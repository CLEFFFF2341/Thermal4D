"""Run the unchanged upstream train.py and couple its full checkpoints to the four RNG states."""
import hashlib
import json
import os
from pathlib import Path
import random
import runpy
import sys
import time
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dtg_ply_stream import save_ply
from dtg_knn_arrays import query_neighbors
from scene.gaussian_model import GaussianModel
from utils import extra_utils
model=Path(sys.argv[sys.argv.index("--model_path")+1])
finish_probe=None
if os.environ.get("DTG_DIAGNOSE_FINITE")=="1":
    from dtg_finite_probe import install
    finish_probe=install(model,probe_raster=True)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def atomic_save(value, dest):
    temp=dest.with_suffix(dest.suffix+".tmp")
    native_save(value,temp)
    with temp.open("r+b") as durable:
        os.fsync(durable.fileno())
    os.replace(temp,dest)


def record(value, path, *args, **kwargs):
    if not isinstance(path,(Path,str)) or not Path(path).name.startswith("chkpnt"):
        return native_save(value,path,*args,**kwargs)
    dest=Path(path)
    save_started=time.perf_counter()
    params,step=value
    assert len(params)==23 and dest.name==f"chkpnt{step}.pth"
    atomic_save(value,dest)
    state=dict(iteration=step, model_sha256=digest(dest), python=random.getstate(), numpy=np.random.get_state(),
               torch_cpu=torch.get_rng_state(), torch_cuda=torch.cuda.get_rng_state_all(),
               elapsed_seconds=restored_time+time.monotonic()-started)
    loop = sys._getframe(1).f_locals
    state["knn_previous_count"] = loop["prev_num_pts"]
    if loop["prev_num_pts"] == len(params[1]):
        state["knn_cache"] = (loop["neighbor_sq_dist"], loop["neighbor_indices"].detach().cpu().numpy())
    atomic_save(state, dest.with_suffix(".rng.pt"))
    checkpoint_writes.append(dict(iteration=step,wall_seconds=time.perf_counter()-save_started,
                                  additional_diagnostic_checkpoint=step%2500!=0))


def check_state(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype and torch.equal(actual, expected)
    elif isinstance(expected, np.ndarray):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype and np.array_equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, val in expected.items():
            check_state(actual[key], val)
    elif isinstance(expected, (list, tuple)):
        for a, b in zip(actual, expected, strict=True):
            check_state(a, b)
    else:
        assert actual == expected


def restore_knn(points, count):
    global saved_neighbors
    if saved_neighbors is None:
        return query_neighbors(extra_utils.o3d, points, count)
    distances, indices = saved_neighbors
    assert distances.shape == indices.shape == (len(points), count)
    saved_neighbors = None
    return distances, indices


def restore_with_rng(self, params, options):
    native_restore(self,params,options)
    for name,index in (("xyz_gradient_accum_rgb",17),("xyz_gradient_accum_th",18),("denom_rgb",19),("denom_th",20)):
        # training_setup in the upstream restore resets these four modality accumulators.
        setattr(self,name,params[index])
    check_state(self.capture(), params)
    snapshot=torch.load(resume.with_suffix(".rng.pt"),map_location="cpu",weights_only=False)
    assert snapshot["model_sha256"]==digest(resume)
    assert resume.name==f"chkpnt{snapshot['iteration']}.pth"
    random.setstate(snapshot["python"])
    np.random.set_state(snapshot["numpy"])
    torch.set_rng_state(snapshot["torch_cpu"])
    torch.cuda.set_rng_state_all(snapshot["torch_cuda"])
    check_state(random.getstate(), snapshot["python"])
    check_state(np.random.get_state(), snapshot["numpy"])
    check_state(torch.get_rng_state(),snapshot["torch_cpu"])
    check_state(torch.cuda.get_rng_state_all(),snapshot["torch_cuda"])
    global restored_time, saved_neighbors
    restored_time=snapshot["elapsed_seconds"]
    if "knn_previous_count" in snapshot:
        previous_count = snapshot["knn_previous_count"]
    else:
        # Older snapshots need evidence from the original pre-densification progress record.
        previous_count = int(os.environ["DTG_RESUME_PRE_DENSIFY_POINTS"])
    saved_neighbors = snapshot.get("knn_cache")
    assert (saved_neighbors is not None) == (previous_count == len(params[1]))
    receipt = dict(iteration=snapshot["iteration"], model_sha256=snapshot["model_sha256"],
                   rng_sidecar_sha256=digest(resume.with_suffix(".rng.pt")), elapsed_seconds=restored_time,
                   native_checkpoint_fields_verified=len(params), rng_states_verified=["python","numpy","torch_cpu","torch_cuda"],
                   optimizer_groups=len(self.optimizer.param_groups), optimizer_states=len(self.optimizer.state),
                   knn_previous_count=previous_count, current_points=len(params[1]), reuse_knn=saved_neighbors is not None)
    (resume.parent/f"recovery_{snapshot['iteration']}.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")


started=time.monotonic()
restored_time=0.
checkpoint_writes=[]
native_save=torch.save
torch.save=record
GaussianModel.save_ply=save_ply
saved_neighbors=None
extra_utils.o3d_knn=restore_knn
resume=None
if "--start_checkpoint" in sys.argv:
    native_restore=GaussianModel.restore
    resume=Path(sys.argv[sys.argv.index("--start_checkpoint")+1]).resolve()
    GaussianModel.restore=restore_with_rng
try:
    runpy.run_path("train.py",run_name="__main__")
finally:
    torch.save=native_save
    if finish_probe is not None:
        finish_probe()
seconds=time.monotonic()-started
runtime=dict(wall_seconds_including_loading=restored_time+seconds,
             current_run_seconds=seconds, resumed_run_seconds=restored_time,
             checkpoint_writes=checkpoint_writes,
             peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
             peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30, gpu=torch.cuda.get_device_name(0),
             torch=torch.__version__, cuda=torch.version.cuda, cpu_threads=torch.get_num_threads())
runtime_path=model/"runtime.json"
runtime_path.write_text(json.dumps(runtime,indent=2),encoding="utf8")
for path in (runtime_path, model/"cfg_args", model/"point_cloud/iteration_30000/point_cloud.ply",
             model/"point_cloud/iteration_30000/deformation.pth", model/"finite_probe_runtime.json"):
    if path.exists():
        with path.open("r+b") as durable:
            os.fsync(durable.fileno())
