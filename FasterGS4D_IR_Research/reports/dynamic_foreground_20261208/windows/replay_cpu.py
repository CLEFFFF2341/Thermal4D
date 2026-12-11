"""Independently replay fixed core/overlap query cameras from the bundled weights alone."""
import argparse
from io import BytesIO
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
from zipfile import ZipFile

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0,str(ROOT/"deployment"))
from gaussian_cpu_geometry import load_model
from gaussian_cpu_render import project, _rgb_sh, blend, to_png_codes
from generalization_faster import digest, read, save


def audit(scene, seed):
    report = HERE/scene/f"seed{seed}"
    rec = read(report/"render_base.json")
    bundle = ROOT/rec["checkpoint_path"]
    pred = ROOT/rec["predictions"]["test"]["path"]
    ready = read(ROOT/"reports/dtg_cross_scene/geometry"/scene/"ready.json")
    source = Path(ready["faster_dataset"])/"alignment.json"
    if ((digest(bundle),digest(pred),digest(source)) !=
            (rec["checkpoint_sha256"],rec["predictions"]["test"]["sha256"],rec["cameras_sha256"])):
        raise ValueError("archive or camera identity")
    query = read(source)["test"]
    anchors = (0,1/8,5/16,11/32,6/16,1/2,10/16,21/32,11/16,7/8,1)
    rows = []
    with tempfile.TemporaryDirectory() as tmp, ZipFile(bundle) as archive, ZipFile(pred) as native:
        spec = json.loads(archive.read("model.json"))
        if spec["windows"] != [[0.,.375],[.3125,.6875],[.625,1.]]:
            raise ValueError("unregistered supports")
        models = []
        for i, e in enumerate(spec["experts"]):
            wt = Path(tmp)/f"w{i}.pt"
            with archive.open(e["file"]) as inp, wt.open("wb") as out:
                shutil.copyfileobj(inp,out,length=1<<20)
            models.append(load_model(wt,e["sha256"]))
        lo, hi = spec["training_time_domain"]
        normalized = np.clip([(r["timestamp"]-lo)/(hi-lo) for r in query],0.,1.)
        for x in anchors:
            for side in ("left","right"):
                possible = [i for i,r in enumerate(query) if f"_{side}_" in r["rgb"]]
                idx = min(possible,key=lambda i:abs(normalized[i]-x))
                t = normalized[idx]
                active = [j for j,(a,b) in enumerate(spec["windows"]) if a <= t <= b]
                if len(active) == 2:
                    a,b = spec["windows"][active[1]][0],spec["windows"][active[0]][1]
                    w = math.sin(.5*math.pi*((t-a)/(b-a)))**2
                    weights = [1-w,w]
                elif len(active) == 1:
                    weights = [1.]
                else:
                    raise ValueError("invalid active window set")
                mixture = np.zeros((240,320,3),np.float32)
                for j,w in zip(active,weights,strict=True):
                    a,b = spec["windows"][j]
                    local_view = {**query[idx],"timestamp":(t-a)/(b-a)}
                    ids, params, pos = project(models[j],local_view)
                    rgb, _ = blend(params, _rgb_sh(models[j], ids, pos), np.zeros(3,np.float32), 240, 320)
                    mixture += np.clip(rgb,0,1)*w
                with Image.open(BytesIO(native.read(f"{idx:05d}.png"))) as img:
                    codes = np.asarray(img)
                error = np.abs(to_png_codes(mixture).astype(np.int16)-codes)
                rows.append(dict(index=idx,camera=side,time=float(t),anchors_at=float(x),active=active,weights=weights,
                                 mean_abs_channel_codes=float(error.mean()),max_abs_channel_codes=int(error.max()),
                                 fraction_abs_error_over_2=float((error>2).mean())))
        del models
        # Explicitly drop the last memmaps before Windows removes the temporary directory.
        import gc
        gc.collect()
    maximum = max(r["mean_abs_channel_codes"] for r in rows)
    fraction = max(r["fraction_abs_error_over_2"] for r in rows)
    if len(set(r["index"] for r in rows)) != 22 or maximum > .25 or fraction > .001:
        raise ValueError(f"CPU/native disagreement on fixed test sample: {maximum}, {fraction}")
    save(report/"independent_cpu_replay.json",dict(status="passed",method=rec["method"],scene=scene,seed=seed,
         cpu_model_inputs=["three checkpoints in experts.zip", "calibrated query focal, pose and timestamp"],
         rgb_ir_target_images_opened=0, torch_imported="torch" in sys.modules, sample_frames=len(rows),
         max_frame_mean_abs_channel_codes=maximum, max_frame_fraction_abs_error_over_2=fraction,
         checkpoint_sha256=digest(bundle),native_test_zip_sha256=digest(pred),alignment_sha256=digest(source),
         script_sha256=digest(__file__), native_replay_rows=rows))
    print(f"{scene} seed {seed}: {len(rows)} query PNGs, maximum mean RGB error {maximum:.8f} codes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene")
    cli.add_argument("seed",type=int)
    args = cli.parse_args()
    audit(args.scene,args.seed)
