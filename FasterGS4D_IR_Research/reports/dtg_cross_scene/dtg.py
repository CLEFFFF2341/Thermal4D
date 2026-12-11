"""Run the matched native DTG stages for one corrected DTG scene."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEPLOY = ROOT / "deployment"
PREVIOUS = ROOT / "reports/pourhotwater_sfm_dtg"
sys.path[:0] = [str(ROOT), str(DEPLOY)]
from generalization_faster import digest, read, save
from run_center_mixture_split import split_lock

NATIVE = ROOT.parent / "DTG"
PLY = "point_cloud/iteration_30000/point_cloud.ply"
NETWORK = "point_cloud/iteration_30000/deformation.pth"
INFERENCE = ("cfg_args", PLY, NETWORK)


def utc():
    return datetime.now(timezone.utc).isoformat()


def link(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        try:
            dest.hardlink_to(src)
        except OSError:
            shutil.copyfile(src, dest)
    if digest(src) != digest(dest):
        raise ValueError(f"Artifact disagrees with source: {dest}")


class Experiment:
    def __init__(self, scene):
        config, = NATIVE.glob(f"arguments/*/{scene}.py")
        if not scene.isalnum() or scene == "default":
            raise ValueError(scene)
        self.scene = scene
        self.config = config
        self.report = HERE / scene / "dtg"
        self.art = ROOT / "artifacts/dtg_cross_scene" / scene / "dtg"
        self.out = ROOT / "output/dtg_cross_scene" / scene / "dtg"
        self.data = ROOT / ".runtime/dtg_cross_scene" / scene / "faster"
        self.source = self.data.parent / "dtg" / scene
        self.geometry = HERE / "geometry" / scene / "ready.json"
        self.manifest = read(self.data / "alignment.json")
        ready = read(self.geometry)
        self.hashes = dict(alignment_sha256=digest(self.data / "alignment.json"),
                           points_sha256=digest(self.data / "points3d.ply"))
        assert all(value in str(ready) for value in self.hashes.values()) and ready["scene"] == scene
        assert (self.manifest["width"], self.manifest["height"]) == (320, 240)
        for band in ("rgb", "thermal"):
            assert digest(self.source / band / "points3D.ply") == self.hashes["points_sha256"]
            ids = read(self.source / band / "dataset.json")
            for key, split in (("train_ids","train"), ("val_ids","test")):
                subset = set(ids[key])
                names = [i+".png" for i in ids["ids"] if i in subset]
                assert len(names) == len(subset) and names == [r[band] for r in self.manifest[split]]

    def endpoint(self, stage):
        receipt = read(self.report / ("train.json" if stage == "base" else "polish.json"))
        assert all(receipt[k] == h for k,h in self.hashes.items())
        for item in INFERENCE:
            assert digest(self.art/stage/item) == receipt["files"][item]
        return receipt


def run_native(logs, argv, env):
    logs.mkdir(parents=True, exist_ok=True)
    with (logs/"stdout.log").open("wb") as out, (logs/"stderr.log").open("wb") as err:
        started = time.monotonic()
        proc = subprocess.Popen(argv, cwd=ROOT, stdout=out, stderr=err, env=env)
        save(logs/"process.json", dict(pid=proc.pid, started_utc=utc(), command=argv))
        code = proc.wait()
        seconds = time.monotonic()-started
    return dict(exit=code, seconds=seconds, finished_utc=utc(), stdout_sha256=digest(logs/"stdout.log"),
                stderr_sha256=digest(logs/"stderr.log"))


def all_attempt_times(folder):
    exits = [read(launch.with_name("exit.json")) for launch in sorted(folder.glob("*/launch.json"))]
    if not exits:
        raise ValueError(f"No native training attempts under {folder}")
    seconds = [item["seconds"] for item in exits]
    bounds = [item.get("seconds_bounds", [value, value]) for item, value in zip(exits, seconds)]
    if any(not (0 <= low <= value <= high) for (low, high),value in zip(bounds, seconds)):
        raise ValueError("Invalid native training duration bounds")
    return dict(all_attempts_seconds=sum(seconds), all_attempts_seconds_bounds=[sum(side) for side in zip(*bounds)],
                all_attempts_seconds_estimated=any(low != high for low,high in bounds))


def train(x):
    from generalization_dtg import inputs
    from audit_dtg_finite_checkpoint import audit
    from archive_generalization_dtg import verify_export
    import torch
    import numpy as np
    from plyfile import PlyData
    seed = getattr(x, "seed", 0)
    seed_binding = getattr(x, "seed_binding", None)
    if seed:
        if seed_binding is None or x.report.resolve() == (HERE/x.scene/"dtg").resolve():
            raise ValueError("A nonzero DTG seed requires an isolated binding and report directory")
    if (x.report/"train.json").is_file():
        assert x.endpoint("base")["seed"] == seed
        return
    model = x.out / "training"
    config, settings, sizes, sources = inputs(x.scene, x.source)
    assert settings["OptimizationParams"]["iterations"] == 30000 and settings["ModelHiddenParams"]["total_num_frames"] == sizes["train_ids"]
    build = read(PREVIOUS/"covariance_numeric/point17680/build.json")
    adjoint = ROOT/build["extension"]
    assert digest(adjoint) == build["extension_sha256"]
    wrapper = [PREVIOUS/"backward_entry.py", adjoint, PREVIOUS/"knn_entry.py",
               PREVIOUS/"memory_code/remat.py", DEPLOY/"generalization_dtg_train.py"]
    if seed:
        wrapper.insert(0, seed_binding)
    sources.update({str(p):digest(p) for p in [*wrapper, PREVIOUS/"knn_isolated.py", Path(__file__)]})
    attempts = sorted((x.report/"attempts").glob("*/launch.json"))
    number = len(attempts)+1
    logs = x.out/"attempts"/f"{number:03d}"
    evidence = x.report/"attempts"/f"{number:03d}"
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", PYTHONFAULTHANDLER="1",
               DTG_DIAGNOSE_FINITE="1", DTG_KNN_ISOLATED_LOG=str(logs/"knn.jsonl"))
    if seed:
        env.update(DTG_SEED_CONTRACT=str(x.seed_contract),DTG_SEED_RECEIPT=str(evidence/"seed_initial.json"))
    argv = [sys.executable,"-X","utf8","-B",str(NATIVE/"deployment/run.py"),*map(str,wrapper),
            "-s",str(x.source),"--configs",str(config),"--model_path",str(model),"--expname",f"{x.scene}_matched_dtg_s{seed}",
            "-r","2","--save_iterations","30000","--checkpoint_iterations",*map(str,range(500,30001,500))]
    resume = None
    if attempts:
        old = read(attempts[0])
        assert old["inputs"] == x.hashes and old["effective_config"] == settings
        if seed:
            assert old["seed"] == seed and old["seed_contract_sha256"] == digest(x.seed_contract)
            assert old["sources"] == sources
        import re
        cuts = sorted((int(re.fullmatch(r"chkpnt(\d+)\.pth", p.name)[1]),p) for p in model.glob("chkpnt*.pth"))
        for at,p in reversed(cuts):
            if seed and at == 30000 and not all((model/item).is_file() for item in ("runtime.json",*INFERENCE)):
                # The supervisor may have lost power during final export. Reuse the previous
                # fully bound seed checkpoint to run the terminal segment again.
                continue
            sidecar = p.with_suffix(".rng.pt")
            if not sidecar.is_file():
                continue
            from zipfile import BadZipFile
            try:
                with ZipFile(p) as z, ZipFile(sidecar) as zr:
                    if z.testzip() is not None or zr.testzip() is not None:
                        continue
            except BadZipFile:
                continue
            rng = torch.load(sidecar, map_location="cpu", weights_only=False)
            if seed and (rng.get("experiment_seed") != seed or rng.get("seed_contract_sha256") != digest(x.seed_contract)):
                raise ValueError(f"Independent seed checkpoint lineage mismatch: {sidecar}")
            if rng["iteration"] == at and rng["model_sha256"] == digest(p):
                checked = audit(p)
                bad = [name for name,v in checked["tensors"].items() if v["nonfinite"] and
                       not (name.endswith("/exp_avg_sq") and v.get("positive_infinity")==v["nonfinite"])]
                if not bad:
                    resume=at
                    break
        if resume and resume < 30000:
            argv += ["--start_checkpoint",str(model/f"chkpnt{resume}.pth")]
    if resume != 30000 or not (model/"runtime.json").is_file():
        if resume == 30000:
            raise RuntimeError("Terminal checkpoint exists without a runtime receipt; check the source process")
        seed_info = dict(seed=seed,seed_contract_sha256=digest(x.seed_contract)) if seed else {}
        save(evidence/"launch.json",dict(scene=x.scene, step=resume or 0, inputs=x.hashes, sources=sources, **seed_info,
                                          command=argv, effective_config=settings, started_utc=utc()))
        exit_record = run_native(logs,argv,env)
        save(evidence/"exit.json",exit_record)
        if exit_record["exit"]:
            raise RuntimeError(f"Native training exited {exit_record['exit']}. Logs: {logs}")
    runtime = read(model/"runtime.json")
    checked = audit(model/"chkpnt30000.pth")
    assert checked["step"]==30000 and digest(model/"input.ply")==x.hashes["points_sha256"]
    exceptional = {k:v["nonfinite"] for k,v in checked["tensors"].items() if v["nonfinite"]}
    for k,n in exceptional.items():
        assert k.endswith("/exp_avg_sq") and checked["tensors"][k].get("positive_infinity")==n
    rng = torch.load(model/"chkpnt30000.rng.pt",map_location="cpu",weights_only=False)
    assert rng["iteration"]==30000 and rng["model_sha256"]==checked["sha256"]
    seed_info = {}
    if seed:
        assert rng.get("experiment_seed") == seed and rng.get("seed_contract_sha256") == digest(x.seed_contract)
        seed_info = dict(seed_contract_sha256=digest(x.seed_contract),terminal_rng_sha256=digest(model/"chkpnt30000.rng.pt"))
    points = PlyData.read(model/PLY)["vertex"].data
    assert all(np.isfinite(points[n]).all() for n in points.dtype.names)
    export = verify_export(model,points)
    for name in INFERENCE:
        link(model/name,x.art/"base"/name)
    for name in ("chkpnt30000.pth","chkpnt30000.rng.pt"):
        with ZipFile(model/name) as z:
            assert z.testzip() is None
        link(model/name,x.art/"state"/name)
    save(x.report/"train.json",dict(scene=x.scene,method="DTG",seed=seed,iterations=30000,status="complete", **seed_info,
        files={n:digest(model/n) for n in INFERENCE},verified_export=export,full_checkpoint_sha256=checked["sha256"],
        native_nonfinite_fields=exceptional,geometry_sha256=digest(x.geometry),**x.hashes,
        seconds_including_preload_and_save=runtime["wall_seconds_including_loading"],
        **all_attempt_times(x.report/"attempts"),
        runtime=runtime,train_frames=sizes["train_ids"],test_frames=sizes["val_ids"],source_sha256=sources))


def render(x,stage):
    from PIL import Image
    import numpy as np
    from zipfile import ZipInfo
    weights=x.endpoint(stage)
    dest=x.out/f"render_{stage}"
    receipt=x.report/f"render-{stage}.json"
    if receipt.is_file():
        record=read(receipt)
        if record["model_files"]==weights["files"] and all(digest(x.art/stage/n)==h for n,h in record["archives"].items()):
            return
    for name in INFERENCE:
        link(x.art/stage/name,dest/name)
    argv=[sys.executable,"-X","utf8","-B",str(NATIVE/"deployment/run.py"),str(HERE/"dtg_views.py"),
          "-s",str(x.source),"--model_path",str(dest),"--configs",str(x.config),"-r","2","--iteration","30000","--skip_video"]
    env=dict(os.environ,DTG_ALIGNMENT=str(x.data/"alignment.json"),PYTHONUNBUFFERED="1")
    result=run_native(dest/"logs",argv,env)
    if result["exit"]:
        raise RuntimeError(f"Render failed; see {dest/'logs/stderr.log'}")
    archives={}
    for split, rows in ((s,x.manifest[s]) for s in ("train","test")):
        rgb=dest/split/"ours_30000"/f"{split}_rgb"
        thermal=rgb.with_name(f"{split}_thermal")
        names=[f"{i:05d}.png" for i in range(len(rows))]
        assert sorted(p.name for p in (rgb/"renders").glob("*.png"))==names
        target=x.art/stage/f"{split}_rgb.zip"
        with ZipFile(target.with_suffix(".tmp"),"w") as z:
            for row,name in zip(rows,names,strict=True):
                for band,folder in (("rgb",rgb),("thermal",thermal)):
                    with Image.open(x.data/band/row[band]) as gt, Image.open(folder/"gt"/name) as original:
                        assert np.array_equal(np.asarray(gt.convert("RGB")),np.asarray(original.convert("RGB"))),row
                z.writestr(ZipInfo(name),(rgb/"renders"/name).read_bytes())
        target.with_suffix(".tmp").replace(target)
        archives[target.name]=digest(target)
    save(receipt,dict(scene=x.scene,stage=stage,model_files=weights["files"],archives=archives,
         camera_checks=read(dest/"native_camera_checks.json"),forward="installed DTG CUDA",command=argv,**x.hashes))


def polish(x):
    from dtg_polish_forward import load_scene,render_scene
    from fit_dtg_rgb_polish import optimize
    from fit_native_rgb_polish import array_sha
    from gaussian_cpu_render import compare_native
    from render_dtg_rgb_polish import export_ply
    from generalization_dtg import inputs
    import numpy as np
    import tempfile
    base=x.endpoint("base")
    if (x.report/"polish.json").is_file():
        x.endpoint("refined")
        return
    settings=inputs(x.scene,x.source)[1]["ModelHiddenParams"]
    levels=(settings["min_embeddings"],settings["max_embeddings"])
    assert settings["change_thermal_geo"] and settings["use_coarse_temporal_embedding"]
    manifest=x.manifest["train"]
    rows=[dict(r,rgb=str(x.data/"rgb"/r["rgb"])) for r in manifest]
    def load():
        return load_scene(x.art/"base"/PLY,deformation_sha=base["files"][NETWORK],expected_routes=None,temporal_levels=levels)
    check=load()
    native=x.out/"render_base/train/ours_30000/train_rgb/renders"
    n=len(rows)
    samples=sorted({0,1,n//2-(n//2%2),n//2-(n//2%2)+1,n-2,n-1})
    parity=[dict(index=i,**compare_native(render_scene(check,rows[i]),native/f"{i:05d}.png")) for i in samples]
    save(x.report/"polish_forward_check.json",dict(frames=parity,passed=all(r["passed"] for r in parity)))
    if not all(r["passed"] for r in parity):
        raise ValueError("Training RGB calibration differs from the stock renderer")
    del check
    started=time.monotonic()
    scene=load()
    seen={}
    total,epochs=optimize(scene,rows,seen)
    assert len(epochs)==3 and len(seen)==len(rows) and all(0<e["step"]["max_stored_bound_px"]<=0.25 for e in epochs)
    assert set(seen)=={r["rgb"] for r in rows}
    frozen=np.ones(len(total),dtype=bool)
    frozen[scene["ids"]]=False
    assert not np.any(total[frozen]) and np.isfinite(total).all()
    stage=x.art/"refined"
    stage.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=x.art) as folder:
        path=Path(folder)/"delta.npz"
        np.savez_compressed(path,delta_means=total)
        raw,final=export_ply((x.art/"base"/PLY).read_bytes(),total,expected_points=len(total))
        np.testing.assert_array_equal(final,scene["means"]+total)
        path.replace(x.art/"delta.npz")
        temp=Path(folder)/"point_cloud.ply"
        temp.write_bytes(raw)
        (stage/PLY).parent.mkdir(parents=True,exist_ok=True)
        temp.replace(stage/PLY)
    for name in ("cfg_args",NETWORK):
        link(x.art/"base"/name,stage/name)
    files={n:digest(stage/n) for n in INFERENCE}
    save(x.report/"polish.json",dict(scene=x.scene,method="DTG",iterations=30000,seed=0,
        files=files,base_files=base["files"],base_receipt_sha256=digest(x.report/"train.json"),
        delta_sha256=digest(x.art/"delta.npz"),final_means_sha256=array_sha(final),
        point_count=len(total),rgb_routed_points=len(scene["ids"]),thermal_only_points_unchanged=int(frozen.sum()),
        temporal_levels=levels,epochs=epochs,optimization_epochs=3,rgb_view_visits=3*n,test_images_opened=0,
        training_rgb_sha256=seen,seconds_including_export=time.monotonic()-started,**x.hashes))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene")
    cli.add_argument("stage",choices=("train","render-base","polish","render-refined"))
    args=cli.parse_args()
    x=Experiment(args.scene)
    with split_lock(ROOT/".runtime/dtg_cross_scene"/args.scene/f"dtg-{args.stage}.lock"):
        if args.stage=="train":
            train(x)
        elif args.stage=="polish":
            polish(x)
        else:
            render(x,args.stage.split("-")[1])


if __name__=="__main__":
    main()

