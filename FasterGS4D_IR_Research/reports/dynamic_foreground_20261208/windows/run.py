"""Train, render and score three time-local native FasterGS4D+IR experts sequentially."""
import argparse
from functools import wraps
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import numpy as np
from PIL import Image
import yaml

from windows import (ART, CAP, HERE, ROOT, STEPS, STORE, WINDOWS, bound, config_for, digest, geom,
                     global_time, local_time, prepare, read, require, routing, save)
from deployment.faster_cuda_memory import install as install_cache
from deployment.run_center_mixture_split import split_lock
from reports.dtg_cross_scene.faster import native_framework
from reports.dynamic_foreground_20261208.evaluation.evaluate import run_evaluation, validate_native_views

RGB_ONLY = False
TIMING = None


def method():
    if TIMING:
        return "time_windows_sampling_"+TIMING
    return "time_windows_rgb" if RGB_ONLY else "time_windows"


def variant_dir(root):
    if TIMING:
        return root/("sampling_"+TIMING)
    return root/"rgb_controls" if RGB_ONLY else root


def install_schedule(trainer, plan):
    # Rounded thirds produce alternating 33/34-step gaps. Splitting each list into
    # three arithmetic progressions lets the native scheduler skip every unused step.
    cls = type(trainer)
    fired = {k: [] for k in plan}
    for name, iterations in plan.items():
        original = getattr(cls, name)
        original.active = False
        for offset in range(min(3, len(iterations))):
            steps = iterations[offset::3]
            spacing = steps[1]-steps[0] if len(steps) > 1 else 1
            require(steps == list(range(steps[0], steps[-1]+1, spacing)), f"schedule spacing {name}")
            @wraps(original)
            def run(self, step, data, func=original, target=fired[name]):
                target.append(step)
                return func(self, step, data)
            run.active = True
            run.start_iteration, run.end_iteration, run.iteration_stride = steps[0], steps[-1], spacing
            setattr(cls, f"window_schedule_{name}_{offset}", run)
    return fired


def folder(scene, seed):
    return variant_dir(HERE) / scene / f"seed{seed}"


def expert_train(scene, seed, idx):
    report = folder(scene, seed)/f"w{idx}"
    done = report/"train.json"
    prep_path = HERE/scene/"prepare.json"
    prepared = read(prep_path)
    if done.exists():
        rec = read(done)
        require(rec["preparation_sha256"] == digest(prep_path) and rec["iterations"] == STEPS and
                rec["seed"] == seed and rec["expert"] == idx, "existing receipt identity")
        bound(Path(rec["checkpoint"]), rec["checkpoint_sha256"])
        return
    local = STORE/scene/f"w{idx}"
    spec = prepared["windows"][idx]
    rows = read(bound(local/"alignment.json", spec["training_manifest_sha256"]))["train"]
    bound(local/"points3d.ply", prepared["points_sha256"])
    config = report/"config.yaml"
    report.mkdir(parents=True, exist_ok=True)
    conf = config_for(scene, seed, idx, prepared)
    if RGB_ONLY:
        conf["TRAINING"]["THERMAL_WEIGHT"] = 0.0
        conf["TRAINING"]["MODEL_NAME"] += "_rgb"
    if TIMING:
        conf["TRAINING"]["MODEL_NAME"] += "_sampling_"+TIMING
    config.write_text(yaml.safe_dump(conf, sort_keys=False), encoding="utf8", newline="\n")
    attempts = report/"attempts"
    attempts.mkdir(exist_ok=True)
    attempt = attempts / f"{len(list(attempts.glob('[0-9]*')))+1:03d}"
    attempt.mkdir()
    started = time.perf_counter()
    with native_framework(config) as (torch, _, datasets, methods):
        ds = datasets.get_dataset("DTGAligned", local)
        require(not ds.data["test"], "unexpected test observations in training")
        for i, (view, row) in enumerate(zip(ds.data["train"], rows, strict=True)):
            require(view.frame_idx == i and view._rgb.path.name == row["rgb"] and
                    abs(view.timestamp-row["timestamp"]) <= 1e-7 and abs(view.camera.focal_x-row["focal"]) <= 1e-6 and
                    np.allclose(view.c2w_numpy[:3], np.asarray(row["c2w"])[:3], rtol=0, atol=1e-6), "native train view")
        trainer = methods.get_training_instance("FasterGS4D")
        if TIMING:
            from reports.dynamic_foreground_20261208.thermal_time.sampling import install
            install(trainer,scene,seed,idx,prepared,TIMING,report)
        fired = install_schedule(trainer, prepared["schedule"])
        install_cache(trainer, torch, attempt/"iterations.jsonl")
        torch.cuda.reset_peak_memory_stats()
        save(attempt/"launch.json", dict(scene=scene, seed=seed, expert=idx, pid=os.getpid(), config_sha256=digest(config),
             output=str(trainer.output_directory), script_sha256=digest(__file__), windows_sha256=digest(HERE/"windows.py"),
             source_sha256={name:digest(ROOT/"src"/name) for name in
                            ("Methods/FasterGS4D/Model.py", "Methods/FasterGS4D/Trainer.py", "Datasets/DTGAligned.py")}))
        opt = time.perf_counter()
        trainer.run(ds)
        seconds = time.perf_counter()-opt
        g = trainer.model.gaussians
        require(fired == prepared["schedule"] and trainer.model.num_iterations_trained == STEPS and
                len(g.spatial_means) <= CAP and (g.thermal_dc is None) == RGB_ONLY and g.active_sh_degree == 3, "incomplete training")
        source = trainer.checkpoint_directory/"final.pt"
        rec = dict(scene=scene, seed=seed, expert=idx, train_views=len(rows), iterations=STEPS, gaussians=len(g.spatial_means),
                   limit=CAP, active_sh_degree=g.active_sh_degree, thermal_weight=trainer.THERMAL_WEIGHT,
                   schedule_verified=True, checkpoint=str(source), checkpoint_sha256=digest(source),
                   config_sha256=digest(config), preparation_sha256=digest(prep_path),
                   optimizer_seconds=seconds, seconds_including_preload_and_save=time.perf_counter()-started,
                   peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30, attempt=attempt.name)
        save(done, rec)
        print(f"{scene} seed {seed} expert {idx}: {STEPS} steps; {rec['gaussians']} Gaussians")


def package(scene, seed, prepared):
    report = folder(scene, seed)
    artifacts = variant_dir(ART)/scene/f"seed{seed}"
    artifacts.mkdir(parents=True, exist_ok=True)
    bundle = artifacts/"experts.zip"
    experts = [read(report/f"w{i}/train.json") for i in range(3)]
    require(all(r["preparation_sha256"] == digest(HERE/scene/"prepare.json") and
                (r["scene"], r["seed"], r["expert"], r["iterations"]) == (scene, seed, i, STEPS)
                for i, r in enumerate(experts)), "expert identity")
    model = dict(format="three_native_fastergs4d_time_experts_v1", scene=scene, seed=seed, windows=WINDOWS,
                 training_time_domain=prepared["training_time_domain"], routing="raised_cosine",
                 experts=[dict(file=f"w{i}/final.pt", sha256=r["checkpoint_sha256"]) for i,r in enumerate(experts)])
    with tempfile.TemporaryDirectory(dir=artifacts) as tmp:
        pending = Path(tmp)/bundle.name
        with ZipFile(pending, "w", compression=ZIP_STORED) as z:
            z.writestr(ZipInfo("model.json"), json.dumps(model, separators=(",", ":")).encode())
            for r, e in zip(experts, model["experts"], strict=True):
                source = bound(Path(r["checkpoint"]), e["sha256"])
                with source.open("rb") as inp, z.open(ZipInfo(e["file"]), "w") as out:
                    shutil.copyfileobj(inp, out, length=1<<20)
        with ZipFile(pending) as z:
            require(z.testzip() is None, "expert bundle CRC")
        pending.replace(bundle)
    save(report/"train.json", dict(scene=scene, method=method(), seed=seed, iterations=sum(r["iterations"] for r in experts),
         total_gaussians=sum(r["gaussians"] for r in experts), cap=3*CAP, stage="base", checkpoint_sha256=digest(bundle),
         checkpoint_path=bundle.relative_to(ROOT).as_posix(), experts=experts, geometry_sha256=prepared["geometry_sha256"],
         protocol_sha256=prepared["protocol_sha256"], preparation_sha256=digest(HERE/scene/"prepare.json"),
         seconds_including_preload_and_save=sum(r["seconds_including_preload_and_save"] for r in experts)))


def train(scene, seed):
    report = folder(scene, seed)
    done = report/"train.json"
    if done.is_file():
        rec = read(done)
        require(rec["iterations"] == 30000 and (rec["seed"], rec["scene"]) == (seed, scene), "bad training receipt")
        bound(ROOT/rec["checkpoint_path"], rec["checkpoint_sha256"])
        return
    prepared = prepare(scene)
    for idx in range(3):
        command=[sys.executable,"-B","-X","utf8","-u",__file__,"expert",scene,str(seed),"--index",str(idx),
                 *(["--rgb"] if RGB_ONLY else []),*(["--timing",TIMING] if TIMING else [])]
        expert=report/f"w{idx}"
        for retry in range(3):
            prior=set(expert.glob("attempts/*/launch.json"))
            started=time.perf_counter()
            process=subprocess.run(command,cwd=ROOT)
            if process.returncode==0:
                break
            # The optimizer is invoked only after the launch receipt is written.
            # Retry a native startup access violation only when no optimizer was launched.
            if (os.name!="nt" or (process.returncode & 0xffffffff)!=0xc0000005 or retry==2
                    or set(expert.glob("attempts/*/launch.json"))!=prior):
                process.check_returncode()
            expert.mkdir(parents=True,exist_ok=True)
            record=expert/"startup_retries.json"
            failures=read(record) if record.exists() else []
            failures.append(dict(exit_code=process.returncode,elapsed_seconds=time.perf_counter()-started,
                                 new_optimizer_launches=0))
            save(record,failures)
            time.sleep(3)
    package(scene, seed, prepared)


def render(scene, seed):
    report = folder(scene, seed)
    train_path = report/"train.json"
    rec = read(train_path)
    bundle = bound(ROOT/rec["checkpoint_path"], rec["checkpoint_sha256"])
    zp = bundle.with_name("test_rgb.zip")
    saved = report/"render_base.json"
    if saved.exists():
        old = read(saved)
        require(old["train_receipt_sha256"] == digest(train_path), "changed trained model")
        bound(zp, old["predictions"]["test"]["sha256"])
        bound(ROOT/old["native_test_views"]["path"], old["native_test_views"]["sha256"])
        return
    _, data, full = geom(scene)
    prep_path = HERE/scene/"prepare.json"
    prepared = read(bound(prep_path, rec["preparation_sha256"]))
    require((rec["scene"], rec["seed"], rec["method"]) == (scene,seed,method()), "model identity")
    config = bound(report/"w0/config.yaml", rec["experts"][0]["config_sha256"])
    started = time.perf_counter()
    observations = []
    with tempfile.TemporaryDirectory(dir=zp.parent) as tmp, ZipFile(bundle) as packed:
        spec = json.loads(packed.read("model.json"))
        require((spec["scene"],spec["seed"]) == (scene,seed) and spec["windows"] == [list(w) for w in WINDOWS] and
                spec["training_time_domain"] == prepared["training_time_domain"] and len(spec["experts"]) == 3, "model spec")
        weights = []
        for i, e in enumerate(spec["experts"]):
            require(e["file"] == f"w{i}/final.pt" and rec["experts"][i]["checkpoint_sha256"] == e["sha256"], "member")
            wt = Path(tmp)/f"model{i}.pt"
            with packed.open(e["file"]) as src, wt.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1<<20)
            weights.append(bound(wt, e["sha256"]))
        with native_framework(config) as (torch, _, datasets, methods):
            ds = datasets.get_dataset("DTGAligned", data)
            models = [methods.get_model("FasterGS4D", checkpoint=str(w)).eval() for w in weights]
            for i, m in enumerate(models):
                require(m.num_iterations_trained == STEPS and (m.gaussians.thermal_dc is None) == RGB_ONLY and
                        len(m.gaussians.spatial_means) == rec["experts"][i]["gaussians"] <= CAP, "invalid expert")
            renderers = [methods.get_renderer("FasterGS4D", m) for m in models]
            with torch.inference_mode(), ZipFile(Path(tmp)/zp.name, "w") as z:
                for i, (v, row) in enumerate(zip(ds.data["test"], full["test"], strict=True)):
                    t = float(v.timestamp)
                    obs = dict(rgb=v._rgb.path.name, focal=float(v.camera.focal_x), timestamp=t, c2w=v.c2w_numpy[:3].tolist())
                    validate_native_views([obs], [row])
                    u = global_time(t, *spec["training_time_domain"])
                    routing_rows = []
                    mixed = None
                    try:
                        for expert, weight in routing(u):
                            local = local_time(u, expert)
                            v.timestamp = local
                            image = renderers[expert].render_image_inference(v, to_chw=True)["rgb"]
                            require(image.shape == (3,240,320) and image.is_cuda and torch.isfinite(image).all(), "invalid RGB")
                            term = image * weight
                            mixed = term if mixed is None else mixed + term
                            routing_rows.append(dict(expert=expert, time_local=local, weight=weight))
                    finally:
                        v.timestamp = t
                    observations.append(dict(**obs, member=f"{i:05d}.png", experts=routing_rows))
                    pixels = mixed.mul(255).add_(.5).clamp_(0,255).permute(1,2,0).to(torch.uint8).cpu().numpy()
                    buf = BytesIO()
                    Image.fromarray(pixels).save(buf, format="PNG")
                    z.writestr(ZipInfo(f"{i:05d}.png"), buf.getvalue())
        validate_native_views(observations, full["test"])
        with ZipFile(Path(tmp)/zp.name) as z:
            require(z.testzip() is None and len(z.infolist()) == len(full["test"]), "incomplete native archive")
        (Path(tmp)/zp.name).replace(zp)
    views = report/"native_test_views.json"
    save(views, observations)
    forwards = sum(len(r["experts"]) for r in observations)
    require(forwards == prepared["native_test_forwards"], "unexpected forward count")
    save(saved, dict(status="complete", scene=scene, method=method(), seed=seed, stage="base",
         geometry_sha256=prepared["geometry_sha256"], cameras_sha256=prepared["cameras_sha256"],
         points_sha256=prepared["points_sha256"], checkpoint_sha256=rec["checkpoint_sha256"],
         checkpoint_path=rec["checkpoint_path"], train_receipt_sha256=digest(train_path), native_test_forwards=forwards,
         inference_seconds_including_load_export_and_archive=time.perf_counter()-started,
         native_test_views=dict(path=views.relative_to(ROOT).as_posix(), sha256=digest(views)),
         predictions=dict(test=dict(path=zp.relative_to(ROOT).as_posix(), sha256=digest(zp), frames=len(observations)))))


def main():
    global RGB_ONLY, TIMING
    parser = argparse.ArgumentParser(description=__doc__)
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--rgb", action="store_true", help="Matched pure-RGB control with no thermal objective or coefficients")
    controls.add_argument("--timing", choices=("rgb","joint"),help="Use online sampling from train-view timing features")
    parser.add_argument("action", choices=("prepare", "expert", "train", "render", "score", "run"))
    parser.add_argument("scene")
    parser.add_argument("seed", nargs="?", type=int, default=0)
    parser.add_argument("--index", type=int, choices=range(3))
    parser.add_argument("--faster-control-only",action="store_true",help="Score a transfer scene with only a verified Faster baseline")
    opts = parser.parse_args()
    RGB_ONLY = opts.rgb
    TIMING = opts.timing
    scene, seed = opts.scene, opts.seed
    if opts.faster_control_only and scene not in ("DeliverIcePacks","HairDryer","Hotwind","IroningClothes","LightTheCandles","WhiteFoamCovers"):
        parser.error("This scene has a matched DTG control")
    require(seed >= 0 and scene.isalnum(), "bad scene/seed")
    if opts.action == "expert":
        require(opts.index is not None, "expert requires --index")
        with split_lock(STORE/scene/f"seed{seed}_w{opts.index}.lock"):
            expert_train(scene, seed, opts.index)
        return
    with split_lock(STORE/scene/f"seed{seed}.lock"):
        if opts.action == "prepare":
            p = prepare(scene)
            print(scene, [len(w["global_train_indices"]) for w in p["windows"]], p["native_test_forwards"])
        if opts.action in ("train", "run"):
            train(scene, seed)
        if opts.action in ("render", "run"):
            render(scene, seed)
        if opts.action in ("score", "run"):
            if scene == "PourHotWater":
                from pour import evaluate
                evaluate(folder(scene, seed)/"render_base.json")
            else:
                run_evaluation([folder(scene, seed)/"render_base.json"], HERE.parent/"results",opts.faster_control_only)


if __name__ == "__main__":
    main()
