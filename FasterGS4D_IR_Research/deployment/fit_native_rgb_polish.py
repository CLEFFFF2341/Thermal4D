"""Apply three identical RGB-only center-update epochs to native RGB and IR-0.1 baselines."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from fit_gaussian_ir_consensus import read_bound
import fit_rgb_thermal_centers as gn
import gaussian_cpu_center_grad as grad
import gaussian_cpu_geometry as geometry
import gaussian_cpu_render as renderer
import gaussian_rgb_base as rgb_base
from ir_temporal_anchors import frame_key
from run_center_mixture_split import sha, split_lock

ROOT = renderer.ROOT
METHOD = "native_rgb_polish"
ARMS = ("matched_ir", "pure_rgb")
IR_CHECKPOINTS = {
    "seed0": "f58e92344906b0b9c811901022a8350c723ed472d760255ff25c42106aeb94ef",
    "seed1": "94f03ef32df3ee958643796ceebaad67a7ec1b0cf1bfdc8f7e9a80e6ac67917d",
    "official": "ab22577f0bb7a6f1ce2898ab26fa551d4c3ff6f50d6f07fc6854a2e53cca0f0a",
}
REPLAY_SHA = "741fc69f74dcd6ab03daabe9f1c22e3aae06c0c287a0828e16d5acfa440cf496"
REPLAY_EXIT_SHA = "4d7664d52bcb8feee79e8543523d59b031a6f14178f8129c1ba7925497098729"
REPLAY_NPZ_SHA = "7f41a0204f0981f325f2964e93e6c4db5a3782ce73f74b0a324503c18438941c"


def read(path):
    return json.loads(Path(path).read_bytes())


def array_sha(value):
    return hashlib.sha256(memoryview(np.ascontiguousarray(value)).cast("B")).hexdigest()


def training_rows(manifest, split):
    expected_sha = rgb_base.OFFICIAL_MANIFEST if split == "official" else rgb_base.INTERNAL_MANIFEST
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError("Unregistered alignment file")
    data = json.loads(raw)
    if (data["width"], data["height"]) != (renderer.WIDTH, renderer.HEIGHT):
        raise ValueError("Unexpected camera image size")
    rows = []
    for original in data["train"]:
        row = {k: original[k] for k in ("rgb", "c2w", "timestamp", "focal")}
        row["rgb"] = str((manifest.parent / "rgb" / row["rgb"]).resolve())
        rows.append(row)
    expected = [i for i in range(736) if split == "official" or i % 16 not in (6, 9)]
    if ([frame_key(row)[1] for row in rows] != expected or len({row["rgb"] for row in rows}) != len(rows)):
        raise ValueError("RGB optimization row identity/order differs from the registered partition")
    return rows, expected_sha


def optimize(base, rows, digests):
    """Each epoch scores the current geometry; the update moves only original spatial means."""
    total = np.zeros_like(base["means"])
    epochs = []
    for epoch in range(3):
        scene = base if epoch == 0 else dict(base, means=np.add(base["means"], total, dtype=np.float32))
        stats = gn.accumulators(len(total), False)
        for index, row in enumerate(rows, start=1):
            target = read_bound(row["rgb"], digests)
            ids, params, center = renderer.project(scene, row)
            colors = renderer._rgb_sh(scene, ids, center)
            image, _ = renderer.blend(params, colors, np.zeros(3, np.float32), renderer.HEIGHT, renderer.WIDTH)
            b, h, _ = grad.center_grad(params, colors, image, target)
            gn.accumulate(stats, ids, gn.center_jacobian(scene, ids, row), b, h, (0,), False)
            if index % 128 == 0 or index == len(rows):
                print(f"RGB center pass {epoch+1}/3: {index}/{len(rows)} training views", flush=True)
        step, diagnostics = gn.solve_step(stats, None, "rgb_only", False)
        del stats
        total = np.add(total, step, dtype=np.float32)
        epochs.append(dict(step=diagnostics, total_sha256=array_sha(total)))
    return total, epochs


def dependencies(protocol):
    directory = Path(__file__).resolve().parent
    paths = [Path(__file__).resolve(), protocol, renderer.DLL, renderer.RECEIPT, grad.DLL, grad.RECEIPT]
    paths += [directory/name for name in ("gaussian_cpu_render.py", "gaussian_cpu_geometry.py", "gaussian_rgb_base.py",
              "gaussian_cpu_blend.cpp", "build_gaussian_cpu_blend.py", "gaussian_cpu_center_grad.py", "gaussian_cpu_center_grad.cpp",
              "fit_rgb_thermal_centers.py", "fit_gaussian_center_update.py", "fit_gaussian_ir_consensus.py",
              "ir_temporal_anchors.py", "train_ir_detail_filter.py")]
    return {str(p): sha(p) for p in paths}


def import_seed0(base, checkpoint, manifest_sha, rows, digests, sources):
    """Accept only the archived three-pass RGB-only trust replay and its byte-identical displacement."""
    directory = ROOT / "reports/rgb_thermal_alternation_20261118/seed0"
    report = directory/"rgb_trust_audit/result.json"
    receipt = directory/"process/rgb_trust_audit/exit.json"
    fit_path = directory/"training.json"
    entrypoint = ROOT/"deployment/audit_rgb_center_trust.py"
    artifact = ROOT/"artifacts/rgb_thermal_alternation/seed0/rgb_trust_audit/delta.npz"
    if sha(report) != REPLAY_SHA or sha(receipt) != REPLAY_EXIT_SHA:
        raise ValueError("RGB replay result or process differs from the verified archive")
    replay, process, parent = (read(p) for p in (report, receipt, fit_path))
    if (process["actual_exit_code"] != 0 or process["stage"] != "rgb_trust_audit" or process["split"] != "seed0"
            or process["pid"] != replay["pid"] or sha(entrypoint) != process["entrypoint_sha256"]
            or replay["source_sha256"] != process["entrypoint_sha256"] or replay["status"] != "complete"
            or replay["split"] != "seed0" or replay["checkpoint_sha256"] != checkpoint["sha256"]
            or replay["thermal_images_opened"] != 0 or len(replay["epochs"]) != 3
            or replay["optimization_rows"] != len(rows) or sha(fit_path) != replay["fit_sha256"]
            or parent["checkpoint_sha256"] != checkpoint["sha256"] or parent["manifest_sha256"] != manifest_sha
            or Path(replay["standalone_weights"]["path"]).resolve() != artifact
            or replay["standalone_weights"]["sha256"] != REPLAY_NPZ_SHA):
        raise ValueError("Archived RGB-only solver, checkpoint, input partition, or final parameter binding differs")
    for path, digest in process["streams_sha256"].items():
        if sha(Path(path)) != digest:
            raise ValueError(f"Changed replay process evidence: {path}")
    shared = set(parent["source_sha256"]) & set(sources)
    if (str(Path(gn.__file__).resolve()) not in shared or any(parent["source_sha256"][p] != sources[p] for p in shared)):
        raise ValueError("Current RGB solver differs from the registered replay dependencies")
    digests.update({row["rgb"]:sha(Path(row["rgb"])) for row in rows})
    if (digests != replay["optimization_rgb_sha256"]
            or any(parent["training_image_sha256"].get(path) != d for path,d in digests.items())):
        raise ValueError("One or more input RGB bytes differ from the independent replay")
    total = gn.read_npz(artifact, "delta_means", REPLAY_NPZ_SHA, base["means"].shape)
    epochs = replay["epochs"]
    if (array_sha(total) != epochs[-1]["total_sha256"] or epochs[0]["total_sha256"] != epochs[0]["step"]["step_sha256"]
            or any(not 0 <= e["step"]["max_stored_bound_px"] <= .25 for e in epochs)):
        raise ValueError("RGB-only replay displacement and recorded epoch transitions disagree")
    provenance = dict(archive_result=str(report), archive_result_sha256=REPLAY_SHA,
                      process=str(receipt), process_sha256=REPLAY_EXIT_SHA, source_npz=str(artifact),
                      source_npz_sha256=REPLAY_NPZ_SHA, fit_receipt=str(fit_path), fit_sha256=replay["fit_sha256"])
    return total, epochs, provenance


def fit(split, arm):
    if split not in IR_CHECKPOINTS or arm not in ARMS:
        raise ValueError("Unknown baseline split or arm")
    report = ROOT/f"reports/{METHOD}_20261118"/split/arm/"training.json"
    weights = ROOT/"artifacts"/METHOD/split/arm/"delta.npz"
    protocol = ROOT/"reports/NATIVE_RGB_POLISH_PROTOCOL_zh.md"
    if report.exists():
        raise FileExistsError(report)
    start = time.monotonic()
    began = datetime.now(timezone.utc).isoformat()
    pure = arm == "pure_rgb"
    checkpoint, _, manifest = (rgb_base.rgb_paths if pure else renderer.split_paths)(split)
    expected = rgb_base.CKPT[split][0] if pure else IR_CHECKPOINTS[split]
    if checkpoint["sha256"] != expected:
        raise ValueError("Wrong native 30k training starting point")
    rows, manifest_sha = training_rows(manifest, split)
    sources = dependencies(protocol)
    base = geometry.load_model(checkpoint["path"], expected, rgb_only=pure)
    digests, provenance = {}, None
    if pure and split == "seed0":
        delta, epochs, provenance = import_seed0(base, checkpoint, manifest_sha, rows, digests, sources)
    else:
        delta, epochs = optimize(base, rows, digests)
    if set(digests) != {r["rgb"] for r in rows} or len(epochs) != 3 or array_sha(delta) != epochs[-1]["total_sha256"]:
        raise ValueError("Incomplete RGB-only optimization")
    if (sha(manifest) != manifest_sha or sha(Path(checkpoint["path"])) != expected
            or any(sha(Path(p)) != d for p,d in sources.items())):
        raise ValueError("Base model, alignment or implementation changed during optimization")
    weights.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=weights.parent) as tmp:
        staged = Path(tmp)/weights.name
        if provenance is None:
            np.savez_compressed(staged, delta_means=delta)
        else:
            shutil.copyfile(provenance["source_npz"], staged)
        file_sha = sha(staged)
        if provenance is not None and file_sha != REPLAY_NPZ_SHA:
            raise ValueError("Copied archive parameter differs from the verified replay")
        check = gn.read_npz(staged, "delta_means", file_sha, base["means"].shape)
        if not np.array_equal(check, delta):
            raise ValueError("Exported center displacements differ")
        final = np.add(base["means"], delta, dtype=np.float32)
        if not np.isfinite(final).all():
            raise ArithmeticError("Nonfinite final native centers")
        result = dict(schema=METHOD+".training.v1", status="complete", split=split, arm=arm, pid=os.getpid(),
                      checkpoint_path=checkpoint["path"], checkpoint_sha256=expected, manifest_path=str(manifest),
                      manifest_sha256=manifest_sha, point_count=len(delta), optimization_views=len(rows),
                      optimization_epochs=len(epochs), rgb_view_visits=len(rows)*len(epochs), thermal_images_opened=0,
                      initial_means_sha256=array_sha(base["means"]), final_means_sha256=array_sha(final),
                      delta_means_sha256=array_sha(delta), weights_path=str(weights), weights_sha256=file_sha,
                      training_rgb_sha256=digests, optimization_rgb_order=[r["rgb"] for r in rows], epochs=epochs,
                      source_sha256=sources, protocol_sha256=sources[str(protocol)], import_provenance=provenance,
                      mode="verified_archived_replay" if provenance else "fresh_three_passes",
                      trust_px=gn.GUARD, started_utc=began, finished_utc=datetime.now(timezone.utc).isoformat(),
                      seconds=time.monotonic()-start, numpy=np.__version__, threads=1)
        receipt = Path(tmp)/"training.json"
        receipt.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        if weights.exists():
            if sha(weights) != file_sha:
                raise FileExistsError(f"Conflicting earlier displacement at {weights}")
        else:
            staged.rename(weights)
        receipt.rename(report)
    print(f"{split}/{arm} complete; {report}", flush=True)


def self_check():
    """Use a real synthetic RGB raster/gradient and make accidental thermal access fail."""
    import importlib.util
    from PIL import Image

    fixture_path = ROOT/"reports/gaussian_center_update_20261118/verify_render.py"
    spec = importlib.util.spec_from_file_location("mini_gaussian_archive", fixture_path)
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    with tempfile.TemporaryDirectory(dir=ROOT/".runtime") as tmp:
        directory = Path(tmp)
        source = directory/"base.pt"
        fixture.checkpoint(source)
        model = geometry.load_model(source, sha(source))
        # Copy the arrays out of the Windows-mapped synthetic ZIP before cleanup.
        model = {k: np.array(v) if isinstance(v, np.ndarray) else v for k,v in model.items()}
        initial = array_sha(model["means"])
        moved = model["means"].copy()
        moved[:,0] += [.008, -.006, .002]
        rows = []
        targets = []
        for i in range(2):
            pose = np.eye(4)
            pose[0,3] = (i-.5)*.04
            row = dict(rgb=str(directory/f"rgb{i}.png"), c2w=pose.tolist(), focal=40., timestamp=0.)
            test_scene = dict(model, means=moved)
            ids, splats, center = renderer.project(test_scene, row)
            features = renderer._rgb_sh(test_scene, ids, center)
            view, _ = renderer.blend(splats, features, np.zeros(3,np.float32), renderer.HEIGHT, renderer.WIDTH)
            codes = renderer.to_png_codes(view)
            Image.fromarray(codes).save(row["rgb"])
            rows.append(row)
            targets.append(codes.astype(np.float32)/255)
        def energy(centers):
            total = 0.
            for row,target in zip(rows,targets,strict=True):
                scene = dict(model,means=centers)
                ids, splats, pos = renderer.project(scene,row)
                image, _ = renderer.blend(splats,renderer._rgb_sh(scene,ids,pos),np.zeros(3,np.float32),
                                          renderer.HEIGHT,renderer.WIDTH)
                total += float(np.sum((image-target)**2,dtype=np.float64))
            return total
        # One representation omits the field entirely; the other's unusable
        # placeholder makes an accidental thermal lookup observable.
        pure = {k:v for k,v in model.items() if k != "thermal_dc"}
        infrared = dict(pure, thermal_dc=object())
        digests1, digests2 = {}, {}
        d1, rounds1 = optimize(pure,rows,digests1)
        d2, rounds2 = optimize(infrared,rows,digests2)
        before, after = energy(model["means"]), energy(model["means"]+d1)
        if (not np.array_equal(d1,d2) or rounds1 != rounds2 or len(rounds1) != 3 or not np.any(d1)
                or not after < before or array_sha(model["means"]) != initial
                or any(not 0 <= r["step"]["max_stored_bound_px"] <= .25 for r in rounds1)
                or digests1 != digests2 or set(digests1) != {r["rgb"] for r in rows}):
            raise AssertionError("Synthetic two-arm RGB-only three-epoch verification failed")
    return dict(passed=True, scope="Three synthetic Gaussian points, two RGB targets, no scene data",
                matched_thermal_absent_and_unusable_models=True, epochs=3, views=2, rgb_sse_before=before,
                rgb_sse_after=after, displacement_sha256=array_sha(d1), max_first_order_bound_px=[
                    r["step"]["max_stored_bound_px"] for r in rounds1],
                trainer_sha256=sha(Path(__file__).resolve()), fixture_source_sha256=sha(fixture_path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--split", choices=IR_CHECKPOINTS)
    mode.add_argument("--self-check", action="store_true")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--out", type=Path, help="Optional new synthetic verification receipt")
    args = parser.parse_args()
    if args.self_check:
        if args.arm:
            parser.error("--arm is used with --split")
        result = self_check()
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, indent=2, allow_nan=False)
                stream.write("\n")
        print(json.dumps(result))
    else:
        if not args.arm or args.out:
            parser.error("Training requires --split and --arm")
        lock = ROOT/f".runtime/{METHOD}_{args.split}_{args.arm}.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        with split_lock(lock):
            fit(args.split, args.arm)
