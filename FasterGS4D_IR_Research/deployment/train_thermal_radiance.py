"""Fit three four-coefficient detail heads on model renders, then write held-out RGB predictions."""
import argparse
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import time

THREAD_ENV = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS")
for key in THREAD_ENV:
    os.environ[key] = "1"

import cv2
import numpy as np
from PIL import Image, __version__ as pillow_version

import gaussian_cpu_render as renderer
import thermal_radiance_adapter as adapter
from build_gaussian_cpu_blend import sha
from gaussian_cpu_geometry import load_model
from ir_temporal_anchors import frame_key

ROOT = Path(__file__).resolve().parents[1]
HEADS = ("candidate", "rgb_only", "wrongtime")
GROUPS = (*HEADS, "cpu_base")


def select_train(rows):
    keys = [frame_key(row) for row in rows]
    selected = []
    for camera in ("left", "right"):
        indices = sorted((i for i, key in enumerate(keys) if key[0] == camera), key=lambda i: keys[i][1])
        if len(indices) != len(rows) // 2 or len(indices) < 32:
            raise ValueError(f"Unexpected number of {camera} optimization views")
        for block in np.array_split(indices, 32):
            selected.append(int(block[len(block) // 2]))
    return selected


def pair_schedule(rows, selected):
    """Group an involution with its inverse so only two rendered views need to be resident."""
    keys = [frame_key(row) for row in rows]
    index = {key: i for i, key in enumerate(keys)}
    if len(index) != len(keys):
        raise ValueError("Duplicate camera/time in the manifest partition")
    pending = set(selected)
    if len(pending) != len(selected):
        raise ValueError("Duplicate requested view")
    for i in selected:
        if i in pending:
            camera, frame = keys[i]
            j = index[camera, (frame + 368) % 736]
            pending.remove(i)
            both = j in pending
            pending.discard(j)
            yield i, j, both


def render_pairs(model, rows, selected, record):
    for i, j, both in pair_schedule(rows, selected):
        q, g, info_i = renderer.render_view(model, rows[i])
        other_q, other_g, info_j = renderer.render_view(model, rows[j])
        record.append(dict(first=i, second=j, both_requested=both, first_render=info_i, second_render=info_j))
        yield i, j, q, g, other_g
        if both:
            yield j, i, other_q, other_g, g


def train_target(manifest, row):
    path = (manifest.parent / "rgb" / row["rgb"]).resolve()
    raw = path.read_bytes()
    with Image.open(BytesIO(raw)) as image:
        if image.mode != "RGB" or image.size != (320, 240):
            raise ValueError(f"Expected RGB 320x240 optimization input: {path}")
        rgb = np.asarray(image, np.float32) / 255
    return rgb, dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest())


def guides(q, correct, shifted):
    return zip(HEADS, (correct, q, shifted), strict=True)


def bind_inputs(split, receipt):
    calibration_path = ROOT / f"reports/gaussian_cpu_render_20261118/{split}.json"
    if not calibration_path.is_file():
        raise FileNotFoundError(f"Missing independent {split} CPU renderer calibration: {calibration_path}")
    calibration = json.loads(calibration_path.read_text())
    receipt["calibration"] = dict(path=str(calibration_path), sha256=sha(calibration_path))
    if calibration["pass"] is not True or calibration["split"] != split:
        raise ValueError(f"Independent renderer calibration did not pass for {split}")
    checkpoint, native, manifest = renderer.split_paths(split)
    if checkpoint["sha256"] != calibration["checkpoint_sha256"] or sha(manifest) != calibration["manifest_sha256"]:
        raise ValueError("Checkpoint or data manifest differs from independent calibration")
    source_paths = [Path(p) for p in calibration["sources"]]
    source_paths.extend((Path(__file__), Path(adapter.__file__), ROOT / "deployment/ir_temporal_anchors.py",
                         ROOT / "reports/THERMAL_RADIANCE_PROTOCOL_zh.md"))
    sources = {str(p.resolve()): sha(p) for p in source_paths}
    if any(sources[str(Path(p).resolve())] != digest for p, digest in calibration["sources"].items()):
        raise ValueError("Renderer source or binary changed since independent calibration")
    data = json.loads(manifest.read_text())
    sizes = (736, 736) if split == "official" else (644, 92)
    train, test = data["train"], data["test"]
    if ((data["width"], data["height"]) != (320, 240) or (len(train), len(test)) != sizes
            or len({frame_key(row) for row in train + test}) != sum(sizes)):
        raise ValueError(f"Unexpected {split} partition")
    expected = {f"{i:05d}.png" for i in range(len(test))}
    if {p.name for p in native.glob("*.png")} != expected:
        raise ValueError("Native render directory differs from the registered evaluation frame set")
    for frame in calibration["frames"]:
        if sha(native / f"{frame['index']:05d}.png") != frame["native_sha256"]:
            raise ValueError("Native reference changed since independent calibration")
    run_path = (ROOT.parent / "FasterGS4D_DTG_Aligned/deployment/ir_run.json" if split == "official"
                else ROOT / f"reports/val_ir_s{split[-1]}/run.json")
    receipt.update(checkpoint=checkpoint, native_render_root=str(native), sources_sha256=sources,
                   manifest=dict(path=str(manifest), sha256=calibration["manifest_sha256"]),
                   native_run=dict(path=str(run_path), sha256=sha(run_path)),
                   partition_counts=dict(optimization=len(train), evaluation=len(test)))
    return checkpoint, native, manifest, train, test


def write_report(path, receipt):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def run(args):
    started = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    report = args.out / "run.json"
    with report.open("x", encoding="utf-8") as stream:
        stream.write("{}\n")
    receipt = dict(schema="thermal_radiance.run.v1", split=args.split, pid=os.getpid(),
                   started_utc=datetime.now(timezone.utc).isoformat(), argv=sys.argv,
                   cwd=str(Path.cwd()), python=sys.version, executable=sys.executable, numpy=np.__version__,
                   opencv=cv2.__version__, pillow=pillow_version, thread_env={k: os.environ[k] for k in THREAD_ENV},
                   cv_threads=cv2.getNumThreads(), opencl=cv2.ocl.useOpenCL(), pred_root=str(args.pred_root),
                   stages=[], status="running", quality_claims_allowed=False)

    def stage(name):
        receipt["stages"].append(dict(name=name, seconds_since_start=time.monotonic() - started,
                                      utc=datetime.now(timezone.utc).isoformat()))
        write_report(report, receipt)
        print(f"{args.split} {name}", flush=True)

    try:
        stage("binding_inputs")
        checkpoint, native, manifest, train, test = bind_inputs(args.split, receipt)
        selected = select_train(train)
        receipt["selected_training_indices"] = selected
        receipt["eval_indices"] = list(range(len(test)))
        if any((args.pred_root / group).exists() for group in GROUPS):
            raise FileExistsError("A prediction group already exists in the requested output root")
        for group in GROUPS:
            (args.pred_root / group).mkdir(parents=True)
        stage("loading_calibrated_model")
        model = load_model(checkpoint["path"], checkpoint["sha256"])
        stats = {name: adapter.new_stats() for name in HEADS}
        receipt.update(training_views=[], train_render_pairs=[])
        stage("fitting")
        for i, j, q, correct, shifted in render_pairs(model, train, selected, receipt["train_render_pairs"]):
            target, rgb_file = train_target(manifest, train[i])
            residual = target - q
            for name, guide in guides(q, correct, shifted):
                adapter.accumulate(stats[name], adapter.basis(q, guide), residual)
            camera, frame = frame_key(train[i])
            receipt["training_views"].append(dict(index=i, camera=camera, frame=frame,
                                                  wrongtime_index=j, rgb_input=rgb_file))
        if sorted(r["index"] for r in receipt["training_views"]) != sorted(selected):
            raise RuntimeError("Optimization render schedule incomplete")
        weights = {name: adapter.solve(s) for name, s in stats.items()}
        receipt.update(basis_names=adapter.BASIS_NAMES, term_names=adapter.TERM_NAMES,
                       fit={name: dict(weights=weights[name].tolist(), counts=s.count.tolist(),
                                       gram=s.gram.tolist(), cross=s.cross.tolist()) for name, s in stats.items()},
                       eval_render_pairs=[], frames=[])
        stage("predicting")
        for i, j, q, correct, shifted in render_pairs(model, test, receipt["eval_indices"], receipt["eval_render_pairs"]):
            filename = f"{i:05d}.png"
            audit = renderer.compare_native(q, native / filename)
            pngs = {}
            for name, guide in (*guides(q, correct, shifted), ("cpu_base", None)):
                result = q if guide is None else adapter.predict(q, adapter.basis(q, guide), weights[name])
                path = args.pred_root / name / filename
                Image.fromarray(renderer.to_png_codes(result)).save(path)
                pngs[name] = sha(path)
            camera, frame = frame_key(test[i])
            receipt["frames"].append(dict(index=i, camera=camera, frame=frame, wrongtime_index=j,
                                          filename=filename, native_audit=audit, png_sha256=pngs))
            if len(receipt["frames"]) % 32 == 0:
                print(f"{args.split} wrote {len(receipt['frames'])}/{len(test)} views", flush=True)
        frames = sorted(receipt["frames"], key=lambda r: r["index"])
        if [r["index"] for r in frames] != receipt["eval_indices"]:
            raise RuntimeError("Evaluation render schedule incomplete")
        changed = [p for p, digest in receipt["sources_sha256"].items() if sha(Path(p)) != digest]
        if changed:
            raise ValueError(f"Sources changed during execution: {changed}")
        failed = [r["index"] for r in frames if not r["native_audit"]["passed"]]
        receipt.update(frames=frames, cpu_native_failed_indices=failed, quality_claims_allowed=not failed,
                       status="cpu_native_gate_failed" if failed else "complete")
        stage(receipt["status"])
        return 1 if failed else 0
    except BaseException as error:
        receipt.update(status="failed", quality_claims_allowed=False,
                       error=dict(type=type(error).__name__, message=str(error)))
        stage("failed")
        raise
    finally:
        receipt.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                       elapsed_seconds=time.monotonic() - started)
        write_report(report, receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("seed0", "seed1", "official"), required=True)
    parser.add_argument("--out", type=Path, required=True, help="Report directory (writes run.json)")
    parser.add_argument("--pred-root", type=Path, required=True, help="Root for the four prediction groups")
    options = parser.parse_args()
    options.out, options.pred_root = options.out.resolve(), options.pred_root.resolve()
    raise SystemExit(run(options))
