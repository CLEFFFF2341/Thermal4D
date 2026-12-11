"""Supplement an existing bound six-arm image evaluation using calibrated OpenCV CPU LPIPS."""
from datetime import datetime, timezone
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "deployment/cpu_lpips_opencv.py"
CALIBRATION = ROOT / "reports/lpips_opencv_single_frame_20261118/result.json"
GROUPS = ("identity", "val_rgb", "val_uniform", "rgb_only", "correct_ir", "wrongtime_ir")
NETS = ("vgg", "alex")
GPU_REFS = {"identity": "ir", "val_rgb": "rgb", "val_uniform": "uniform"}
CHUNK_SIZE = 8


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, record):
    if path.exists():
        if read(path) != record:
            raise ValueError(f"Cannot replace different evidence at {path}")
        return
    temp = path.with_suffix(".tmp")
    with temp.open("x", encoding="utf-8") as f:
        json.dump(record, f, allow_nan=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def bind(src, out):
    manifest = read(src)
    ref = read(CALIBRATION)
    if sha(BACKEND) != ref["script_sha256"] or not all(ref["scores"][n]["within_tolerance"] for n in NETS):
        raise ValueError("The supplementary backend must match the calibrated source")
    if set(manifest["render_dirs"]) != set(GROUPS):
        raise ValueError("Expected the six registered image sets")
    names = sorted(manifest["gt_png_sha256"]["gt"])
    if len(names) != 92 or any(sorted(v) != names for v in manifest["render_png_sha256"].values()):
        raise ValueError("Incomplete bound image sets")
    history = {}
    for k, role in GPU_REFS.items():
        folder = ROOT / f"reports/val_{role}_s{manifest['seed']}"
        old = read(folder / "metrics.json")
        if old["frames"] != 92 or old["device"] != "cuda" or old["inputs"]["renders"] != manifest["render_dirs"][k]:
            raise ValueError(f"Wrong historical comparator {k}")
        if sha(folder / "run.json") != manifest["run_sha256"][str(folder / "run.json")]:
            raise ValueError(f"Prior run changed for {k}")
        history[k] = {str(p): sha(p) for p in (folder/"metrics.json", folder/"metrics_per_view.json")}
    out.mkdir(exist_ok=True, parents=True)
    save(out / "sources.json", dict(schema="lpips_opencv.sources.v1", binding=str(src), binding_sha256=sha(src),
         backend_sha256=sha(BACKEND), script_sha256=sha(Path(__file__)), single_frame_calibration_sha256=sha(CALIBRATION),
         historical_gpu_outputs=history, diagnostic_threshold_abs_delta=1e-4, chunk_size=CHUNK_SIZE, groups=list(GROUPS)))
    return manifest


def score_group(src, folder, group):
    import cpu_lpips_opencv as cpu
    manifest = read(src)
    binding_hash = sha(src)
    gt = Path(manifest["gt_root"])/"gt"
    prediction = Path(manifest["render_dirs"][group])
    names = sorted(manifest["gt_png_sha256"]["gt"])
    gt_hashes = manifest["gt_png_sha256"]["gt"]
    pred_hashes = manifest["render_png_sha256"][group]
    models = {n: cpu.OpenCVLPIPS(n) for n in NETS}
    for i in range(0, len(names), CHUNK_SIZE):
        chunk = names[i:i + CHUNK_SIZE]
        chunk_file = folder/f"frames_{i:03d}.json"
        if chunk_file.exists():
            record = read(chunk_file)
            if record["inputs_sha256"] != binding_hash or record["group"] != group or list(record["rows"]) != chunk:
                raise ValueError(f"Incompatible existing chunk {chunk_file}")
            continue
        rows = {}
        for name in chunk:
            images = []
            for path, expected in ((prediction/name, pred_hashes[name]), (gt/name, gt_hashes[name])):
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError(f"Changed PNG: {path}")
                im = cpu.read_image(io.BytesIO(data))
                if im.shape != (240, 320, 3):
                    raise ValueError(f"Wrong image size: {path}")
                images.append(im)
            values = {n: model.distance(model.features(images[0]), model.features(images[1]))
                      for n, model in models.items()}
            if not all(math.isfinite(v) for v in values.values()):
                raise ValueError(f"Nonfinite {group} {name}")
            rows[name] = dict(scores=values, render_sha256=pred_hashes[name], gt_sha256=gt_hashes[name])
        save(chunk_file, dict(group=group, inputs_sha256=binding_hash, rows=rows))
        print(f"{group} {i+len(chunk)}/{len(names)}", flush=True)


def launch_group(src, folder, group):
    receipt = folder/"process.json"
    if receipt.exists():
        if read(receipt)["actual_exit_code"] != 0:
            raise RuntimeError(f"Prior failure retained at {receipt}")
        return
    launch = folder/"launch.json"
    if launch.exists():
        raise RuntimeError(f"Unresolved prior process at {launch}; preserve and inspect before resuming")
    cmd = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--inputs", str(src),
           "--out", str(folder.parent), "--worker", group]
    start = time.monotonic()
    info = dict(command=cmd, cwd=str(ROOT), started_utc=utc(), inputs_sha256=sha(src), supervisor_pid=os.getpid())
    with (folder/"stdout.log").open("xb") as stdout, (folder/"stderr.log").open("xb") as stderr:
        p = subprocess.Popen(cmd, cwd=ROOT, env={**os.environ, "PYTHONFAULTHANDLER": "1"},
                             stdout=stdout, stderr=stderr)
        info["pid"] = p.pid
        save(launch, info)
        print(f"{group} pid={p.pid}", flush=True)
        code = p.wait()
    chunks = {p.name: sha(p) for p in sorted(folder.glob("frames_*.json"))}
    info.update(actual_exit_code=code, finished_utc=utc(), seconds=time.monotonic()-start, chunks=chunks,
                stdout_sha256=sha(folder/"stdout.log"), stderr_sha256=sha(folder/"stderr.log"))
    save(receipt, info)
    if code:
        raise RuntimeError(f"Stopped at {group} with exit {code}; see {receipt}")


def summarize(src, group, folder, manifest):
    import numpy as np
    receipt = read(folder/"process.json")
    binding_hash = sha(src)
    if receipt["actual_exit_code"] != 0 or receipt["inputs_sha256"] != binding_hash:
        raise ValueError(f"Incomplete group {group}")
    chunks = receipt["chunks"]
    rows = {}
    names = sorted(manifest["render_png_sha256"][group])
    for offset in range(0, len(names), CHUNK_SIZE):
        p = folder/f"frames_{offset:03d}.json"
        rec = read(p)
        if (chunks[p.name] != sha(p) or rec["inputs_sha256"] != binding_hash or rec["group"] != group
                or list(rec["rows"]) != names[offset:offset+CHUNK_SIZE]):
            raise ValueError(f"Invalid partial record: {p}")
        rows.update(rec["rows"])
    mean = {n: float(np.mean([r["scores"][n] for r in rows.values()], dtype=np.float32)) for n in NETS}
    result = dict(group=group, frames=len(rows), mean=mean, process_sha256=sha(folder/"process.json"))
    if group in GPU_REFS:
        old_folder = ROOT / f"reports/val_{GPU_REFS[group]}_s{manifest['seed']}"
        old = read(old_folder/"metrics_per_view.json")
        if sorted(old) != names:
            raise ValueError(f"Historical filenames differ: {group}")
        diff = {name: {n: rows[name]["scores"][n]-old[name]["full"][f"LPIPS_{n.upper()}"] for n in NETS}
                for name in names}
        stats = {n: dict(max_abs=max(abs(row[n]) for row in diff.values()),
                         frames_abs_gt_0_0001=sum(abs(row[n]) > 1e-4 for row in diff.values()),
                         mean_signed=float(np.mean([row[n] for row in diff.values()]))) for n in NETS}
        save(folder/"gpu_delta_per_view.json", diff)
        result["opencv_minus_historical_gpu"] = stats
    save(folder/"summary.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--worker", choices=GROUPS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    src, out = args.inputs.resolve(), args.out.resolve()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    if args.worker:
        score_group(src, out/args.worker, args.worker)
        return
    manifest = bind(src, out)
    results = {}
    for group in GROUPS:
        folder = out/group
        folder.mkdir(exist_ok=True)
        launch_group(src, folder, group)
        results[group] = summarize(src, group, folder, manifest)
    bind(src, out)
    save(out/"result.json", dict(groups=results, sources_sha256=sha(out/"sources.json"),
                                 scope="Supplementary OpenCV CPU LPIPS, same backend for all six groups."))


if __name__ == "__main__":
    main()
