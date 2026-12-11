"""Evaluate the six image-domain IR detail-filter arms on the fixed 92 views."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from uuid import uuid4

from prepare_shape_training import evaluation_dependencies


ROOT = Path(__file__).resolve().parents[1]
EVALUATOR = ROOT / "deployment/evaluate.py"
PYTHON = ROOT.parent / "FasterGS4D_IR/.conda/nerficg/python.exe"
PREDICTIONS = ("rgb_only", "correct_ir", "wrongtime_ir")
FULL_METRICS = ("PSNR", "SSIM", "LPIPS_VGG", "LPIPS_ALEX")
ENVIRONMENT = {
    "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1", "PYTHONNOUSERSITE": "1",
    "TORCH_HOME": str(ROOT.parent / "DTG/.runtime/torch"),
    "PYTHONIOENCODING": "utf-8", "PYTHONPATH": "",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    """Publish only a fully written JSON. Existing immutable evidence is checked."""
    if path.exists():
        if read(path) != data:
            raise ValueError(f"Existing evidence differs: {path}")
        return
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def png_hashes(folder):
    files = sorted(folder.glob("*.png"))
    if len(files) != 92:
        raise ValueError(f"Expected 92 PNGs in {folder}, found {len(files)}")
    return {file.name: sha(file) for file in files}


def inputs(seed, pred_root):
    references = {}
    run_hashes = {}
    for label, role in (("identity", "ir"), ("val_rgb", "rgb"), ("val_uniform", "uniform")):
        name = f"val_{role}_s{seed}"
        path = ROOT / "reports" / name / "run.json"
        run = read(path)
        if run["name"] != name or run["iterations"] != 30000 or run["seed"] != seed:
            raise ValueError(f"Wrong reference: {path}")
        folder = Path(run["evaluation_path"]).resolve()
        if not folder.is_relative_to(ROOT / "output/FasterGS4D"):
            raise ValueError(f"Unexpected evaluation path: {folder}")
        references[label] = folder
        run_hashes[str(path)] = sha(path)
    base = references["identity"]
    gt = {kind: png_hashes(base / kind) for kind in ("gt", "thermal")}
    if gt["gt"].keys() != gt["thermal"].keys():
        raise ValueError("RGB and thermal target filenames differ")
    for folder in list(references.values())[1:]:
        if any(png_hashes(folder / kind) != value for kind, value in gt.items()):
            raise ValueError(f"Reference RGB/thermal GT differs: {folder}")
    folders = {label: folder / "renders" for label, folder in references.items()}
    folders.update({label: pred_root / label for label in PREDICTIONS})
    renders = {label: png_hashes(folder) for label, folder in folders.items()}
    if any(value.keys() != gt["gt"].keys() for value in renders.values()):
        raise ValueError("Prediction filenames differ from reference GT")
    files = evaluation_dependencies()["file_sha256"]
    for file in (EVALUATOR, Path(__file__).resolve(), PYTHON, PYTHON.parent / "Library/bin/torch_cpu.dll"):
        files[str(file)] = sha(file)
    return {
        "schema": "ir_detail_filter.cpu_inputs.v1", "seed": seed,
        "pred_root": str(pred_root), "gt_root": str(base), "gt_png_sha256": gt,
        "render_dirs": {k: str(v) for k, v in folders.items()}, "render_png_sha256": renders,
        "run_sha256": run_hashes, "evaluation_source_sha256": files, "cpu_env": ENVIRONMENT,
        "cpu": platform.processor(), "platform": platform.platform(), "python_version": sys.version,
        "versions": {pkg: version(pkg) for pkg in ("torch", "torchvision", "numpy", "scipy", "Pillow")},
    }


def values(summary):
    row = {key: summary["full"][key] for key in FULL_METRICS}
    row["E"] = summary["regions"]["dark_thermal_structure"]["gradient_MAE"]
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in row.values()):
        raise ValueError("Missing or nonfinite evaluation metric")
    return row


def evaluate_arm(out, binding_sha, binding, label):
    arm = out / label
    arm.mkdir(exist_ok=True)
    accepted = arm / "complete.json"
    base = Path(binding["gt_root"])
    folders = {"renders": binding["render_dirs"][label], "gt": str(base / "gt"),
               "thermal": str(base / "thermal")}
    if accepted.exists():
        receipt = read(accepted)
        attempt = Path(receipt["attempt"])
        if attempt.parent != arm or receipt["inputs_sha256"] != binding_sha:
            raise ValueError(f"Cached sources differ: {label}")
    else:
        attempt = arm / f"attempt_{uuid4().hex}"
        attempt.mkdir()
        command = [str(PYTHON), "-B", "-u", str(EVALUATOR)]
        for key, folder in folders.items():
            command.extend([f"--{key}", folder])
        command.extend(["--out", str(attempt / "metrics.json"), "--device", "cpu", "--threads", "1"])
        started = time.monotonic()
        receipt = dict(attempt=str(attempt), inputs_sha256=binding_sha, command=command,
                       cwd=str(ROOT), started_utc=datetime.now(timezone.utc).isoformat())
        with (attempt / "stdout.log").open("xb") as so, (attempt / "stderr.log").open("xb") as se:
            child = subprocess.Popen(command, cwd=ROOT, env={**os.environ, **ENVIRONMENT}, stdout=so, stderr=se)
            receipt["pid"] = child.pid
            save(attempt / "launch.json", receipt)
            print(f"Evaluating {label}, pid={child.pid}", flush=True)
            receipt["actual_exit_code"] = child.wait()
        receipt.update(seconds=time.monotonic() - started, finished_utc=datetime.now(timezone.utc).isoformat())
        receipt["sha256"] = {p.name: sha(p) for p in (attempt / n for n in
                             ("stdout.log", "stderr.log", "metrics.json", "metrics_per_view.json")) if p.is_file()}
        save(attempt / "process.json", receipt)
    if receipt["actual_exit_code"] != 0 or receipt != read(attempt / "process.json"):
        raise ValueError(f"Evaluation failed: {attempt}")
    for name in ("stdout.log", "stderr.log", "metrics.json", "metrics_per_view.json"):
        if sha(attempt / name) != receipt["sha256"][name]:
            raise ValueError(f"Changed output: {attempt / name}")
    summary = read(attempt / "metrics.json")
    per_view = read(attempt / "metrics_per_view.json")
    if (summary["frames"] != 92 or summary["device"] != "cpu" or summary["protocol"]["lpips_skipped"]
            or summary["inputs"] != folders or per_view.keys() != binding["gt_png_sha256"]["gt"].keys()):
        raise ValueError(f"Invalid evaluation coverage: {label}")
    for item in per_view.values():
        if item["shape"] != [240, 320, 3] or not all(math.isfinite(item["full"][k]) for k in FULL_METRICS):
            raise ValueError(f"Invalid frame metrics: {label}")
    row = values(summary)
    save(accepted, receipt)
    return row, (summary["gt_sha256"], summary["thermal_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(0, 1), required=True)
    parser.add_argument("--pred-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if Path(sys.executable).resolve() != PYTHON:
        raise ValueError(f"Use {PYTHON}")
    out, pred_root = args.out.resolve(), args.pred_root.resolve()
    binding = inputs(args.seed, pred_root)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "inputs.json"
    if not manifest.exists() and any(out.iterdir()):
        raise FileExistsError(f"New evaluation requires an empty directory: {out}")
    save(manifest, binding)
    binding_sha = sha(manifest)
    table, target_pairs = {}, set()
    for label in binding["render_dirs"]:
        table[label], gt_pair = evaluate_arm(out, binding_sha, binding, label)
        target_pairs.add(gt_pair)
    if len(target_pairs) != 1 or inputs(args.seed, pred_root) != binding:
        raise ValueError("Input sources or evaluated GT identities differ")
    candidate = table["correct_ir"]
    flags, deltas = {}, {}
    for label, row in table.items():
        if label == "correct_ir":
            continue
        deltas[label] = {key: candidate[key] - row[key] for key in candidate}
        flags[f"E<{label}"] = candidate["E"] < row["E"]
        if label != "val_uniform":
            flags[f"PSNR-{label}>=-0.1"] = deltas[label]["PSNR"] >= -0.1
            flags[f"VGG-{label}<=0"] = deltas[label]["LPIPS_VGG"] <= 0
    if len(flags) != 13:
        raise RuntimeError("Wrong number of prespecified comparisons")
    gt_sha, thermal_sha = target_pairs.pop()
    decision = dict(schema="ir_detail_filter.cpu_decision.v1", seed=args.seed, inputs_sha256=binding_sha,
                    table=table, candidate_minus_reference=deltas, gates=flags, passed=sum(flags.values()),
                    eligible=all(flags.values()), gt_sha256=gt_sha, thermal_sha256=thermal_sha,
                    receipts={label: sha(out / label / "complete.json") for label in table})
    save(out / "decision.json", decision)
    print(f"Seed {args.seed}: {decision['passed']}/13. Results in {out}", flush=True)


if __name__ == "__main__":
    main()
