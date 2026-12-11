"""Evaluate cached temporal-anchor outputs on internal or official image sets."""
from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
if os.name == "nt":
    dll_handle = os.add_dll_directory(str(Path(sys.prefix) / "Library/bin"))

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, sobel

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
ROOT = Path(__file__).resolve().parents[1]
METRIC_SOURCE = ROOT / "deployment/evaluate.py"
ARMS = ("candidate", "rgb_only", "wrongtime", "reference_only")
METHOD_ARMS = {
    "temporal_detail": ARMS,
    "pair_motion": (*ARMS, "raw_with_base", "correct_no_base"),
    "thermal_radiance": ("candidate", "rgb_only", "wrongtime", "cpu_base"),
    "gaussian_ir_consensus": ("candidate", "uniform_update", "rgb_only", "wrongtime", "cpu_base"),
    "gaussian_center_update": ("candidate", "curvature_only", "rgb_only", "wrongtime", "cpu_base"),
    "center_mixture": ("candidate", "curvature_only", "rgb_only", "wrongtime", "cpu_base",
                       "full_candidate", "full_curvature_only", "full_rgb_only", "full_wrongtime"),
}
RADIANCE_GUARDRAILS = ("identity", "cpu_base", "val_rgb", "rgb_only", "wrongtime")
METHOD_GUARDRAILS = {
    "thermal_radiance": RADIANCE_GUARDRAILS,
    "gaussian_ir_consensus": (*RADIANCE_GUARDRAILS, "uniform_update"),
    "gaussian_center_update": (*RADIANCE_GUARDRAILS, "curvature_only"),
    "center_mixture": (*RADIANCE_GUARDRAILS, "curvature_only", "full_candidate",
                       "full_curvature_only", "full_rgb_only", "full_wrongtime"),
}
ROI = "dark_thermal_structure"
WINDOW = np.array([math.exp(-(i - 5) ** 2 / (2 * 1.5**2)) for i in range(11)], dtype=np.float32)
WINDOW /= WINDOW.sum()


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read_record(path, source_hashes):
    data = path.read_bytes()
    source_hashes[str(path)] = digest(data)
    return json.loads(data)


def mixture_predictions(split, pred_root, source_hashes):
    """Bind both fitted mixtures and the four independently rendered full-data proposals."""
    folders, expected = {}, {}
    prior_fit = prior_base = prior_frames = prior_root = None
    n_train, n_test = (736, 736) if split == "official" else (644, 92)
    for method in ("gaussian_center_update", "center_mixture"):
        directory = ROOT / f"reports/{method}_20261118/{split}"
        path = directory / "render/render.json"
        record = read_record(path, source_hashes)
        if (record["schema"] != f"{method}.render.v1" or record["split"] != split
                or record["status"] != "complete" or record["quality_claims_allowed"] is not True
                or record["cpu_native_failed_indices"]):
            raise ValueError(f"Unverified center renders at {path}")
        fit_path = directory / "training.json"
        fit = read_record(fit_path, source_hashes)
        if (Path(record["fit_receipt"]).resolve() != fit_path.resolve()
                or record["fit_receipt_sha256"] != source_hashes[str(fit_path)]
                or fit["status"] != "complete" or fit["split"] != split or fit["optimization_views"] != n_train
                or fit["checkpoint_sha256"] != record["checkpoint"]["sha256"]
                or fit["manifest_sha256"] != record["manifest_sha256"]
                or fit["weights_sha256"] != record["weights_sha256"]):
            raise ValueError(f"Rendered centers do not match the training receipt at {fit_path}")
        root = Path(record["pred_root"]).resolve()
        if method == "gaussian_center_update":
            if fit.get("schema") is not None or "proposal_indices" in fit:
                raise ValueError("Expected the original full-data center fit")
            prior_fit = dict(receipt=str(fit_path.resolve()), sha256=record["fit_receipt_sha256"],
                             weights_sha256=record["weights_sha256"])
            prior_base = (fit["checkpoint_sha256"], fit["manifest_sha256"])
            prior_root = root
        else:
            origin = fit["full_proposals"]
            if (root != pred_root or root == prior_root or fit.get("schema") != "center_mixture.training.v1"
                    or fit["calibration_views"] != 64 or (fit["checkpoint_sha256"], fit["manifest_sha256"]) != prior_base
                    or Path(origin["receipt"]).resolve() != Path(prior_fit["receipt"])
                    or origin["sha256"] != prior_fit["sha256"] or origin["weights_sha256"] != prior_fit["weights_sha256"]):
                raise ValueError("Mixture transfer and scored full proposals have different origins")
        frames = record["frames"]
        if (len(frames) != n_test or any(f["index"] != i or f["filename"] != f"{i:05d}.png"
                                         or f["native_audit"]["passed"] is not True for i, f in enumerate(frames))):
            raise ValueError(f"Missing, reordered or unverified render frames at {path}")
        identities = [(f["manifest_rgb_identity"], f["timestamp"], f["png_sha256"]["cpu_base"],
                       f["native_audit"]["native_sha256"]) for f in frames]
        if prior_frames is not None and identities != prior_frames:
            raise ValueError("Full proposals and fitted mixture have different view or reference image identities")
        prior_frames = identities
        expected["identity"] = {f["filename"]: f["native_audit"]["native_sha256"] for f in frames}
        for arm in ("candidate", "curvature_only", "rgb_only", "wrongtime", "cpu_base"):
            if method == "gaussian_center_update" and arm == "cpu_base":
                continue
            label = f"full_{arm}" if method == "gaussian_center_update" else arm
            folders[label] = root / arm
            expected[label] = {f["filename"]: f["png_sha256"][arm] for f in frames}
    return folders, expected


def reference_functions(source):
    names = {"read_rgb", "region_masks", "region_error", "gradient_error", "json_safe"}
    nodes = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in nodes} != names:
        raise ValueError("Incomplete evaluator function set")
    scope = dict(math=math, np=np, Path=Path, Image=Image, binary_dilation=binary_dilation, sobel=sobel)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(METRIC_SOURCE), "exec"), scope)
    return scope


def psnr(p, g):
    mse = np.mean(np.ascontiguousarray((p - g).transpose(2, 0, 1)) ** 2, dtype=np.float32)
    if mse == 0:
        return math.inf
    return float(np.float32(20) * np.log10(np.float32(1) / np.sqrt(mse)))


def window_mean(x):
    return cv2.sepFilter2D(x, cv2.CV_32F, WINDOW, WINDOW, borderType=cv2.BORDER_CONSTANT)


def ssim(p, g, mean_g, var_g):
    mean_p = window_mean(p)
    var_p = window_mean(p * p) - mean_p * mean_p
    cross = mean_p * mean_g
    cov = window_mean(p * g) - cross
    image = ((2 * cross + .01**2) * (2 * cov + .03**2)) / (
        (mean_p * mean_p + mean_g * mean_g + .01**2) * (var_p + var_g + .03**2))
    return float(np.mean(image, dtype=np.float32))


def references(split, source_hashes):
    labels = {"identity": "ir01", "val_rgb": "rgb", "dtg": "dtg"} if split == "official" else {
        "identity": "ir", "val_rgb": "rgb", "val_uniform": "uniform"}
    tables, folders = {}, {}
    for label, role in labels.items():
        if split == "official":
            ref = ROOT / f"reports/diagnosis/{role}_fixed_regions.json"
            metrics = read_record(ref, source_hashes)
            paths = {k: Path(v).resolve() for k, v in metrics["inputs"].items()}
        else:
            report = ROOT / f"reports/val_{role}_s{split[-1]}"
            run = read_record(report / "run.json", source_hashes)
            if run["iterations"] != 30000 or run["seed"] != int(split[-1]) or run["name"] != report.name:
                raise ValueError(f"Unexpected reference identity in {report}")
            metrics = read_record(report / "metrics.json", source_hashes)
            folder = Path(run["evaluation_path"]).resolve()
            paths = {k: folder/k for k in ("renders", "gt", "thermal")}
            if paths != {k: Path(v).resolve() for k, v in metrics["inputs"].items()}:
                raise ValueError(f"Reference paths disagree in {report}")
        tables[label] = metrics
        folders[label] = paths
    return tables, folders


def verified_image(folder, name, files, decoder):
    b = (folder / name).read_bytes()
    files[name] = digest(b)
    image = decoder(io.BytesIO(b))
    if image.shape != (240, 320, 3):
        raise ValueError(f"Unexpected image shape at {folder / name}")
    return image


def summary_arm(rows, pixels, full_gradient_count):
    full = {k: float(np.mean([r["full"][k] for r in rows], dtype=np.float32)) for k in ("PSNR", "SSIM")}
    full["gradient_MAE"] = sum(r["full_gradient"]["gradient_abs_error_sum"] for r in rows)/full_gradient_count
    regions = {}
    for name in rows[0]["regions"]:
        values = [r["regions"][name] for r in rows]
        sums = {key: sum(r[key] for r in values) for key in (
            "pixels", "squared_error_sum", "absolute_error_sum", "gradient_samples", "gradient_abs_error_sum")}
        count, edges = sums["pixels"], sums["gradient_samples"]
        valid = [r["PSNR"] for r in values if r["pixels"]]
        mse = sums["squared_error_sum"]/(3*count) if count else None
        regions[name] = dict(**sums, coverage=count/pixels, gradient_coverage=edges/full_gradient_count,
                             PSNR_pooled=None if mse is None else -10*math.log10(mse) if mse else math.inf,
                             PSNR_mean_frame=float(np.mean(valid)) if valid else None, nonempty_frames=len(valid),
                             MAE=sums["absolute_error_sum"]/(3*count) if count else None,
                             gradient_MAE=sums["gradient_abs_error_sum"]/edges if edges else None)
    return dict(frames=len(rows), full=full, regions=regions, full_gradient_samples=full_gradient_count)


def check_reference(summary, ref, decoded):
    if (ref["gt_sha256"], ref["thermal_sha256"]) != decoded or summary["frames"] != ref["frames"]:
        raise ValueError("Reference GT identity differs")
    delta = {k: summary["full"][k] - ref["full"][k] for k in ("PSNR", "SSIM")}
    delta["E"] = summary["regions"][ROI]["gradient_MAE"] - ref["regions"][ROI]["gradient_MAE"]
    if (any(not math.isfinite(d) for d in delta.values()) or
            abs(delta["E"]) > 1e-12 or max(abs(delta[k]) for k in ("PSNR", "SSIM")) > 1e-5):
        raise ValueError(f"Reference parity failed: {delta}")
    return delta


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def stage_conditions(method, table):
    candidate = table["candidate"]
    # The historical val_uniform model and DTG are primary-region references.
    guardrails = METHOD_GUARDRAILS.get(method, set(table) - {"val_uniform", "dtg"})
    gates = {}
    for label, ref in table.items():
        if label == "candidate":
            continue
        gates[f"E<{label}"] = candidate["regions"][ROI]["gradient_MAE"] < ref["regions"][ROI]["gradient_MAE"]
        if label in guardrails:
            gates[f"PSNR-{label}>=-0.1"] = candidate["full"]["PSNR"] - ref["full"]["PSNR"] >= -.1
    return gates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHOD_ARMS, default="temporal_detail")
    parser.add_argument("--split", required=True, choices=("seed0", "seed1", "official"))
    parser.add_argument("--pred-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Fresh result directory")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    started = time.monotonic()
    source = METRIC_SOURCE.read_bytes()
    functions = reference_functions(source)
    sources = {str(METRIC_SOURCE): digest(source), str(Path(__file__).resolve()): digest(Path(__file__).read_bytes())}
    refs, paths = references(args.split, sources)
    renders = {k: v["renders"] for k, v in paths.items()}
    expected = {}
    if args.method == "center_mixture":
        extra, expected = mixture_predictions(args.split, args.pred_root.resolve(), sources)
        renders.update(extra)
    else:
        renders.update({k: args.pred_root.resolve()/k for k in METHOD_ARMS[args.method]})
    gt = {k: paths["identity"][k] for k in ("gt", "thermal")}
    n = 736 if args.split == "official" else 92
    names = [f"{i:05d}.png" for i in range(n)]
    folders = {**gt, **renders}
    for folder in folders.values():
        if sorted(p.name for p in folder.glob("*.png")) != names:
            raise ValueError(f"Unexpected filenames in {folder}")
    file_hashes = {k: {} for k in folders}
    content_hashes = {k: hashlib.sha256() for k in gt}
    all_rows = {}
    for name in names:
        targets = {}
        for k, folder in gt.items():
            targets[k] = verified_image(folder, name, file_hashes[k], functions["read_rgb"])
            content_hashes[k].update(name.encode())
            content_hashes[k].update(targets[k].tobytes())
        g = targets["gt"]
        mean_g = window_mean(g)
        var_g = window_mean(g * g) - mean_g * mean_g
        masks = functions["region_masks"](g, targets["thermal"])
        full_mask = np.ones(g.shape[:2], dtype=bool)
        row = {}
        for label, folder in renders.items():
            p = verified_image(folder, name, file_hashes[label], functions["read_rgb"])
            if label in expected and file_hashes[label][name] != expected[label][name]:
                raise ValueError(f"Scored PNG differs from its bound render receipt: {folder / name}")
            regions = {mask_name: functions["region_error"](p, g, mask) for mask_name, mask in masks.items()}
            row[label] = dict(full=dict(PSNR=psnr(p, g), SSIM=ssim(p, g, mean_g, var_g)), regions=regions,
                              full_gradient=functions["gradient_error"](p, g, full_mask))
        all_rows[name] = row
    decoded = tuple(content_hashes[k].hexdigest() for k in ("gt", "thermal"))
    table = {k: summary_arm([r[k] for r in all_rows.values()], n*320*240, n*3*(319*240+239*320)) for k in renders}
    deltas = {k: check_reference(table[k], v, decoded) for k, v in refs.items()}
    gates = stage_conditions(args.method, table)

    out.mkdir(parents=True)
    write(out / "inputs.json", dict(split=args.split, method=args.method, folders={k: str(v) for k, v in folders.items()},
                                    png_sha256=file_hashes, sources_sha256=sources,
                                    gt_sha256=decoded[0], thermal_sha256=decoded[1]))
    write(out / "per_view.json", functions["json_safe"](all_rows))
    result = dict(split=args.split, method=args.method, pid=os.getpid(), seconds=time.monotonic()-started, numpy=np.__version__,
                  opencv=cv2.__version__, scope="RGB PSNR/SSIM and fixed ROI metrics, no LPIPS evaluated",
                  table=table, reference_parity_differences=deltas, stage_gates=gates,
                  stage_all_pass=all(gates.values()), stage_passed=sum(gates.values()),
                  inputs_sha256=digest((out / "inputs.json").read_bytes()),
                  per_view_sha256=digest((out / "per_view.json").read_bytes()))
    write(out / "result.json", functions["json_safe"](result))
    print(f"{args.split}: {sum(gates.values())}/{len(gates)} ROI/PSNR conditions; {out}", flush=True)


if __name__ == "__main__":
    main()
