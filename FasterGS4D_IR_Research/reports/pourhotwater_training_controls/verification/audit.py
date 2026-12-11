"""Verify native training receipts and recompute PourHotWater RGB metrics on CPU."""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
from zipfile import ZipFile

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from PIL import Image
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ORIGINAL = ROOT / "reports/generalization_20261124/PourHotWater"
DIAG = ROOT / "reports/pourhotwater_diagnosis"
DATA = ROOT / "data/generalization_20261124/PourHotWater"
sys.path.insert(0, str(ROOT / "reports/generalization_20261124/verification"))
from verify import METRIC_SOURCE, reference_functions

SPLITS = ("train", "test")
VIEWS = [f"{i:05d}.png" for i in range(808)]
ORIGINAL_CONFIG = ORIGINAL / "faster/ir.yaml"
PSNR_TOLERANCE = 0.000012
ROI_TOLERANCE = 0.00000001


def require(condition, description):
    if not condition:
        raise ValueError(description)


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def bound(path, expected):
    require(sha(path) == expected, f"SHA256 mismatch: {path}")
    return Path(path)


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, obj, compact=False):
    opts = dict(separators=(",", ":")) if compact else dict(indent=2)
    path.write_text(json.dumps(obj, allow_nan=False, **opts) + "\n", encoding="utf8")


def terminal(folder, stage, pid=None):
    folder = folder / "process" / stage
    launch = read(folder / "launch.json")
    end = read(folder / "exit.json")
    require(all(end[k] == v for k, v in launch.items()), f"Launch/exit differ: {folder}")
    require(end["actual_exit_code"] == 0 and end["stage"] == stage and
            end["split"] == "PourHotWater" and end["pid"] > 0, f"Invalid exit: {folder}")
    require(pid is None or end["pid"] == pid, f"PID mismatch: {folder}")
    bound(end["command"][0], end["executable_sha256"])
    bound(end["command"][2], end["entrypoint_sha256"])
    for path, expected in end["streams_sha256"].items():
        bound(path, expected)
    return dict(exit_sha256=sha(folder / "exit.json"), pid=end["pid"],
                entrypoint_sha256=end["entrypoint_sha256"])


def flatten(obj, prefix=""):
    result = {}
    for k, v in obj.items():
        path = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            result.update(flatten(v, path))
        else:
            result[path] = v
    return result


def source_receipt(train, folder, seed):
    cfg = flatten(yaml.safe_load((folder / "ir.yaml").read_bytes()))
    ref = flatten(yaml.safe_load(ORIGINAL_CONFIG.read_bytes()))
    changes = {k: [ref.get(k), cfg.get(k)] for k in set(ref) | set(cfg) if ref.get(k) != cfg.get(k)}
    require(cfg["GLOBAL.RANDOM_SEED"] == seed == train["seed"], "Config/receipt seed mismatch")
    for k, v in {"TRAINING.MAX_GAUSSIANS": 1500000, "TRAINING.NUM_ITERATIONS": 30000,
                 "TRAINING.BATCH_SIZE": 4, "TRAINING.THERMAL_WEIGHT": .1,
                 "TRAINING.LOAD_CHECKPOINT": None, "TRAINING.RUN_VALIDATION": False}.items():
        require(cfg[k] == v, f"Unexpected training setting {k}")
    require(train["status"] == "complete" and train["iterations"] == 30000 and
            train["train_frames"] == train["test_frames"] == 808 and
            train["thermal_weight"] == .1 and 0 < train["point_count"] <= 1500000, "Training receipt mismatch")
    bound(folder / "ir.yaml", train["config_sha256"])
    bound(train["checkpoint"], train["checkpoint_sha256"])
    bound(DATA / "points3d.ply", train["initial_points_sha256"])
    bound(DATA / "alignment.json", train["manifest_sha256"])
    for path, expected in train["source_sha256"].items():
        bound(path, expected)
    return dict(seed=seed, point_count=train["point_count"], training_seconds=train["seconds"],
                config_sha256=train["config_sha256"], checkpoint_sha256=train["checkpoint_sha256"],
                config_diff=dict(sorted(changes.items())), train_receipt_sha256=sha(folder / "train.json"))


def ground_truth():
    binding = read(ORIGINAL / "data/validation.json")
    manifest_path = bound(ORIGINAL / "data/alignment.json", binding["alignment_sha256"])
    bound(DATA / "alignment.json", sha(manifest_path))
    bound(DATA / "points3d.ply", binding["initial_ply_sha256"])
    masks = bound(ORIGINAL / "data/aligned_png_sha256.json", binding["aligned_png_sha256"])
    coverage = read(ORIGINAL / "data/roi_coverage.json")
    bound(METRIC_SOURCE, coverage["metric_source_sha256"])
    require(coverage["alignment_sha256"] == sha(manifest_path) and coverage["png_manifest_sha256"] == sha(masks),
            "Historical mask registration mismatch")
    manifest = read(manifest_path)
    require(manifest["width"] == 320 and manifest["height"] == 240, "Unexpected size")
    require(all(len(manifest[s]) == 808 for s in SPLITS), "Split count mismatch")
    names = [row["rgb"] for s in SPLITS for row in manifest[s]]
    require(len(set(names)) == len(names), "Duplicated training/test image")
    for i, (tr, te) in enumerate(zip(*(manifest[s] for s in SPLITS), strict=True)):
        require(tr["timestamp"] == te["timestamp"] == i/808 and
                camera(tr["rgb"]) != camera(te["rgb"]), "Camera/time split mismatch")
    return manifest, read(masks), dict(manifest_sha256=sha(manifest_path),
            gt_hash_file_sha256=sha(masks), points_sha256=binding["initial_ply_sha256"],
            metric_source_sha256=sha(METRIC_SOURCE))


def camera(name):
    sides = [side for side in ("left", "right") if f"_{side}_" in name]
    require(len(sides) == 1, f"Ambiguous camera: {name}")
    return sides[0]


def png(blob, expected):
    require(hashlib.sha256(blob).hexdigest() == expected, "PNG digest mismatch")
    with Image.open(io.BytesIO(blob)) as im:
        require(im.size == (320, 240) and im.mode in ("RGB", "RGBA"), "Unexpected PNG format")
        return np.asarray(im, dtype=np.uint8)[..., :3]


def values(rgb, pred, mx, my):
    residual = pred.astype(np.int16) - rgb
    sse = int(np.square(residual, dtype=np.int32).sum(dtype=np.int64))
    dx = np.diff(residual, axis=1)
    dy = np.diff(residual, axis=0)
    absolute = int(np.abs(dx[mx]).sum(dtype=np.int64) + np.abs(dy[my]).sum(dtype=np.int64))
    return 10 * math.log10((255**2 * rgb.size)/sse), sse, absolute


@dataclass
class Predictions:
    path: Path
    prefix: str
    hashes: dict


def historical(arm, manifest):
    fit = read(DIAG / "fit/result.json")
    frame_path = bound(DIAG / "fit/per_view.json", fit["fit_frames_sha256"])
    fit_rows = {(x["split"], x["index"]): x for x in read(frame_path)}
    stage = read(DIAG / "stages_PourHotWater.json")
    test_rows = read(bound(DIAG / "stages_PourHotWater_per_view.json", stage["per_view_sha256"]))
    train_zip = bound(DIAG / "fit/native_train_rgb.zip", fit["training_predictions_zip_sha256"])
    arm_key = "faster_base" if arm == "baseline" else "dtg"
    folder = ORIGINAL / ("faster" if arm == "baseline" else "dtg")
    train = read(folder / "train.json")
    processes = {"train": terminal(folder, "train", train["pid"]),
                 "native_train": terminal(DIAG / "fit", arm_key)}
    require(processes["native_train"]["exit_sha256"] == fit["sources_sha256"][arm_key+"_render_exit"],
            "Original training view render process mismatch")
    old_train_roi = {}
    if arm == "baseline":
        info = source_receipt(train, folder, seed=0)
        native = read(folder / "native.json")
        arch = read(folder / "archive_native.json")
        bound(folder / "native.json", arch["native_base_receipt_sha256"])
        require(native["checkpoint_sha256"] == info["checkpoint_sha256"], "Original checkpoint mismatch")
        processes["native_test"] = terminal(folder, "native", native["pid"])
        prefix = "base"
        test_hashes = native["png_sha256"]
        previous = read(DIAG / "temporal_split/baseline.json")
        bound(folder / "train.json", previous["train_receipt_sha256"])
        require(previous["metric_source_sha256"] == sha(METRIC_SOURCE), "Prior mask code mismatch")
        baseline_rows = read(bound(DIAG / "temporal_split/baseline_per_view.json", previous["per_view_sha256"]))
        old_train_roi = {r["index"]: r for r in baseline_rows if r["split"] == "train"}
    else:
        protocol = bound(folder / "protocol.json", train["protocol_sha256"])
        require(read(protocol)["effective_seed"] == 0, "Unexpected DTG seed")
        for path, expected in train["model_sha256"].items():
            bound(path, expected)
        arch = read(folder / "archive_predictions.json")
        native = read(bound(folder / "render.json", arch["render_receipt_sha256"]))
        require(native["protocol_sha256"] == train["protocol_sha256"], "DTG render protocol mismatch")
        processes["native_test"] = terminal(folder, "render", native["pid"])
        require(train["exit_sha256"] == processes["train"]["exit_sha256"] and
                arch["render_exit_sha256"] == processes["native_test"]["exit_sha256"], "DTG process binding")
        prefix = "rgb"
        test_hashes = native["png_sha256"]["rgb_renders"]
        info = dict(seed=0, protocol_sha256=sha(protocol), train_receipt_sha256=sha(folder / "train.json"))
    expected = {}
    train_hashes = {}
    for split in SPLITS:
        for i, row in enumerate(manifest[split]):
            old = fit_rows[split, i]
            require(old["rgb"] == row["rgb"] and old["timestamp"] == row["timestamp"], "Historical view order")
            name = VIEWS[i]
            ref = dict(psnr=old["psnr"][arm_key])
            if split == "train":
                train_hashes[name] = old["prediction_sha256"][arm_key]
                if arm == "baseline":
                    t = old_train_roi[i]
                    require(t["camera"] == old["side"] and abs(t["psnr"] - ref["psnr"]) <= PSNR_TOLERANCE,
                            "Historical training ROI scores mismatched")
                    ref.update(gradient_samples=t["gradient_samples"], error_sum=t["error_sum"])
            else:
                require(test_hashes[name] == old["prediction_sha256"][arm_key], "Historical render mismatch")
                t = test_rows[i]
                require(t["view"] == row["rgb"], "Historical ROI frame order")
                ref.update(gradient_samples=t["gradient_samples"], error_sum=t[arm_key]["error_sum"])
            expected[split, name] = ref
    test_zip = bound(ROOT / arch["archive"], arch["archive_sha256"])
    info.update(processes=processes, archive_sha256=dict(train=sha(train_zip), test=arch["archive_sha256"]))
    return info, {"train": Predictions(train_zip, arm_key, train_hashes),
                  "test": Predictions(test_zip, prefix, test_hashes)}, expected, None


def xyz_evidence(train, registration):
    spec = registration["dtg_xyz"]
    opt = read(ORIGINAL / "dtg/protocol.json")["effective_config"]["OptimizationParams"]
    radius = registration["dtg_radius"]
    require(spec["initial"] == opt["position_lr_init"]*radius and spec["final"] == opt["position_lr_final"]*radius
            and spec["max_steps"] == opt["position_lr_max_steps"], "XYZ schedule parameters mismatch")
    t = np.minimum(np.arange(1, 30001, dtype=np.float64) / spec["max_steps"], 1.)
    curve = np.exp(np.log(spec["initial"])*(1.-t) + np.log(spec["final"])*t).astype("<f8")
    signature = hashlib.sha256(curve.tobytes()).hexdigest()
    require(train["applied_xyz_curve_sha256"] == registration["native_dtg_curve_sha256"] == signature
            and train["xyz_steps"] == len(t), "Actual optimizer schedule differs from DTG")
    for step, value in registration["dtg_checkpoint_xyz_rates"].items():
        require(curve[int(step)-1] == value, "DTG checkpoint group disagrees with applied curve")
    groups = train["non_spatial_group_rates_verified_each_step"]
    baseline = yaml.safe_load(ORIGINAL_CONFIG.read_bytes())["TRAINING"]["OPTIMIZER"]
    expected_groups = dict(temporal_means=registration["original_faster"]["lr_init"])
    for suffix, names in {"SH_COEFFICIENTS_0": ("sh_coefficients_0", "thermal_dc"),
                          "SH_COEFFICIENTS_REST": ("sh_coefficients_rest",), "OPACITIES": ("opacities",),
                          "SCALES": ("spatial_scales", "temporal_scales"),
                          "ROTATIONS": ("left_isoclinic_rotations", "right_isoclinic_rotations")}.items():
        expected_groups.update(dict.fromkeys(names, baseline["LEARNING_RATE_" + suffix]))
    require(groups == expected_groups, "Non-XYZ optimizer rates changed")
    return dict(xyz_curve_sha256=signature, dtg_optimizer_snapshots=len(registration["dtg_checkpoint_xyz_rates"]),
                checked_optimizer_updates=len(t), non_spatial_rates=groups)


def density_evidence(folder, train, registration):
    table = read(bound(folder / "events.json", train["events_sha256"]))
    require([e["step"] for e in table] == list(range(600, 20000, 100)), "Density update schedule")
    require(set(train["loaded_modules"]) == set(registration["effective_modules_sha256"]), "Loaded density modules")
    require(registration["preserved_point_budget"] == 1500000 and registration["batch_size"] == 4,
            "Preserved density settings")
    for event in table:
        require(0 < event["before"] <= 1500000 and 0 < event["after"] <= 1500000, "Density budget exceeded")
        require(event["before"] + event["clones"] + event["split_parents"] - event["pruned_outside_split_parents"]
                == event["after"], "Density population balance")
        require(event["shared_modality_score"] == (event["step"] >= 10000), "Density stage mismatch")
    probe = read(folder / "probe.json")
    require(probe["registration_sha256"] == train["registration_sha256"], "Density probe registration")
    return dict(probe=terminal(folder, "probe", probe["pid"]), events=len(table),
                events_sha256=train["events_sha256"], effective_modules_sha256=registration["effective_modules_sha256"],
                peak_post_event_points=max(e["after"] for e in table))


def candidate(folder, seed, allowed_config):
    train, native, score = [read(folder / f"{stage}.json") for stage in ("train", "native", "score")]
    info = source_receipt(train, folder, seed)
    counts = {stage: terminal(folder, stage, record["pid"])
              for stage, record in (("train", train), ("native", native), ("score", score))}
    for record in (native, score):
        for k in ("manifest_sha256", "checkpoint_sha256", "config_sha256", "scene", "status"):
            require(record[k] == train[k], f"Receipt mismatch: {k}")
    allowed = {"GLOBAL.RANDOM_SEED", "TRAINING.MODEL_NAME", *allowed_config}
    standard_entry = train.get("training_entrypoint") == "deployment/run.py"
    if standard_entry:
        allowed.update({"TRAINING.DENSIFICATION_RECYCLE_INACTIVE_TIME", "TRAINING.GUIDANCE_MODE",
                        "TRAINING.RECOVERY_INTERVAL"})
    if folder.name == "density":
        density_fields = {"TRAINING.DENSIFICATION_END_ITERATION": [14900, 19900],
                          "TRAINING.OPACITY_RESET_INTERVAL": [3000, 6000000]}
        require(info["config_diff"] == density_fields, "Density configuration differs from registered control")
        allowed.update(density_fields)
    require(set(info["config_diff"]) <= allowed, f"Unregistered config changes: {info['config_diff']}")
    if standard_entry:
        require("registration_sha256" in train, "Missing deployment registration")
    else:
        require(train["source_sha256"] == read(ORIGINAL / "faster/train.json")["source_sha256"],
                "Original backend sources differ before intervention")
    if "registration_sha256" in train:
        registration = read(bound(folder / "registration.json", train["registration_sha256"]))
        require(all(r["registration_sha256"] == train["registration_sha256"] for r in (native, score)),
                "Registration changed across training/render/scoring")
        for key in ("inputs_sha256", "sources_sha256"):
            for path, expected_signature in registration.get(key, {}).items():
                bound(ROOT / path, expected_signature)
        info["registration_sha256"] = train["registration_sha256"]
        if standard_entry:
            from versioned import evidence
            info["versioned_deployment"] = evidence(folder, train, native, registration)
        if "applied_xyz_curve_sha256" in train:
            info["intervention"] = xyz_evidence(train, registration)
        if folder.name == "density":
            info["intervention"] = density_evidence(folder, train, registration)
    archive = bound(ROOT / score["archive"], score["archive_sha256"])
    per_view = read(bound(folder / "per_view.json", score["per_view_sha256"]))
    expected = {(r["split"], r["view"] if "view" in r else VIEWS[r["index"]]): r for r in per_view}
    require(len(expected) == len(per_view) == 1616, "Reported frame count")
    info.update(processes=counts, archive_sha256=score["archive_sha256"],
                score_receipt_sha256=sha(folder / "score.json"))
    return info, {s: Predictions(archive, s, native["frames"][s]) for s in SPLITS}, expected, score["summary"]


def audit(arm, seed, allowed_config):
    manifest, registered, inputs = ground_truth()
    if arm in ("baseline", "dtg"):
        require(seed == 0 and not allowed_config, "Historical arm specification")
        info, predictions, expected, published = historical(arm, manifest)
    else:
        require(Path(arm).name == arm, "Pass a study subdirectory name")
        info, predictions, expected, published = candidate(HERE.parent / arm, seed, allowed_config)
    region = reference_functions(METRIC_SOURCE.read_bytes())["region_masks"]
    records, summary = [], {}
    max_psnr = max_mae = 0.
    with ExitStack() as stack:
        zips = {p: stack.enter_context(ZipFile(p)) for p in {x.path for x in predictions.values()}}
        for split in SPLITS:
            source = predictions[split]
            archive = zips[source.path]
            prefix = source.prefix + "/"
            listed = sorted(n[len(prefix):] for n in archive.namelist() if n.startswith(prefix))
            require(listed == sorted(source.hashes) == VIEWS, "Missing/extra/repeated native PNG")
            split_rows = []
            for i, row in enumerate(manifest[split]):
                name = VIEWS[i]
                rgb, thermal = [png((DATA/k/row[k]).read_bytes(), registered[k+"/"+row[k]]) for k in ("rgb","thermal")]
                pred = png(archive.read(prefix + name), source.hashes[name])
                mask = region(rgb.astype(np.float32)/255, thermal.astype(np.float32)/255)["dark_thermal_structure"]
                mx, my = mask[:, 1:] & mask[:, :-1], mask[1:] & mask[:-1]
                samples = int(3*(mx.sum() + my.sum()))
                psnr, sse, grad = values(rgb, pred, mx, my)
                ref = expected[split, name]
                psnr_difference = abs(psnr - ref["psnr"])
                require(psnr_difference < PSNR_TOLERANCE, f"Per-image PSNR mismatch: {split} {name}")
                max_psnr = max(max_psnr, psnr_difference)
                if "gradient_samples" in ref:
                    require(ref["gradient_samples"] == samples and samples > 0, f"ROI mask mismatch: {split} {name}")
                    difference = abs(grad/255 - ref["error_sum"])/samples
                    require(difference < ROI_TOLERANCE, f"ROI MAE mismatch: {split} {name}")
                    max_mae = max(max_mae, difference)
                side = camera(row["rgb"])
                require(ref.get("camera", side) == side, "Camera label mismatch")
                split_rows.append(dict(split=split, index=i, rgb=row["rgb"], camera=side, psnr=psnr,
                                       sse_u8=sse, gradient_sum_u8=grad, gradient_samples=samples))
            records.extend(split_rows)
            summary[split] = {}
            for side in ("all", "left", "right"):
                part = [r for r in split_rows if side == "all" or r["camera"] == side]
                require(len(part) == (808 if side == "all" else 404), "Unexpected side count")
                samples = sum(r["gradient_samples"] for r in part)
                result = dict(frames=len(part), gradient_samples=samples,
                              psnr=sum(r["psnr"] for r in part)/len(part),
                              roi_gradient_mae=sum(r["gradient_sum_u8"] for r in part)/(255*samples))
                if published is not None:
                    old = published[split][side]
                    reference_mae = old["gradient_mae"] if "gradient_mae" in old else old["roi_gradient_mae"]
                    require(old.get("frames", old.get("n")) == len(part) and abs(result["psnr"]-old["psnr"]) < PSNR_TOLERANCE
                            and abs(result["roi_gradient_mae"]-reference_mae) < ROI_TOLERANCE,
                            f"Aggregate mismatch: {split} {side}")
                summary[split][side] = result
    out = HERE / f"{arm}_frames.json"
    save(out, records, compact=True)
    save(HERE / f"{arm}.json", dict(arm=arm, **info, **inputs, summary=summary, per_view_sha256=sha(out),
         max_published_frame_psnr_difference_db=max_psnr, max_published_frame_roi_mae_difference=max_mae))
    print(arm, summary["train"]["all"], summary["test"]["all"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    parser.add_argument("--seed", type=int, choices=(0, 1), default=0)
    parser.add_argument("--allow-config", action="append", default=[],
                        help="Protocol-declared additional YAML leaf allowed to change")
    args = parser.parse_args()
    audit(args.arm, args.seed, args.allow_config)
