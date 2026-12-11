"""Compare training-only IR labels for interpolating two RGB anchors."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
if os.name == "nt":
    handle = os.add_dll_directory(str(Path(sys.prefix) / "Library/bin"))
import cv2
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "deployment"))
import ir_temporal_anchors as anchors

ARMS = ("time", "correct_ir", "wrongtime_ir", "rgb_oracle")
SETS = ("all_dark", "valid_dark", "common_dark")
EXPECTED = {"left": [48, 140, 232, 322, 414, 506, 596, 688],
            "right": [49, 141, 231, 323, 415, 507, 597, 689]}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_image(path, hashes):
    with Image.open(path) as im:
        if im.size != (320, 240) or im.mode not in ("RGB", "RGBA"):
            raise ValueError(str(path))
        data = np.asarray(im.convert("RGB"), np.float32) / 255
    hashes.setdefault(str(path), sha(path))
    return data


def weights(target, a, b, t):
    diff = b - a
    power = np.mean(diff * diff, axis=-1)
    cross = np.mean(diff * (target - a), axis=-1)
    return np.clip((cross + .03**2 * t) / (power + .03**2), 0, 1), power


def score(left, center, right, shifted, t, hashes):
    triple = (left, center, right)
    rgb_a, rgb_y, rgb_b = [read_image(r["rgb"], hashes) for r in triple]
    f, b = anchors._dis_pair(rgb_a, rgb_b)
    lm, lv = anchors._inverse_fractional(f, b, t)
    rm, rv = anchors._inverse_fractional(b, f, 1-t)
    a, z = anchors.warp(rgb_a, lm), anchors.warp(rgb_b, rm)
    valid = lv & rv
    dark = rgb_y @ anchors.LUMA < .2
    oracle, rgb_power = weights(rgb_y, a, z, t)
    alpha = {"time": np.full_like(oracle, t), "rgb_oracle": oracle}
    distinct = rgb_power > .03**2
    for arm, rows in (("correct_ir", triple), ("wrongtime_ir", shifted)):
        th_a, th_y, th_b = [read_image(r["thermal"], hashes) for r in rows]
        alpha[arm], power = weights(th_y, anchors.warp(th_a, lm), anchors.warp(th_b, rm), t)
        distinct &= power > .03**2
    masks = {"all_dark": dark, "valid_dark": dark & valid, "common_dark": dark & valid & distinct}
    results = {key: dict(pixels=int(mask.sum()), alpha_pixels=int((mask & valid).sum()), arms={})
               for key, mask in masks.items()}
    neither = ~lv & ~rv
    for arm, weight in alpha.items():
        prediction = a * (1 - weight[..., None]) + z * weight[..., None]
        prediction[lv & ~rv] = a[lv & ~rv]
        prediction[rv & ~lv] = z[rv & ~lv]
        prediction[neither] = (1-t) * rgb_a[neither] + t * rgb_b[neither]
        image_error = np.mean(np.abs(prediction-rgb_y), axis=-1, dtype=np.float64)
        alpha_error = np.abs(weight - oracle)
        for key, mask in masks.items():
            n, n_alpha = results[key]["pixels"], results[key]["alpha_pixels"]
            image_sum = float(image_error[mask].sum())
            alpha_sum = float(alpha_error[mask & valid].sum(dtype=np.float64))
            results[key]["arms"][arm] = dict(rgb_sum=image_sum, alpha_sum=alpha_sum,
                                              rgb_mae=image_sum/n if n else None,
                                              alpha_mae=alpha_sum/n_alpha if n_alpha else None)
    for cell in results.values():
        cell["coverage_of_dark"] = cell["pixels"] / max(1, int(dark.sum()))
    return results


def summarize(rows):
    by_set = {}
    for key in SETS:
        cells = [row["regions"][key] for row in rows]
        pixels = sum(v["pixels"] for v in cells)
        alphas = sum(v["alpha_pixels"] for v in cells)
        summary = dict(frames=len(rows), pixels=pixels, alpha_pixels=alphas,
                       nonempty=sum(v["pixels"] > 0 for v in cells),
                       coverage_of_dark=pixels/sum(row["regions"]["all_dark"]["pixels"] for row in rows),
                       arms={}, comparisons={})
        for arm in ARMS:
            sub = [cell["arms"][arm] for cell in cells]
            scores = {}
            for metric, total in (("rgb", pixels), ("alpha", alphas)):
                frame = [cell[metric+"_mae"] for cell in sub if cell[metric+"_mae"] is not None]
                scores[metric+"_frame_mean"] = float(np.mean(frame)) if frame else None
                scores[metric+"_pooled"] = sum(cell[metric+"_sum"] for cell in sub) / total if total else None
            summary["arms"][arm] = scores
        for ref in ("time", "wrongtime_ir"):
            trends = {}
            for metric in ("rgb_mae", "alpha_mae"):
                differences = [v["arms"][ref][metric] - v["arms"]["correct_ir"][metric]
                               for v in cells if v["arms"][ref][metric] is not None]
                trends[metric] = dict(positive=sum(x > 0 for x in differences), negative=sum(x < 0 for x in differences),
                                      equal=sum(x == 0 for x in differences),
                                      mean=float(np.mean(differences)) if differences else None)
            summary["comparisons"]["reference_minus_correct_"+ref] = trends
        by_set[key] = summary
    return by_set


def main():
    start = time.monotonic()
    regular = ROOT / "data/validation/alignment.json"
    altered = ROOT / "data/validation_wrongtime/alignment.json"
    dependencies = {str(p): sha(p) for p in (regular, altered, Path(anchors.__file__), OUT/"PLAN_zh.md", Path(__file__))}
    if dependencies[str(Path(anchors.__file__))] != "a061a502f5ad577e463fd0177cc40c1fedfe3f09bca986d11b89897219d7bb96":
        raise ValueError("Anchor flow implementation changed")
    correct, wrong = (json.loads(p.read_text())["train"] for p in (regular, altered))
    lookup = {anchors.frame_key(row): row for row in correct}
    if len(lookup) != len(correct) or len(lookup) != 644:
        raise ValueError("Unexpected optimization population")
    wrong_lookup = {anchors.frame_key(row): row for row in wrong}
    for (cam, time_id), row in lookup.items():
        displaced = wrong_lookup[(cam, time_id)]
        if displaced["rgb"] != row["rgb"] or displaced["thermal"] != lookup[(cam, (time_id+368)%736)]["thermal"]:
            raise ValueError("Wrongtime identity differs")
    index = anchors.anchor_index(correct)
    rows, hashes = [], {}
    for camera in ("left", "right"):
        times = index[camera][0][1:-1]
        selected = [int(block[len(block)//2]) for block in np.array_split(times, 8)]
        if len(times) != 320 or selected != EXPECTED[camera]:
            raise ValueError("Sample differs from the preregistered time blocks")
        for block, time_id in enumerate(selected):
            target = lookup[camera, time_id]
            left, right, t = anchors.bracket(index, camera, time_id)
            ids = [anchors.frame_key(row) for row in (left,target,right)]
            shifted = [wrong_lookup[k] for k in ids]
            regions = score(left,target,right,shifted,t,hashes)
            rows.append(dict(camera=camera, block=block+1, times=[k[1] for k in ids],
                             wrongtimes=[(k[1]+368)%736 for k in ids], fraction=t, regions=regions))
    summary = {"all":summarize(rows)}
    gates = {}
    for camera in ("left","right"):
        group = summarize([r for r in rows if r["camera"] == camera])
        summary[camera] = group
        common = group["common_dark"]
        gates[camera+"_complete"] = common["nonempty"] == 8
        for ref in ("time","wrongtime_ir"):
            for metric in ("rgb_frame_mean","alpha_frame_mean"):
                v = common["arms"]["correct_ir"][metric]
                gates[f"{camera}_{metric}_vs_{ref}"] = v is not None and v < common["arms"][ref][metric]
    result=dict(rows=rows, summary=summary, gates=gates, supports_teacher=all(gates.values()),
                file_sha256=hashes, dependencies_sha256=dependencies, seconds=time.monotonic()-start,
                pid=os.getpid(), numpy=np.__version__, opencv=cv2.__version__)
    with (OUT/"result.json").open("x",encoding="utf-8") as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(supports_teacher=result["supports_teacher"],gates=gates),ensure_ascii=False))


if __name__ == "__main__":
    main()
