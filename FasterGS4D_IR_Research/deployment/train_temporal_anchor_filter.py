"""Calibrate RGB temporal detail transfer with training-only thermal reliability."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
from train_ir_detail_filter import ROOT, blur, quantize, read, sha
import numpy as np
from PIL import Image
import ir_temporal_anchors as anchors


HEADS = ("rgb_only", "candidate", "wrongtime")
LABELS = ("rgb", "thermal")
PROTOCOL = ROOT / "reports/IR_TEMPORAL_DETAIL_PROTOCOL_zh.md"


def source_hashes():
    paths = (Path(__file__), Path(anchors.__file__), ROOT / "deployment/train_ir_detail_filter.py", PROTOCOL)
    return {str(p.resolve()): sha(p) for p in paths}


def load_split(official):
    manifest = (ROOT.parent / "FasterGS4D_DTG_Aligned/data/HairDryerDark/alignment.json"
                if official else ROOT / "data/validation/alignment.json")
    data = json.loads(manifest.read_text())
    expected = (736, 736) if official else (644, 92)
    if (len(data["train"]), len(data["test"])) != expected:
        raise ValueError("Unexpected split")
    return data, manifest


def thermal_weight(query_row, left, right, alignment, fraction, shift):
    def target_high(row):
        return anchors.highpass(read(shift[row["thermal"]]))
    target = target_high(query_row)
    lhs = anchors.warp(target_high(left), alignment.left_map)
    rhs = anchors.warp(target_high(right), alignment.right_map)
    moved = (1 - fraction) * lhs + fraction * rhs
    strength = np.sqrt(np.mean(target * target, axis=2))
    difference = np.sqrt(np.mean((moved - target) ** 2, axis=2))
    floor = 3 / 255
    return 1 + 2 * strength / (strength + floor) * np.exp(-difference / (strength + floor))


def save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def fit(args):
    started = time.monotonic()
    data, manifest = load_split(args.official)
    train = data["train"]
    by_key = {anchors.frame_key(row): row for row in train}
    index = anchors.anchor_index(train)
    correct = {r["thermal"]: r["thermal"] for r in train}
    wrong = {row["thermal"]: by_key[(camera, (frame+368) % 736)]["thermal"]
             for (camera, frame), row in by_key.items()}
    if not args.official:
        registered = json.loads((ROOT / "data/validation_wrongtime/alignment.json").read_text())["train"]
        if any(row["rgb"] != perm["rgb"] or wrong[row["thermal"]] != perm["thermal"]
               for row, perm in zip(train, registered, strict=True)):
            raise ValueError("Wrongtime permutation differs")
    files = {row[key]: sha(row[key]) for row in train for key in LABELS}
    scatter = {k: np.zeros((10, 10)) for k in HEADS}
    response = {k: np.zeros(10) for k in HEADS}
    feature_sum, feature_sq = np.zeros(9), np.zeros(9)
    count = 0
    accepted = 0
    alignment_count = 0
    for i, row in enumerate(train):
        left, right, t = anchors.bracket(index, *anchors.frame_key(row))
        if left is None or right is None:
            continue
        a, b = read(left["rgb"]), read(right["rgb"])
        query = np.clip(blur(anchors.interpolate(a, b, t), .8), 0, 1)
        match = anchors.align(query, a, b, t)
        alignment_count += 1
        grid = (slice(i % 8, None, 8), slice(i // 8 % 8, None, 8))
        x = match.features[grid]
        gate = np.clip((.4 - x[..., 0]) / .2, 0, 1)
        valid = match.valid[grid] & (gate > 0)
        if not valid.any():
            continue
        accepted += 1
        h = (gate[..., None] * match.detail[grid])[valid].astype(np.float64)
        residual = (read(row["rgb"])[grid] - query[grid])[valid].astype(np.float64)
        hh, hr = np.sum(h*h, axis=1), np.sum(h*residual, axis=1)
        x = x[valid].astype(np.float64)
        feature_sum += x.sum(axis=0)
        feature_sq += np.square(x).sum(axis=0)
        x = np.column_stack((np.ones(len(h)), x))
        count += len(x)
        weights = {"rgb_only": np.ones(len(h))}
        for name, mapping in (("candidate", correct), ("wrongtime", wrong)):
            weights[name] = thermal_weight(row, left, right, match, t, mapping)[grid][valid]
        for name, w in weights.items():
            scatter[name] += x.T @ ((w * hh)[:, None] * x)
            response[name] += x.T @ (w * hr)
        if (i+1) % 100 == 0:
            print(f"Visited {i+1}/{len(train)} training rows", flush=True)
    if not count or alignment_count != len(train)-4:
        raise ValueError(f"Unexpected training support: {count}, {alignment_count}")
    mean = feature_sum / count
    scale = np.sqrt(np.maximum(feature_sq/count - mean**2, 0))
    scale[scale == 0] = 1
    transform = np.diag(np.r_[1., 1/scale])
    transform[0, 1:] = -mean/scale
    heads = {}
    for name in HEADS:
        matrix = transform.T @ scatter[name] @ transform
        penalty = np.diag(np.r_[0., np.ones(9) * .001 * matrix[0, 0]])
        coefficients = transform @ np.linalg.solve(matrix+penalty, transform.T @ response[name])
        heads[name] = coefficients.tolist()
    save(args.out, dict(heads=heads, training_rows=len(train), bracketed_rows=alignment_count,
                        nonempty_rows=accepted, samples=count, feature_mean=mean.tolist(),
                        feature_scale=scale.tolist(), implementation_sha256=source_hashes(),
                        training_input_sha256=files, manifest_sha256=sha(manifest), pid=os.getpid(),
                        fit_flow_calls=6*alignment_count, seconds=time.monotonic()-started))
    print(f"Fitted three heads on {count} positions in {accepted} training frames", flush=True)


def render(args):
    started = time.monotonic()
    data, manifest = load_split(args.official)
    model = json.loads(args.weights.read_text())
    if model["implementation_sha256"] != source_hashes() or model["manifest_sha256"] != sha(manifest):
        raise ValueError("Render differs from fit sources or manifest")
    index = anchors.anchor_index(data["train"])
    n = len(data["test"])
    if {p.name for p in args.source.glob("*.png")} != {f"{i:05d}.png" for i in range(n)}:
        raise ValueError("Expected all registered renders")
    if args.out.exists():
        raise FileExistsError(args.out)
    for head in (*HEADS, "reference_only"):
        (args.out/head).mkdir(parents=True)
    image_hashes = {}
    reference_inputs = {r['rgb']: sha(r['rgb']) for r in data['train']}
    if any(model['training_input_sha256'].get(p) != h for p,h in reference_inputs.items()):
        raise ValueError("Reference RGB changed")
    stats = []
    for i, row in enumerate(data["test"]):
        camera, frame = anchors.frame_key(row)
        left, right, t = anchors.bracket(index, camera, frame)
        filename = f"{i:05d}.png"
        path = args.source / filename
        image_hashes[filename] = sha(path)
        query = read(path)
        if left is None or right is None:
            ref = read((left or right)["rgb"])
            output = {name: query for name in HEADS}
            valid_count = transfer_count = 0
        else:
            a, b = read(left["rgb"]), read(right["rgb"])
            ref = anchors.interpolate(a, b, t)
            alignment = anchors.align(query, a, b, t)
            gate = np.clip((.4-alignment.features[..., 0])/.2, 0, 1) * alignment.valid
            valid_count = int(alignment.valid.sum())
            transfer_count = int(np.count_nonzero(gate))
            output = {}
            for name, values in model["heads"].items():
                beta = np.asarray(values)
                gain = np.clip(beta[0] + alignment.features @ beta[1:], 0, .75)
                output[name] = query + (gate * gain)[..., None] * alignment.detail
        output["reference_only"] = ref
        for name, image in output.items():
            Image.fromarray(quantize(image)).save(args.out/name/filename)
        stats.append(dict(name=filename, camera=camera, frame=frame,
                          left=anchors.frame_key(left)[1] if left is not None else None,
                          right=anchors.frame_key(right)[1] if right is not None else None,
                          fraction=t, valid_pixels=valid_count, gated_pixels=transfer_count))
    brackets = sum(s['left'] is not None and s['right'] is not None for s in stats)
    save(args.receipt,dict(views=stats, base_sha256=image_hashes, reference_rgb_sha256=reference_inputs,
                          reference_png_bytes=sum(Path(p).stat().st_size for p in reference_inputs),
                          source_sha256=source_hashes(), weights_sha256=sha(args.weights),
                          all_four_outputs_flow_calls=6*brackets, learned_heads_shared_flow_calls=4*brackets,
                          seconds=time.monotonic()-started, pid=os.getpid(), rendered_utc=datetime.now(timezone.utc).isoformat()))
    print(f"Wrote four predictions for {n} views", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    training = commands.add_parser("fit")
    inference = commands.add_parser("render")
    for child in (training, inference):
        child.add_argument("--official", action="store_true")
        child.add_argument("--out", type=Path, required=True)
    inference.add_argument("--weights", type=Path, required=True)
    inference.add_argument("--source", type=Path, required=True)
    inference.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    (fit if args.action == "fit" else render)(args)
