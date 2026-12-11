"""Fit and save paired scene motion from optimization images, then render RGB queries."""
import argparse
from contextlib import ExitStack
import hashlib
import io
import json
import os
from pathlib import Path
import time
import zipfile

from train_ir_detail_filter import ROOT, quantize, read, sha
from train_temporal_anchor_filter import load_split, save
import cv2
import numpy as np
from PIL import Image
import ir_pair_motion as motion
import ir_temporal_anchors as anchors


HEADS = ("rgb_only", "candidate", "wrongtime")
RENDER_MODES = {"candidate": ("candidate", True), "rgb_only": ("rgb_only", True),
                "wrongtime": ("wrongtime", True), "reference_only": ("raw", False),
                "raw_with_base": ("raw", True), "correct_no_base": ("candidate", False)}


def sources():
    paths = [Path(__file__), Path(motion.__file__), Path(anchors.__file__),
             ROOT / "deployment/train_temporal_anchor_filter.py", ROOT / "deployment/train_ir_detail_filter.py",
             ROOT / "reports/IR_PAIR_MOTION_PROTOCOL_zh.md"]
    return {str(p.resolve()): sha(p) for p in paths}


def interval_name(left, right):
    name, start = anchors.frame_key(left)
    camera, end = anchors.frame_key(right)
    if camera != name or end <= start:
        raise ValueError("Invalid temporal interval")
    return f"{name}_{start:04d}_{end:04d}"


def raw_digest(pair):
    h = hashlib.sha256()
    for direction in pair:
        h.update(direction.tobytes())
    return h.hexdigest()


def fit(args):
    started = time.monotonic()
    data, manifest = load_split(args.official)
    train = data["train"]
    by_key = {anchors.frame_key(row): row for row in train}
    wrong = {row["thermal"]: by_key[(camera, (i + 368) % 736)]["thermal"]
             for (camera, i), row in by_key.items()}
    if not args.official:
        fixed = json.loads((ROOT / "data/validation_wrongtime/alignment.json").read_text())["train"]
        if any(a["rgb"] != b["rgb"] or wrong[a["thermal"]] != b["thermal"]
               for a, b in zip(train, fixed, strict=True)):
            raise ValueError("Thermal control differs from the registered permutation")
    pairs = []
    for ids, camera in anchors.anchor_index(train).values():
        pairs.extend((camera[a], camera[b]) for a, b in zip(ids, ids[1:]))
    if len(pairs) != len(train)-2:
        raise ValueError("Unexpected adjacent interval count")
    args.weights.mkdir(parents=True, exist_ok=False)
    files = {row[modality]: sha(row[modality]) for row in train for modality in ("rgb", "thermal")}
    intervals, archives = {}, {}
    for offset in range(0, len(pairs), 32):
        path = args.weights / f"block_{offset:04d}.zip"
        with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as block:
            for a, b in pairs[offset:offset+32]:
                key = interval_name(a, b)
                fields = motion.fit_pair(read(a["rgb"]), read(b["rgb"]), read(a["thermal"]), read(b["thermal"]),
                                         read(wrong[a["thermal"]]), read(wrong[b["thermal"]]))
                deltas = np.stack([np.stack(fields[h])-np.stack(fields["raw"]) for h in HEADS]).astype(np.float16)
                if not np.isfinite(deltas).all():
                    raise ArithmeticError("Nonfinite fitted motion")
                buffer = io.BytesIO()
                np.save(buffer, deltas, allow_pickle=False)
                block.writestr(key+".npy", buffer.getvalue())
                intervals[key] = dict(block=path.name, raw_sha256=raw_digest(fields["raw"]))
        archives[path.name] = dict(sha256=sha(path), bytes=path.stat().st_size)
        print(f"Fitted {len(intervals)}/{len(pairs)} adjacent frame pairs", flush=True)
    save(args.receipt, dict(weights=str(args.weights.resolve()), blocks=archives, intervals=intervals,
                            coefficient_order=HEADS, fit_rows=len(train), source_sha256=sources(),
                            fit_inputs_sha256=files, manifest_sha256=sha(manifest), opencv=cv2.__version__,
                            numpy=np.__version__, pid=os.getpid(), seconds=time.monotonic()-started))


def render(args):
    started = time.monotonic()
    data, manifest = load_split(args.official)
    fit_record = json.loads(args.fit_receipt.read_text())
    if fit_record["source_sha256"] != sources() or fit_record["manifest_sha256"] != sha(manifest):
        raise ValueError("Fit sources or split changed")
    rgb_files = {r["rgb"]: sha(r["rgb"]) for r in data["train"]}
    if any(fit_record["fit_inputs_sha256"][p] != h for p, h in rgb_files.items()):
        raise ValueError("Reference RGB changed")
    index = anchors.anchor_index(data["train"])
    folder = Path(fit_record["weights"])
    names = [f"{i:05d}.png" for i in range(len(data["test"]))]
    if sorted(p.name for p in args.source.glob("*.png")) != names:
        raise ValueError("Base renders do not cover the query schedule")
    args.out.mkdir(parents=True, exist_ok=False)
    for name in RENDER_MODES:
        (args.out/name).mkdir()
    records = []
    with ExitStack() as stack:
        opened = {}
        for row, filename in zip(data["test"], names, strict=True):
            left, right, fraction = anchors.bracket(index, *anchors.frame_key(row))
            source = args.source/filename
            base = read(source)
            counts = {}
            key = None
            if left is None or right is None:
                only = read((left or right)["rgb"])
                for name, (_, use_base) in RENDER_MODES.items():
                    Image.fromarray(quantize(base if use_base else only)).save(args.out/name/filename)
            else:
                key = interval_name(left, right)
                meta = fit_record["intervals"][key]
                shard = meta["block"]
                if shard not in opened:
                    if sha(folder/shard) != fit_record["blocks"][shard]["sha256"]:
                        raise ValueError("Coefficient archive changed")
                    opened[shard] = stack.enter_context(zipfile.ZipFile(folder/shard))
                a, b = read(left["rgb"]), read(right["rgb"])
                raw = anchors._dis_pair(a, b)
                if raw_digest(raw) != meta["raw_sha256"]:
                    raise ValueError("Reconstructed RGB flow differs from fitted base")
                delta = np.load(io.BytesIO(opened[shard].read(key+".npy")), allow_pickle=False)
                fields = {"raw": raw}
                for h, residual in zip(HEADS, delta, strict=True):
                    fields[h] = tuple(f+d.astype(np.float32) for f,d in zip(raw,residual,strict=True))
                for name, (h, use_base) in RENDER_MODES.items():
                    image, counts[name] = motion.predict_pair(a, b, fields[h], fraction, base if use_base else None)
                    Image.fromarray(quantize(image)).save(args.out/name/filename)
            records.append(dict(name=filename, interval=key, fraction=fraction, valid=counts, base_sha256=sha(source)))
    save(args.receipt, dict(pid=os.getpid(), seconds=time.monotonic()-started,
                            fit_receipt_sha256=sha(args.fit_receipt), requested_views=len(names),
                            used_blocks=sorted(opened), training_rgb_bytes=sum(Path(p).stat().st_size for p in rgb_files),
                            views=records, source_sha256=sources()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="action", required=True)
    fitting = cmd.add_parser("fit")
    rendering = cmd.add_parser("render")
    for mode in (fitting, rendering):
        mode.add_argument("--official", action="store_true")
        mode.add_argument("--receipt", type=Path, required=True)
    fitting.add_argument("--weights", type=Path, required=True)
    rendering.add_argument("--fit-receipt", type=Path, required=True)
    rendering.add_argument("--source", type=Path, required=True)
    rendering.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (fit if args.action == "fit" else render)(args)
