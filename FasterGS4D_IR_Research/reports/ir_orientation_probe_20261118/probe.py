"""Measure screen-space gradient axis agreement on fixed training-only triples."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "deployment"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from evaluate import region_masks
import numpy as np
from PIL import Image
from scipy.ndimage import sobel


EXPECTED = {
    "left": [46, 140, 232, 322, 414, 506, 596, 688],
    "right": [47, 141, 231, 323, 415, 507, 597, 689],
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identifiers(path):
    stem = Path(path).stem.split("_")
    return stem[-3], int(stem[-1])


def orientation(image):
    values = image.astype(np.int64)
    dx, dy = [np.stack([sobel(channel, axis=axis, mode="reflect")
                        for channel in values.transpose(2, 0, 1)], axis=-1) for axis in (1, 0)]
    xx, xy, yy = [np.sum(product, axis=-1) for product in (dx*dx, dx*dy, dy*dy)]
    vector = np.stack((xx - yy, 2 * xy), axis=-1)
    norm = np.hypot(vector[..., 0], vector[..., 1])
    trace = xx + yy
    valid = norm > 0
    unit = np.zeros_like(vector, dtype=np.float64)
    np.divide(vector, norm[..., None], where=valid[..., None], out=unit)
    anisotropy = np.divide(norm, trace, where=trace > 0, out=np.zeros_like(norm))
    return dict(unit=unit, valid=valid, strength=np.sqrt(trace/3)/(8*255), anisotropy=anisotropy)


def pair_stats(rgb, ir, mask):
    if not mask.any():
        return None
    r, t = rgb["unit"][mask], ir["unit"][mask]
    raw = np.einsum("ij,ij->", r, t)/len(r)
    layout = r.mean(axis=0) @ t.mean(axis=0)
    return dict(raw=float(raw), position_permutation_expectation=float(layout),
                centered=float(raw-layout), rgb_rms=float(rgb["strength"][mask].mean()),
                ir_rms=float(ir["strength"][mask].mean()),
                rgb_anisotropy=float(rgb["anisotropy"][mask].mean()),
                ir_anisotropy=float(ir["anisotropy"][mask].mean()))


def measure(images):
    rgb, good, wrong = [orientation(image) for image in images]
    rgb_float, good_float, wrong_float = [image.astype(np.float32)/255 for image in images]
    regions = region_masks(rgb_float, good_float)
    dark, good_support = regions["dark"], regions["thermal_structure"]
    wrong_support = region_masks(rgb_float, wrong_float)["thermal_structure"]
    domains = {
        "dark_common": (dark & good_support & wrong_support, ["correct", "wrong"]),
        "dark_full": (dark, ["correct", "wrong"]),
        "dark_correct_own": (dark & good_support, ["correct"]),
        "dark_wrong_own": (dark & wrong_support, ["wrong"]),
    }
    modalities = {"correct": good, "wrong": wrong}
    measurements = {}
    for name, (domain, pairs) in domains.items():
        mask = domain & rgb["valid"]
        for pair in pairs:
            mask &= modalities[pair]["valid"]
        count, valid = int(domain.sum()), int(mask.sum())
        result = dict(domain_pixels=count, valid_pixels=valid, undefined_pixels=count-valid,
                      valid_fraction=valid/count if count else None)
        for pair in pairs:
            result[pair] = pair_stats(rgb, modalities[pair], mask)
        if len(pairs) == 2:
            for key in ("raw", "centered"):
                result[key+"_delta"] = result["correct"][key]-result["wrong"][key] if valid else None
        measurements[name] = result
    return measurements


def summary(rows):
    results = {}
    for name in rows[0]["measurements"]:
        entries = [row["measurements"][name] for row in rows]
        nonempty = [e for e in entries if e["valid_pixels"]]
        result = dict(frames=len(rows), empty_frames=len(rows)-len(nonempty),
                      domain_pixels=sum(e["domain_pixels"] for e in entries),
                      valid_pixels=sum(e["valid_pixels"] for e in entries))
        result["undefined_pixels"] = result["domain_pixels"]-result["valid_pixels"]
        for pair in ("correct", "wrong"):
            if pair in entries[0]:
                result[pair] = {key: float(np.mean([e[pair][key] for e in nonempty]))
                                for key in nonempty[0][pair]} if nonempty else None
        for key in ("raw_delta", "centered_delta"):
            if key in entries[0]:
                values = np.asarray([e[key] for e in nonempty], dtype=np.float64)
                result[key] = dict(mean=float(values.mean()) if values.size else None,
                                   positive=int((values>0).sum()), negative=int((values<0).sum()),
                                   zero=int((values==0).sum()))
        results[name] = result
    return results


def main():
    output = HERE / "result.json"
    if output.exists():
        raise FileExistsError(output)
    manifests = [ROOT / "data" / group / "alignment.json" for group in ("validation", "validation_wrongtime")]
    tables = []
    for p in manifests:
        dataset = json.loads(p.read_text())
        assert (dataset["width"],dataset["height"]) == (320,240)
        table = {identifiers(row["rgb"]):row for row in dataset["train"]}
        assert len(dataset["train"]) == len(table) == 644
        tables.append(table)
    paired, permuted = tables
    assert paired.keys() == permuted.keys()
    for (rig,i), row in paired.items():
        target = permuted[rig,i]
        assert {k:v for k,v in row.items() if k!="thermal"} == {k:v for k,v in target.items() if k!="thermal"}
        assert identifiers(row["thermal"]) == (rig,i)
        assert paired[rig,(i+368)%736]["thermal"] == target["thermal"]
    files, rows = {}, []
    for rig in ("left", "right"):
        ids = sorted(i for camera,i in paired if camera == rig)
        assert len(ids) == 322
        chunks = np.array_split(ids,8)
        selected = [int(chunk[(len(chunk)-1)//2]) for chunk in chunks]
        assert selected == EXPECTED[rig]
        for block, i in enumerate(selected,1):
            paths = [Path(paired[rig,i]["rgb"]), Path(paired[rig,i]["thermal"]), Path(permuted[rig,i]["thermal"])]
            images = []
            for p in paths:
                with Image.open(p) as image:
                    assert image.mode in ("RGB","RGBA") and image.size == (320,240)
                    pixels = np.asarray(image)[...,:3]
                    assert pixels.dtype == np.uint8
                    images.append(pixels)
                files[str(p)] = sha(p)
            rows.append(dict(rig=rig, block=block, rgb_id=i, wrong_id=(i+368)%736,
                             paths=list(map(str,paths)), measurements=measure(images)))
    totals = {rig:summary([row for row in rows if row["rig"] == rig]) for rig in EXPECTED}
    totals["all"] = summary(rows)
    result = dict(completed_utc=datetime.now(timezone.utc).isoformat(), python=sys.version,
                  plan_sha256=sha(HERE/"PLAN_zh.md"),script_sha256=sha(Path(__file__)),
                  evaluator_sha256=sha(ROOT/"deployment/evaluate.py"),
                  manifests={str(p):sha(p) for p in manifests},files=files, rows=rows, summary=totals)
    with output.open("x",encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({rig: stats["dark_common"]["centered_delta"] for rig,stats in totals.items()}))


if __name__ == "__main__":
    main()
