"""Locate base-model PSNR differences using the independently audited per-frame RGB sums."""
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "dtg_cross_scene"
SCENES = ("Bacon", "HotPressMachine")
CAMERAS = ("left", "right")
METHODS = ("dtg", "faster")
RGB_ELEMENTS = 320 * 240 * 3


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(rows, reference):
    n = len(rows)
    indices = np.arange(n)
    assert all(row["index"] == i for i, row in enumerate(rows))
    camera = np.array([row["camera"] for row in rows])
    assert set(camera) == set(CAMERAS)
    sse = {}
    psnr = {}
    for method in METHODS:
        key = method + "_base"
        sse[method] = np.array([row[key]["sse_u8"] for row in rows], dtype=np.int64)
        psnr[method] = 10 * np.log10((255**2 * RGB_ELEMENTS) / sse[method])
        np.testing.assert_allclose(psnr[method], [r[key]["psnr_db"] for r in rows], rtol=0, atol=1e-10)
        for side, subset in (("all", indices), *((s, indices[camera == s]) for s in CAMERAS)):
            np.testing.assert_allclose(psnr[method][subset].mean(), reference[side]["models"][key]["psnr_db"],
                                       rtol=0, atol=1e-10)

    gap = psnr["dtg"] - psnr["faster"]
    excess = sse["faster"] - sse["dtg"]

    def group(subset):
        values = gap[subset]
        return {
            "frames": len(subset),
            "dtg_mean_psnr_db": float(psnr["dtg"][subset].mean()),
            "faster_mean_psnr_db": float(psnr["faster"][subset].mean()),
            "mean_gap_db": float(values.mean()),
            "median_gap_db": float(np.median(values)),
            "dtg_higher_frames": int((values > 0).sum()),
            "contribution_to_scene_gap_db": float(values.sum()/n),
            "fraction_of_net_db_gap": float(values.sum()/gap.sum()),
            "fraction_of_net_excess_sse": float(excess[subset].sum()/excess.sum()),
        }

    def interval(part):
        first, last = rows[part[0]], rows[part[-1]]
        return {"indices_inclusive": [first["index"], last["index"]],
                "normalized_t_first_last": [first["timestamp"], last["timestamp"]],
                **group(part),
                "mean_gap_db_by_camera": {s: float(gap[part[camera[part] == s]].mean()) for s in CAMERAS}}

    def frame(i):
        return {"index": int(i), "rgb": rows[i]["rgb"], "camera": rows[i]["camera"],
                "normalized_t": rows[i]["timestamp"],
                "dtg_psnr_db": float(psnr["dtg"][i]), "faster_psnr_db": float(psnr["faster"][i]),
                "gap_db": float(gap[i])}

    rank = np.argsort(-gap, kind="stable")
    tails = []
    for k in (1, 6, math.ceil(n * 0.1)):
        tails.append({"k_largest_gaps": k, "selected": group(rank[:k]), "remaining": group(rank[k:])})
    eighths = np.array_split(indices, 8)
    result = {
        "all": group(indices), "by_camera": {s: group(indices[camera == s]) for s in CAMERAS},
        "gap_percentiles_db": {str(q): float(np.percentile(gap, q)) for q in (5, 25, 50, 75, 95)},
        "fixed_eighths": [interval(part) for part in eighths],
        "fixed_32_frame_blocks": [interval(indices[i:i+32]) for i in range(0, n, 32)],
        "largest_delta_frames": [frame(i) for i in rank[:10]],
        "smallest_delta_frames": [frame(i) for i in rank[:-11:-1]],
        "remove_largest_delta_frames": tails,
        "refined_mean_gap_db": float(np.mean([r["dtg_refined"]["psnr_db"] - r["faster_refined"]["psnr_db"]
                                               for r in rows])),
    }
    np.testing.assert_allclose(sum(part["contribution_to_scene_gap_db"] for part in result["fixed_eighths"]),
                               result["all"]["mean_gap_db"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(result["all"]["mean_gap_db"],
                               -reference["all"]["differences"]["faster_minus_dtg_30k"]["psnr_db"]["difference"],
                               rtol=0, atol=1e-10)
    return result, gap


def scene(name):
    folder = SOURCE / name
    comp_file = folder / "comparison.json"
    row_file = folder / "rows.json.gz"
    audit_file = SOURCE / "integrity" / name / "audit.json"
    comp = json.loads(comp_file.read_bytes())
    audit = json.loads(audit_file.read_bytes())
    assert audit["status"] == "verified" and audit["comparison_sha256"] == sha(comp_file)
    assert sha(row_file) == comp["rows_sha256"]
    data = json.loads(gzip.decompress(row_file.read_bytes()))
    a, b = data["train"], data["test"]
    assert len(a) == len(b) and all(x["timestamp"] == y["timestamp"] and x["camera"] != y["camera"]
                                     for x, y in zip(a, b))
    assert all(x["timestamp"] < y["timestamp"] and x["camera"] != y["camera"] for x, y in zip(b, b[1:]))
    profiles = {}
    gaps = {}
    for split in ("train", "test"):
        profiles[split], gaps[split] = stats(data[split], comp["splits"][split])
    train, test = gaps["train"], gaps["test"]
    return {"rows_sha256": sha(row_file), "comparison_sha256": sha(comp_file), "audit_sha256": sha(audit_file),
            "comparison_revision": audit["comparison_revision"], "splits": profiles,
            "same_time_opposite_camera": {"paired_instants": len(train),
                "gap_pearson_train_test": float(np.corrcoef(train, test)[0, 1]),
                "both_dtg_higher": int(((train > 0) & (test > 0)).sum()),
                "both_faster_higher": int(((train < 0) & (test < 0)).sum()),
                "train_minus_test_gap_db": float(np.mean(train-test))}}


if __name__ == "__main__":
    result = {
        "definition": {
            "gap_db": "DTG minus FasterGS4D+IR per-frame full-RGB PSNR at 30k, positive favors DTG.",
            "contribution": "Sum of a group's per-frame dB gaps divided by the full split's frame count. Disjoint groups sum to the reported scene gap.",
            "fractions": "Signed group sum divided by signed split sum, separately in dB and excess SSE. Net fractions can be negative or exceed one.",
            "bins": "Eight equal consecutive index bins and fixed 32-frame blocks starting at index zero. Time is the dataset normalized time, not elapsed seconds.",
            "tails": "Frames ranked by the observed dB difference within the split. Deleting the largest gaps is a descriptive sensitivity calculation.",
            "paired_views": "Each training and held-out pair shares a time but has opposite physical cameras. Association is descriptive.",
        },
        "scenes": {name: scene(name) for name in SCENES},
    }
    (HERE / "temporal.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                        encoding="utf8", newline="\n")
