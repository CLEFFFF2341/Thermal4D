"""Paired 32-frame intervals for independently rescored native predictions."""
import argparse
import itertools
from pathlib import Path
import random

from audit import HERE, SPLITS, VIEWS, bound, read, require, save, sha
import numpy as np

BLOCK = 32
REPETITIONS = 2000
SEED = 20261114


def bootstrap(metric, delta, denominator, selected):
    # Draw the same contiguous chronological blocks for both models and both cameras.
    starts = np.arange(0, len(delta), BLOCK)
    n = len(starts)
    rng = random.Random(SEED)
    draws = np.fromiter((rng.randrange(n) for _ in range(n*REPETITIONS)), dtype=int).reshape(REPETITIONS, n)
    block_numerators = np.add.reduceat(np.where(selected, delta, 0.), starts)
    block_denominators = np.add.reduceat(np.where(selected, denominator, 0), starts)
    samples = block_numerators[draws].sum(axis=1) / block_denominators[draws].sum(axis=1)
    change = block_numerators.sum() / float(block_denominators.sum())
    selected_delta = delta[selected]
    better = selected_delta > 0 if metric == "psnr" else selected_delta < 0
    worse = selected_delta < 0 if metric == "psnr" else selected_delta > 0
    return dict(candidate_minus_reference=float(change), ci95=np.percentile(samples, [2.5, 97.5]).tolist(),
                better_frames=int(better.sum()), worse_frames=int(worse.sum()),
                tied_frames=int((selected_delta == 0).sum()))


def compare(reference, candidate):
    reports = [read(HERE / f"{a}.json") for a in (reference, candidate)]
    truth = read(HERE / "truth.json")
    for key in ("manifest_sha256", "gt_hash_file_sha256", "points_sha256", "metric_source_sha256"):
        require(reports[0][key] == reports[1][key] == truth[key], f"Evaluation input mismatch: {key}")
    require(reports[0]["seed"] == reports[1]["seed"] or reference == "dtg" or candidate == "dtg",
            "Compare the baseline/candidate within the same seed")
    all_rows = [read(bound(HERE / f"{a}_frames.json", r["per_view_sha256"]))
                for a, r in zip((reference, candidate), reports, strict=True)]
    by_split = {}
    for split in SPLITS:
        ref, run = [[r for r in rows if r["split"] == split] for rows in all_rows]
        require(len(ref) == len(run) == len(VIEWS), "Frame count mismatch")
        for i, (a, b) in enumerate(zip(ref, run, strict=True)):
            require(i == a["index"] == b["index"] and all(a[k] == b[k] for k in
                    ("split", "rgb", "camera", "gradient_samples")), "Per-frame pairing mismatch")
        psnr_delta = np.array([b["psnr"]-a["psnr"] for a, b in zip(ref, run)])
        grad_delta = np.array([(b["gradient_sum_u8"]-a["gradient_sum_u8"])/255 for a, b in zip(ref, run)])
        counts = np.array([a["gradient_samples"] for a in ref])
        cameras = np.array([a["camera"] for a in ref])
        scores = {}
        for side in ("all", "left", "right"):
            keep = np.ones(len(ref), dtype=bool) if side == "all" else cameras == side
            scores[side] = dict(frames=int(keep.sum()),
                                psnr=bootstrap("psnr", psnr_delta, np.ones(len(ref)), keep),
                                roi_gradient_mae=bootstrap("roi_gradient_mae", grad_delta, counts, keep))
            for key in ("psnr", "roi_gradient_mae"):
                expected = reports[1]["summary"][split][side][key] - reports[0]["summary"][split][side][key]
                require(abs(scores[side][key]["candidate_minus_reference"] - expected) < 1e-10,
                        f"Aggregate delta mismatch: {split} {side} {key}")
        by_split[split] = scores
    return dict(reference=reference, candidate=candidate, splits=by_split)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="+", help="Comparison order is candidate minus earlier arm")
    parser.add_argument("--out", required=True, help="Filename stem inside the verification directory")
    args = parser.parse_args()
    require(len(set(args.arms)) == len(args.arms) >= 2, "Supply distinct audited arms")
    require(all(Path(a).name == a for a in [args.out, *args.arms]), "Use file stems")
    pairs = [compare(a, b) for a, b in itertools.combinations(args.arms, 2)]
    out = HERE / f"{args.out}.json"
    require(all(out != HERE / f"{a}.json" for a in args.arms), "Choose a separate comparisons path")
    save(out, dict(block_size=BLOCK, blocks=26, final_block_size=8, repetitions=REPETITIONS,
                   random_seed=SEED, confidence_percent=95, arm_sha256={a:sha(HERE / f"{a}.json") for a in args.arms},
                   truth_sha256=sha(HERE / "truth.json"), contrasts=pairs))
    for row in pairs:
        print(row["candidate"], "minus", row["reference"], {split:{
              k:round(v["candidate_minus_reference"], 8) for k, v in row["splits"][split]["all"].items()
              if k != "frames"} for split in SPLITS})


if __name__ == "__main__":
    main()
