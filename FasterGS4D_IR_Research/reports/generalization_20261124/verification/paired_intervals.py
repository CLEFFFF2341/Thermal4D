"""Check native confidence intervals directly from the frame-level numerators and counts."""
import hashlib
import json
from pathlib import Path
import random

import numpy as np


HERE = Path(__file__).resolve().parent
REGION = "dark_thermal_structure"


def audit(scene):
    folder = HERE.parent / scene / "native_evaluation/quality"
    per_view = (folder / "per_view.json").read_bytes()
    summary_bytes = (folder / "result.json").read_bytes()
    summary = json.loads(summary_bytes)
    frame_digest = hashlib.sha256(per_view).hexdigest()
    assert frame_digest == summary["per_view_sha256"]
    frames = json.loads(per_view)
    assert list(frames) == [f"{i:05d}.png" for i in range(summary["frames"])]
    starts = np.arange(0, len(frames), 32)
    blocks = len(starts)
    rng = random.Random(20261114)
    draws = np.fromiter((rng.randrange(blocks) for _ in range(2000 * blocks)), dtype=int).reshape(2000, blocks)
    intervals = {}
    errors = []
    for metric in ("PSNR", "SSIM", "gradient_MAE"):
        sums, counts = [], []
        for row in frames.values():
            models = [row[model] for model in ("dtg", "faster_refined")]
            if metric == "gradient_MAE":
                parts = [model["regions"][REGION] for model in models]
                assert parts[0]["gradient_samples"] == parts[1]["gradient_samples"]
                counts.append(parts[0]["gradient_samples"])
                sums.append([part["gradient_abs_error_sum"] for part in parts])
            else:
                counts.append(1)
                sums.append([model["full"][metric] for model in models])
        totals = np.add.reduceat(sums, starts, axis=0)[draws].sum(axis=1)
        denominator = np.add.reduceat(counts, starts)[draws].sum(axis=1)
        assert (denominator > 0).all()
        difference = (totals[:, 1] - totals[:, 0]) / denominator
        endpoints = np.percentile(difference, [2.5, 97.5])
        expected = summary["paired_faster_minus_dtg"][metric]["ci95_difference_run_minus_reference"]
        np.testing.assert_allclose(endpoints, expected, rtol=0., atol=2e-13)
        intervals[metric] = endpoints.tolist()
        errors.append(float(np.max(abs(endpoints - expected))))
    return dict(frames=len(frames), blocks=blocks, replicates=2000, seed=20261114,
                per_view_sha256=frame_digest, result_sha256=hashlib.sha256(summary_bytes).hexdigest(),
                ci95_faster_minus_dtg=intervals, max_endpoint_error=max(errors))


if __name__ == "__main__":
    checked = {scene: audit(scene) for scene in ("Heatingtable", "PourHotWater")}
    (HERE / "paired_intervals.json").write_text(json.dumps(checked, indent=2) + "\n", encoding="utf8")
