"""Count checkpoint Gaussians rejected by the native gate at every training time, on CPU."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "deployment"))
from run_center_mixture_split import read, sha, write
from gaussian_cpu_geometry import MIN_ALPHA, MIN_MARGINAL, load_model, temporal_gate
import numpy as np


def marginal(delta, variance):
    return np.exp(-np.float32(0.5) * delta * delta * np.reciprocal(variance))


def passes(model, weight, threshold_factor=1):
    return (model["valid"] & (model["opacity"] >= MIN_ALPHA * threshold_factor)
            & (weight >= MIN_MARGINAL * threshold_factor)
            & (model["opacity"] * weight >= MIN_ALPHA * threshold_factor))


def summarize(path, grid, digest):
    model = load_model(path, digest)
    center, variance, opacity = (model[k] for k in ("means_t", "temporal_variance", "opacity"))
    n = len(center)
    # The maximum of exp(-0.5*(t-center)^2/variance) lies at a nearest timestamp.
    right = np.searchsorted(grid, center)
    dist = np.minimum(abs(center - grid[np.maximum(right - 1, 0)]),
                      abs(center - grid[np.minimum(right, len(grid) - 1)]))
    weight = marginal(dist, variance)
    active = passes(model, weight)
    never = ~active
    exclusive = {}
    remaining = np.ones(n, bool)
    for name, mask in (("invalid_quaternion", ~model["valid"]), ("raw_opacity", opacity < MIN_ALPHA),
                       ("time_weight", weight < MIN_MARGINAL), ("effective_alpha", opacity * weight < MIN_ALPHA)):
        exclusive[name] = int(np.count_nonzero(remaining & mask))
        remaining &= ~mask
    np.testing.assert_array_equal(remaining, active)

    # Verify all 808 individual times on evenly spaced IDs and cutoff-sensitive IDs.
    sensitive = passes(model, weight, 0.99999) != passes(model, weight, 1.00001)
    ids = np.union1d(np.linspace(0, n-1, 4096, dtype=np.int64), np.flatnonzero(sensitive))
    sampled = {key: model[key][ids] for key in ("valid", "means_t", "temporal_variance", "opacity")}
    any_sampled = np.zeros(len(ids), dtype=bool)
    for timestamp in grid:
        any_sampled |= temporal_gate(sampled, timestamp)[0]
    np.testing.assert_array_equal(active[ids], any_sampled)

    outside = (center < grid[0]) | (center > grid[-1])
    continuous_dist = np.abs(center - np.clip(center, grid[0], grid[-1]))
    continuous = passes(model, marginal(continuous_dist, variance))
    assert not np.any(active & ~continuous)
    return {
        "checkpoint": str(path.relative_to(ROOT)), "sha256": digest, "points": n,
        "never_passes": int(never.sum()), "never_passes_percent": float(never.mean() * 100),
        "passes_at_least_once": int(active.sum()), "exclusive_rejects_native_order": exclusive,
        "never_with_center_outside_first_to_last_train_time": int(np.sum(never & outside)),
        "never_with_center_inside_first_to_last_train_time": int(np.sum(never & ~outside)),
        "never_even_on_continuous_first_to_last_train_time": int((~continuous).sum()),
        "never_on_train_grid_but_passes_on_continuous_interval": int(np.sum(never & continuous)),
        "never_even_at_half_of_all_cutoffs": int((~passes(model, weight, 0.5)).sum()),
        "membership_sensitive_to_1e-5_relative_cutoff_shift": int(sensitive.sum()),
        "all_808_frames_direct_OR_crosscheck_ids": len(ids),
    }


def main():
    scene = ROOT / "data/generalization_20261124/PourHotWater/alignment.json"
    grid = np.sort(np.array([v["timestamp"] for v in read(scene)["train"]], dtype=np.float32))
    np.testing.assert_array_equal(grid, np.arange(808, dtype=np.float32) / 808)
    include = ROOT / "src/Methods/FasterGS4D/FasterGS4DCudaBackend/FasterGS4DCudaBackend/rasterization/include"
    files = [scene, Path(__file__).resolve(), ROOT / "deployment/gaussian_cpu_geometry.py",
             include / "kernels_forward.cuh", include / "rasterization_config.h"]
    output = {"source_hashes": {str(p.relative_to(ROOT)): sha(p) for p in files}, "train_times": len(grid),
              "first_timestamp": float(grid[0]), "last_timestamp": float(grid[-1]), "arms": {}}
    for name, receipt_path in (("original_seed0", ROOT / "reports/generalization_20261124/PourHotWater/faster/train.json"),
                               ("dtg_density_seed0", HERE.parent / "density/train.json")):
        receipt = read(receipt_path)
        points = {}
        for stage, filename in (("10k", "0010000.pt"), ("20k", "0020000.pt"), ("30k", "final.pt")):
            path = Path(receipt["source_model"]).with_name(filename)
            digest = receipt["checkpoint_sha256"] if stage == "30k" else sha(path)
            points[stage] = summarize(path, grid, digest)
        assert points["30k"]["points"] == receipt["point_count"]
        output["arms"][name] = {"train_receipt_sha256": sha(receipt_path), "snapshots": points}
    write(HERE / "results.json", output)


if __name__ == "__main__":
    main()
