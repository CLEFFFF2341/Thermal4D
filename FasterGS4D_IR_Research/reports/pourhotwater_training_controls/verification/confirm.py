"""Check the final method and both seed-specific contrasts against their paired native baselines."""
import yaml

from audit import HERE, bound, flatten, read, require, save, sha
from compare import bootstrap, compare
import numpy as np


def time_interval_for_mean_effect(arm_rows, split, metric):
    data = [[r for r in rows if r["split"] == split] for rows in arm_rows]
    counts = np.array([r["gradient_samples"] for r in data[0]])
    for rows in data[1:]:
        require([r["rgb"] for r in data[0]] == [r["rgb"] for r in rows] and
                np.array_equal(counts, [r["gradient_samples"] for r in rows]), "Cross-seed frame mismatch")
    if metric == "psnr":
        values = np.array([[r["psnr"] for r in group] for group in data])
        denominator = np.ones(len(counts))
    else:
        values = np.array([[r["gradient_sum_u8"]/255 for r in group] for group in data])
        denominator = counts
    delta = ((values[0]-values[2])+(values[1]-values[3]))/2
    return bootstrap(metric, delta, denominator, np.ones(len(counts), dtype=bool))


def main():
    arms = ["final_seed0", "final_seed1"]
    refs = ["production_base0", "production_base1"]
    old = ["baseline", "seed1_baseline"]
    formal = arms + refs
    reports = [read(HERE / f"{a}.json") for a in formal]
    versions = [r["versioned_deployment"] for r in reports]
    registrations = [read(bound(HERE.parent / a / "registration.json", r["registration_sha256"]))
                     for a, r in zip(formal, reports, strict=True)]
    configs = [flatten(yaml.safe_load((HERE.parent/a/"ir.yaml").read_bytes())) for a in formal]
    require([r["seed"] for r in reports] == [0, 1, 0, 1], "Incorrect confirmation seeds")
    for field in ("loaded_method_hashes", "externally_loaded_backend_sha256"):
        require(all(v[field] == versions[0][field] for v in versions), f"Deployment arms changed {field}")
    sources = []
    for registration in registrations:
        normal_sources = dict(registration["sources_sha256"])
        del normal_sources[registration["config_path"]]
        sources.append(normal_sources)
    require(all(s == sources[0] for s in sources), "Confirmation used different registered code")
    def differences(a, b):
        return {k:[a.get(k), b.get(k)] for k in set(a) | set(b) if a.get(k) != b.get(k)}
    seed_difference = differences(configs[0], configs[1])
    require("GLOBAL.RANDOM_SEED" in seed_difference and set(seed_difference) <= {"GLOBAL.RANDOM_SEED", "TRAINING.MODEL_NAME"},
            f"Final seeds have different algorithm settings: {seed_difference}")
    config_differences = {}
    switch = "TRAINING.DENSIFICATION_RECYCLE_INACTIVE_TIME"
    for i in range(2):
        diff = differences(configs[i+2], configs[i])
        require(set(diff) == {switch, "TRAINING.MODEL_NAME"} and diff[switch] == [False, True],
                f"Unmatched on/off configurations: {diff}")
        config_differences[str(i)] = diff
    pairs = [compare(ref, arm) for ref, arm in zip(refs, arms)]
    rows = [read(bound(HERE/f"{a}_frames.json", r["per_view_sha256"])) for a, r in zip(formal, reports)]
    against_dtg = [compare("dtg", arm) for arm in formal]
    historical_to_formal = [compare(a, b) for a, b in zip(old, refs)]
    result = {}
    for split in ("train", "test"):
        result[split] = {}
        for metric in ("psnr", "roi_gradient_mae"):
            cells = [p["splits"][split]["all"][metric] for p in pairs]
            values = [c["candidate_minus_reference"] for c in cells]
            signs = [v > 0 if metric == "psnr" else v < 0 for v in values]
            conditional = time_interval_for_mean_effect(rows, split, metric)
            require(abs(conditional["candidate_minus_reference"]-sum(values)/2) < 1e-10, "Mean effect mismatch")
            dtg_cells = [p["splits"][split]["all"][metric] for p in against_dtg[:2]]
            dtg_values = [c["candidate_minus_reference"] for c in dtg_cells]
            result[split][metric] = dict(seed0=values[0], seed1=values[1], both_seeds_improve=all(signs),
                                         equal_seed_mean_change=sum(values)/2,
                                         equal_seed_mean_within_scene_ci95=conditional["ci95"],
                                         seed0_within_scene_ci95=cells[0]["ci95"], seed1_within_scene_ci95=cells[1]["ci95"],
                                         final_seed0_minus_dtg=dtg_values[0], final_seed1_minus_dtg=dtg_values[1],
                                         equal_seed_mean_final_minus_dtg=sum(dtg_values)/2)
    recycling, timing = {}, {}
    differences_seconds = []
    for i in range(2):
        intervention = versions[i]
        control = versions[i+2]
        require(intervention["temporal_recycling_enabled"] and not control["temporal_recycling_enabled"]
                and control["actual_recycling_events"] == 0, "Control/algorithm switch or events mismatch")
        events = intervention["recycling_step_counts"]
        recycling[str(i)] = dict(events_with_recycling=len(events), first_step=events[0][0] if events else None,
                                 cumulative_recycled_slots=sum(count for _, count in events),
                                 candidate_final_points=reports[i]["point_count"], control_final_points=reports[i+2]["point_count"])
        t_run, t_ref = reports[i]["training_seconds"], reports[i+2]["training_seconds"]
        differences_seconds.append(t_run-t_ref)
        timing[str(i)] = dict(candidate_seconds=t_run, control_seconds=t_ref,
                             difference_seconds=t_run-t_ref, percent_change=100*(t_run/t_ref-1))
    timing["equal_seed_mean_difference_seconds"] = sum(differences_seconds)/2
    timing["percent_change_from_total_durations"] = 100*(sum(r["training_seconds"] for r in reports[:2]) /
                                                          sum(r["training_seconds"] for r in reports[2:])-1)
    save(HERE / "confirmation.json", dict(on_off_config_differences=config_differences,
            final_config_seed_differences=seed_difference, same_registered_sources=True,
            registered_hash_count_excluding_seed_config=len(sources[0]), frame_level_differences=result,
            temporal_point_recycling=recycling, matched_standard_trainer_time=timing,
            recycling_units="sum of slots freed across training events",
            equal_seed_ci_interpretation="resample chronological blocks synchronously across both fixed seeds and all arms",
            arm_sha256={a:sha(HERE/f"{a}.json") for a in formal+old+["dtg"]}, contrasts=pairs,
            contrasts_vs_dtg=against_dtg, historical_to_formal_disabled=historical_to_formal))
    print(result)


if __name__ == "__main__":
    main()
