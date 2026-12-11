"""Verify six native sampling receipts against the frozen code, budgets and realized draws."""
from pathlib import Path
import json
import numpy as np
from sampling import HERE, digest, save


def read(p):
    return json.loads(Path(p).read_bytes())


def main():
    scene = "HotPressMachine"
    ready = read(HERE/f"{scene}_sampling_ready.json")
    for name, expected in ready["package_sha256"].items():
        assert digest(HERE/name) == expected
    evidence, hist = {}, {}
    for model in ("rgb","joint"):
        path = HERE.parent/"windows"/("sampling_"+model)/scene/"seed0"
        final = read(path/"train.json")
        assert final["iterations"] == 30000 and final["method"] == "time_windows_sampling_"+model
        experts = []
        hist[model] = []
        for i in range(3):
            source = path/f"w{i}"/"sampling.json"
            a = read(source)
            assert (a["scene"],a["seed"],a["expert"],a["predictor"]) == (scene,0,i,model)
            assert a["algorithm_sha256"] == ready["package_sha256"]["sampling.py"]
            assert a["preparation_receipt_sha256"] == ready["package_sha256"][f"features/{scene}.json"]
            assert a["native_training_iterations"] == final["experts"][i]["iterations"] == 10000
            assert (a["rgb_training_forwards"],a["ir_training_forwards"],a["extra_neural_forwards"]) == (40000,10000,0)
            assert a["observed_uniform_rgb"] == a["valid_labels"] == 1250
            assert a["weighted_draws"] == 18800 and 0 < a["draws_changed_from_native"] <= a["weighted_draws"]
            updates = a["update_history"]
            assert [u["completed_steps"] for u in updates] == list(range(200,10001,200))
            assert all(u["labels_in_batch"] == 25 for u in updates)
            assert all(u["min_relative"] >= .5-1e-7 and u["max_relative"] <= 1.5+1e-7 for u in updates)
            assert [u["total_variation"] for u in updates[:2]] == [0.,0.] and min(u["total_variation"] for u in updates[2:]) > 0
            counts = np.array(a["selected_counts_by_slot"], dtype="i8")
            assert counts.shape == (4,len(a["window_global_training_indices"])) and np.all(counts.sum(axis=1) == 10000)
            hist[model].append(counts)
            experts.append(dict(expert=i, source_sha256=digest(source), unique_real_views=len(a["window_global_training_indices"]),
                warmup_completed_steps=updates[2]["completed_steps"], warmup_valid_labels=updates[2]["rolling_labels"],
                weighted_draws=a["weighted_draws"], changed_from_native_draws=a["draws_changed_from_native"],
                realized_uniform_slot_min=int(counts[:2].sum(axis=0).min()), realized_adaptive_slot_min=int(counts[2:].sum(axis=0).min()),
                min_relative_probability=min(u["min_relative"] for u in updates),
                max_relative_probability=max(u["max_relative"] for u in updates),
                min_adaptive_total_variation=min(u["total_variation"] for u in updates[2:]),
                optimizer_seconds=final["experts"][i]["optimizer_seconds"]))
        evidence[model] = {"training_receipt_sha256":digest(path/"train.json"), "experts":experts,
                           "total_optimizer_seconds":sum(r["optimizer_seconds"] for r in experts),
                           "total_changed_of_56400_weighted_draws":sum(r["changed_from_native_draws"] for r in experts)}
    comparison = []
    for a,b in zip(hist["rgb"],hist["joint"],strict=True):
        def tv(x,y):
            return float(.5 * abs(x/x.sum()-y/y.sum()).sum())
        comparison.append(dict(uniform_slots_histogram_total_variation=tv(a[:2].sum(axis=0), b[:2].sum(axis=0)),
                               adaptive_slots_histogram_total_variation=tv(a[2:].sum(axis=0), b[2:].sum(axis=0))))
    result = dict(status="verified", scene=scene, seed=0, per_arm_native_steps=30000,
                  per_arm_rgb_forwards=120000,per_arm_ir_forwards=30000,per_arm_additional_neural_forwards=0,
                  per_arm_uniform_error_observations=3750,protocol_sha256=ready["package_sha256"]["SAMPLING_PROTOCOL.md"],
                  arms=evidence, rgb_joint_realized_sampling_histograms=comparison)
    save(HERE/f"{scene}_sampling_verification.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
