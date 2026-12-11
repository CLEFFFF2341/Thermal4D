"""Reconcile the completed Bacon seed-one DTG clock with its two durable restarts."""
from datetime import datetime
import json
from math import isclose
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPORT = HERE / "Bacon/seed1"
MODEL = HERE.parents[2] / "output/dynamic_foreground_20261208/dtg/Bacon/seed1/training"


def read(path):
    return json.loads(path.read_bytes())


def main():
    training = read(REPORT / "train.json")
    runtime = training["runtime"]
    pause = read(REPORT / "attempts/002/pause_28100.json")
    starts = []
    ends = []
    for attempt in ("001", "002", "003"):
        folder = REPORT / "attempts" / attempt
        starts.append(read(folder / "launch.json"))
        ends.append(read(folder / "exit.json"))
    assert [launch["step"] for launch in starts] == [0, 2000, 28000]
    assert all(launch["seed"] == training["seed"] == 1 for launch in starts)
    assert ends[0]["interrupted"] and ends[1]["interrupted"] and ends[2]["exit"] == 0
    assert training["iterations"] == pause["training_target"] == 30_000

    restores = [read(MODEL / f"recovery_{step}.json") for step in (2000, 28000)]
    for step, receipt in zip((2000,28000), restores, strict=True):
        assert receipt["iteration"] == step and set(receipt["rng_states_verified"]) == {"python","numpy","torch_cpu","torch_cuda"}
        assert receipt["optimizer_states"] > 0
    restored = restores[-1]
    assert restored["model_sha256"] == pause["checkpoint"]["model_sha256"]
    assert restored["rng_sidecar_sha256"] == pause["checkpoint"]["rng_sha256"]
    assert restored["elapsed_seconds"] == runtime["resumed_run_seconds"]
    # A native launch clocks the successful segment from loading through saving.
    # The parent process observes extra startup, shutdown and partially repeated work.
    elapsed = restored["elapsed_seconds"] + runtime["current_run_seconds"]
    observed = sum(attempt["seconds"] for attempt in ends)
    assert isclose(elapsed, training["seconds_including_preload_and_save"], abs_tol=1e-5)
    assert isclose(observed, training["all_attempts_seconds"], abs_tol=1e-5)
    assert observed >= elapsed and all(r["elapsed_seconds"] > 0 for r in restores)
    restart_gap = datetime.fromisoformat(starts[2]["started_utc"]) - datetime.fromisoformat(pause["observed_utc"])
    assert restart_gap.total_seconds() > 0

    result = dict(scene="Bacon", seed=1, iterations=training["iterations"],
        original_seed0_same_clock_seconds=read(HERE.parents[1]/"dtg_cross_scene/Bacon/dtg/train.json")["seconds_including_preload_and_save"],
        retained_trajectory_seconds=elapsed, retained_trajectory_minutes=elapsed/60,
        cumulative_native_clock_through_step_2000=restores[0]["elapsed_seconds"],
        cumulative_native_clock_through_step_28000=restored["elapsed_seconds"],
        native_seconds_final_segment=runtime["current_run_seconds"],
        previous_observed_iteration=pause["latest_logged_iteration"], final_restart_iteration=restored["iteration"],
        observed_replayed_steps_at_least=pause["latest_logged_iteration"]-restored["iteration"],
        observed_launch_seconds_lower_bound_including_repeated_work=observed,
        unobserved_attempt_endings=True,
        seconds_between_observed_pause_and_new_launch=restart_gap.total_seconds(),
        independent_render_and_scoring_excluded=True, verified_native_restores=restores)
    (REPORT/"timing_audit.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    print(f"Retained native time {elapsed:.2f}s, all native launches observed at least {observed:.2f}s.")


if __name__ == "__main__":
    main()
