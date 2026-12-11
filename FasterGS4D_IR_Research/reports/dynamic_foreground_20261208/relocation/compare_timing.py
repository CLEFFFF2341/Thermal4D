"""Pair the two residual measurement schedules on the identical Bacon test frames."""
import gzip
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from reports.dynamic_foreground_20261208.evaluation.evaluate import bound, digest, summarize


def read(path):
    return json.loads(path.read_bytes())


def load_trial(mode):
    reports = HERE.parent / "virtual/Bacon" / f"{mode}_s0"
    folder = HERE.parent / "results/Bacon" / f"faster_ir_{mode}" / "seed0/base"
    scores = read(folder / "metrics.json")
    train = read(reports / "train.json")
    render = read(reports / "render.json")
    assert train["iterations"] == 30000 and train["seed"] == 0
    assert train["real_rgb_calls"] == 120000 and train["real_ir_calls"] == 30000
    assert train["checkpoint_sha256"] == scores["source"]["checkpoint_sha256"]
    assert render["predictions"]["test"]["sha256"] == scores["source"]["archive_sha256"]
    stored = scores["per_frame"]
    frames = json.loads(gzip.decompress(bound(folder / stored["file"],stored["sha256"]).read_bytes()))
    return frames, read(reports / "relocation.json"), train, scores


def compare():
    rows, log, training, score = load_trial("relocate_pre_reset")
    old_rows, old_log, old_training, old_score = load_trial("relocate")
    assert log["proposals_sha256"] == old_log["proposals_sha256"]
    assert score["references"] == old_score["references"]
    assert [e["step"] for e in log["events"]] == [e["step"] for e in old_log["events"]] == [6001,12001,18001,24001]
    assert [e["scored_step"] for e in log["events"]] == [6000,12000,18001,24001]
    window_path = HERE.parent / "results/Bacon/time_windows/seed0/base/metrics.json"
    window = read(window_path)
    table = window["per_frame"]
    windows = json.loads(gzip.decompress(bound(window_path.parent / table["file"],table["sha256"]).read_bytes()))
    assert len(rows) == len(old_rows) == len(windows) == 608
    combined = []
    for row, old, expert in zip(rows,old_rows,windows,strict=True):
        for key in ("index","timestamp","camera","rgb","thermal","gradient_samples"):
            assert row[key] == old[key] == expert[key]
        for baseline in ("faster_ir","dtg","dtg_refined"):
            assert row["models"][baseline] == old["models"][baseline] == expert["models"][baseline]
        combined.append(dict(index=row["index"], gradient_samples=row["gradient_samples"],
            models=dict(**row["models"], original_timing=old["models"]["candidate"], windows=expert["models"]["candidate"])))
    results = summarize(combined)
    evidence = dict(scene="Bacon", seed=0, method="relocation residual timing", comparison=results,
        protocol_sha256=digest(HERE / "RESET_TIMING_zh.md"), event_logs=dict(original=old_log, pre_reset=log),
        training_seconds=dict(original=old_training["seconds_including_setup_and_save"],
                              pre_reset=training["seconds_including_setup_and_save"]),
        checkpoints={name:record["source"]["checkpoint_sha256"] for name,record in
                     (("original",old_score),("pre_reset",score),("windows",window))})
    (HERE / "Bacon/reset_timing.json").write_text(json.dumps(evidence,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")


if __name__ == "__main__":
    compare()
