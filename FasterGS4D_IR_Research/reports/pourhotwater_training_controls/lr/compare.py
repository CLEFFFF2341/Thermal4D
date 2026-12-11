"""Summarize the paired seed-0 spatial LR effect using the measured native image scores."""
import io
from pathlib import Path
import pickletools
import sys
import zipfile

HERE = Path(__file__).resolve().parent
DIAG = HERE.parents[1] / "pourhotwater_diagnosis"
sys.path.insert(0, str(DIAG))
from compare_controls import bound_rows, compare
from generalization_faster import digest, read, save
from gaussian_cpu_geometry import _MetadataReader


def metadata(file):
    with zipfile.ZipFile(file) as archive:
        header, = [n for n in archive.namelist() if n.endswith("/data.pkl")]
        return archive.read(header)


def checkpoint_anchors(final_model_path):
    folder = Path(final_model_path).parent
    summary = {}
    for name in ("0010000", "0020000", "final"):
        model = _MetadataReader(io.BytesIO(metadata(folder / f"{name}.pt"))).load()
        rows, = [v.shape[0] for k, v in model["model_state_dict"].items() if k == "gaussians._spatial_means"]
        item = summary[name] = dict(reported_iterations=model["num_iterations_trained"], point_count=rows)
        if name == "final":
            continue
        ops = list(pickletools.genops(metadata(folder / f"{name}.train")))
        i, = [i for i, (_, v, _) in enumerate(ops) if v == "lr"]
        key = ops[i + 1][1]  # pickle memo index for the optimizer "lr" key
        begin, = [i for i, (_, v, _) in enumerate(ops) if v == "param_groups"]
        end, = [i for i, (_, v, _) in enumerate(ops) if v == "percent_dense"]
        strings = {ops[j+1][1]: v for j, (op, v, _) in enumerate(ops[:-1]) if op.name == "BINUNICODE"
                   and ops[j+1][0].name in ("BINPUT", "LONG_BINPUT")}
        rates = {}
        for i in range(begin, end):
            if ops[i][0].name not in ("BINGET", "LONG_BINGET") or ops[i][1] != key:
                continue
            assert ops[i+1][0].name == "BINFLOAT"
            j = i+4 if ops[i+2][1] == "name" else i+3
            op, value, _ = ops[j]
            group_name = value if op.name == "BINUNICODE" else strings[value]
            rates[group_name] = ops[i+1][1]
        assert len(rates) == 10
        item.update(actual_lr_step=int(name)+1, saved_optimizer_group_rates=rates)
    return summary


def compare_run():
    baseline = bound_rows("temporal_split/baseline.json", "temporal_split/baseline_per_view.json")
    arm_record = read(HERE / "score.json")
    assert digest(HERE / "per_view.json") == arm_record["per_view_sha256"]
    candidate = read(HERE / "per_view.json")
    assert len(baseline) == len(candidate) == 1616
    for before, after in zip(baseline, candidate, strict=True):
        assert before["index"] == int(Path(after["view"]).stem)
        assert all(before[k] == after[k] for k in ("split", "camera", "gradient_samples"))
    results = {}
    for split in ("train", "test"):
        rows = [[v for v in arm if v["split"] == split] for arm in (baseline, candidate)]
        results[split] = compare(*rows)
    original = read(DIAG.parent / "generalization_20261124/PourHotWater/faster/train.json")
    anchors = {arm: checkpoint_anchors(m["source_model"]) for arm, m in
               (("original", original), ("matched", read(HERE / "train.json")))}
    for name in ("0010000", "0020000"):
        rates = [part[name]["saved_optimizer_group_rates"] for part in anchors.values()]
        assert rates[0].keys() == rates[1].keys()
        assert set(k for k in rates[0] if rates[0][k] != rates[1][k]) == {"spatial_means"}
    save(HERE / "contrast.json", dict(
        relative_to="Original FasterGS4D+IR 30k, same seed 0", candidate_minus_reference=results,
        frame_block_size=32, bootstrap_draws=2000, bootstrap_seed=20261114,
        saved_model_and_optimizer_anchors=anchors,
        baseline_scores_sha256=digest(DIAG / "temporal_split/baseline.json"),
        candidate_scores_sha256=digest(HERE / "score.json"),
    ))


if __name__ == "__main__":
    compare_run()
