"""Verify the frame pairing across native 30k ablations and summarize within-scene variation."""
from pathlib import Path

from stages import HERE, mean, paired_block_bootstrap, read, sha
from generalization_faster import save


def bound_rows(summary_name, rows_name):
    summary = read(HERE / summary_name)
    path = HERE / rows_name
    assert summary["per_view_sha256"] == sha(path)
    return read(path)


def compare(reference, candidate):
    counts = [v["gradient_samples"] for v in reference]
    assert len(counts) == 808 and counts == [v["gradient_samples"] for v in candidate]
    assert [v["camera"] for v in reference] == [v["camera"] for v in candidate]
    out = {}
    for quantity, field, weights in (("PSNR", "psnr", [1]*len(counts)),
                                    ("dark_thermal_gradient_MAE", "error_sum", counts)):
        a, b = ([v[field] for v in rows] for rows in (reference, candidate))
        values = paired_block_bootstrap(a, b, weights, block_size=32, repetitions=2000, seed=20261114)
        absolute = mean(b) if quantity == "PSNR" else sum(b)/sum(counts)
        out[quantity] = dict(absolute=absolute, difference=values["difference_run_minus_reference"],
                             paired_block_ci95=values["ci95_difference_run_minus_reference"])
    return out


def main():
    originals = bound_rows("rgb_control/scores.json", "rgb_control/scores_per_view.json")
    assert [v["index"] for v in originals] == list(range(808))
    arms = {k:[dict(camera=v["camera"], gradient_samples=v["gradient_samples"], **v[k]) for v in originals]
            for k in ("dtg", "rgb_base", "rgb_refined", "faster_base", "faster_refined")}
    receipts = ["rgb_control/scores.json"]
    for key, directory in (("ir_2m", "capacity/2m"), ("ir_temporal_split", "temporal_split")):
        receipt = f"{directory}/score.json"
        receipts.append(receipt)
        values = [v for v in bound_rows(receipt, f"{directory}/per_view.json") if v["split"] == "test"]
        order = [v["index"] if "index" in v else int(Path(v["view"]).stem) for v in values]
        assert order == list(range(808))
        arms[key] = values
    pairs = (("dtg","faster_base"), ("dtg","faster_refined"), ("rgb_base","faster_base"),
             ("rgb_refined","faster_refined"), ("faster_base","faster_refined"),
             ("faster_base","ir_2m"), ("faster_base","ir_temporal_split"))
    contrasts = {f"{candidate}_minus_{ref}": compare(arms[ref], arms[candidate]) for ref, candidate in pairs}
    save(HERE/"control_comparison.json", dict(
        frames=len(originals), block_frames=32, repetitions=2000, training_seed=0,
        inputs_sha256={k:sha(HERE/k) for k in receipts}, heldout_contrasts=contrasts))


if __name__ == "__main__":
    main()
