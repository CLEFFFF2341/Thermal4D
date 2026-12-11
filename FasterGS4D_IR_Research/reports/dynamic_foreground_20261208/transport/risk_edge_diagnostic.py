"""Partition official dark thermal edge MAE by ground-truth RGB gradient magnitude after scoring."""
import argparse
import numpy as np
from calibration import region_fn
from experiment import decode, read, save, sha
from risk import DATA, RISK, inputs


def audit(scene):
    scores = read(RISK / f"{scene}.json")
    receipt = read(DATA / scene / "render.json")
    assert sha(DATA / scene / "render.json") == scores["render_sha256"]
    names = [f"{s}_{n}" for s in (1, 4) for n in ("faster_v2", "faster_v3", "dtg_v2", "dtg_v3")]
    frames = {n: np.load(DATA / scene / (n + ".npy"), mmap_mode="r") for n in names}
    bins = ["0", "1-3", "4-11", "12-255"]
    count, truth = np.zeros(4, dtype="i8"), np.zeros(4, dtype="f8")
    accum = {n: np.zeros((3, 4), dtype="f8") for n in names}
    region = region_fn()
    with inputs(scene) as (bank, _, _):
        for i, row in enumerate(bank.rows["test"]):
            gt = decode((bank.data / "rgb" / row["rgb"]).read_bytes())
            ir = decode((bank.data / "thermal" / row["thermal"]).read_bytes())
            mask = region(gt.astype("f4") / 255, ir.astype("f4") / 255)["dark_thermal_structure"]
            for axis, keep in ((1, mask[:, 1:] & mask[:, :-1]), (0, mask[1:] & mask[:-1])):
                g = np.diff(gt.astype("i2"), axis=axis)[keep].ravel()
                ids = np.searchsorted([0, 3, 11], np.abs(g))
                count += np.bincount(ids, minlength=4)
                truth += np.bincount(ids, weights=np.abs(g), minlength=4)
                for n in names:
                    a = np.diff(frames[n][i].astype("i2"), axis=axis)[keep].ravel()
                    for k, vals in enumerate((np.abs(a - g), np.abs(a), a * np.sign(g))):
                        accum[n][k] += np.bincount(ids, weights=vals, minlength=4)
    output = {}
    for n, (error, mag, projected) in accum.items():
        assert abs(scores["metrics"][n]["dark_thermal_edge_gradient_mae"] - error.sum() / (255 * count.sum())) < 1e-12
        output[n] = {b: {"edge_sample_count": int(count[j]), "true_abs_gradient_u8": truth[j] / count[j],
                         "predicted_abs_gradient_u8": mag[j] / count[j],
                         "predicted_gradient_along_true_direction_u8": projected[j] / count[j],
                         "contribution_to_official_mae": error[j] / (255 * count.sum())}
                     for j, b in enumerate(bins)}
    save(RISK / f"{scene}_edge_diagnosis.json", {"scene": scene, "score_sha256": sha(RISK / f"{scene}.json"),
        "diagnostic": "After primary scoring, partition horizontal and vertical signed RGB gradient samples inside "
        "the official dark thermal mask into disjoint absolute truth-gradient bins. Contributions sum exactly "
        "to the reported official metric. A zero true gradient is a flat RGB sample within the thermal mask.",
        "by_method": output})
    for stride in (1, 4):
        v2, v3 = (output[f"{stride}_faster_{v}"] for v in ("v2", "v3"))
        print(scene, stride, {b: round(v3[b]["contribution_to_official_mae"] - v2[b]["contribution_to_official_mae"], 7)
                              for b in bins})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene", choices=("Bacon", "HotPressMachine"))
    audit(cli.parse_args().scene)
