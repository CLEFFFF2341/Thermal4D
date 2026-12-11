"""Measure individual source quality and the risk model's independence approximation after freezing it."""
from contextlib import ExitStack
from zipfile import ZipFile
import argparse
import numpy as np

from experiment import Camera, decode, read, save, sha
from risk import ALL_SCENES, RISK, inputs, subset
from risk_experiment import psnr
from transport import warp


def audit(scene):
    fit_path = RISK / f"{scene}_fit.json"
    fit = read(fit_path)
    rows = []
    with inputs(scene) as (full, directory, art), ExitStack() as stack:
        native = {(name, split): stack.enter_context(ZipFile(art / scene / name / f"base/{split}_rgb.zip"))
                  for name in ("faster", "dtg") for split in ("train", "test")}
        query_ids = {"train": fit["queries"],
                     "test": [int(c[len(c) // 2]) for c in np.array_split(np.arange(len(full.rows["test"])), 48)]}
        for split, selected in query_ids.items():
            for stride in (1, 4):
                banks = {phase: subset(full, stride, phase) for phase in range(stride if split == "train" else 1)}
                for number, i in enumerate(selected):
                    phase = number % stride if split == "train" else 0
                    bank = banks[phase]
                    row = full.rows[split][i]
                    q = Camera.from_row(row)
                    motion = bank.geom.forward(q)
                    sources = [bank.full_ids[j] for j in motion.indices]
                    assert all(abs(q.t - full.cameras[j].t) > 1e-8 for j in sources)
                    target = full.colors[i] if split == "train" else decode((full.data / "rgb" / row["rgb"]).read_bytes())
                    scores, steps = {}, {}
                    for j, mapping in zip(motion.indices, motion.maps, strict=True):
                        dt = (bank.cameras[j].t - q.t) / bank.nominal_step
                        direction = "earlier" if dt < 0 else "later"
                        scores[direction] = psnr(warp(bank.colors[j], mapping), target)
                        steps[direction] = float(abs(dt))
                    scores["geometry_flow"] = psnr(motion.reference, target)
                    er = motion.reference - target.astype("f4")
                    cross = {}
                    for m in ("faster", "dtg"):
                        image = decode(native[m, split].read(f"{i:05d}.png"))
                        en = image.astype("f4") - target
                        scores[m + "_native"] = psnr(image, target)
                        # Positive inner product measures aligned signed errors; independence would give E[r*n]=0.
                        cross[m] = float(np.mean(er * en, dtype="f8") / np.sqrt(np.mean(er**2, dtype="f8") *
                                      np.mean(en**2, dtype="f8")))
                    rows.append({"split": split, "source_stride": stride, "phase": phase, "query_index": int(i),
                                 "source_indices": sources, "source_steps": steps, "psnr_db": scores,
                                 "geometry_reference_native_error_cosine": cross})
    summary = {}
    for split in ("train", "test"):
        summary[split] = {}
        for stride in (1, 4):
            group = [r for r in rows if r["split"] == split and r["source_stride"] == stride]
            summary[split][stride] = {
                "frames": len(group),
                "psnr_db": {m: float(np.mean([r["psnr_db"][m] for r in group if m in r["psnr_db"]]))
                            for m in ("earlier", "later", "geometry_flow", "faster_native", "dtg_native")},
                "mean_geometry_reference_native_error_cosine": {m: float(np.mean([
                    r["geometry_reference_native_error_cosine"][m] for r in group])) for m in ("faster", "dtg")},
            }
    save(RISK / f"{scene}_source_audit.json", {"scene": scene, "fit_sha256": sha(fit_path),
         "protocol": "Frozen diagnostic. 48 V3 training queries and 48 equal-time-bin midpoint test queries. "
         "Earlier and later are separate projected optical-flow source images. Test RGB is used only for scores. "
         "Error cosine compares geometric reference versus raw native RGB; it is separate from the model's "
         "calibrated-reference and frequency-weighted local estimator.", "summary": summary, "rows": rows})
    print(scene, summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=ALL_SCENES)
    audit(parser.parse_args().scene)
