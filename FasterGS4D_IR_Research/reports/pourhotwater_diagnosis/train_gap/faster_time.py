"""Change only the clock on 52 training cameras of the frozen original FasterGS4D+IR."""
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
FIT = HERE.parent / "fit"
sys.path.insert(0, str(FIT))
from probe import ALIGNED, JOB, TARGETS, codes, digest, read


def decode(raw):
    with Image.open(io.BytesIO(raw)) as image:
        assert image.mode == "RGB" and image.size == (320, 240)
        return np.array(image, dtype=np.int16)


def psnr(prediction, target):
    mse = np.mean(np.square((prediction - target).astype(np.float64)))
    return float(10 * np.log10(255 ** 2 / mse))


def main():
    dll = Path(sys.prefix) / "Library/bin"
    with os.add_dll_directory(str(dll)):
        os.environ["PATH"] = str(dll) + os.pathsep + os.environ["PATH"]
        os.chdir(ALIGNED)
        sys.path.insert(0, str(ALIGNED / "src"))
        import torch
        import Framework
        from Implementations import Datasets, Methods

        torch.set_num_threads(8)
        torch.set_num_interop_threads(4)
        native = JOB.verify_stage("native")
        assert digest(JOB.base) == native["checkpoint_sha256"]
        Framework.setup(config_path=JOB.config, require_custom_config=True)
        cfg = Framework.config
        dataset = Datasets.get_dataset(cfg.GLOBAL.DATASET_TYPE, cfg.DATASET.PATH)
        train = dataset.data["train"]
        manifest = JOB.split()["train"]
        assert [v._rgb.path.name for v in train] == [r["rgb"] for r in manifest]
        truth_records = [r for r in read(FIT / "per_view.json") if r["split"] == "train"]
        rows = []
        with torch.no_grad(), ZipFile(FIT / "native_train_rgb.zip") as archive:
            model = Methods.get_model(cfg.GLOBAL.METHOD_TYPE, checkpoint=str(JOB.base)).eval()
            assert model.num_iterations_trained == 30000
            renderer = Methods.get_renderer(cfg.GLOBAL.METHOD_TYPE, model)
            def forward(view):
                return codes(renderer.render_image_inference(view, to_chw=True)["rgb"]).astype(np.int16)

            for index in TARGETS:
                view = train[index]
                record = truth_records[index]
                assert record["index"] == index and record["rgb"] == manifest[index]["rgb"]
                truth = (JOB.data / "rgb" / record["rgb"]).read_bytes()
                reference = archive.read(f"faster_base/{index:05d}.png")
                assert hashlib.sha256(truth).hexdigest() == record["gt_sha256"]
                assert hashlib.sha256(reference).hexdigest() == record["prediction_sha256"]["faster_base"]
                target = decode(truth)
                nominal = forward(view)
                replay = np.abs(nominal - decode(reference))
                assert replay.mean() <= 0.25 and np.mean(replay > 2) <= 0.001
                nominal_psnr = psnr(nominal, target)
                row = dict(index=index, side=record["side"], psnr_nominal=nominal_psnr,
                           replay_max_codes=int(replay.max()), replay_changed_channels=int(np.count_nonzero(replay)))
                row["offsets"] = {}
                for magnitude in range(1, 5 if index in TARGETS[:50] else 2):
                    for offset in (-magnitude, magnitude):
                        neighbor = index + offset
                        side_changes = record["side"] != truth_records[neighbor]["side"]
                        assert side_changes == (magnitude % 2 == 1)
                        perturbed = copy.copy(view)
                        perturbed.timestamp = train[neighbor].timestamp
                        assert abs(float(perturbed.timestamp - view.timestamp) - offset / len(train)) < 1e-7
                        changed = forward(perturbed)
                        row["offsets"][str(offset)] = dict(
                            psnr=psnr(changed, target), output_mae_codes=float(np.abs(changed - nominal).mean()))
                rows.append(row)
        Framework.teardown()
    nominal_mean = float(np.mean([row["psnr_nominal"] for row in rows]))
    def summarize(entries, distance):
        scores = [row["offsets"][str(offset)] for row in entries for offset in (-distance, distance)]
        return dict(psnr=float(np.mean([s["psnr"] for s in scores])),
                    output_mae_codes=float(np.mean([s["output_mae_codes"] for s in scores])))

    neighbor_time = summarize(rows, 1)
    balanced = rows[:50]
    assert [row["side"] for row in balanced].count("left") == 25
    lag_sweep = {str(lag): summarize(balanced, lag) for lag in range(1, 5)}
    lag_sweep["0"] = dict(psnr=float(np.mean([row["psnr_nominal"] for row in balanced])), output_mae_codes=0.)
    result = dict(scene=JOB.scene, model="FasterGS4D+IR", split="train", iterations=30000,
                  checkpoint_sha256=native["checkpoint_sha256"], manifest_sha256=native["manifest_sha256"],
                  views=len(rows), psnr_nominal=nominal_mean, psnr_neighbor_time=neighbor_time["psnr"],
                  psnr_loss=nominal_mean-neighbor_time["psnr"], output_mae_codes=neighbor_time["output_mae_codes"],
                  lag_sweep_first_50=lag_sweep, per_view=rows)
    output = HERE / "faster_time.json"
    output.with_suffix(".tmp").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    output.with_suffix(".tmp").replace(output)
    print({key: value for key, value in result.items() if key != "per_view"})


if __name__ == "__main__":
    main()
