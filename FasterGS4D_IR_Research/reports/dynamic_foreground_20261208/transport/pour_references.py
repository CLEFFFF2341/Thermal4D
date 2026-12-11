"""Recover missing PourHotWater RGB training-view archives from native 30k predictions."""
from experiment import HERE, OUT, ROOT, decode, read, save, sha
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np


def utc():
    return datetime.now(timezone.utc).isoformat()


def main(pure_rgb):
    name = "pourhotwater_sfm_rgb_s0" if pure_rgb else "pourhotwater_sfm_ir_s0"
    label = "pour_rgb0" if pure_rgb else "pour0"
    folder = OUT / "variants" / label / "train_sources"
    folder.mkdir(parents=True, exist_ok=True)
    scores = (ROOT / "reports/pourhotwater_rgb_repair" / name / "train_30000.json" if pure_rgb else
              ROOT / "reports/pourhotwater_sfm_ir_refine/scores/pourhotwater_sfm_ir_s0/base/train.json")
    official = read(scores)
    checkpoint = (ROOT / "artifacts/pourhotwater_rgb_repair" / name / "final.pt" if pure_rgb else
                  ROOT / "artifacts/pourhotwater_sfm_ir_refine/base/final.pt")
    geom = ROOT / ".runtime/pourhotwater_rgb_sfm/static_keyframes/ready"
    assert sha(checkpoint) == official["checkpoint_sha256"]
    official_ir = read(ROOT / "reports/pourhotwater_sfm_ir_refine/inputs.json")
    assert sha(geom / "alignment.json") == official_ir["camera_sha256"] and sha(geom / "points3d.ply") == official_ir["initial_cloud_sha256"]
    config = ROOT / "configs" / (name + ".yaml")
    assert sha(config) == official["config_sha256"]
    train = read(geom / "alignment.json")["train"]
    sys.path.insert(0, str(ROOT / "reports/dtg_cross_scene"))
    from faster import native_framework
    bound = read(ROOT / "reports/generalization_20261124/PourHotWater/data/aligned_png_sha256.json")
    root = ROOT / "data/generalization_20261124/PourHotWater/rgb"

    def error(i, image, old):
        row = train[i]
        assert row["rgb"] == old["rgb"] and old["index"] == i
        path = root / row["rgb"]
        assert sha(path) == bound["rgb/" + path.name]
        rgb = decode(path.read_bytes())
        mse = np.square(image.astype("f4") - rgb).mean(dtype="f8")
        return abs(10 * np.log10(255**2 / mse) - old["psnr_db"])

    receipt = {"scene": "PourHotWater", "faster_checkpoint_sha256": sha(checkpoint), "alignment_sha256": official_ir["camera_sha256"],
               "faster_archived_training_scores_sha256": sha(scores)}
    gpu_start = utc()
    with native_framework(config) as (torch, fw, datasets, methods), torch.no_grad():
        dataset = datasets.get_dataset(fw.config.GLOBAL.DATASET_TYPE, geom)
        model = methods.get_model("FasterGS4D", checkpoint=str(checkpoint)).eval()
        assert model.num_iterations_trained == 30000 and (model.gaussians.thermal_dc is None) == pure_rgb
        renderer = methods.get_renderer("FasterGS4D", model)
        errors = []
        destination = folder / "faster_train_rgb.zip"
        with ZipFile(destination.with_suffix(".tmp"), "w") as z:
            for i, (view, row, known) in enumerate(zip(dataset.data["train"], train, official["rows"], strict=True)):
                assert view._rgb.path.name == row["rgb"] and abs(view.timestamp - row["timestamp"]) < 1e-7
                assert np.allclose(view.c2w_numpy[:3], np.asarray(row["c2w"])[:3], atol=1e-6, rtol=0)
                value = renderer.render_image_inference(view, to_chw=True)["rgb"]
                a = value.mul(255).add_(.5).clamp_(0, 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
                errors.append(error(i, a, known))
                ok, png = cv2.imencode(".png", cv2.cvtColor(a, cv2.COLOR_RGB2BGR))
                assert ok
                z.writestr(ZipInfo(f"{i:05d}.png"), png.tobytes())
        receipt["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        receipt["gpu_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        torch.cuda.synchronize()
    receipt.update(gpu_window_start_utc=gpu_start, gpu_window_end_utc=utc())
    print("GPU window", receipt["gpu_window_start_utc"], receipt["gpu_window_end_utc"], flush=True)
    receipt["faster_max_frame_psnr_delta_db"] = max(errors)
    assert max(errors) < .01
    destination.with_suffix(".tmp").replace(destination)
    receipt["faster_train_zip_sha256"] = sha(destination)
    if pure_rgb:
        historical_test = read(scores.with_name("test_30000.json"))
        assert sha(checkpoint.parent / "test_rgb.zip") == historical_test["predictions"]["sha256"]
        receipt.update(seed=0, thermal_weight=0., checkpoint_sha256=sha(checkpoint), frames=len(train),
                       predictions={"train": {"sha256": sha(destination)}, "test": historical_test["predictions"]})
        save(HERE / "pour_rgb_train_archive.json", receipt)
        return
    dtg_dir = ROOT / "output/pourhotwater_sfm_dtg/render_base/train/ours_30000/train_rgb/renders"
    old_path = ROOT / "reports/pourhotwater_sfm_dtg/scores/base/train.json"
    receipt["dtg_archived_training_scores_sha256"] = sha(old_path)
    destination = folder / "dtg_train_rgb.zip"
    errors = []
    with ZipFile(destination.with_suffix(".tmp"), "w") as z:
        for i, row in enumerate(read(old_path)["rows"]):
            name = f"{i:05d}.png"
            raw = (dtg_dir / name).read_bytes()
            errors.append(error(i, decode(raw), row))
            z.writestr(ZipInfo(name), raw)
    assert len(errors) == len(train) == 808 and max(errors) < 1e-8
    destination.with_suffix(".tmp").replace(destination)
    receipt.update(dtg_max_frame_psnr_delta_db=max(errors), dtg_train_zip_sha256=sha(destination), frames=len(train))
    save(HERE / "pour_train_archives.json", receipt)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pure-rgb", action="store_true")
    main(cli.parse_args().pure_rgb)
