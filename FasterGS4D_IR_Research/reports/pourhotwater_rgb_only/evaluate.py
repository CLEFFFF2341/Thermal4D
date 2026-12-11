"""Evaluate the unrefined 30k RGB-only endpoint on both official PourHotWater splits."""
from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DIAG = ROOT / "reports/pourhotwater_diagnosis"
CONTROL = DIAG / "rgb_control"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deployment"))
from reports.pourhotwater_training_controls.verification import audit
from generalization_faster import ALIGNED, save
import numpy as np
import yaml


def summarize(rows):
    samples = sum(r["gradient_samples"] for r in rows)
    return dict(frames=len(rows), psnr_db=float(np.mean([r["psnr_db"] for r in rows])),
                dark_thermal_edge_gradient_mae=sum(r["gradient_sum_u8"] for r in rows)/(255*samples))


def main():
    manifest, truth, provenance = audit.ground_truth()
    train = audit.read(CONTROL / "train.json")
    checkpoint = audit.bound(ROOT / "artifacts/pourhotwater_diagnosis/rgb_control/base/final.pt",
                             train["checkpoint_sha256"])
    config_path = audit.bound(CONTROL / "rgb.yaml", train["config_sha256"])
    config = yaml.safe_load(config_path.read_bytes())
    assert train["iterations"] == 30000 and train["seed"] == 0 and train["thermal_weight"] == 0
    assert train["manifest_sha256"] == provenance["manifest_sha256"]
    assert config["TRAINING"]["THERMAL_WEIGHT"] == 0 and config["TRAINING"]["LOAD_CHECKPOINT"] is None
    assert config["TRAINING"]["DATA"]["FIELDS"] == ["rgb"]
    assert audit.sha(train["source_model"]) == train["checkpoint_sha256"]
    native = audit.read(CONTROL / "native.json")
    assert native["checkpoints"]["rgb_base"] == train["checkpoint_sha256"]
    archived_test = Path(native["pred_roots"]["rgb_base"])
    masks = audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]
    def gt(frame, channel):
        key = channel + "/" + frame[channel]
        return audit.png((audit.DATA / key).read_bytes(), truth[key])

    os.chdir(ALIGNED)
    dll = Path(sys.prefix) / "Library/bin"
    rows = []
    with os.add_dll_directory(str(dll)):
        os.environ["PATH"] = str(dll) + os.pathsep + os.environ["PATH"]
        sys.path.insert(0, str(ALIGNED / "src"))
        import torch
        import Framework
        from Implementations import Datasets, Methods

        torch.set_num_threads(8)
        torch.set_num_interop_threads(4)
        Framework.setup(config_path=config_path, require_custom_config=True)
        cfg = Framework.config
        dataset = Datasets.get_dataset(cfg.GLOBAL.DATASET_TYPE, cfg.DATASET.PATH)
        with torch.no_grad():
            model = Methods.get_model(cfg.GLOBAL.METHOD_TYPE, checkpoint=str(checkpoint)).eval()
            assert model.num_iterations_trained == 30000 and model.gaussians.thermal_dc is None
            params = list(model.state_dict())
            assert len(params) == 9 and all("thermal" not in p for p in params)
            renderer = Methods.get_renderer(cfg.GLOBAL.METHOD_TYPE, model)
            for split in ("test", "train"):
                for i, (frame, view) in enumerate(zip(manifest[split], dataset.data[split], strict=True)):
                    assert view._rgb.path.name == frame["rgb"] and abs(view.timestamp-frame["timestamp"]) < 1e-7
                    output = renderer.render_image_inference(view, to_chw=True)
                    assert set(output) == {"rgb"}
                    rgb = output["rgb"]
                    assert rgb.is_cuda and rgb.shape == (3,240,320) and torch.isfinite(rgb).all()
                    pred = rgb.mul(255).add_(.5).clamp_(0,255).permute(1,2,0).to(torch.uint8).cpu().numpy()
                    target, thermal = gt(frame,"rgb"), gt(frame,"thermal")
                    roi = masks(target.astype(np.float32)/255, thermal.astype(np.float32)/255)["dark_thermal_structure"]
                    mx, my = roi[:,1:] & roi[:,:-1], roi[1:] & roi[:-1]
                    psnr, sse, grad = audit.values(target, pred, mx, my)
                    row = dict(split=split, index=i, rgb=frame["rgb"], camera=audit.camera(frame["rgb"]),
                               psnr_db=psnr, sse_u8=sse, gradient_sum_u8=grad,
                               gradient_samples=3*int(mx.sum()+my.sum()))
                    if split == "test":
                        name = f"{i:05d}.png"
                        reference = audit.png((archived_test/name).read_bytes(), native["png_sha256"]["rgb_base"][name])
                        diff = np.abs(reference.astype(np.int16)-pred)
                        row["changed_channels_vs_archive"] = int(np.count_nonzero(diff))
                        row["max_code_diff_vs_archive"] = int(diff.max())
                        assert diff.mean() <= .25 and np.mean(diff > 2) <= .001
                    rows.append(row)
        gpu = torch.cuda.get_device_name()
        Framework.teardown()
    splits = {}
    for split in ("test", "train"):
        part = [r for r in rows if r["split"] == split]
        assert len(part) == 808
        splits[split] = dict(all=summarize(part), **{s:summarize([r for r in part if r["camera"] == s])
                                                    for s in ("left","right")})
    fields = HERE / "per_view.json"
    save(fields, rows)
    test = [r for r in rows if r["split"] == "test"]
    historical = audit.read(CONTROL / "scores.json")["all"]["models"]["rgb_base"]
    result = dict(scene="PourHotWater", renderer="FasterGS4D native CUDA RGB", gpu=gpu,
                  seed=train["seed"], iterations=train["iterations"], max_gaussians=config["TRAINING"]["MAX_GAUSSIANS"],
                  training_thermal_weight=0, refinement_steps=0, thermal_images_in_renderer=0,
                  train_receipt_sha256=audit.sha(CONTROL / "train.json"), checkpoint_sha256=train["checkpoint_sha256"],
                  parameter_names=params, config_sha256=train["config_sha256"], **provenance,
                  script_sha256=audit.sha(Path(__file__)), per_view_sha256=audit.sha(fields), splits=splits,
                  historical_test=historical, test_replay_max_code_difference=max(r["max_code_diff_vs_archive"] for r in test),
                  test_replay_changed_channels=sum(r["changed_channels_vs_archive"] for r in test))
    save(HERE / "result.json", result)
    print(splits, flush=True)


if __name__ == "__main__":
    main()
