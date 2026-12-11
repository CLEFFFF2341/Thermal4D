"""Render one frozen corrected-camera IR endpoint on both official PourHotWater splits."""
import argparse
from contextlib import ExitStack
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPAIR = ROOT / "reports/pourhotwater_rgb_repair"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deployment"))
from generalization_faster import save
from reports.pourhotwater_rgb_only.evaluate import summarize
from reports.pourhotwater_training_controls.verification import audit


def dataset_rows(split, data, manifest, hashes, mask_fn, renderer, archive):
    import torch

    rows = []
    for index, (view, frame) in enumerate(zip(data[split], manifest[split], strict=True)):
        assert view._rgb.path.name == frame["rgb"] and abs(view.timestamp - frame["timestamp"]) < 1e-7
        image = renderer.render_image_inference(view, to_chw=True)["rgb"]
        assert image.is_cuda and image.shape == (3, 240, 320) and torch.isfinite(image).all()
        pred = image.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to(torch.uint8).cpu().numpy()
        if archive is not None:
            encoded = BytesIO()
            Image.fromarray(pred).save(encoded, format="PNG")
            archive.writestr(ZipInfo(f"{index:05d}.png"), encoded.getvalue())
        target = {}
        for kind in ("rgb", "thermal"):
            key = f"{kind}/{frame[kind]}"
            target[kind] = audit.png((audit.DATA / key).read_bytes(), hashes[key])
        gt = target["rgb"]
        mask = mask_fn(gt.astype(np.float32)/255, target["thermal"].astype(np.float32)/255)["dark_thermal_structure"]
        mx, my = mask[:, 1:] & mask[:, :-1], mask[1:] & mask[:-1]
        psnr, sse, gradient = audit.values(gt, pred, mx, my)
        rows.append(dict(index=index, rgb=frame["rgb"], camera=audit.camera(frame["rgb"]),
                         psnr_db=psnr, sse_u8=sse, gradient_sum_u8=gradient,
                         gradient_samples=3*int(mx.sum()+my.sum())))
    assert len(rows) == 808
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Stem under configs/")
    parser.add_argument("stage", choices=("base", "refined", "rgb_refined"))
    parser.add_argument("--checkpoint", type=Path, help="Alternate location of the archived native .pt")
    parser.add_argument("--sha256", help="Optional additional checkpoint SHA-256 check")
    args = parser.parse_args()
    is_ir = args.stage != "rgb_refined"
    expected_config = "pourhotwater_sfm_ir_s0" if is_ir else "pourhotwater_sfm_rgb_s0"
    if args.config != expected_config:
        parser.error(f"Expected {expected_config} for {args.stage}")
    cfg = ROOT / "configs" / (args.config + ".yaml")
    train_path = ROOT / "reports" / args.config / "run.json"
    receipt = audit.read(train_path)
    audit.bound(cfg, receipt["config_sha256"])
    config = yaml.safe_load(cfg.read_bytes())
    assert config["GLOBAL"]["METHOD_TYPE"] == "FasterGS4D" and receipt["seed"] == 0
    assert receipt["iterations"] == 30000 and not receipt["resumed_from"]
    assert config["TRAINING"]["THERMAL_WEIGHT"] == receipt["thermal_weight"] == (0.1 if is_ir else 0.0)
    sparse = audit.read(REPAIR / "selection.json")["candidates"]["pourhotwater_sfm_rgb_s0"]
    data = Path(config["DATASET"]["PATH"])
    audit.bound(data/"alignment.json", sparse["cameras_sha256"])
    audit.bound(data/"points3d.ply", sparse["initial_points_sha256"])
    manifest, hashes, origins = audit.ground_truth()
    base_sha = receipt["checkpoint"]["sha256"]
    expected = base_sha
    refinement_hash = None
    if args.stage != "base":
        report = HERE / ("refine_ir.json" if is_ir else "refine_rgb.json")
        fit = audit.read(report)
        assert fit["source_checkpoint_sha256"] == base_sha and fit["run_sha256"] == audit.sha(train_path)
        assert fit["config_sha256"] == receipt["config_sha256"] and fit["status"] == "complete"
        assert fit["manifest_sha256"] == sparse["cameras_sha256"] and fit["initial_points_sha256"] == sparse["initial_points_sha256"]
        assert fit["original_manifest_sha256"] == origins["manifest_sha256"]
        assert fit["selection_sha256"] == audit.sha(REPAIR/"selection.json")
        assert fit["arm"] == ("ir" if is_ir else "rgb") and fit["changed_parameter"] == "gaussians._spatial_means"
        assert fit["point_count"] == receipt["gaussians"] and len(fit["epochs"]) == 3
        assert fit["optimization_epochs"] == 3 and fit["rgb_view_visits"] == 3*808
        assert fit["test_images_opened"] == fit["thermal_images_opened"] == 0
        expected, refinement_hash = fit["checkpoint_sha256"], audit.sha(report)
    if args.sha256 and args.sha256 != expected:
        parser.error("Checkpoint digest differs from the registered stage receipt")
    artifact_dir = ROOT / "artifacts/pourhotwater_sfm_ir_refine" / args.stage
    checkpoint = audit.bound(args.checkpoint or artifact_dir/"final.pt", expected)
    mask_fn = audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]
    output = HERE / "scores" / args.config / args.stage
    archive = artifact_dir / "test_rgb.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    dll = Path(sys.prefix) / "Library/bin"
    os.chdir(ROOT)
    with os.add_dll_directory(str(dll)):
        os.environ["PATH"] = str(dll) + os.pathsep + os.environ["PATH"]
        sys.path.insert(0, str(ROOT/"src"))
        import torch
        import Framework
        from Implementations import Datasets, Methods

        torch.set_num_threads(4)
        torch.set_num_interop_threads(2)
        Framework.setup(config_path=cfg, require_custom_config=True)
        try:
            dataset = Datasets.get_dataset(Framework.config.GLOBAL.DATASET_TYPE, data)
            model = Methods.get_model("FasterGS4D", checkpoint=str(checkpoint)).eval()
            assert model.num_iterations_trained == 30000 and (model.gaussians.thermal_dc is not None) == is_ir
            assert len(model.gaussians.spatial_means) == receipt["gaussians"]
            renderer = Methods.get_renderer("FasterGS4D", model)
            with torch.no_grad():
                for split in ("train", "test"):
                    with ExitStack() as stack:
                        packed = None
                        if split == "test":
                            packed = stack.enter_context(ZipFile(archive.with_suffix(".tmp"), "w"))
                        rows = dataset_rows(split, dataset.data, manifest, hashes, mask_fn, renderer, packed)
                    scores = dict(all=summarize(rows),
                                  **{side: summarize([r for r in rows if r["camera"] == side])
                                     for side in ("left", "right")})
                    result = dict(stage=args.stage, split=split, config=args.config,
                                  checkpoint_sha256=expected, base_sha256=base_sha, refinement_receipt_sha256=refinement_hash,
                                  training_receipt_sha256=audit.sha(train_path), config_sha256=audit.sha(cfg),
                                  origins=origins, cameras_sha256=sparse["cameras_sha256"],
                                  points_sha256=sparse["initial_points_sha256"], rows=rows, score=scores,
                                  gaussians=receipt["gaussians"], gpu=torch.cuda.get_device_name(),
                                  scorer_sha256=audit.sha(__file__))
                    if split == "test":
                        archive.with_suffix(".tmp").replace(archive)
                        result["predictions"] = dict(path=archive.relative_to(ROOT).as_posix(), sha256=audit.sha(archive))
                    save(output / (split+".json"), result)
                    print(args.stage, split, json.dumps(scores, allow_nan=False), flush=True)
        finally:
            Framework.teardown()


if __name__ == "__main__":
    main()
