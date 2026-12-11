"""Score a frozen research FasterGS4D endpoint against the original PourHotWater RGB pixels."""
import argparse
from contextlib import ExitStack
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deployment"))
from generalization_faster import save
from reports.pourhotwater_training_controls.verification import audit
from reports.pourhotwater_rgb_only.evaluate import summarize
import numpy as np
from PIL import Image
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="Training configuration stem")
    parser.add_argument("split", choices=["train", "test", "train_probe"])
    parser.add_argument("--checkpoint", type=Path, help="Intermediate native checkpoint for training-set probes")
    parser.add_argument("--archive", action="store_true", help="Archive the official test RGB renders as PNG")
    args = parser.parse_args()
    cfg_file = ROOT / "configs" / (args.name + ".yaml")
    raw = yaml.safe_load(cfg_file.read_bytes())
    assert raw["TRAINING"]["THERMAL_WEIGHT"] == 0 and raw["GLOBAL"]["RANDOM_SEED"] == 0
    if args.checkpoint:
        assert args.split == "train_probe"
        checkpoint = args.checkpoint.resolve()
    else:
        trained = audit.read(ROOT / "reports" / args.name / "run.json")
        assert trained["iterations"] == 30000 and not trained["resumed_from"]
        assert trained["config_sha256"] == audit.sha(cfg_file)
        checkpoint = Path(trained["checkpoint"]["path"])
        if not checkpoint.is_file():
            archived = {"pourhotwater_canonical_grid_s0":"canonical_grid","pourhotwater_camera_rgb_s0":"camera_rgb"}
            checkpoint = ROOT / "artifacts/pourhotwater_rgb_repair" / archived.get(args.name,args.name) / "final.pt"
        checkpoint = audit.bound(checkpoint, trained["checkpoint"]["sha256"])
    manifest, hashes, origins = audit.ground_truth()
    mask_fn = audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]
    split = "train" if args.split == "train_probe" else args.split
    archive_path = ROOT / "artifacts/pourhotwater_rgb_repair" / args.name / "test_rgb.zip"
    if args.archive and args.split != "test":
        parser.error("--archive applies to the complete official test set")
    indices = list(range(808))
    if args.split == "train_probe":
        indices = [i for start in range(0, 800, 32) for i in (start+15, start+16)] + [803,804]
    dll = Path(sys.prefix) / "Library/bin"
    os.chdir(ROOT)
    with os.add_dll_directory(str(dll)):
        os.environ["PATH"] = str(dll) + os.pathsep + os.environ["PATH"]
        sys.path.insert(0, str(ROOT / "src"))
        import torch
        import Framework
        from Implementations import Methods, Datasets

        torch.set_num_threads(4)
        torch.set_num_interop_threads(2)
        Framework.setup(config_path=cfg_file, require_custom_config=True)
        cfg = Framework.config
        dataset = Datasets.get_dataset(cfg.GLOBAL.DATASET_TYPE, cfg.DATASET.PATH)
        rows = []
        with torch.no_grad(), ExitStack() as files:
            packed = None
            if args.archive:
                archive_path.parent.mkdir(parents=True,exist_ok=True)
                packed = files.enter_context(ZipFile(archive_path.with_suffix(".tmp"),"w"))
            model = Methods.get_model(cfg.GLOBAL.METHOD_TYPE, checkpoint=str(checkpoint)).eval()
            renderer = Methods.get_renderer(cfg.GLOBAL.METHOD_TYPE, model)
            assert model.gaussians.thermal_dc is None
            for i in indices:
                row = manifest[split][i]
                view = dataset.data[split][i]
                assert view._rgb.path.name == row["rgb"] and abs(view.timestamp - row["timestamp"]) < 1.e-7
                out = renderer.render_image_inference(view, to_chw=True)["rgb"]
                assert out.is_cuda and out.shape == (3,240,320) and torch.isfinite(out).all()
                pred = out.mul(255).add_(.5).clamp_(0,255).permute(1,2,0).to(torch.uint8).cpu().numpy()
                if packed is not None:
                    encoded = BytesIO()
                    Image.fromarray(pred).save(encoded,format="PNG")
                    packed.writestr(f"{i:05d}.png",encoded.getvalue())
                gt = audit.png((audit.DATA / "rgb" / row["rgb"]).read_bytes(),hashes["rgb/"+row["rgb"]])
                # Apply IR truth only when scoring a frozen model. Model selection probes use RGB alone.
                if args.split == "train_probe":
                    sse = np.square(pred.astype(np.int32)-gt).sum(dtype=np.int64)
                    rows.append(dict(index=i, camera=audit.camera(row["rgb"]), rgb=row["rgb"],
                                     psnr_db=float(10*np.log10(255**2*gt.size/sse))))
                    continue
                thermal = audit.png((audit.DATA / "thermal" / row["thermal"]).read_bytes(),
                                    hashes["thermal/"+row["thermal"]])
                roi = mask_fn(gt.astype(np.float32)/255,thermal.astype(np.float32)/255)["dark_thermal_structure"]
                mx, my = roi[:,1:] & roi[:,:-1], roi[1:] & roi[:-1]
                psnr, sse, grad = audit.values(gt,pred,mx,my)
                rows.append(dict(index=i, camera=audit.camera(row["rgb"]), rgb=row["rgb"], psnr_db=psnr,
                                 sse_u8=sse, gradient_sum_u8=grad,gradient_samples=3*int(mx.sum()+my.sum())))
        iterations = model.num_iterations_trained
        gaussians = int(model.gaussians.spatial_means.shape[0])
        Framework.teardown()
    if args.split == "train_probe":
        scores = dict(frames=len(rows), psnr_db=float(np.mean([r["psnr_db"] for r in rows])))
    else:
        scores = dict(all=summarize(rows), **{s:summarize([r for r in rows if r["camera"]==s]) for s in ("left","right")})
    dest = HERE / args.name / (args.split+"_"+str(iterations)+".json")
    result = dict(split=args.split, score=scores, config_sha256=audit.sha(cfg_file), checkpoint_sha256=audit.sha(checkpoint),
                  gaussians=gaussians, iterations=iterations, origins=origins, rows=rows)
    model_data = Path(raw["DATASET"]["PATH"])
    result["model_inputs"] = dict(camera_manifest_sha256=audit.sha(model_data/"alignment.json"),
                                  initial_ply_sha256=audit.sha(model_data/"points3d.ply"))
    if args.archive:
        archive_path.with_suffix(".tmp").replace(archive_path)
        result["predictions"] = dict(path=archive_path.relative_to(ROOT).as_posix(), sha256=audit.sha(archive_path))
    save(dest,result)
    print(json.dumps(scores), flush=True)


if __name__=="__main__":
    main()
