"""Reload a polished checkpoint through FasterGS4D's CUDA renderer after GPU training ends."""
import argparse
import hashlib
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "deployment"))
from generalization_faster import ALIGNED, Run, digest, save
from generalization_data_coverage import side


def verify(scene):
    job = Run(scene)
    fit = job.verify_stage("refine")
    scored = job.verify_stage("render")
    if not digest(job.final) == fit["checkpoint_sha256"] == scored["checkpoint_sha256"]:
        raise ValueError("Polished checkpoint hash mismatch")
    os.chdir(ALIGNED)
    dll = Path(sys.prefix) / "Library/bin"
    dll_handle = os.add_dll_directory(str(dll))
    os.environ["PATH"] = str(dll) + os.pathsep + os.environ["PATH"]
    sys.path.insert(0, str(ALIGNED / "src"))
    import numpy as np
    import torch
    from PIL import Image
    from torchvision.utils import save_image
    import Framework
    from Implementations import Datasets, Methods
    from render_native_rgb_polish import audit_codes

    Framework.Directories.OUTPUT_DIR = job.output / "faster_training"
    Framework.setup(config_path=job.config, require_custom_config=True)
    try:
        cfg = Framework.config
        dataset = Datasets.get_dataset(cfg.GLOBAL.DATASET_TYPE, cfg.DATASET.PATH).test()
        expected = [r["rgb"] for r in job.split()["test"]]
        if [view._rgb.path.name for view in dataset] != expected:
            raise ValueError("Native loader reordered official test views")
        model = Methods.get_model(cfg.GLOBAL.METHOD_TYPE, checkpoint=str(job.final)).eval()
        centers = model.gaussians.spatial_means.detach().contiguous().cpu().numpy()
        center_sha = hashlib.sha256(centers.tobytes()).hexdigest()
        if center_sha != fit["final_centers_sha256"]:
            raise ValueError("Native loader returned a different center tensor")
        renderer = Methods.get_renderer(cfg.GLOBAL.METHOD_TYPE, model)
        sample = [0, len(dataset) // 2, len(dataset) - 1]
        # The exact midpoint of the odd 345-view sequence shares the endpoint camera.
        # Move only the middle sample by one frame when required to cover both cameras.
        if len({side(expected[index]) for index in sample}) == 1:
            sample[1] += 1
        if len({side(expected[index]) for index in sample}) != 2:
            raise ValueError("The three deterministic sample views must cover both physical cameras")
        saved = {}

        def render(index, folder):
            name = f"{index:05d}.png"
            image = renderer.render_image_inference(dataset[index], to_chw=True)["rgb"]
            if tuple(image.shape) != (3, 240, 320) or not torch.isfinite(image).all():
                raise ValueError(f"Invalid CUDA render for {scene}/{name}")
            folder.mkdir(parents=True, exist_ok=True)
            native_path = folder / name
            save_image(image.clamp(0, 1), native_path)
            scored_path = Path(scored["pred_root"]) / name
            observed = digest(scored_path)
            if scored["frames"][name]["sha256"] != observed:
                raise ValueError(f"Scored prediction differs for {scene}/{name}")
            with Image.open(scored_path) as output:
                code_error = audit_codes(np.asarray(output.convert("RGB")), native_path)
            saved[name] = dict(official_test_rgb=expected[index], scored_sha256=observed, **code_error)

        with torch.no_grad():
            for index in sample:
                render(index, HERE / "native_samples" / scene)
            expanded = not all(r["passed"] for r in saved.values())
            if expanded:
                # Keep one complete native render folder available for rescoring if required.
                target = job.output / "faster_refined_native/renders"
                for index in range(len(dataset)):
                    render(index, target)
        result = dict(scene=scene, checkpoint=str(job.final), checkpoint_sha256=fit["checkpoint_sha256"],
                      final_centers_sha256=center_sha, sampled_indices=sample, total_test_views=len(dataset),
                      expanded_to_all_views=expanded, audited_views=len(saved), frames=saved,
                      thresholds=dict(mean_code_difference=.25, fraction_over_two=.001),
                      passed=all(r["passed"] for r in saved.values()), gpu=torch.cuda.get_device_name(0),
                      source_sha256={str(p):digest(p) for p in [Path(__file__).resolve(),
                             ALIGNED/"src/Methods/FasterGS4D/Model.py", ALIGNED/"src/Methods/FasterGS4D/Renderer.py"]})
        save(HERE / (scene + "_native_refined.json"), result)
        print(scene, "polished CUDA verification", len(saved), "views; passed:", result["passed"], flush=True)
    finally:
        Framework.teardown()
        dll_handle.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=("Heatingtable", "PourHotWater"))
    verify(parser.parse_args().scene)
