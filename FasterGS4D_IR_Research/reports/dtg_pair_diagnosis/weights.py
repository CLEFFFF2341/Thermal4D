"""Frozen checkpoint RGB forward interventions. Run with the original nerficg Python."""
import argparse
from contextlib import ExitStack
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from unittest.mock import patch
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DTG = ROOT.parent / "DTG"
SCENES = ("Bacon", "HotPressMachine")


def read(path):
    return json.loads(path.read_text("utf8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")


def image(path_or_file):
    import numpy as np
    from PIL import Image
    with Image.open(path_or_file) as im:
        return np.asarray(im.convert("RGB")).copy()


def encode(tensor):
    import torch
    if not torch.isfinite(tensor).all():
        raise ValueError("Nonfinite RGB rendering")
    return tensor.mul(255).add_(0.5).clamp_(0, 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()


def probe_frames(scene, method, predictions):
    import numpy as np
    root = ROOT / ".runtime/dtg_cross_scene" / scene / "faster"
    rows = read(root / "alignment.json")["test"]
    archive = ROOT / "artifacts/dtg_cross_scene" / scene / method / "base/test_rgb.zip"
    frames = []
    interventions = []
    examples = {}
    max_adu = max_db = max_frame_mean_adu = 0
    unequal = 0
    with ExitStack() as stack:
        z = stack.enter_context(ZipFile(archive))
        if method == "faster":
            dtg_archive = archive.parents[2] / "dtg/base/test_rgb.zip"
            dtg = stack.enter_context(ZipFile(dtg_archive))
        for i, (row, variants) in enumerate(zip(rows, predictions, strict=True)):
            gt = image(root / "rgb" / row["rgb"]).astype(np.float32)
            stored = image(BytesIO(z.read(f"{i:05d}.png")))
            rendered = {name: encode(rgb) for name, rgb in variants.items()}
            native = rendered["native"]
            delta = np.abs(native.astype(np.int16) - stored)
            max_adu = max(max_adu, int(delta.max()))
            max_frame_mean_adu = max(max_frame_mean_adu, float(delta.mean()))
            unequal += np.count_nonzero(delta)
            rendered["archive"] = stored
            scores = {}
            sse_halves = {}
            for name, rgb in rendered.items():
                errors = np.square(rgb - gt)
                sse_halves[name] = np.array([half.sum(dtype=np.float64) for half in np.split(errors, 2)])
                mse = sse_halves[name].sum() / gt.size
                scores[name] = 10 * math.log10(255**2 / mse)
            max_db = max(max_db, abs(scores["archive"] - scores["native"]))
            if max_db > 0.01 or max_frame_mean_adu > 0.03:
                raise ValueError(f"{scene}/{method} frame {i} differs from archive: {max_frame_mean_adu=} {max_db=}")
            frames.append((row["timestamp"], scores))
            effects = {}
            for name, halves in sse_halves.items():
                if name in {"native", "archive"}:
                    continue
                delta_sse = halves - sse_halves["native"]
                total = delta_sse.sum()
                scale = ((scores["native"] - scores[name]) / total if total else
                         10 / (math.log(10) * sse_halves["native"].sum()))
                effects[name] = {"top_contribution_db": float(delta_sse[0] * scale),
                                 "bottom_contribution_db": float(delta_sse[1] * scale)}
                if name.endswith("_bg"):
                    abs_change = np.abs(rendered[name].astype(np.int16) - native)
                    for label, half in zip(("top", "bottom"), np.split(abs_change.mean(axis=2), 2), strict=True):
                        effects[name][label + "_fraction_mean_rgb_change_ge_26_adu"] = float((half >= 26).mean())
                    if method == "faster":
                        # Does Faster's background-sensitive support coincide with the archived *native* gap?
                        mask = abs_change.mean(axis=2) >= 26
                        dtg_rgb = image(BytesIO(dtg.read(f"{i:05d}.png")))
                        diff = np.square(stored - gt) - np.square(dtg_rgb - gt)
                        dtg_sse = np.square(dtg_rgb - gt).sum(dtype=np.float64)
                        native_delta = diff.sum(dtype=np.float64)
                        db_scale = (10 * math.log10(1 + native_delta / dtg_sse) / native_delta
                                    if native_delta else 10 / (math.log(10) * dtg_sse))
                        effects[name]["sensitive_pixels_native_pair_gap_db"] = float(
                            db_scale * diff[mask].sum(dtype=np.float64))
                        effects[name]["remaining_pixels_native_pair_gap_db"] = float(
                            db_scale * diff[~mask].sum(dtype=np.float64))
            interventions.append(effects)
            if scene == "Bacon" and i in (119, 393, 593):
                examples[str(i)] = {"rgb": row["rgb"], "scores_db": scores, "effects": effects}
    if len(frames) != len(rows):
        raise ValueError("Incomplete test set")

    def mean_scores(group):
        return {name: statistics.fmean(scores[name] for _, scores in group) for name in frames[0][1]}

    ordered = sorted(frames, key=lambda frame: frame[0])
    return {
        "frames": len(frames), "mean_per_frame_psnr_db": mean_scores(frames),
        "max_abs_channel_adu_vs_archive": max_adu, "unequal_channel_values_vs_archive": int(unequal),
        "max_frame_mean_abs_channel_adu_vs_archive": max_frame_mean_adu,
        "max_abs_frame_psnr_db_vs_archive": max_db,
        "mean_intervention_effect_by_half": {
            name: {key: statistics.fmean(item[name][key] for item in interventions)
                   for key in group} for name, group in interventions[0].items()},
        "bacon_visual_examples_posthoc": examples,
        "chronological_octiles_mean_per_frame_psnr_db": [
            mean_scores(ordered[len(ordered) * j // 8:len(ordered) * (j + 1) // 8]) for j in range(8)],
    }


def faster_control(scene):
    sys.path.insert(0, str(ROOT / "reports/dtg_cross_scene"))
    from faster import Experiment, native_framework
    exp = Experiment(scene)
    with native_framework(exp.config) as (torch, framework, datasets, methods), torch.inference_mode():
        dataset = datasets.get_dataset(framework.config.GLOBAL.DATASET_TYPE, exp.data)
        model = methods.get_model("FasterGS4D", checkpoint=str(exp.base)).eval()
        assert model.num_iterations_trained == 30000 and model.gaussians.thermal_dc is not None
        renderer = methods.get_renderer("FasterGS4D", model)

        def predictions():
            for view, row in zip(dataset.data["test"], exp.manifest["test"], strict=True):
                assert view._rgb.path.name == row["rgb"]
                original = view.camera.background_color
                assert torch.count_nonzero(original) == 0
                base = renderer.render_image_inference(view, to_chw=True)["rgb"]
                try:
                    view.camera.background_color = torch.ones_like(original)
                    alternate = renderer.render_image_inference(view, to_chw=True)["rgb"]
                finally:
                    view.camera.background_color = original
                yield {"native": base, "white_bg": alternate}

        return probe_frames(scene, "faster", predictions())


def dtg_control(scene):
    import torch
    from arguments import ModelHiddenParams, ModelParams, OptimizationParams, PipelineParams, get_combined_args
    from gaussian_renderer import GaussianModel, GaussianRasterizer, render
    from scene import Scene
    from utils.params_utils import merge_hparams
    from utils.python_config import load_python_config

    archive = ROOT / "artifacts/dtg_cross_scene" / scene / "dtg/base"
    data = ROOT / ".runtime/dtg_cross_scene" / scene
    manifest = read(data / "faster/alignment.json")
    config, = (DTG / "arguments").glob(f"*/{scene}.py")
    parser = argparse.ArgumentParser()
    model, pipeline = ModelParams(parser, sentinel=True), PipelineParams(parser)
    opt, hyper = OptimizationParams(parser), ModelHiddenParams(parser)
    sys.argv[1:] = ["-s", str(data / "dtg" / scene), "--model_path", str(archive), "-r", "2"]
    args = merge_hparams(get_combined_args(parser), load_python_config(str(config)))
    args.model_path = str(archive)
    model_args, pipeline_args, hidden = model.extract(args), pipeline.extract(args), hyper.extract(args)
    if not model_args.white_background or pipeline_args.convert_SHs_python:
        raise ValueError("Counterfactual requires the recorded white native background and CUDA SH path")

    with torch.no_grad():
        gaussians = GaussianModel(model_args.sh_degree, hidden)
        scene_obj = Scene(model_args, gaussians, load_iteration=30000, shuffle=False, duration=hidden.total_num_frames,
                          loader=model_args.loader, opt=opt.extract(args))
        white = torch.ones(3, device="cuda")
        black = torch.zeros_like(white)
        options = dict(iter=30000, num_down_emb_c=hidden.min_embeddings, num_down_emb_f=hidden.min_embeddings,
                       modality_stage="D")

        def forward(view):
            return render(view, gaussians, pipeline_args, white, **options)

        train = scene_obj.getTrainCameras()
        order = sorted(range(len(train)), key=lambda ix: manifest["train"][ix]["timestamp"])
        indices = [order[(2 * j + 1) * len(order) // 64] for j in range(32)]
        mean_sh = None
        for i in indices:
            sh = forward(train[i])["sh_coefs_final"]
            if mean_sh is None:
                mean_sh = torch.zeros_like(sh)
            mean_sh.add_(sh)
        mean_sh.div_(len(indices))

        def predictions():
            # RGB rasterization is the first of DTG's two calls (RGB and thermal).
            # Replace only the indicated input; native direction-dependent SH evaluation stays active.
            original = GaussianRasterizer.forward
            variants = {}

            def alternatives(raster, **kw):
                if not variants:
                    assert kw["shs"].shape == mean_sh.shape and kw["colors_precomp"] is None
                    variants["train_mean_rgb_sh"] = original(raster, **{**kw, "shs": mean_sh})[0]
                    black_raster = GaussianRasterizer(raster_settings=raster.raster_settings._replace(bg=black))
                    variants["black_bg"] = original(black_raster, **kw)[0]
                return original(raster, **kw)

            with patch.object(GaussianRasterizer, "forward", alternatives):
                for view in scene_obj.getTestCameras():
                    variants.clear()
                    variants["native"] = forward(view)["render_rgb"]
                    yield variants

        result = probe_frames(scene, "dtg", predictions())
        result["reference_train_indices_in_manifest"] = indices
        return result


def verify_inputs(scene, method):
    record_dir = ROOT / "reports/dtg_cross_scene" / scene / method
    artifact_dir = ROOT / "artifacts/dtg_cross_scene" / scene / method / "base"
    if method == "dtg":
        receipt = read(record_dir / "render-base.json")
        hashes = {**receipt["model_files"], "test_rgb.zip": receipt["archives"]["test_rgb.zip"]}
    else:
        receipt = read(record_dir / "render_base.json")
        hashes = {"final.pt": receipt["checkpoint_sha256"], "test_rgb.zip": receipt["predictions"]["test"]["sha256"]}
    for name, expected in hashes.items():
        with (artifact_dir / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Mismatch in recorded input {artifact_dir / name}")
    return hashes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("dtg", "faster"))
    parser.add_argument("--scene", choices=SCENES)
    parser.add_argument("--output", type=Path, default=HERE / "weights.json")
    cli = parser.parse_args()
    if cli.worker:
        work = dtg_control if cli.worker == "dtg" else faster_control
        hashes = verify_inputs(cli.scene, cli.worker)
        result = work(cli.scene)
        result["verified_weights_and_test_archive_sha256"] = hashes
        write(cli.output, result)
    else:
        output = {"protocol": "Native 30000-step checkpoints. All held-out frames, uint8 sRGB, mean frame PSNR. "
                  "Swap only the compositing background, or replace each DTG Gaussian's RGB SH coefficients with "
                  "its mean over midpoint samples of 32 equal-count chronological bins of training timestamps. "
                  "Top/bottom signed contributions split each frame's native-minus-alternate PSNR in proportion "
                  "to the local alternate-minus-native SSE using the continuous limit at equal total SSE. Their "
                  "sum equals the PSNR change. Background sensitivity counts pixels with mean-channel absolute "
                  "difference at least 26 digital values between black and white compositing, after clipping. "
                  "On Faster, this model-dependent mask and its complement also partition the signed original "
                  "DTG-minus-Faster gap using archived native predictions and the same SSE attribution rule. "
                  "Bacon examples 119, 393, 593 were identified by visual analysis of archived images. "
                  "No learned parameters are changed. A fixed-SH test probes sensitivity of an already-fitted "
                  "solution, not an architectural or IR training ablation.", "scenes": {}}
        with tempfile.TemporaryDirectory() as tmp:
            for scene in SCENES:
                output["scenes"][scene] = {}
                for method in ("dtg", "faster"):
                    target = Path(tmp) / f"{scene}.{method}.json"
                    launcher = [str(DTG / "deployment/run.py")] if method == "dtg" else []
                    subprocess.run([sys.executable, "-B", "-X", "utf8", *launcher, str(Path(__file__).resolve()),
                                    "--worker", method, "--scene", scene, "--output", str(target)], check=True)
                    output["scenes"][scene][method] = read(target)
                    print(scene, method, output["scenes"][scene][method]["mean_per_frame_psnr_db"], flush=True)
        write(cli.output, output)
