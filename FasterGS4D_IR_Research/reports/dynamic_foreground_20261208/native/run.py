"""Train or evaluate the time-local stereo seed variant of native FasterGS4D+IR."""
import argparse
from io import BytesIO
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image
import yaml

from seed_cloud import HERE, ROOT, destination, digest, prepare, save_json
sys.path.insert(0, str(ROOT))
from reports.dtg_cross_scene.faster import native_framework
from deployment.faster_cuda_memory import install as install_cache


def read(path):
    return json.loads(path.read_bytes())


def archive_checkpoint(source, target):
    signature = digest(source)
    if not target.exists():
        pending = target.with_suffix(".pending")
        shutil.copyfile(source, pending)
        assert signature == digest(pending)
        pending.replace(target)
    assert signature == digest(target)
    return signature


def install_seed_cloud(cloud_path, torch, motion_path=None):
    from Methods.FasterGS4D.Model import Gaussians
    from Methods.FasterGS4D.utils import rgb_to_sh0
    initialize = Gaussians.initialize_from_point_cloud

    @torch.no_grad()
    def initialize_with_stereo(self, point_cloud, min_timestamp, max_timestamp):
        initialize(self, point_cloud, min_timestamp, max_timestamp)
        with np.load(cloud_path) as cloud:
            convert = lambda a: torch.as_tensor(a, device=self.spatial_means.device, dtype=torch.float32)
            xyz = convert(cloud["xyz"])
            color = convert(cloud["rgb"]) / 255
            ts = convert(cloud["timestamp"]).unsqueeze(1)
            spatial = convert(cloud["sigma_xyz"]).unsqueeze(1).log().repeat(1, 3)
            temporal = convert(cloud["sigma_time"]).unsqueeze(1).log()
        assert (ts >= min_timestamp - 1e-6).all() and (ts <= max_timestamp + 1e-6).all()
        # Preserve every existing SfM parameter and its native random initialization.
        # The stereo population is constructed in the same parameterization, before Adam starts.
        n = len(xyz)
        rotation = torch.zeros(n, 4, device=xyz.device)
        rotation[:, 0] = 1
        extra = dict(_spatial_means=xyz, _temporal_means=ts, _spatial_scales=spatial, _temporal_scales=temporal,
                     _sh_coefficients_0=rgb_to_sh0(color[:, None, :]),
                     _sh_coefficients_rest=xyz.new_zeros((n, self._sh_coefficients_rest.shape[1], 3)),
                     _left_isoclinic_rotations=rotation, _right_isoclinic_rotations=rotation,
                     _opacities=xyz.new_full((n, 1), math.log(.1/.9)))
        if motion_path:
            with np.load(motion_path) as movement:
                scales = convert(movement["scales4d"]).log()
                assert len(scales) == n
                extra.update(_spatial_scales=scales[:,:3], _temporal_scales=scales[:,3:],
                             _left_isoclinic_rotations=convert(movement["left"]),
                             _right_isoclinic_rotations=convert(movement["right"]))
        for attr, additions in extra.items():
            old = getattr(self, attr)
            setattr(self, attr, torch.nn.Parameter(torch.cat([old, additions.to(old)]).contiguous()))
        print(f"Initialized {len(point_cloud.positions)} native SfM and {n} time-local stereo seeds", flush=True)
    Gaussians.initialize_from_point_cloud = initialize_with_stereo


def paths(scene, seed, motion, color=False, original=False):
    method = "motion" if motion else "native"
    if color:
        geometry = "original" if original else "motion" if motion else "stereo"
        relative = Path("appearance") / scene / geometry / f"seed{seed}"
        return HERE.parent/relative, ROOT/"artifacts/dynamic_foreground_20261208"/relative
    folder = HERE.parent / method / scene / f"seed{seed}"
    art = ROOT / "artifacts/dynamic_foreground_20261208" / method / scene / f"seed{seed}"
    return folder, art


def train(scene, seed, motion=False, color=False, original=False):
    if not original:
        prepare(scene)
    folder, art = paths(scene, seed, motion, color, original)
    folder.mkdir(parents=True, exist_ok=True)
    art.mkdir(parents=True, exist_ok=True)
    if (folder / "train.json").is_file():
        assert digest(art / "final.pt") == read(folder/"train.json")["checkpoint_sha256"]
        return
    prior = ROOT / "configs/dtg_cross_scene" / scene / "faster.yaml"
    conf = yaml.safe_load(prior.read_bytes())
    conf["GLOBAL"]["RANDOM_SEED"] = seed
    method = "native" if original else "stereo_velocity" if motion else "stereo_temporal"
    if color:
        method += "_timecolor"
        conf["GLOBAL"]["METHOD_TYPE"] = "FasterGS4DTemporalColor"
    conf["TRAINING"]["MODEL_NAME"] = f"{method}_{scene}_s{seed}"
    config = folder / "config.yaml"
    config.write_text(yaml.safe_dump(conf, sort_keys=False), encoding="utf8", newline="\n")
    trials = folder / "attempts"
    trials.mkdir(exist_ok=True)
    attempt = trials / f"{1+len(list(trials.glob('[0-9]*'))):03d}"
    attempt.mkdir()
    cloud = destination(scene)
    constraints = dict(count=0,seconds=0.,cloud_sha256=None) if original else read(HERE / scene / "cloud.json")
    if not original:
        assert constraints["cloud_sha256"] == digest(cloud)
    motion_path, motion_sha, motion_seconds = None, None, 0.
    if motion:
        from reports.dynamic_foreground_20261208.motion import velocity
        check_path = HERE.parent/"motion"/scene/"geometry_check.json"
        motion_path = art.parent/"motion.npz"
        if not check_path.is_file() or not motion_path.is_file():
            velocity.prepare(scene)
        check = read(check_path)
        motion_sha = digest(motion_path)
        assert check["motion_sha256"] == motion_sha and check["native_stereo_cloud_sha256"] == digest(cloud)
        assert check["generator_sha256"] == digest(Path(velocity.__file__))
        motion_seconds = check["seconds"]
    started = time.monotonic()
    with native_framework(config) as (torch, framework, datasets, methods):
        torch.cuda.reset_peak_memory_stats()
        dataset = datasets.get_dataset(framework.config.GLOBAL.DATASET_TYPE, framework.config.DATASET.PATH)
        trainer = methods.get_training_instance(conf["GLOBAL"]["METHOD_TYPE"])
        if not original:
            install_seed_cloud(cloud, torch, motion_path)
        install_cache(trainer, torch, attempt / "iterations.jsonl")
        save_json(attempt / "launch.json", dict(pid=os.getpid(), scene=scene, seed=seed,
                  git=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                  config_sha256=digest(config), entry_sha256=digest(Path(__file__)),
                  cloud_sha256=constraints["cloud_sha256"], motion_sha256=motion_sha, base_config_sha256=digest(prior),
                  color_sources=({p.name:digest(p) for p in (ROOT/"src/Methods/FasterGS4DTemporalColor").glob("*.py")} if color else {}),
                  native_model_source_sha256=digest(ROOT/"src/Methods/FasterGS4D/Model.py"),
                  native_trainer_source_sha256=digest(ROOT/"src/Methods/FasterGS4D/Trainer.py"),
                  output=str(trainer.output_directory)))
        train_started = time.monotonic()
        trainer.run(dataset)
        elapsed = time.monotonic()-train_started
        assert trainer.model.num_iterations_trained == conf["TRAINING"]["NUM_ITERATIONS"] == 30000
        assert trainer.model.gaussians.thermal_dc is not None
        checkpoint = trainer.checkpoint_directory / "final.pt"
        signature = archive_checkpoint(checkpoint, art / "final.pt")
        record = dict(scene=scene, seed=seed, iterations=30000, train_views=len(dataset.data["train"]),
                      test_views=len(dataset.data["test"]), thermal_weight=trainer.THERMAL_WEIGHT,
                      initializer_sfm_points=dataset.point_cloud.n_points, initializer_stereo_points=constraints["count"],
                      final_gaussians=len(trainer.model.gaussians.spatial_means), checkpoint_sha256=signature,
                      checkpoint=(art/"final.pt").relative_to(ROOT).as_posix(), config_sha256=digest(config),
                      initialization_sha256=constraints["cloud_sha256"], optimizer_seconds=elapsed,
                      cloud_seconds=constraints["seconds"], motion_sha256=motion_sha, motion_seconds=motion_seconds,
                      seconds_including_preload_and_save=time.monotonic()-started,
                      completed_attempt=attempt.name, peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
        save_json(folder / "train.json", record)
        print(json.dumps(record), flush=True)


def evaluate(scene, seed, motion=False, color=False, original=False):
    from reports.dynamic_foreground_20261208.evaluation.evaluate import run_evaluation, validate_native_views
    folder, art = paths(scene, seed, motion, color, original)
    receipt = read(folder/"train.json")
    assert receipt["checkpoint_sha256"] == digest(art/"final.pt") and receipt["config_sha256"] == digest(folder/"config.yaml")
    geo = ROOT/"reports/dtg_cross_scene/geometry"/scene
    data = ROOT/".runtime/dtg_cross_scene"/scene/"faster"
    rows = read(data/"alignment.json")["test"]
    archive = art/"test_rgb.zip"
    render_receipt = folder / "render_base.json"
    if not render_receipt.exists():
        native_views = []
        with native_framework(folder/"config.yaml") as (torch, framework, datasets, methods):
            dataset = datasets.get_dataset(framework.config.GLOBAL.DATASET_TYPE, data)
            method_type = framework.config.GLOBAL.METHOD_TYPE
            model = methods.get_model(method_type, checkpoint=str(art/"final.pt")).eval()
            render = methods.get_renderer(method_type, model)
            with ZipFile(art/"test_rgb.tmp", "w") as out, torch.no_grad():
                for i, (view, row) in enumerate(zip(dataset.data["test"], rows, strict=True)):
                    assert view._rgb.path.name == row["rgb"] and abs(view.timestamp-row["timestamp"]) < 1e-7
                    native_views.append(dict(rgb=view._rgb.path.name, timestamp=float(view.timestamp),
                                        focal=float(view.camera.focal_x), c2w=view.c2w_numpy[:3].tolist()))
                    image = render.render_image_inference(view,to_chw=True)["rgb"]
                    assert image.shape == (3,240,320) and torch.isfinite(image).all()
                    rgb = image.mul(255).add_(.5).clamp_(0,255).permute(1,2,0).to(torch.uint8).cpu().numpy()
                    encoded = BytesIO()
                    Image.fromarray(rgb).save(encoded, format="PNG")
                    out.writestr(ZipInfo(f"{i:05d}.png"), encoded.getvalue())
            validate_native_views(native_views, rows)
            (art/"test_rgb.tmp").replace(archive)
        view_path = folder / "native_test_views.json"
        save_json(view_path, native_views)
        ready = read(geo/"ready.json")
        method = "native" if original else "stereo_velocity" if motion else "stereo_temporal"
        save_json(render_receipt, dict(status="complete", scene=scene,
                  method=method + ("_timecolor" if color else ""), seed=seed,
                  stage="base", geometry_sha256=digest(geo/"ready.json"), cameras_sha256=ready["alignment_sha256"],
                  points_sha256=ready["points_sha256"], stereo_cloud_sha256=receipt["initialization_sha256"],
                  motion_sha256=receipt.get("motion_sha256"),
                  checkpoint_sha256=receipt["checkpoint_sha256"], checkpoint_path=receipt["checkpoint"],
                  native_test_views=dict(path=view_path.relative_to(ROOT).as_posix(),sha256=digest(view_path)),
                  predictions=dict(test=dict(path=archive.relative_to(ROOT).as_posix(),
                                             sha256=digest(archive),frames=len(rows)))))
    run_evaluation([render_receipt], HERE.parent/"results")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["train","evaluate"])
    cli.add_argument("scene")
    cli.add_argument("seed", type=int)
    cli.add_argument("--motion", action="store_true", help="Encode validated track velocities on the identical stereo cloud")
    cli.add_argument("--color", action="store_true", help="Optimize a three-channel local time slope for RGB")
    cli.add_argument("--original", action="store_true", help="Use the original SfM initialization for the color ablation")
    args = cli.parse_args()
    if args.original and (args.motion or not args.color):
        cli.error("--original requires --color and excludes --motion")
    (train if args.stage=="train" else evaluate)(args.scene, args.seed, args.motion, args.color, args.original)
