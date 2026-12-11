"""Train and directly render a model-only FasterGS4D result with optional virtual RGB supervision."""
import argparse
from io import BytesIO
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

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from reports.dynamic_foreground_20261208.virtual.prepare import HERE, ROOT, STORE, SUITE, read, save, sha
sys.path.insert(0, str(SUITE))
from faster import native_framework


class MixedSampler:
    """Keep the native real-view sampler, replacing only the last RGB slot each step."""
    def __init__(self, real, virtual, seed):
        self.real = real
        self.views = virtual
        self.rng = np.random.default_rng(seed)
        self.permutation = self.rng.permutation(len(virtual))
        self.calls = self.virtual_calls = 0

    def get(self, dataset):
        self.calls += 1
        if self.calls % 4:
            return self.real.get(dataset=dataset)
        index = self.virtual_calls % len(self.views)
        if self.virtual_calls and index == 0:
            self.permutation = self.rng.permutation(len(self.views))
        self.virtual_calls += 1
        return {"view": self.views[self.permutation[index]]}


def add_supervision(trainer, data, scene, seed):
    from Datasets.utils import View, ImageData
    from Methods.Base.utils import pre_training_callback
    path = STORE / scene
    receipt = read(HERE / scene / "prepare.json")
    assert sha(path / "labels.json") == receipt["labels_sha256"]
    virtual = []
    for i, row in enumerate(read(path / "labels.json")):
        filename = path / row["name"]
        assert sha(filename) == row["sha256"]
        rgb = ImageData(filename, n_channels=3)
        rgb.prefetch(to_default_device=False)
        a, b = (data.data["train"][j] for j in row["train_source_indices"])
        assert a.timestamp < row["timestamp"] < b.timestamp and a.camera is b.camera
        virtual.append(View(camera=a.camera, camera_index=a.camera_index, frame_idx=len(data.data["train"])+i,
                            global_frame_idx=-1, c2w=np.asarray(row["c2w"]), timestamp=row["timestamp"], rgb=rgb))
    # Native training uses this object on the same device as the original data.
    # Prefetch to GPU only once; native code expects a CUDA tensor at view.rgb.
    for view in virtual:
        view._rgb.prefetch(to_default_device=True)

    @pre_training_callback(priority=30)
    def install(self, iteration, dataset):
        assert self.BATCH_SIZE == 4 and self.THERMAL_BATCH_MODE == "first"
        self.train_sampler = MixedSampler(self.train_sampler, virtual, seed)

    type(trainer).install_virtual_sampler = install


def run(scene, seed, mode):
    started = time.perf_counter()
    ready_path = SUITE / "geometry" / scene / "ready.json"
    ready = read(ready_path)
    datadir = Path(ready["faster_dataset"])
    for filename, key in (("points3d.ply","points_sha256"),("alignment.json","alignment_sha256")):
        assert sha(datadir / filename) == ready[key]
    records = read(datadir / "alignment.json")
    hashes = read(ready_path.with_name("aligned_png_sha256.json"))
    assert not ({r["rgb"] for r in records["train"]} & {r["rgb"] for r in records["test"]})
    for row in records["train"]:
        for k in (("rgb",) if mode == "rgb" else ("rgb", "thermal")):
            key = k + "/" + row[k]
            assert sha(datadir / key) == hashes[key]
    report = HERE / scene / f"{mode}_s{seed}"
    output = ROOT / "artifacts/dynamic_foreground_20261208/virtual" / scene / f"{mode}_s{seed}"
    output.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((ROOT / "configs/dtg_cross_scene" / scene / "faster.yaml").read_bytes())
    config["GLOBAL"]["RANDOM_SEED"] = seed
    config["TRAINING"]["MODEL_NAME"] = f"dynamic_{mode}_{scene}_s{seed}"
    if mode == "rgb":
        config["TRAINING"]["THERMAL_WEIGHT"] = 0.0
    # Final.pt contains the complete inference checkpoint. Skip intermediate saves and optimizer archives.
    config["TRAINING"]["BACKUP"].update(INTERVAL=100000, TRAINING_STATE=False)
    config_file = report / "config.yaml"
    config_file.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf8", newline="\n")
    checkpoint = output / "final.pt"
    method = "faster_rgb_native" if mode == "rgb" else f"faster_ir_{mode}"
    bindings = dict(scene=scene, method=method, seed=seed, stage="base",
                    geometry_sha256=sha(ready_path), cameras_sha256=ready["alignment_sha256"],
                    points_sha256=ready["points_sha256"], config_sha256=sha(config_file), source_sha256=sha(Path(__file__)))
    with native_framework(config_file) as (torch, framework, datasets, methods):
        data = datasets.get_dataset(framework.config.GLOBAL.DATASET_TYPE, datadir)
        if (report / "train.json").exists():
            receipt = read(report / "train.json")
            if (any(receipt[k] != v for k,v in bindings.items() if k != "source_sha256")
                    or sha(checkpoint) != receipt["checkpoint_sha256"]):
                raise ValueError("Existing training receipt differs")
        else:
            if checkpoint.exists():
                raise ValueError(f"Unrecorded checkpoint: {checkpoint}")
            trainer = methods.get_training_instance(framework.config.GLOBAL.METHOD_TYPE)
            import faster_cuda_memory
            cache_log = output / f"cuda_{os.getpid()}.jsonl"
            faster_cuda_memory.install(trainer, torch, cache_log)
            launch = dict(**bindings, pid=os.getpid(), git_head=subprocess.check_output(
                          ["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip(), started_unix=time.time())
            save(report / "launch.json", launch)
            if mode == "stereo_virtual":
                from reports.dynamic_foreground_20261208.native.seed_cloud import destination
                native_src = HERE.parent / "native"
                sys.path.insert(0, str(native_src))
                from reports.dynamic_foreground_20261208.native.run import install_seed_cloud
                cloud = destination(scene)
                assert sha(cloud) == read(native_src / scene / "cloud.json")["cloud_sha256"]
                install_seed_cloud(cloud, torch)
            if mode in ("virtual", "stereo_virtual"):
                add_supervision(trainer, data, scene, seed)
            if mode == "foreground":
                from reports.dynamic_foreground_20261208.virtual import motion_loss
                motion_loss.install(trainer,scene,torch)
            if mode in ("relocate","relocate_pre_reset"):
                from reports.dynamic_foreground_20261208.relocation.optimizer import install
                install(trainer, scene, torch, report, before_reset=(mode=="relocate_pre_reset"))
            trainer.run(data)
            steps = trainer.model.num_iterations_trained
            assert steps == 30000
            if mode in ("relocate","relocate_pre_reset"):
                assert [e["step"] for e in read(report/"relocation.json")["events"]] == [6001,12001,18001,24001]
            virtual_calls = getattr(trainer.train_sampler, "virtual_calls", 0)
            if mode in ("virtual", "stereo_virtual"):
                assert virtual_calls == steps and trainer.train_sampler.calls == 4*steps
            pending = checkpoint.with_suffix(".pending")
            native_checkpoint = trainer.checkpoint_directory / "final.pt"
            shutil.copyfile(native_checkpoint, pending)
            assert sha(pending) == sha(native_checkpoint)
            os.replace(pending, checkpoint)
            save(report / "train.json", dict(**bindings, iterations=steps, virtual_rgb_calls=virtual_calls,
                 real_rgb_calls=4*steps-virtual_calls, real_ir_calls=0 if mode == "rgb" else steps, checkpoint_sha256=sha(checkpoint),
                 gaussians=len(trainer.model.gaussians.spatial_means), source_training_views=len(data.data["train"]),
                 seconds_including_setup_and_save=time.perf_counter()-started, allocator_log_sha256=sha(cache_log)))
            del trainer
            import gc
            gc.collect()
            torch.cuda.empty_cache()
        render_receipt = report / "render.json"
        if render_receipt.exists():
            if sha(output / "test_rgb.zip") != read(render_receipt)["predictions"]["test"]["sha256"]:
                raise ValueError("Stored predictions changed")
            return
        start_render = time.perf_counter()
        model = methods.get_model("FasterGS4D", checkpoint=str(checkpoint)).eval()
        assert model.num_iterations_trained == 30000
        assert (model.gaussians.thermal_dc is None) == (mode == "rgb")
        renderer = methods.get_renderer("FasterGS4D", model)
        dest = output / "test_rgb.zip"
        mapping = []
        with torch.inference_mode(), ZipFile(dest.with_suffix(".pending"), "w") as out:
            for i, (v, row) in enumerate(zip(data.data["test"], records["test"],strict=True)):
                actual = dict(rgb=v._rgb.path.name, timestamp=float(v.timestamp), focal=float(v.camera.focal_x),
                              c2w=v.c2w_numpy[:3].tolist())
                assert actual["rgb"] == row["rgb"] and abs(actual["timestamp"]-row["timestamp"]) < 1e-7
                assert np.allclose(actual["c2w"],np.array(row["c2w"])[:3],atol=1e-6,rtol=0)
                assert abs(actual["focal"] - row["focal"]) < 1e-6
                mapping.append(actual)
                pred = renderer.render_image_inference(v,to_chw=True)["rgb"]
                assert pred.shape == (3,240,320) and torch.isfinite(pred).all()
                rgb = pred.mul(255).add_(.5).clamp_(0,255).to(torch.uint8).permute(1,2,0).cpu().numpy()
                buf = BytesIO()
                Image.fromarray(rgb).save(buf,format="PNG")
                out.writestr(ZipInfo(f"{i:05d}.png"),buf.getvalue())
        os.replace(dest.with_suffix(".pending"),dest)
        mapping_path = report / "views.json"
        save(mapping_path, mapping)
        save(render_receipt,dict(**bindings,status="complete",renderer="FasterGS4D native CUDA",
             native_test_views=dict(path=mapping_path.relative_to(ROOT).as_posix(),sha256=sha(mapping_path)),
             predictions=dict(test=dict(path=dest.relative_to(ROOT).as_posix(),sha256=sha(dest),frames=len(mapping))),
             checkpoint_path=checkpoint.relative_to(ROOT).as_posix(), checkpoint_sha256=sha(checkpoint),
             seconds=time.perf_counter()-start_render))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene")
    parser.add_argument("seed",type=int)
    parser.add_argument("mode",choices=["virtual","native","stereo_virtual","foreground","rgb","relocate","relocate_pre_reset"])
    args=parser.parse_args()
    run(args.scene,args.seed,args.mode)
