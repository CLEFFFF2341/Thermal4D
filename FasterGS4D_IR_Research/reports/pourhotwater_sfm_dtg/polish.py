"""Apply the historical DTG RGB-only center fit to the corrected-camera 30k PourHotWater model."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEPLOY = ROOT / "deployment"
sys.path.insert(0, str(DEPLOY))
import dtg_polish_forward as forward
import dtg_polish_raster as raster
from fit_dtg_rgb_polish import optimize
from fit_native_rgb_polish import array_sha
from gaussian_cpu_render import compare_native
from generalization_faster import digest, read, save
from render_dtg_rgb_polish import export_ply
from run_center_mixture_split import split_lock

ART = ROOT / "artifacts" / HERE.name
PLY = "point_cloud/iteration_30000/point_cloud.ply"
NETWORK = "point_cloud/iteration_30000/deformation.pth"
MEMBERS = ("cfg_args", PLY, NETWORK)
LEVELS = (81, 405)
SAMPLE = (0, 1, 400, 401, 806, 807)


def file_hashes(root):
    return {name: digest(root / name) for name in MEMBERS}


def training_inputs():
    train = read(HERE / "train.json")
    faster = read(ROOT / "reports/pourhotwater_sfm_ir_refine/refine_ir.json")
    cfg = yaml.safe_load((ROOT / "configs/pourhotwater_sfm_ir_s0.yaml").read_bytes())
    data = Path(cfg["DATASET"]["PATH"])
    manifest = data / "alignment.json"
    assert train["status"] == "complete" and train["method"] == "DTG"
    assert train["iterations"] == 30000 and train["seed"] == 0 and train["train_frames"] == 808
    assert train["corrected_camera_sha256"] == faster["manifest_sha256"] == digest(manifest)
    assert train["initial_ply_sha256"] == faster["initial_points_sha256"] == digest(data / "points3d.ply")
    assert file_hashes(ART / "base") == train["files"]
    metadata = read(manifest)
    assert (metadata["width"], metadata["height"]) == (320, 240)
    rows = [dict(c2w=row["c2w"], focal=row["focal"], timestamp=row["timestamp"],
                 rgb=str(data / "rgb" / row["rgb"])) for row in metadata["train"]]
    expected = faster["training_rgb_sha256"]
    assert len(rows) == len(expected) == 808 and [r["rgb"] for r in rows] == list(expected)
    return train, rows, expected


def load(base_dir, signatures):
    return forward.load_scene(base_dir / PLY, deformation_sha=signatures[NETWORK],
                              expected_routes=None, temporal_levels=LEVELS)


def verify_forward():
    train, rows, _ = training_inputs()
    scene = load(ART / "base", train["files"])
    native = ROOT / "output/pourhotwater_sfm_dtg/render_base"
    assert file_hashes(native) == train["files"]
    frames = []
    for index in SAMPLE:
        reference = native / "train/ours_30000/train_rgb/renders" / f"{index:05d}.png"
        frames.append(dict(index=index, **compare_native(forward.render_scene(scene, rows[index]), reference)))
    record = dict(source_sha256=digest(Path(forward.__file__)), train_model_sha256=train["files"],
                  subset="train", frames=frames, passed=all(r["passed"] for r in frames))
    save(HERE / "polish_forward_check.json", record)
    if not record["passed"]:
        raise ValueError("CPU refinement forward disagrees with native 30k RGB training-view renders")
    print(f"Reproduced {len(frames)} native training-camera renders", flush=True)


def polish():
    started = time.monotonic()
    started_utc = datetime.now(timezone.utc).isoformat()
    train, rows, expected = training_inputs()
    base_dir, refined_dir = ART / "base", ART / "refined"
    delta_file, report = ART / "delta.npz", HERE / "polish.json"
    if report.exists():
        done = read(report)
        assert done["base_model_sha256"] == train["files"] and done["train_sha256"] == digest(HERE/"train.json")
        assert file_hashes(refined_dir) == done["model_sha256"] and digest(delta_file) == done["delta_sha256"]
        print("Verified completed DTG three-pass refinement", flush=True)
        return
    sources = [Path(__file__), HERE / "PROTOCOL_zh.md", ROOT / "reports/dtg_polish_20261123/PROTOCOL_zh.md",
               ROOT / "reports/pourhotwater_sfm_ir_refine/refine_ir.json", raster.SOURCE, raster.RECEIPT, raster.DLL,
               *[DEPLOY / name for name in ("dtg_polish_forward.py", "dtg_polish_raster.py", "fit_dtg_rgb_polish.py",
                                            "render_dtg_rgb_polish.py", "fit_rgb_thermal_centers.py",
                                            "fit_gaussian_ir_consensus.py", "gaussian_cpu_render.py",
                                            "gaussian_cpu_geometry.py", "fit_native_rgb_polish.py")]]
    source_hashes = {str(p): digest(p) for p in sources}
    base = load(base_dir, train["files"])
    means = base["means"]
    initial_sha = array_sha(means)
    used = {}
    total, epochs = optimize(base, rows, used)
    thermal_only = np.ones(len(means), dtype=bool)
    thermal_only[base["ids"]] = False
    assert len(epochs) == 3 and used == expected and array_sha(means) == initial_sha
    assert all(0 < e["step"]["max_stored_bound_px"] <= 0.25 for e in epochs)
    assert not np.any(total[thermal_only]) and array_sha(total) == epochs[-1]["total_sha256"]

    with tempfile.TemporaryDirectory(dir=ART) as temp:
        staging = Path(temp)
        delta = staging / "delta.npz"
        np.savez_compressed(delta, delta_means=total)
        with np.load(delta, allow_pickle=False) as stored:
            assert stored.files == ["delta_means"] and np.array_equal(stored["delta_means"], total)
        seconds = time.monotonic() - started
        raw, final = export_ply((base_dir / PLY).read_bytes(), total, expected_points=len(total))
        assert np.array_equal(final, np.add(means, total, dtype=np.float32))
        final_sha = array_sha(final)
        model = staging / "model"
        (model / PLY).parent.mkdir(parents=True)
        (model / PLY).write_bytes(raw)
        del raw
        for name in ("cfg_args", NETWORK):
            shutil.copyfile(base_dir / name, model / name)
        signatures = file_hashes(model)
        assert signatures["cfg_args"] == train["files"]["cfg_args"] and signatures[NETWORK] == train["files"][NETWORK]
        assert np.array_equal(load(model, signatures)["means"], final)
        assert file_hashes(base_dir) == train["files"]
        assert all(digest(Path(p)) == signature for p, signature in source_hashes.items())
        if refined_dir.exists():
            if file_hashes(refined_dir) != signatures:
                raise FileExistsError(f"Refined DTG weights conflict with a previous export: {refined_dir}")
        else:
            model.replace(refined_dir)
        delta.replace(delta_file)
    elapsed = time.monotonic() - started
    record = dict(status="complete", method="DTG", iterations=30000, seed=0, started_utc=started_utc,
                  seconds=seconds, seconds_including_export=elapsed, train_sha256=digest(HERE / "train.json"),
                  corrected_camera_sha256=train["corrected_camera_sha256"], initial_ply_sha256=train["initial_ply_sha256"],
                  base_model_sha256=train["files"], model_sha256=signatures, delta_sha256=digest(delta_file),
                  initial_means_sha256=initial_sha, final_means_sha256=final_sha,
                  updated_parameter="canonical xyz", point_count=len(means), rgb_routed_points=len(base["ids"]),
                  thermal_only_points_unchanged=int(thermal_only.sum()), temporal_levels=LEVELS,
                  training_rgb_sha256=used, rgb_view_visits=3*len(rows), optimization_epochs=3,
                  thermal_images_opened=0, test_images_opened=0, threads=1, epochs=epochs, source_sha256=source_hashes)
    save(report, record)
    print(f"DTG RGB refinement and native model export completed in {elapsed:.2f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-forward", action="store_true", help="Check the baseline CPU forward on six native training renders")
    args = parser.parse_args()
    if args.verify_forward:
        verify_forward()
    else:
        with split_lock(ROOT / ".runtime/pourhotwater_sfm_dtg_polish.lock"):
            polish()
