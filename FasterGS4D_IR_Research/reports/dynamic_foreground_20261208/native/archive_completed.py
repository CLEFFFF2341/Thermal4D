"""Recover a completed native optimizer run if exporting its final checkpoint failed."""
import argparse
from pathlib import Path
import re
import torch

from run import HERE, archive_checkpoint, digest, paths, read, save_json


def recover(scene, seed, attempt):
    folder, art = paths(scene, seed, False)
    launch_path = folder / "attempts" / attempt / "launch.json"
    launch = read(launch_path)
    output = Path(launch["output"])
    checkpoint = output/"checkpoints/final.pt"
    weights = torch.load(checkpoint,weights_only=False,map_location="cpu",mmap=True)
    assert weights["num_iterations_trained"] == 30000 and weights["model_name"] == f"stereo_temporal_{scene}_s{seed}"
    assert digest(folder/"config.yaml") == launch["config_sha256"]
    population = len(weights["model_state_dict"]["gaussians._spatial_means"])
    assert len(weights["model_state_dict"]["gaussians.thermal_dc"]) == population
    assert int((output/"n_gaussians.txt").read_text().split("N_Gaussians:")[-1]) == population
    cloud = read(HERE/scene/"cloud.json")
    ready = read(HERE.parents[1]/"dtg_cross_scene/geometry"/scene/"ready.json")
    assert cloud["cloud_sha256"] == launch["cloud_sha256"]
    signature = archive_checkpoint(checkpoint, art/"final.pt")
    end = max(checkpoint.stat().st_mtime,(output/"checkpoints/final.train").stat().st_mtime)
    native_seconds = float((output/"timings.txt").read_text().split("Time:")[-1])
    peak = int(re.search(r"VRAM_allocated:(\d+)",(output/"vram_stats.txt").read_text())[1])
    record = dict(scene=scene,seed=seed,iterations=30000,train_views=ready["train_frames"],test_views=ready["test_frames"],
             thermal_weight=.1, initializer_sfm_points=ready["points"],initializer_stereo_points=cloud["count"],
             final_gaussians=population,checkpoint_sha256=signature,checkpoint=(art/"final.pt").relative_to(HERE.parents[2]).as_posix(),
             config_sha256=launch["config_sha256"],initialization_sha256=cloud["cloud_sha256"],
             native_callback_seconds=native_seconds, optimizer_seconds=end-launch_path.stat().st_mtime,
             cloud_seconds=cloud["seconds"],seconds_including_preload_and_save=end-(folder/"config.yaml").stat().st_mtime,
             time_basis="Wall-clock times reconstructed from config-write/optimizer-launch and final native save file mtimes after a post-training hardlink permission failure.",
             completed_attempt=attempt,peak_allocated_gib=peak/2**30,
             recovery="Verified the final model, optimizer completion and reported point count. Copied and hashed the checkpoint.")
    save_json(folder/"train.json",record)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene")
    cli.add_argument("seed",type=int)
    cli.add_argument("attempt")
    args=cli.parse_args()
    recover(args.scene,args.seed,args.attempt)
