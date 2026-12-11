"""Inspect the failed row before the captured optimizer step with stock deformation on CPU."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DTG = ROOT.parent / "DTG"
sys.path.insert(0, str(DTG))
if os.name == "nt":
    dll = Path(sys.prefix) / "Library/bin"
    handle = os.add_dll_directory(str(dll))
    os.environ["PATH"] = str(dll) + os.pathsep + os.environ["PATH"]
import torch
from arguments import ModelHiddenParams


def main():
    torch.set_num_threads(1)
    snapshot = ROOT / "output/pourhotwater_sfm_dtg/base/nonfinite_17680_backward.pth"
    fault = torch.load(snapshot, map_location="cpu", weights_only=False)
    detail, state = fault["detail"], fault["native"]
    it = detail["iteration"]
    row = detail["invalid"]["xyz/0"]["first_flat_indices"][0] // 3
    parser = argparse.ArgumentParser()
    params = ModelHiddenParams(parser)
    cfg = params.extract(parser.parse_args([]))
    launch = json.loads((HERE.parents[1] / "process/attempt_05/launch.json").read_bytes())
    for key, value in launch["effective_config"]["ModelHiddenParams"].items():
        setattr(cfg, key, value)
    spec = importlib.util.spec_from_file_location("frozen_deformation", DTG / "scene/deformation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.multiemb_thermal_deform_network(
        cfg.defor_depth, cfg.net_width, cfg.min_embeddings, cfg.max_embeddings, cfg.total_num_frames, args=cfg)
    model.load_state_dict(state[2])
    views = json.loads((ROOT / ".runtime/pourhotwater_rgb_sfm/static_keyframes/ready/alignment.json").read_bytes())["train"]
    # The native network squeezes temporal embeddings, so use two rows and retain the first.
    idx = torch.tensor([row, row])
    color = torch.cat((state[3][idx], state[4][idx]), 1)
    thermal = torch.cat((state[5][idx], state[6][idx]), 1)
    pc = SimpleNamespace(get_embedding=state[12][idx], get_thermal_embedding=state[13][idx])
    result = dict(step=it, row=row, number_of_gaussians=len(state[1]), canonical_position=state[1][row].tolist(),
                  canonical_log_scale=state[7][row].tolist(), views=[])
    for number in detail["frame_no_list"]:
        cam = views[number]
        with patch.object(torch.Tensor, "cuda", lambda t: t), torch.no_grad():
            xyz, scales, rot, op, th_op, sh, th_sh, _ = model(
                state[1][idx], state[7][idx], state[8][idx], state[9][idx], state[10][idx],
                torch.full((2, 1), cam["timestamp"]), 0, pc, None, None, color, thermal,
                iter=it, num_down_emb_c=cfg.min_embeddings, num_down_emb_f=cfg.min_embeddings)
        pos = xyz[0].numpy()
        c2w = np.asarray(cam["c2w"])
        world_direction = pos.astype(np.float64) - c2w[:3, 3]
        view_pos = c2w[:3, :3].T @ world_direction
        result["views"].append(dict(
            frame=number, timestamp=cam["timestamp"], position=pos.tolist(), view_xyz=view_pos.tolist(),
            distance_from_camera=float(np.linalg.norm(world_direction)),
            log_scales=scales[0].tolist(), scales=scales[0].exp().tolist(), quaternion_raw=rot[0].tolist(),
            unrouted_opacity_rgb=float(op[0].sigmoid()), unrouted_opacity_ir=float(th_op[0].sigmoid()),
            max_abs_SH_rgb=float(sh[0].abs().max()), max_abs_SH_thermal=float(th_sh[0].abs().max())))
    assert not torch.cuda.is_initialized()
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
