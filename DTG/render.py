#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import imageio
import numpy as np
import torch
from scene import Scene
import os
import cv2
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render
import torchvision
from plyfile import PlyData, PlyElement
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, OptimizationParams, get_combined_args, ModelHiddenParams
from gaussian_renderer import GaussianModel
from time import time
to8b = lambda x : (255*np.clip(x.cpu().numpy(),0,1)).astype(np.uint8)


def render_set(model_path, name, iteration, views, gaussians, pipeline, background, hyperparam=None):
    rgb_render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "{}_rgb".format(name), "renders")
    rgb_gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "{}_rgb".format(name), "gt")
    thermal_render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "{}_thermal".format(name), "renders")
    thermal_gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "{}_thermal".format(name), "gt")

    makedirs(rgb_render_path, exist_ok=True)
    makedirs(rgb_gts_path, exist_ok=True)
    makedirs(thermal_render_path, exist_ok=True)
    makedirs(thermal_gts_path, exist_ok=True)
    render_images_rgb = []
    render_images_thermal = []

    num_down_emb_c = hyperparam.min_embeddings
    num_down_emb_f = hyperparam.min_embeddings    
    
    total_time = 0
    count = 0
    
    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        if type(view.original_image) == type(None):
            if name == 'video':
                view.set_image()
            else:
                view.load_image()

        # -------- GPU timing start --------
        torch.cuda.synchronize()
        time1 = time()

        result = render(
            view,
            gaussians,
            pipeline,
            background,
            iter=iteration,
            num_down_emb_c=num_down_emb_c,
            num_down_emb_f=num_down_emb_f,
            modality_stage="D"
        )

        torch.cuda.synchronize()
        time2 = time()
        # -------- GPU timing end --------

        total_time += (time2 - time1)

        rendering_rgb = result["render_rgb"]
        rendering_thermal = result["render_thermal"]

        render_images_rgb.append(to8b(rendering_rgb).transpose(1,2,0))
        render_images_thermal.append(to8b(rendering_thermal).transpose(1,2,0))

        torchvision.utils.save_image(rendering_rgb, os.path.join(rgb_render_path, f"{count:05d}.png"))
        torchvision.utils.save_image(rendering_thermal, os.path.join(thermal_render_path, f"{count:05d}.png"))

        if name in ["train", "test"]:
            gt_rgb = view.original_image[0:3, :, :]
            gt_thermal = view.thermal_image[0:3, :, :]
            torchvision.utils.save_image(gt_rgb, os.path.join(rgb_gts_path, f"{count:05d}.png"))
            torchvision.utils.save_image(gt_thermal, os.path.join(thermal_gts_path, f"{count:05d}.png"))

        count += 1
        
    # ---------- statistics ----------
    avg_time = total_time / count
    fps = 1.0 / avg_time

    print("Average render time:", avg_time)
    print("FPS:", fps)

    # ---------- save to file ----------
    save_path = os.path.join(model_path, "render_time.txt")

    with open(save_path, "w") as f:
        f.write("Render Time Statistics(2 modality)\n")
        f.write("----------------------\n")
        f.write(f"Total views: {count}\n\n")
        f.write(f"Total render time: {total_time:.6f} s\n")
        f.write(f"Average render time per frame: {avg_time:.6f} s\n")
        f.write(f"FPS: {fps:.2f}\n")

def render_sets(dataset : ModelParams, hyperparam, opt, iteration : int, pipeline : PipelineParams, skip_train : bool, skip_test : bool, skip_video: bool):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree, hyperparam)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False, duration=hyperparam.total_num_frames, loader=dataset.loader, opt=opt)

        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        if not skip_train:
            render_set(dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), gaussians, pipeline, background, hyperparam=hyperparam)
        if not skip_test:
            render_set(dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(), gaussians, pipeline, background, hyperparam=hyperparam)


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    opt = OptimizationParams(parser)
    pipeline = PipelineParams(parser)
    hyperparam = ModelHiddenParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--skip_video", action="store_true")
    parser.add_argument("--configs", type=str)
    
    # import sys
    # args = parser.parse_args(sys.argv[1:])
    args = get_combined_args(parser)
    print("Rendering " , args.model_path)
    if args.configs:
        from utils.python_config import load_python_config
        from utils.params_utils import merge_hparams
        config = load_python_config(args.configs)
        args = merge_hparams(args, config)
    # Initialize system state (RNG)
    safe_state(args.quiet)

    render_sets(model.extract(args), hyperparam.extract(args), opt.extract(args), args.iteration, pipeline.extract(args), args.skip_train, args.skip_test, args.skip_video)
