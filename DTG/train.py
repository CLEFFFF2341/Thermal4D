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
import math
import numpy as np
import random
import os
import torch
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
from tqdm import tqdm
from utils.image_utils import psnr
from torch.utils.tensorboard import SummaryWriter
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams, ModelHiddenParams
from utils.timer import Timer
from utils.extra_utils import o3d_knn, weighted_l2_loss_v2, image_sampler, calculate_distances, sample_camera
from utils.modality_routing import compute_modality_routing

from time import time


def scene_reconstruction(dataset, opt, hyper, pipe, testing_iterations, saving_iterations, 
                         checkpoint_iterations, checkpoint, debug_from,
                         gaussians, scene, tb_writer, train_iter,timer, start_time):
    first_iter = 0

    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint, weights_only=False)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    ema_loss_for_log = 0.0
    ema_psnr_for_log = 0.0

    final_iter = train_iter
    
    progress_bar = tqdm(range(first_iter, final_iter), desc="Training progress")
    first_iter += 1

    train_cams = scene.getTrainCameras()

    num_traincams = 1
    if dataset.loader != 'nerfies': # for multi-view setting
        num_traincams = int(len(train_cams) / scene.maxtime)
    
        camera_centers = []
        for i in range(num_traincams):
            camera_centers.append(train_cams[i*scene.maxtime].camera_center.cpu().numpy())
        camera_centers = np.array(camera_centers)
        cam_dists = calculate_distances(camera_centers)
        sorted_dists = np.unique(cam_dists)
        min_dist = sorted_dists[int(sorted_dists.shape[0] * 0.5)]

        last_camera_index = 0
    
    cam_no_list = list(set(c.cam_no for c in train_cams))
    print("train cameras:", cam_no_list)
    if dataset.loader in ['nerfies']:  # single-view
        loss_list = np.zeros([num_traincams, scene.maxtime]) + 100  # pick frames that have not yet been sampled
    else:  # multi-view loaders
        loss_list = np.zeros([max(cam_no_list) + 1, scene.maxtime])
        for c in cam_no_list:
            loss_list[c] = 100

    ssim_cnt = 0
    sampled_frame_no = None
    prev_num_pts = 0

    # We sort training images to sample image of the desired camera number and frame.
    if dataset.loader not in ['nerfies']:
        train_cams = sorted(train_cams, key=lambda x: (x.cam_no, x.frame_no))

    viewpoint_stack = train_cams
    method = None

    start_time = time()
    for iteration in range(first_iter, final_iter+1):             
        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # opt.batch_size = 2
        ### Instead of the complex process below, simply training on random frames will also work well. If you follow this, comment out the `train_cams` sorting process above.
        if dataset.loader == 'nerfies':
            frame_set = np.random.choice(range(math.ceil(len(viewpoint_stack) / 2)), size=max(opt.batch_size // 2, 1))
            viewpoint_cams = [viewpoint_stack[(f*2) % scene.maxtime] for f in frame_set] + \
                             [viewpoint_stack[(f*2+1) % scene.maxtime] for f in frame_set]
        else:
            # Pick camera
            method = "random" if iteration < opt.random_until or iteration % 2 == 1 else "by_error"

            cam_no = []
            for _ in range(opt.batch_size):
                last_camera_index = sample_camera(cam_dists, last_camera_index, min_dist)
                cam_no.append(last_camera_index)
            
            viewpoint_cams, sampled_cam_no, sampled_frame_no = image_sampler(method=method, loader=viewpoint_stack, loss_list=loss_list, batch_size=opt.batch_size, \
                cam_no=cam_no, frame_no=sampled_frame_no, total_num_frames=scene.maxtime)
            if iteration >= opt.random_until and opt.num_multiview_ssim > 0 and iteration % 50 < opt.num_multiview_ssim:
                sampled_frame_no = sampled_frame_no  # reuse sampled frame (num_multiview_ssim) times
            else:
                sampled_frame_no = None
        ###

        # Routing stage control (A: force shared, B/C: gumbel + prior, D: freeze)
        if iteration < opt.modality_stage_a_until:
            routing_stage = "A"
        elif iteration < opt.modality_stage_b_until:
            routing_stage = "B"
        elif iteration < opt.modality_stage_c_until:
            routing_stage = "C"
        else:
            routing_stage = "D"

        if routing_stage == "A":
            s_hard = torch.zeros((gaussians.get_xyz.shape[0], 3), device="cuda")
            s_hard[:, 0] = 1.0
            s_soft = s_hard
        elif routing_stage == "D":
            s_soft = torch.softmax(gaussians._logit_modality, dim=-1)
            s_hard = torch.zeros_like(s_soft)
            s_hard.scatter_(1, torch.argmax(s_soft, dim=-1, keepdim=True), 1.0)
        else:
            s_hard, s_soft = compute_modality_routing(gaussians._logit_modality, tau=opt.modality_tau, hard=True)

        if routing_stage == "D":
            gaussians._logit_modality.requires_grad_(False)
            for param_group in gaussians.optimizer.param_groups:
                if param_group["name"] == "logit_modality":
                    param_group["lr"] = 0.0

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True
        
        images_rgb = []
        images_thermal = []
        gt_images_rgb = []
        gt_images_thermal = []
        radii_list = []
        visibility_filter_list = []
        viewspace_point_tensor_list = []
        cam_no_list, frame_no_list = [], []

        for viewpoint_cam in viewpoint_cams:
            if type(viewpoint_cam.original_image) == type(None):
                viewpoint_cam.load_image()  # for lazy loading (to avoid OOM issue)
            
            cam_no = viewpoint_cam.cam_no
            frame_no = viewpoint_cam.frame_no
            cam_no_list.append(cam_no)
            frame_no_list.append(frame_no)

            render_pkg = render(viewpoint_cam, gaussians, pipe, background, cam_no=cam_no, iter=iteration, \
                num_down_emb_c=hyper.min_embeddings, num_down_emb_f=hyper.min_embeddings, modality_routing=s_hard, modality_tau=opt.modality_tau, modality_stage=routing_stage)

            if isinstance(render_pkg, dict) and ('render_rgb' in render_pkg and 'render_thermal' in render_pkg):
                image_rgb = render_pkg["render_rgb"]
                image_thermal = render_pkg["render_thermal"]
                viewspace_point_tensor = render_pkg["viewspace_points"]
                visibility_filter = render_pkg["visibility_filter"]
                radii = render_pkg["radii"]

            images_rgb.append(image_rgb.unsqueeze(0))
            images_thermal.append(image_thermal.unsqueeze(0))

            gt_rgb = viewpoint_cam.original_image.cuda()
            gt_thermal = viewpoint_cam.thermal_image.cuda()

            gt_images_rgb.append(gt_rgb.unsqueeze(0))
            gt_images_thermal.append(gt_thermal.unsqueeze(0))

            del image_rgb, image_thermal, gt_rgb, gt_thermal

            radii_list.append(radii.unsqueeze(0))
            visibility_filter_list.append(visibility_filter.unsqueeze(0))
            viewspace_point_tensor_list.append(viewspace_point_tensor)

        radii = torch.cat(radii_list,0).max(dim=0).values
        visibility_filter = torch.cat(visibility_filter_list).any(dim=0)
        image_tensor_rgb = torch.cat(images_rgb,0)
        image_tensor_thermal = torch.cat(images_thermal,0)
        gt_image_tensor_rgb = torch.cat(gt_images_rgb,0)
        gt_image_tensor_thermal = torch.cat(gt_images_thermal,0)

        # Ll1 = l1_loss(image_tensor, gt_image_tensor, keepdim=True)
        # Ll1_items = Ll1.detach()
        # Ll1 = Ll1.mean()
        # if opt.lambda_dssim > 0. and sampled_frame_no != None or (method == "by_error" and (iteration % 10 == 0) and opt.num_multiview_ssim==0):
        #     ssim_value, ssim_map = ssim(image_tensor, gt_image_tensor)
        #     Lssim = (1 - ssim_value) / 2
        #     loss = Ll1 + opt.lambda_dssim * Lssim
        # else:
        #     loss = Ll1

        Ll1_rgb = l1_loss(image_tensor_rgb, gt_image_tensor_rgb, keepdim=True)
        Ll1_rgb_items = Ll1_rgb.detach()
        Ll1_rgb = Ll1_rgb.mean()

        if opt.lambda_dssim > 0. and sampled_frame_no != None or (method == "by_error" and (iteration % 10 == 0) and opt.num_multiview_ssim==0):
            ssim_value_rgb, _ = ssim(image_tensor_rgb, gt_image_tensor_rgb)
            Lssim_rgb = (1 - ssim_value_rgb) / 2
            loss_rgb = Ll1_rgb + opt.lambda_dssim * Lssim_rgb
        else:
            loss_rgb = Ll1_rgb

        Ll1_thermal = l1_loss(image_tensor_thermal, gt_image_tensor_thermal, keepdim=True)
        Ll1_thermal_items = Ll1_thermal.detach()
        Ll1_thermal = Ll1_thermal.mean()
        loss_thermal = Ll1_thermal

        # dynamic_loss_th=False keeps the baseline loss:
        #     loss = loss_rgb + loss_thermal
        # dynamic_loss_th=True balances RGB/Thermal loss magnitudes after warmup.
        lambda_th = 1.0
        lambda_rgb = 1.0
        eps = 1e-8
        if iteration > 500 and opt.dynamic_loss_th:
            s = (loss_rgb.detach() + loss_thermal.detach()) / 2.0
            lambda_th  = s / (loss_thermal.detach() + eps)
            lambda_rgb = s / (loss_rgb.detach() + eps)

        loss_thermal_new = lambda_th * loss_thermal
        loss_rgb_new = lambda_rgb * loss_rgb
        loss = loss_rgb_new + loss_thermal_new

        # Routing prior loss uses soft probabilities to avoid hard collapse.
        if routing_stage in {"B", "C"}:
            p = s_soft.mean(dim=0)
            if routing_stage == "B":
                p0 = torch.tensor([opt.modality_prior_b_shared, opt.modality_prior_b_rgb, opt.modality_prior_b_thermal], device=p.device)
            else:
                # Linear interpolate p0 over Stage C
                t0 = opt.modality_stage_b_until
                t1 = opt.modality_stage_c_until
                alpha = (iteration - t0) / max(1, (t1 - t0))
                alpha = float(max(0.0, min(1.0, alpha)))

                p0_start = torch.tensor([opt.modality_prior_c_start_shared,
                                        opt.modality_prior_c_start_rgb,
                                        opt.modality_prior_c_start_thermal], device=p.device)
                p0_end   = torch.tensor([opt.modality_prior_c_end_shared,
                                        opt.modality_prior_c_end_rgb,
                                        opt.modality_prior_c_end_thermal], device=p.device)

                p0 = (1 - alpha) * p0_start + alpha * p0_end
            p = torch.clamp(p, min=1e-8)
            p0 = torch.clamp(p0, min=1e-8)
            loss_prior = torch.sum(p * torch.log(p / p0))
            loss = loss + opt.modality_prior_weight * loss_prior
        else:
            p = s_soft.mean(dim=0)
            loss_prior = torch.tensor(0.0, device=loss.device)

        psnr_rgb = psnr(image_tensor_rgb, gt_image_tensor_rgb).mean().double()
        psnr_thermal = psnr(image_tensor_thermal, gt_image_tensor_thermal).mean().double()
        
        del image_tensor_rgb, gt_image_tensor_rgb, image_tensor_thermal, gt_image_tensor_thermal

        if tb_writer:
            tb_writer.add_scalar("loss/total", loss.item(), iteration)
            tb_writer.add_scalar("loss/rgb", loss_rgb.item(), iteration)
            tb_writer.add_scalar("loss/thermal", loss_thermal.item(), iteration)
            tb_writer.add_scalar("psnr/rgb", psnr_rgb.item(), iteration)
            tb_writer.add_scalar("psnr/thermal", psnr_thermal.item(), iteration)
            tb_writer.add_scalar("routing/prior_kl", loss_prior.item(), iteration)
            tb_writer.add_scalar("routing/p_shared", p[0].item(), iteration)
            tb_writer.add_scalar("routing/p_rgb", p[1].item(), iteration)
            tb_writer.add_scalar("routing/p_thermal", p[2].item(), iteration)

        for i in range(len(Ll1_rgb_items)):
            loss_list[cam_no_list[i], frame_no_list[i]] = Ll1_rgb_items[i].item()

        # use l1 instead of opacity reset
        if opt.opacity_l1_coef_fine > 0.:
            loss += opt.opacity_l1_coef_fine * torch.sigmoid(gaussians._opacity.mean())

        # embedding reg using knn (https://github.com/JonathonLuiten/Dynamic3DGaussians)
        if prev_num_pts != gaussians._xyz.shape[0]:
            neighbor_sq_dist, neighbor_indices = o3d_knn(gaussians._xyz.detach().cpu().numpy(), 20)
            neighbor_weight = np.exp(-2000 * neighbor_sq_dist)
            neighbor_indices = torch.tensor(neighbor_indices).cuda().long().contiguous()
            neighbor_weight = torch.tensor(neighbor_weight).cuda().float().contiguous()
            prev_num_pts = gaussians._xyz.shape[0]
        
        loss_reg = weighted_l2_loss_v2(
            gaussians._embedding[:,None,:].repeat(1,20,1),
            gaussians._embedding[neighbor_indices],
            neighbor_weight)
        loss += opt.reg_coef * loss_reg

        # smoothness reg on temporal embeddings
        if opt.coef_tv_temporal_embedding > 0:
            weights = gaussians._deformation.weight
            N, C = weights.shape
            first_difference = weights[1:,:] - weights[N-1,:]
            second_difference = first_difference[1:,:] - first_difference[N-2,:]
            loss += opt.coef_tv_temporal_embedding * torch.square(second_difference).mean()

        need_modality_densify_grads = (
            opt.enable_modality_densify
            and routing_stage in {"C", "D"}
            and iteration < opt.densify_until_iter
            and iteration > opt.densify_from_iter
        )
        viewspace_grad_rgb = None
        viewspace_grad_th = None
        if need_modality_densify_grads:
            viewspace_grad_rgb_list = torch.autograd.grad(
                loss_rgb,
                viewspace_point_tensor_list,
                retain_graph=True,
                allow_unused=True,
            )
            viewspace_grad_th_list = torch.autograd.grad(
                loss_thermal,
                viewspace_point_tensor_list,
                retain_graph=True,
                allow_unused=True,
            )
            viewspace_grad_rgb = torch.zeros_like(viewspace_point_tensor)
            viewspace_grad_th = torch.zeros_like(viewspace_point_tensor)
            for grad_rgb_i, grad_th_i in zip(viewspace_grad_rgb_list, viewspace_grad_th_list):
                if grad_rgb_i is not None:
                    viewspace_grad_rgb += grad_rgb_i
                if grad_th_i is not None:
                    viewspace_grad_th += grad_th_i

        loss.backward()
        
        viewspace_point_tensor_grad = torch.zeros_like(viewspace_point_tensor)
        for idx in range(0, len(viewspace_point_tensor_list)):
            viewspace_point_tensor_grad = viewspace_point_tensor_grad + viewspace_point_tensor_list[idx].grad

        iter_end.record()

        if iteration in saving_iterations:
            elapsed_time = time()
            
            total_time_seconds = elapsed_time - start_time
            hours, remainder = divmod(total_time_seconds, 3600)
            minutes, seconds = divmod(remainder, 60)
            with open(os.path.join(args.model_path, 'training_time.txt'), 'a') as file:
                file.write(f'Iteration {iteration}: {total_time_seconds} seconds ... {int(hours)}h {int(minutes)}m {seconds}sec  points: {gaussians._xyz.shape[0]}\n')

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            # ema_psnr_for_log = 0.4 * psnr_ + 0.6 * ema_psnr_for_log
            ema_psnr_for_log = 0.4 * psnr_rgb + 0.6 * ema_psnr_for_log
            total_point = gaussians._xyz.shape[0]
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{5}f}",
                                          "Loss_rgb": f"{loss_rgb:.{5}f}",
                                          "Loss_th": f"{loss_thermal:.{5}f}",
                                          "psnr": f"{psnr_rgb:.{2}f}",
                                          "psnr_t": f"{psnr_thermal:.{2}f}",
                                          "point":f"{total_point}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            timer.pause()
 
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)
            timer.start()
            # Densification
            if iteration < opt.densify_until_iter :
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor_grad, visibility_filter)
  
                opacity_threshold = opt.opacity_threshold_fine_init - iteration*(opt.opacity_threshold_fine_init - opt.opacity_threshold_fine_after)/(opt.densify_until_iter)  
                densify_threshold = opt.densify_grad_threshold_fine_init - iteration*(opt.densify_grad_threshold_fine_init - opt.densify_grad_threshold_after)/(opt.densify_until_iter )  
                grad_rgb_for_densify = viewspace_grad_rgb.detach() if viewspace_grad_rgb is not None else None
                grad_th_for_densify = viewspace_grad_th.detach() if viewspace_grad_th is not None else None
                gaussians.add_modality_densification_stats(
                    grad_rgb_for_densify,
                    grad_th_for_densify,
                    visibility_filter,
                )

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0 :
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify(
                        densify_threshold,
                        opacity_threshold,
                        scene.cameras_extent,
                        size_threshold,
                        routing_stage=routing_stage,
                        enable_modality_densify=opt.enable_modality_densify,
                    )
                if iteration > opt.pruning_from_iter and iteration % opt.pruning_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None

                    gaussians.prune(
                        densify_threshold,
                        opacity_threshold,
                        scene.cameras_extent,
                        size_threshold,
                        routing_stage=routing_stage,
                        enable_modality_densify=opt.enable_modality_densify,
                    )

                    if opt.reset_opacity_ratio > 0 and iteration % opt.pruning_interval == 0:
                        gaussians.reset_opacity(opt.reset_opacity_ratio)

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")

            if tb_writer is not None and iteration % 50 == 0:
                tb_writer.add_scalar("time/iter_ms", float(iter_start.elapsed_time(iter_end)), iteration)
                tb_writer.add_scalar("cuda/mem_alloc_GB", torch.cuda.memory_allocated() / 1024**3, iteration)
                tb_writer.add_scalar("cuda/mem_reserved_GB", torch.cuda.memory_reserved() / 1024**3, iteration)


def training(dataset, hyper, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from, expname):
    tb_writer = prepare_output_and_logger(expname)
    gaussians = GaussianModel(dataset.sh_degree, hyper)
    dataset.model_path = args.model_path
    timer = Timer()
    scene = Scene(dataset, gaussians, shuffle=dataset.shuffle, loader=dataset.loader, duration=hyper.total_num_frames, opt=opt)
    timer.start()
    
    start_time = time()
    scene_reconstruction(dataset, opt, hyper, pipe, testing_iterations, saving_iterations,
                         checkpoint_iterations, checkpoint, debug_from,
                         gaussians, scene, tb_writer, opt.iterations, timer, start_time)
    end_time = time()
    
    total_time_seconds = end_time - start_time
    hours, remainder = divmod(total_time_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"training time: {int(hours)}h {int(minutes)}m {seconds}sec")


def prepare_output_and_logger(expname):    
    if not args.model_path:
        unique_str = expname

        args.model_path = os.path.join("./output/", unique_str)
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))
    writer = SummaryWriter(log_dir=os.path.join(args.model_path, "tensorboard"))
    return writer


        
def setup_seed(seed):
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     np.random.seed(seed)
     random.seed(seed)
     torch.backends.cudnn.deterministic = True
     
     
if __name__ == "__main__":
    # Set up command line argument parser
    # torch.set_default_tensor_type('torch.FloatTensor')
    torch.cuda.empty_cache()
    parser = ArgumentParser(description="Training script parameters")
    setup_seed(6666)
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    hp = ModelHiddenParams(parser)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[i*500 for i in range(0,120)])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[3000, 7000, 15000, 20000, 25000, 30000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[15000, 25000])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--expname", type=str, default = "")
    parser.add_argument("--configs", type=str, default = "")
    parser.add_argument("--port", type=int, default=6002)

    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    if args.configs:
        from utils.python_config import load_python_config
        from utils.params_utils import merge_hparams
        config = load_python_config(args.configs)
        args = merge_hparams(args, config)
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), hp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from, args.expname)

    # All done
    print("\nTraining complete.")
