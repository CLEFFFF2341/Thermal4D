import torch
import math
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh
from time import time as get_time
from utils.modality_routing import compute_modality_routing
def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None, override_thermal = None, cam_no=None, iter=None, train_coarse=False, \
    num_down_emb_c=5, num_down_emb_f=5, modality_routing=None, modality_tau=1.0, modality_stage="B"):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    
    means3D = pc.get_xyz
    # if cam_type != "PanopticSports":
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    raster_settings = GaussianRasterizationSettings(
        image_height=torch.tensor(viewpoint_camera.image_height).cuda(),
        image_width=torch.tensor(viewpoint_camera.image_width).cuda(),
        tanfovx=torch.tensor(tanfovx).cuda(),
        tanfovy=torch.tensor(tanfovy).cuda(),
        bg=bg_color.cuda(),
        scale_modifier=torch.tensor(scaling_modifier).cuda(),
        viewmatrix=viewpoint_camera.world_view_transform.cuda(),
        projmatrix=viewpoint_camera.full_proj_transform.cuda(),
        sh_degree=torch.tensor(pc.active_sh_degree).cuda(),
        campos=viewpoint_camera.camera_center.cuda(),
        prefiltered=False,
        debug=pipe.debug,
    )
    time = torch.tensor(viewpoint_camera.time).to(means3D.device).repeat(means3D.shape[0],1)
        
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means2D = screenspace_points
    opacity = pc._opacity
    thermal_opacity = pc._thermal_opacity
    shs = pc.get_features
    thermal_shs = pc.get_thermal_features

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc._scaling
        rotations = pc._rotation

    if modality_routing is None:
        if modality_stage == "A":
            s_hard = torch.zeros((pc.get_xyz.shape[0], 3), device=means3D.device)
            s_hard[:, 0] = 1.0
        elif modality_stage == "D":
            s_soft = torch.softmax(pc._logit_modality, dim=-1)
            s_hard = torch.zeros_like(s_soft)
            s_hard.scatter_(1, torch.argmax(s_soft, dim=-1, keepdim=True), 1.0)
        else:
            s_hard, _ = compute_modality_routing(pc._logit_modality, tau=modality_tau, hard=True)
    else:
        s_hard = modality_routing

    # 两种模态
    means3D_final, scales_final, rotations_final, opacity_final, thermal_opacity_final, shs_final, thermal_shs_final, extras = pc._deformation(means3D, scales, 
                rotations, opacity, thermal_opacity, time, cam_no, pc, None, None, shs, thermal_shs, iter = iter, num_down_emb_c=num_down_emb_c, num_down_emb_f=num_down_emb_f)

    scales_final = pc.scaling_activation(scales_final)
    rotations_final = pc.rotation_activation(rotations_final)
    opacity = pc.opacity_activation(opacity_final)
    thermal_opacity = pc.opacity_activation(thermal_opacity_final)
    # Routing-derived structural masks: shared (0) + modality-specific identity.
    m_rgb = s_hard[:, 0:1] + s_hard[:, 1:2]
    m_th = s_hard[:, 0:1] + s_hard[:, 2:3]
    opacity = opacity * m_rgb
    thermal_opacity = thermal_opacity * m_th
    colors_precomp = None
    thermal_precomp = None

    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.cuda().repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)

            thermal_shs_view = pc.get_thermal_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.cuda().repeat(pc.get_thermal_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2thermal = eval_sh(pc.active_sh_degree, thermal_shs_view, dir_pp_normalized)
            thermal_precomp = torch.clamp_min(sh2thermal + 0.5, 0.0)
        else:
            pass
    else:
        colors_precomp = override_color
        thermal_precomp = override_thermal

    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    # time3 = get_time()
    depth = None

    outputs = rasterizer(
        means3D = means3D_final,
        means2D = means2D,
        shs = shs_final,
        colors_precomp = colors_precomp,
        opacities = opacity,
        scales = scales_final,
        rotations = rotations_final,
        cov3D_precomp = cov3D_precomp)
    if len(outputs) == 2:
        rendered_rgb, radii = outputs
    elif len(outputs) == 3:
        rendered_rgb, radii, depth = outputs
    else:
        assert False, "only (depth-)diff-gaussian-rasterization supported!"
    # thermal rendering
    outputs_thermal = rasterizer(
        means3D = means3D_final,
        means2D = means2D,
        shs = thermal_shs_final,
        colors_precomp = thermal_precomp,
        opacities = thermal_opacity,
        scales = scales_final,
        rotations = rotations_final,
        cov3D_precomp = cov3D_precomp)
    if len(outputs_thermal) == 2:
        rendered_thermal, _ = outputs_thermal
    elif len(outputs_thermal) == 3:
        rendered_thermal, _, depth = outputs_thermal
    else:
        assert False, "only (depth-)diff-gaussian-rasterization supported!"


    if isinstance(extras, dict):
        extras["s_hard"] = s_hard

    return {"render_thermal": rendered_thermal,
            "render_rgb": rendered_rgb,
            "viewspace_points": screenspace_points,
            "visibility_filter" : radii > 0,
            "radii": radii,
            "sh_coefs_final": shs_final,
            "thermal_sh_coefs_final": thermal_shs_final,
            "s_hard": s_hard,
            "extras":extras,}
