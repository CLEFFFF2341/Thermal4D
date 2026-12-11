_base_ = './default.py'
ModelHiddenParams = dict(
    min_embeddings = 56,
    max_embeddings = 280,
    c2f_temporal_iter = 20000,
    total_num_frames = 560,
    change_thermal_geo = True,
)

OptimizationParams = dict(
    maxtime = 560,
    iterations = 30_000,
    densify_until_iter = 20_000,
    position_lr_max_steps = 20_000,
    deformation_lr_max_steps = 20_000,
    enable_modality_densify = True,
    scene_bbox_min = [-38.0, -15.0, -5.0],
    scene_bbox_max = [2.0, 5.0, 90.0],    
)