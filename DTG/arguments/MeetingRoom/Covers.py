_base_ = './default.py'
ModelHiddenParams = dict(
    min_embeddings = 27,
    max_embeddings = 135,
    c2f_temporal_iter = 20000,
    total_num_frames = 266,
    change_thermal_geo = True,
)

OptimizationParams = dict(
    maxtime = 266,
    iterations = 30_000,
    densify_until_iter = 20_000,
    position_lr_max_steps = 20_000,
    deformation_lr_max_steps = 20_000,
    scene_bbox_min = [-3.0, -1.8, -1.2],
    scene_bbox_max = [3.0, 1.8, 1.2],
    enable_modality_densify = True,
)