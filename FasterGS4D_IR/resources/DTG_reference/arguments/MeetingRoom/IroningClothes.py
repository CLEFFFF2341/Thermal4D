_base_ = './default.py'
ModelHiddenParams = dict(
    min_embeddings = 76,
    max_embeddings = 380,
    c2f_temporal_iter = 20000,
    total_num_frames = 752,
    change_thermal_geo = True,
)

OptimizationParams = dict(
    maxtime = 752,
    iterations = 30_000,
    densify_until_iter = 20_000,
    position_lr_max_steps = 20_000,
    deformation_lr_max_steps = 20_000,
    enable_modality_densify = True,
)