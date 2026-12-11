_base_ = './HairDryerDark.py'
OptimizationParams = dict(
    iterations=600, modality_stage_a_until=100, modality_stage_b_until=200,
    modality_stage_c_until=500, densify_from_iter=50, densify_until_iter=550,
)
