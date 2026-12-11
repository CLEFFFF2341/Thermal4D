_base_ = './hairdryer_dark.py'
# Convert distances to the dataset-declared scene units, without moving cameras
# or Gaussians relative to the rasterizer's fixed near-plane thresholds.
OptimizationParams = dict(reg_coef=0.1,
                         spatial_regularization_unit_scale=0.017548104550743772)
