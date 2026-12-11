_base_ = './vrig-chicken.py'
# Paper A.2 states 0.1 for HyperNeRF, while released default.py says 1.
OptimizationParams = dict(reg_coef=0.1)
