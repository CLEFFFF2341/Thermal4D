_base_ = './default.py'
ModelParams = dict(white_background=False)
ModelHiddenParams = dict(min_embeddings=74, max_embeddings=368,
                        c2f_temporal_iter=10000, total_num_frames=736)
OptimizationParams = dict(maxtime=736, iterations=30000, densify_until_iter=20000,
                         position_lr_max_steps=30000, deformation_lr_max_steps=30000)
