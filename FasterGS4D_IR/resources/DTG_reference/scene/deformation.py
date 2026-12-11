import functools
import math
import os
import time
from tkinter import W

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
# 用于自定义的C++拓展
from torch.utils.cpp_extension import load
import torch.nn.init as init

def apply_modality_residual(dx_shared, dx_rgb_residual, dx_th_residual, s_hard):
    """Combine shared displacement with modality-specific residuals.

    Shared displacement models geometry common to all modalities, while residuals
    capture rgb/thermal-specific deviations that are gated by routing identity.
    """
    if s_hard is None:
        return dx_shared + dx_rgb_residual + dx_th_residual
    return dx_shared + s_hard[:, 1:2] * dx_rgb_residual + s_hard[:, 2:3] * dx_th_residual

# 定义 deform_network 类，继承自 PyTorch 的 nn.Module
class multiemb_thermal_deform_network(nn.Module):
    def __init__(self, D=8, W=256, min_embeddings=30, max_embeddings=150, num_frames=300, num_cam=None, args=None,):
        super(multiemb_thermal_deform_network, self).__init__()
        self.D = D
        self.W = W

        self.args = args
        self.min_embeddings = min_embeddings
        self.max_embeddings = max_embeddings
        self.num_frames = num_frames
        self.temporal_embedding_dim = args.temporal_embedding_dim
        self.gaussian_embedding_dim = args.gaussian_embedding_dim
        
        # new thermal_embedding_dim
        self.thermal_embedding_dim = args.thermal_embedding_dim

        self.c2f_temporal_iter = args.c2f_temporal_iter

        self.feature_out_c_1, self.feature_out_c_2, self.pos_deform_c, self.scales_deform_c, self.rotations_deform_c, self.opacity_deform_c, self.rgb_deform_c, self.thermal_deform_c, self.thermal_opacity_deform_c = self.create_net()
        self.feature_out_f_1, self.feature_out_f_2, self.pos_deform_f, self.scales_deform_f, self.rotations_deform_f, self.opacity_deform_f, self.rgb_deform_f, self.thermal_deform_f, self.thermal_opacity_deform_f = self.create_net()

        if args.zero_temporal:
            self.weight = torch.nn.Parameter(torch.zeros(max_embeddings, self.temporal_embedding_dim))
        else:
            self.weight = torch.nn.Parameter(torch.normal(0., 0.01/np.sqrt(self.temporal_embedding_dim),size=(max_embeddings, self.temporal_embedding_dim)))
        self.offsets = torch.nn.Parameter(torch.zeros((30, 1)))

    # add thermal_embedding_dim
    def create_net(self):
        self.feature_out_1 = [nn.Linear(self.temporal_embedding_dim + self.gaussian_embedding_dim, self.W)]
        self.feature_out_2 = [nn.Linear(self.temporal_embedding_dim + self.thermal_embedding_dim, self.W)]
        
        for i in range(self.D-1):
            self.feature_out_1.append(nn.ReLU())
            self.feature_out_1.append(nn.Linear(self.W,self.W))
            self.feature_out_2.append(nn.ReLU())
            self.feature_out_2.append(nn.Linear(self.W,self.W))
        feature_out_1 = nn.Sequential(*self.feature_out_1)
        feature_out_2 = nn.Sequential(*self.feature_out_2)
        return  \
            feature_out_1, feature_out_2,\
            nn.Sequential(nn.ReLU(),nn.Linear(self.W,self.W),nn.ReLU(),nn.Linear(self.W, 3)),\
            nn.Sequential(nn.ReLU(),nn.Linear(self.W,self.W),nn.ReLU(),nn.Linear(self.W, 3)),\
            nn.Sequential(nn.ReLU(),nn.Linear(self.W,self.W),nn.ReLU(),nn.Linear(self.W, 4)), \
            nn.Sequential(nn.ReLU(),nn.Linear(self.W,self.W),nn.ReLU(),nn.Linear(self.W, 1)), \
            nn.Sequential(nn.ReLU(),nn.Linear(self.W,self.W),nn.ReLU(),nn.Linear(self.W, 3*16)),\
            nn.Sequential(nn.ReLU(),nn.Linear(self.W,self.W),nn.ReLU(),nn.Linear(self.W, 3*16)),\
            nn.Sequential(nn.ReLU(),nn.Linear(self.W,self.W),nn.ReLU(),nn.Linear(self.W, 1))

    def get_temporal_embed(self, t, current_num_embeddings, align_corners=True):
        emb_resized = F.interpolate(self.weight[None,None,...], 
                                 size=(current_num_embeddings, self.temporal_embedding_dim), 
                                 mode='bilinear', align_corners=True)
        N, _ = t.shape
        t = t[0,0]

        fdim = self.temporal_embedding_dim
        grid = torch.cat([torch.arange(fdim).cuda().unsqueeze(-1)/(fdim-1), torch.ones(fdim,1).cuda() * t, ], dim=-1)[None,None,...]
        grid = (grid - 0.5) * 2

        emb = F.grid_sample(emb_resized, grid, align_corners=align_corners, mode='bilinear', padding_mode='reflection')
        emb = emb.repeat(1,1,N,1).squeeze()

        return emb
    
    def int_lininterp(self, t, init_val, final_val, until):
        return int(init_val + (final_val - init_val) * min(max(t, 0), until) / until)
    
    def query_time_1(self, pts, scales, rotations, time_emb, pc=None, embeddings=None, sh_coef=None, 
                    iter=None, feature_out=None, use_coarse_temporal_embedding=False, num_down_emb=30):
        t = time_emb[:,:1]
        if use_coarse_temporal_embedding:
            h = self.get_temporal_embed(t, num_down_emb)
        else:
            if self.args.no_c2f_temporal_embedding:
                h = self.get_temporal_embed(t, self.max_embeddings)
            else:
                h = self.get_temporal_embed(t, self.int_lininterp(iter, num_down_emb, self.max_embeddings, self.c2f_temporal_iter))
    
        if type(pc) == type(None):
            h = torch.cat([h, embeddings], dim=-1)
        else:        
            h = torch.cat([h, pc.get_embedding], dim=-1)

        h = feature_out(h)
        return h

    def query_time_2(self, pts, scales, rotations, time_emb, pc=None, thermal_embeddings=None, sh_coef=None, 
                    iter=None, feature_out=None, use_coarse_temporal_embedding=False, num_down_emb=30):
        t = time_emb[:,:1]
        if use_coarse_temporal_embedding:
            h = self.get_temporal_embed(t, num_down_emb)
        else:
            if self.args.no_c2f_temporal_embedding:
                h = self.get_temporal_embed(t, self.max_embeddings)
            else:
                h = self.get_temporal_embed(t, self.int_lininterp(iter, num_down_emb, self.max_embeddings, self.c2f_temporal_iter))
    
        if type(pc) == type(None):
            h = torch.cat([h, thermal_embeddings], dim=-1)
        else:        
            h = torch.cat([h, pc.get_thermal_embedding], dim=-1)

        h = feature_out(h)
        return h

    def deform(self, hidden, pts, scales, rotations, opacity, sh_coefs,
                pos_deform, scales_deform, rotations_deform, opacity_deform, rgb_deform,
                  scale=1., scale_c=1., scale_o=1., coef_s=1.):
        dx, ds, dr, do = pos_deform(hidden), None, None, None
        pts = pts + dx * scale
        
        if not self.args.no_ds:
            ds = scales_deform(hidden)
            scales = scales + ds * scale * coef_s
        if not self.args.no_dr:
            dr = rotations_deform(hidden)
            rotations = rotations + dr * scale
        if not self.args.no_do:
            do = opacity_deform(hidden) 
            opacity = opacity + do * scale * scale_o
        if not self.args.no_dc:
            dc = rgb_deform(hidden) 
            sh_coefs = sh_coefs + dc.view(-1,16,3) * scale_c
        return pts, scales, rotations, opacity, sh_coefs


    def deform_thermal(self, hidden, pts, scales, rotations, thermal_opacity, thermal_sh_coefs,
                        pos_deform, scales_deform, rotations_deform, thermal_deform, thermal_opacity_deform,
                        scale=1., scale_c=1., scale_o=1., coef_s=1.):
        # add geometric deformation for thermal
        if self.args.change_thermal_geo:
            dx, ds, dr, do = pos_deform(hidden), None, None, None
            pts = pts + dx * scale
            
            if not self.args.no_ds:
                ds = scales_deform(hidden)
                scales = scales + ds * scale * coef_s
            if not self.args.no_dr:
                dr = rotations_deform(hidden)
                rotations = rotations + dr * scale

        if not self.args.no_do:
            thermal_do = thermal_opacity_deform(hidden)  # ← 新增 thermal 不透明度
            thermal_opacity = thermal_opacity + thermal_do * scale * scale_o
        if not self.args.no_dc:
            thermal_dc = thermal_deform(hidden)
            thermal_sh_coefs = thermal_sh_coefs + thermal_dc.view(-1,16,3) * scale_c
        # return thermal_opacity, thermal_sh_coefs
        return pts, scales, rotations, thermal_opacity, thermal_sh_coefs

    def forward(self, point, scales=None, rotations=None, opacity=None, thermal_opacity=None,
                time_emb=None, cam_no=None, pc=None, embeddings=None, thermal_embeddings=None,
                sh_coefs=None, thermal_sh_coefs=None, iter=None, num_down_emb_c=30, num_down_emb_f=30):
        pts, scales, rotations, opacity, thermal_opacity = point[:, :3], scales[:,:3], rotations[:,:4], opacity[:,:1], thermal_opacity[:,:1]
        pts_orig, scales_orig, rotations_orig, opacity_orig, thermal_opacity_orig, sh_coefs_orig, thermal_sh_coefs_orig = pts, scales, rotations, opacity, thermal_opacity, sh_coefs, thermal_sh_coefs

        if type(cam_no) == type(None):
            offset = torch.masked_select(self.offsets, self.offsets.ne(0)).mean()
            offset[torch.isnan(offset)] = 0
        else:
            offset = self.offsets[cam_no]
        time_emb += offset

        use_anneal = self.args.use_anneal
        if use_anneal:
            coef = np.clip(iter / 1000, 0, 1)
            coef_c = np.clip((iter - self.args.deform_from_iter) / 1000, 0, 1)
            coef_o = coef_s = coef_c
        else:
            coef = coef_c = coef_o = coef_s = 1

        if self.args.no_coarse_deform:
            pts_sub, scales_sub, rotations_sub, opacity_sub, thermal_opacity_sub, sh_coefs_sub, thermal_sh_coefs_sub = pts_orig, scales_orig, rotations_orig, opacity_orig, thermal_opacity_orig, sh_coefs_orig, thermal_sh_coefs_orig
        else:
            hidden_1 = self.query_time_1(pts, scales, rotations, time_emb, pc, embeddings,
                                     sh_coefs, iter, self.feature_out_c_1, self.args.use_coarse_temporal_embedding, num_down_emb=num_down_emb_c).float()
            pts_sub, scales_sub, rotations_sub, opacity_sub, sh_coefs_sub = self.deform(hidden_1, pts, scales, rotations, opacity, sh_coefs,
                self.pos_deform_c, self.scales_deform_c, self.rotations_deform_c, self.opacity_deform_c, self.rgb_deform_c,
                  coef, coef_c, coef_o, coef_s)
            # 释放显存
            del hidden_1

            # second query_time for thermal embeddings
            hidden_2 = self.query_time_2(pts_sub, scales_sub, rotations_sub, time_emb, pc, thermal_embeddings,
                                     thermal_sh_coefs, iter, self.feature_out_c_2, self.args.use_coarse_temporal_embedding, num_down_emb=num_down_emb_c).float()
            # thermal_opacity_sub, thermal_sh_coefs_sub = self.deform_thermal(hidden_2, thermal_opacity, thermal_sh_coefs, self.thermal_deform_c, self.thermal_opacity_deform_c, coef, coef_c, coef_o)
            pts_sub, scales_sub, rotations_sub, thermal_opacity_sub, thermal_sh_coefs_sub = self.deform_thermal(hidden_2, pts_sub, scales_sub, rotations_sub, thermal_opacity, thermal_sh_coefs, self.pos_deform_c, self.scales_deform_c, self.rotations_deform_c, self.thermal_deform_c, self.thermal_opacity_deform_c,
                  coef, coef_c, coef_o, coef_s)
            # 释放显存
            del hidden_2

        if self.args.no_fine_deform:
            pts, scales, rotations, opacity, thermal_opacity, sh_coefs, thermal_sh_coefs = pts_sub, scales_sub, rotations_sub, opacity_sub, thermal_opacity_sub, sh_coefs_sub, thermal_sh_coefs_sub
        else:
            hidden_1 = self.query_time_1(pts_sub, scales_sub, rotations_sub, time_emb, pc, embeddings,
                                      sh_coefs_sub, iter, self.feature_out_f_1, num_down_emb=num_down_emb_f).float()
            pts, scales, rotations, opacity, sh_coefs = self.deform(hidden_1, pts_sub, scales_sub, rotations_sub, opacity_sub, sh_coefs_sub, \
                self.pos_deform_f, self.scales_deform_f, self.rotations_deform_f, self.opacity_deform_f, self.rgb_deform_f,
                  coef, coef_c, coef_o, coef_s)
            # 释放显存
            del hidden_1

            # second query_time for thermal embeddings
            hidden_2 = self.query_time_2(pts, scales, rotations, time_emb, pc, thermal_embeddings,
                                      thermal_sh_coefs_sub, iter, self.feature_out_f_2, num_down_emb=num_down_emb_f).float()
            # thermal_opacity, thermal_sh_coefs = self.deform_thermal(hidden_2, thermal_opacity_sub, thermal_sh_coefs_sub, self.thermal_deform_f, self.thermal_opacity_deform_f, coef, coef_c, coef_o)
            pts, scales, rotations, thermal_opacity, thermal_sh_coefs = self.deform_thermal(hidden_2, pts, scales, rotations, thermal_opacity_sub, thermal_sh_coefs_sub, self.pos_deform_f, self.scales_deform_f, self.rotations_deform_f, self.thermal_deform_f, self.thermal_opacity_deform_f,
                  coef, coef_c, coef_o, coef_s)
            # 释放显存
            del hidden_2
                        
        return pts, scales, rotations, opacity, thermal_opacity, sh_coefs, thermal_sh_coefs, \
            ((pts_sub, scales_sub, rotations_sub, opacity_sub, thermal_opacity_sub, sh_coefs_sub, thermal_sh_coefs_sub), \
            (pts_orig, scales_orig, rotations_orig, opacity_orig, thermal_opacity_orig, sh_coefs_orig, thermal_sh_coefs_orig))

    def get_mlp_parameters(self):
        parameter_list = []
        for name, param in self.named_parameters():
            if name != "offsets":
                parameter_list.append(param)
        return parameter_list

def initialize_weights(m):
    if isinstance(m, nn.Linear):
        init.xavier_uniform_(m.weight,gain=1)
        if m.bias is not None:
            init.xavier_uniform_(m.weight,gain=1)