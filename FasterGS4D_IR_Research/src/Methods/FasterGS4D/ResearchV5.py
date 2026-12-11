"""Shared reconstruction with fixed, train-estimated time-varying IR observation geometry."""
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import BSpline
import torch
import torch.nn.functional as F
from Methods.FasterGS4D.ResearchV4 import PaletteBranch, PaletteRenderer


def normalized_inverse(pixel_affines,width=296,height=216):
    """RoMa uses pixel centers in [0,W]x[0,H]; affine_grid uses [-1,1]."""
    matrices = np.broadcast_to(np.eye(3),(*pixel_affines.shape[:-2],3,3)).copy()
    matrices[...,:2,:] = pixel_affines
    S = np.array([[width/2,0,width/2],[0,height/2,height/2],[0,0,1.]])
    return (np.linalg.inv(S)@np.linalg.inv(matrices)@S)[...,:2,:].astype(np.float32)


class ObservationRenderer(PaletteRenderer):
    def render_image_training(self,view,update_densification_info,bg_color,thermal=False):
        image,info = super().render_image_training(view,update_densification_info,bg_color,thermal)
        if not thermal:
            return image,info
        global_index = int(view.global_frame_idx)
        assert 0 <= global_index < len(self.model.thermal_observation_rigs), 'IR observation warp requires a known paired view'
        rig = int(self.model.thermal_observation_rigs[global_index])
        time_index = round(float(view.timestamp)*735)
        theta = self.model.thermal_observation_affines[rig,time_index]
        grid = F.affine_grid(theta[None],(1,*image.shape),align_corners=False)
        warped = F.grid_sample(image[None],grid,mode='bilinear',padding_mode='zeros',align_corners=False)[0]
        return warped,info


class ObservationBranch(PaletteBranch):
    def __init__(self,trainer,dataset,args,start):
        super().__init__(trainer,dataset,args,start)
        path = Path('reports/thermal_v2/observation_calibration.json')
        calibration = json.loads(path.read_text())
        assert calibration['main_validation_or_test_images_used'] is False
        safe_x,safe_y = calibration['safe_crop_padding_xy']
        assert args.ir_crop_x>=safe_x and args.ir_crop_y>=safe_y
        identity = args.mode=='calibration_identity'
        assert identity or args.mode=='calibrated_palette'
        k = calibration['selected']['basis_count']
        knots = np.r_[np.zeros(4),np.linspace(0,1,k-2)[1:-1],np.ones(4)]
        basis = BSpline.design_matrix(np.arange(736)/735,knots,3).toarray()
        S = np.array([[148.,0,148.],[0,108.,108.],[0,0,1.]])
        affines = []
        for rig in [0,1]:
            coeff = np.array(calibration['normalized_affine_spline_coefficients'][str(rig)])
            beta = (basis@coeff+S[:2].reshape(6)).reshape(736,2,3)
            affines.append(beta@np.linalg.inv(S))
        pixel_affines = np.stack(affines)
        if identity:
            pixel_affines[:] = np.eye(3)[:2]
        normalized = normalized_inverse(pixel_affines)
        # Validate the exact crop used by the loss, in normalized sample coordinates.
        if not identity:
            gx = 2*np.array([args.ir_crop_x+.5,295.5-args.ir_crop_x])/296-1
            gy = 2*np.array([args.ir_crop_y+.5,215.5-args.ir_crop_y])/216-1
            corners = np.array([[x,y,1.] for x in gx for y in gy])
            for view in dataset.data['train']:
                rig = self.rigs[view.frame_idx]
                q = normalized[rig,round(view.timestamp*735)]@corners.T
                assert (np.abs(q[0])<=1-1/296+1e-5).all() and (np.abs(q[1])<=1-1/216+1e-5).all()
        known_rigs = []
        for subset in ['train','test']:
            frames = json.loads((dataset.dataset_path/f'transforms_{subset}.json').read_text())['frames']
            known_rigs.extend(int('_right_' in f['file_path']) for f in frames)
        device = trainer.model.gaussians.spatial_means.device
        tensors = dict(thermal_observation_affines=torch.from_numpy(normalized).to(device),
                       thermal_observation_rigs=torch.tensor(known_rigs,dtype=torch.long,device=device))
        for name,tensor in tensors.items():
            if hasattr(trainer.model,name):
                assert torch.allclose(getattr(trainer.model,name),tensor), 'Observation calibration changed across resume'
            else:
                trainer.model.register_buffer(name,tensor)
        old_renderer = trainer.renderer
        trainer.renderer = ObservationRenderer(trainer.model)
        for name in ['SCALE_MODIFIER','RENDER_DIFFUSE','RENDER_SPECULAR']:
            setattr(trainer.renderer,name,getattr(old_renderer,name))
        self.guard = False
        self.joint_growth = False
