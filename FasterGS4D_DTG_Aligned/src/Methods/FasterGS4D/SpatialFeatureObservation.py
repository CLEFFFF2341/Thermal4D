"""Frozen spatial observation operator for the existing shared-feature model.

Only IR sampling changes. RGB synthesis, optimization and growth remain inherited.
The operator is empirical train-only registration, not a physical thermal camera.
"""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import BSpline
from Methods.FasterGS4D.SharedSpectralFeatures import SharedFeatureBranch,SharedFeatureRenderer


def _basis(values,k):
    knots=np.r_[np.zeros(4),np.linspace(0,1,k-2)[1:-1],np.ones(4)]
    return BSpline.design_matrix(np.asarray(values),knots,3).toarray()


def install_spatial_operator(model,directory):
    directory=Path(directory);artifact=directory/'operator.npz'
    protocol=json.loads((directory/'protocol.json').read_text())
    digest=hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert digest==protocol['artifact_sha256']
    assert protocol['format_version']==1 and protocol['operator_valid_for_controlled_experiment']
    assert not protocol['official_test_or_main_validation_images_used']
    assert protocol['image_size_wh']==[296,216] and protocol['crop_padding_xy']==[48,40]
    if hasattr(model,'spatial_observation_sha256'):
        assert model.spatial_observation_sha256==digest,'Do not switch observation operators on continuation'
        assert model.spatial_observation_basis.dtype==torch.float64
        return digest
    data=np.load(artifact);k=protocol['spatial_basis_count'];kt=protocol['temporal_basis_count']
    bt=_basis(np.arange(736)/735,kt)
    S=np.array([[148.,0,148.],[0,108.,108.],[0,0,1.]])
    affines=[];residuals=[]
    for rig in [0,1]:
        C=data[f'rig{rig}_affine_coefficients_float64']
        forward=(bt@C+S[:2].reshape(6)).reshape(-1,2,3)@np.linalg.inv(S)
        affines.append(np.stack([cv2.invertAffineTransform(a) for a in forward]))
        C=data[f'rig{rig}_residual_coefficients_float64']
        residuals.append((bt@C.reshape(kt,-1)).reshape(736,k*k,2))
    yy,xx=np.mgrid[:216,:296];xy=np.c_[xx.ravel()+.5,yy.ravel()+.5,np.ones(xx.size)]
    bx=_basis(xy[:,0]/296,k);by=_basis(xy[:,1]/216,k)
    spatial=np.einsum('ni,nj->nij',by,bx).reshape(len(xy),k*k)
    device=model.gaussians.spatial_means.device
    for name,value in dict(spatial_observation_pixels=xy,spatial_observation_basis=spatial,
            spatial_observation_affines=np.stack(affines),spatial_observation_residuals=np.stack(residuals)).items():
        tensor=torch.from_numpy(np.ascontiguousarray(value)).to(device=device,dtype=torch.float64)
        assert torch.isfinite(tensor).all()
        model.register_buffer(name,tensor)
    model.spatial_observation_sha256=digest
    return digest


class SpatialFeatureRenderer(SharedFeatureRenderer):
    @torch.no_grad()
    def observation_grid(self,view,dtype=torch.float32):
        model=self.model
        rig=int(model.thermal_observation_rigs[view.global_frame_idx])
        t=round(float(view.timestamp)*735)
        assert 0<=t<736
        # Float64 avoids TF32/global-matmul-setting dependence at the crop boundary.
        mapped=model.spatial_observation_pixels@model.spatial_observation_affines[rig,t].T
        mapped=mapped+model.spatial_observation_basis@model.spatial_observation_residuals[rig,t]
        grid=2*mapped/mapped.new_tensor([296,216])-1
        return grid.reshape(1,216,296,2).to(dtype=dtype)

    def render_image_training(self,view,update_densification_info,bg_color,thermal=False):
        if not thermal:
            return super().render_image_training(view,update_densification_info,bg_color,False)
        features=self.latent_image(view,detach_geometry=True)
        value=self.model.shared_spectral_decoder.ir_scalar(features)*255
        index=value.floor().long().clamp(0,254);fraction=value-index
        palette=self.model.thermal_palette
        image=(palette[index]*(1-fraction[...,None])+palette[index+1]*fraction[...,None]).permute(2,0,1).contiguous()
        assert image.shape==(3,216,296)
        # One resampling of the unwarped image; no composition of two interpolations.
        grid=self.observation_grid(view,dtype=image.dtype)
        return F.grid_sample(image[None],grid,align_corners=False)[0],torch.empty(0)


class SpatialFeatureBranch(SharedFeatureBranch):
    def __init__(self,trainer,dataset,args,start):
        assert args.mode=='feature_ir'
        if hasattr(trainer.model,'shared_spectral_decoder'):
            assert hasattr(trainer.model,'spatial_observation_sha256'),'Start from the common RGB prefix or resume this observation arm'
        super().__init__(trainer,dataset,args,start)
        digest=install_spatial_operator(trainer.model,args.observation_directory)
        previous=trainer.renderer;trainer.renderer=SpatialFeatureRenderer(trainer.model)
        for name in ['SCALE_MODIFIER','RENDER_DIFFUSE','RENDER_SPECULAR']:
            setattr(trainer.renderer,name,getattr(previous,name))
        path=trainer.output_directory/'feature_architecture.json'
        record=json.loads(path.read_text())
        record.update(observation_operator='backward affine plus frozen spatial/temporal cubic residual',
            observation_artifact_sha256=digest,observation_trainable_parameters=0,
            observation_grid_calculation_dtype='float64, cast to image dtype before a single grid_sample',
            supervision_crop_unchanged=True,rgb_forward_and_optimizer_step_inherited=True)
        path.write_text(json.dumps(record,indent=2))
