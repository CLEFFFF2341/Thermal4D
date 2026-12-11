"""Extract frozen RGB-model depth moments at optimization-only RoMa matches.

Depth is a model estimate, not sensor ground truth. No camera or model is changed.
"""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import Framework
from Implementations import Datasets
from Methods.FasterGS4D.utils import build_4d_rotation, rgb_to_sh0
from probe_temporal_coverage import render_constant


def file_hash(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while chunk:=f.read(8*1024*1024):
            h.update(chunk)
    return h.hexdigest()


def main():
    out=ROOT/'reports/thermal_v2/thermal_stereo_depth_v1'
    out.mkdir(exist_ok=False)
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
    dataset=Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE,path=Framework.config.DATASET.PATH)
    views={v.frame_idx:v for v in dataset.data['train']}
    source=ROOT/'reports/thermal_v2/round5_rgb_s0'
    protocol=json.loads((source/'protocol.json').read_text())
    allowed=set(protocol['training_indices'])
    metadata=json.loads((ROOT/'dataset/dtg_prepared/HairDryerDark/transforms_train.json').read_text())
    calibration=json.loads((ROOT/'reports/thermal_v2/observation_calibration.json').read_text())
    indices=sorted(set(calibration['trusted_frames']) & allowed)
    assert len(allowed)==640 and len(indices)==622
    assert all(not 24<=round(views[i].timestamp*735)%64<32 for i in indices)
    trainer=torch.load(source/'prefix.train',weights_only=False)
    assert trainer.model.num_iterations_trained==30000
    trainer.model.eval();gs=trainer.model.gaussians
    unit=float(gs.training_cameras_extent)
    rows=[]
    with torch.no_grad():
        velocity=[]
        for start in range(0,len(gs.spatial_means),100000):
            s=slice(start,start+100000)
            rot=build_4d_rotation(gs.raw_left_isoclinic_rotations[s],gs.raw_right_isoclinic_rotations[s])
            variance=torch.cat([gs.raw_spatial_scales[s],gs.raw_temporal_scales[s]],1).mul(2).exp()
            cross=(rot*(variance*rot[:,3])[:,None,:]).sum(-1)
            velocity.append(cross[:,:3]/cross[:,3:].clamp_min(1e-12))
        velocity=torch.cat(velocity)
        base=gs.spatial_means-velocity*gs.temporal_means
        one=torch.ones_like(gs.temporal_means)
        zero_bg=gs.spatial_means.new_zeros(3)
        for count,i in enumerate(indices):
            view=views[i];camera=view.camera
            assert abs(camera.focal_x-metadata['fl_x'])<1e-5
            mean=base+velocity*view.timestamp
            z=(mean@view.w2c[2,:3]+view.w2c[2,3]).clamp_min(0)[:,None]
            coeff=rgb_to_sh0(torch.cat([z,z.square(),one],1))[:,None].contiguous()
            moments=render_constant(gs,view,coeff,zero_bg).cpu().numpy()
            assert np.isfinite(moments).all()
            a=np.clip(moments[2],0,1)
            depth=moments[0]/np.maximum(a,1e-6)
            variance=moments[1]/np.maximum(a,1e-6)-depth**2
            if count==0:
                white=render_constant(gs,view,torch.full_like(gs.sh_coefficients_0,rgb_to_sh0(1.)),zero_bg).mean(0).cpu().numpy()
                alpha_check=float(np.abs(white-a).max())
                assert alpha_check<1/255,alpha_check
            match_path=ROOT/'reports/thermal_v2/registration_alltrain_v1'/f'{i:04d}.npz'
            matches=np.load(match_path)
            keep=matches['inliers'];rgb=matches['rgb'][keep];ir=matches['ir'][keep]
            # RoMa and the CUDA rasterizer share half-integer pixel centers.
            # OpenCV sampling centers are integer, so subtract .5 only for remap.
            points=(rgb-.5).astype(np.float32)
            sampled=[cv2.remap(m,points[:,0:1],points[:,1:2],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)[:,0] for m in [a,depth,variance]]
            alpha,dep,var=sampled
            relative_std=np.sqrt(np.maximum(var,0))/np.maximum(dep,1e-6)
            quality=(alpha>=.9)&(relative_std<=.1)&(dep>camera.near_plane)&np.isfinite(dep)
            xy=(rgb-[camera.center_x,camera.center_y])/[camera.focal_x,camera.focal_y]
            xyz=np.c_[xy,np.ones(len(xy))]*dep[:,None]
            np.savez_compressed(out/f'{i:04d}.npz',rgb=rgb,ir=ir,xyz_camera=xyz,depth=dep,
                alpha=alpha,relative_depth_std=relative_std,accepted=quality,confidence=matches['confidence'][keep])
            rows.append(dict(frame=i,rig=int('_right_' in metadata['frames'][i]['file_path']),
                check=i%64<8,correspondences=len(rgb),accepted=int(quality.sum()),
                depth_quantiles=np.quantile(dep[quality],[.1,.5,.9]).tolist() if quality.any() else None,
                match_sha256=file_hash(match_path)))
            if count%100==0:
                print(json.dumps(dict(frames=count+1,retained=sum(r['accepted'] for r in rows))),flush=True)
    record=dict(status='complete',official_test_or_main_validation_pixels_used=False,
        run=str(source.relative_to(ROOT)),completed_steps=30000,training_camera_extent=unit,
        camera_intrinsics={k:metadata[k] for k in ['w','h','fl_x','fl_y','cx','cy']},
        alpha_channel_max_error=alpha_check,
        method='One actual CUDA alpha-compositing pass encodes per-Gaussian conditional-camera z, z squared, and 1 as three SH0 channels. Normalize moments by accumulated alpha. At matched pixels retain alpha>=.9, relative between-Gaussian depth std<=.1 and depth beyond near plane. No RGB/IR target pixel is used in extraction; RoMa matches come only from optimization views.',
        caveats='This is expected splat-center depth from a frozen RGB reconstruction, not physical measured surface depth. The second moment excludes within-Gaussian depth extent. Geometry/opacity/occlusion ambiguity and incorrect feature matches can bias calibration. Given SfM initialization is shared transductively as in the original protocol.',
        source_sha256={str(p.relative_to(ROOT)):file_hash(p) for p in [Path(__file__),ROOT/'deployment/probe_temporal_coverage.py',
            ROOT/'src/Methods/FasterGS4D/utils.py',source/'prefix.train',source/'protocol.json']},frames=rows)
    (out/'protocol.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(dict(status='complete',frames=len(rows),accepted=sum(r['accepted'] for r in rows),alpha_check=alpha_check)),flush=True)
    Framework.teardown()


if __name__=='__main__':
    main()
