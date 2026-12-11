"""Train-only perspective-observation diagnostic using RGB-only rendered depth.

Depth is an estimated nuisance, not ground truth. This script never changes a model.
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
from Methods.FasterGS4D.Model import FasterGS4DModel
from Methods.FasterGS4D.Renderer import extract_settings
from Methods.FasterGS4D.utils import rgb_to_sh0,build_4d_rotation
from Methods.FasterGS4D.FasterGS4DCudaBackend import diff_rasterize


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    cv2.setRNGSeed(0)
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
    out=ROOT/'reports/thermal_v2/extrinsics_probe'
    out.mkdir(exist_ok=False)
    base=ROOT/'reports/thermal_v2/round5_rgb_s0'
    protocol=json.loads((base/'protocol.json').read_text())
    allowed=protocol['training_indices']
    dataset=Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE,path=Framework.config.DATASET.PATH)
    views={v.frame_idx:v for v in dataset.data['train']}
    model=FasterGS4DModel.load(str(base/'final.pt')).eval()
    gs=model.gaussians
    records=[]
    with torch.no_grad():
        R=build_4d_rotation(gs.raw_left_isoclinic_rotations,gs.raw_right_isoclinic_rotations)
        cov_xt=(R*(gs.raw_scales.mul(2).exp()*R[:,3])[:,None,:]).sum(-1)
        velocity=cov_xt[:,:3]/cov_xt[:,3:].clamp_min(1e-12)
        del R,cov_xt
        for i in allowed[::11]:
            pair=np.load(ROOT/f'reports/thermal_v2/registration_alltrain_v1/{i:04d}.npz')
            p,q=pair['rgb'][pair['inliers']],pair['ir'][pair['inliers']]
            if len(p)<25:
                continue
            v=views[i]
            conditional=gs.spatial_means+velocity*(v.timestamp-gs.temporal_means)
            depth=conditional@v.w2c[2,:3]+v.w2c[2,3]
            color=torch.stack([depth,torch.ones_like(depth),torch.ones_like(depth)],dim=-1)[:,None,:]
            rendered=diff_rasterize(spatial_means=gs.spatial_means,temporal_means=gs.temporal_means,
                spatial_scales=gs.raw_spatial_scales,temporal_scales=gs.raw_temporal_scales,
                left_isoclinic_rotations=gs.raw_left_isoclinic_rotations,right_isoclinic_rotations=gs.raw_right_isoclinic_rotations,
                opacities=gs.raw_opacities,sh_coefficients_0=rgb_to_sh0(color).contiguous(),
                sh_coefficients_rest=gs.sh_coefficients_rest,densification_info=torch.empty(0),
                rasterizer_settings=extract_settings(v,1,torch.zeros(3)))
            alpha=rendered[1].cpu().numpy()
            depthmap=(rendered[0]/rendered[1].clamp_min(1e-6)).cpu().numpy()
            x=(p[:,0]-.5).astype(np.float32)[:,None];y=(p[:,1]-.5).astype(np.float32)[:,None]
            z=cv2.remap(depthmap,x,y,cv2.INTER_LINEAR)[:,0]
            a=cv2.remap(alpha,x,y,cv2.INTER_LINEAR)[:,0]
            good=(a>.9)&np.isfinite(z)&(z>.001)
            p,q,z=p[good],q[good],z[good]
            if len(p)<25:
                continue
            xyz=v.unproject_points(torch.from_numpy(p).to(gs.spatial_means),torch.from_numpy(z[:,None]).to(gs.spatial_means)).cpu().numpy().astype(np.float64)
            # Fixed spatial hash holds out correspondences, not whole reconstruction views.
            check=((np.floor(p[:,0]/8).astype(int)*13+np.floor(p[:,1]/8).astype(int)*7)%5)==0
            if check.sum()<5 or (~check).sum()<18:
                continue
            K=np.array([[v.camera.focal_x,0,v.camera.center_x],[0,v.camera.focal_y,v.camera.center_y],[0,0,1.]])
            pose=v.w2c.cpu().numpy().astype(np.float64)
            r0=cv2.Rodrigues(pose[:3,:3])[0];t0=pose[:3,3:4].copy()
            ok,r,t,inliers=cv2.solvePnPRansac(xyz[~check],q[~check].astype(float),K,None,r0.copy(),t0.copy(),True,
                iterationsCount=1000,reprojectionError=3.,confidence=.999,flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok or inliers is None or len(inliers)<12:
                records.append(dict(frame=i,success=False));continue
            inds=np.flatnonzero(~check)[inliers[:,0]]
            r,t=cv2.solvePnPRefineLM(xyz[inds],q[inds].astype(float),K,None,r,t)
            perspective=cv2.projectPoints(xyz,r,t,K,None)[0][:,0]
            M,_=cv2.estimateAffine2D(p[~check],q[~check],method=cv2.RANSAC,ransacReprojThreshold=3,maxIters=1000,confidence=.999)
            affine=p@M[:,:2].T+M[:,2]
            irpose=np.eye(4);irpose[:3,:3]=cv2.Rodrigues(r)[0];irpose[:3,3]=t[:,0]
            delta=irpose@np.linalg.inv(pose)
            record=dict(frame=i,success=True,fit_points=int((~check).sum()),check_points=int(check.sum()),
                pnp_inliers=len(inliers),depth_range=np.quantile(z,[.05,.5,.95]).tolist(),
                affine_check_median=float(np.median(np.linalg.norm(affine[check]-q[check],axis=1))),
                perspective_check_median=float(np.median(np.linalg.norm(perspective[check]-q[check],axis=1))),
                relative_rotation_degrees=float(np.linalg.norm(cv2.Rodrigues(delta[:3,:3])[0])*180/np.pi),
                relative_translation=float(np.linalg.norm(delta[:3,3])),relative_w2c=delta.tolist())
            records.append(record)
    successful=[r for r in records if r['success']]
    summary={k:float(np.mean([r[k] for r in successful])) for k in ['affine_check_median','perspective_check_median','relative_rotation_degrees','relative_translation']}
    result=dict(rgb_checkpoint=str(base/'final.pt'),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        official_test_or_main_validation_used=False,
        limitations='Estimated RGB-only depth and RGB-domain matched features. Spatially held-out correspondence error is not independent camera-calibration ground truth.',
        successful_frames=len(successful),summary=summary,frames=records)
    (out/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({'successful_frames':len(successful),**summary}))
    Framework.teardown()


if __name__=='__main__':
    main()
