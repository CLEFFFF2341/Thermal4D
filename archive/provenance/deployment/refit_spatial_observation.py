"""Freeze a screened spatial observation map and validate its actual pixel grid."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.interpolate import BSpline
import torch
import torch.nn.functional as F
from probe_nonlinear_observation import (
    ROOT,SOURCE,S,knots,basis,fit_affine_time,flatten,affine_prediction,design,
    fit_residual,scored,warp_audit,spatial_basis,
)

OUT=ROOT/'reports/thermal_v2/spatial_observation_v1'


def main():
    OUT.mkdir(exist_ok=False);cv2.setNumThreads(1);torch.set_num_threads(2)
    screening_path=ROOT/'reports/thermal_v2/nonlinear_observation_probe/result.json'
    screening=json.loads(screening_path.read_text())
    assert screening['correspondence_screen_passed']
    chosen=screening['best_nonlinear_candidate']
    pieces=chosen.split('_');k=int(pieces[0][1:]);space=float(pieces[1][1:]);time=float(pieces[2][1:])
    assert k in [4,6]
    calibration_path=ROOT/'reports/thermal_v2/observation_calibration.json'
    calibration=json.loads(calibration_path.read_text())
    allowed=set(json.loads((SOURCE/'protocol.json').read_text())['allowed_indices'])
    frames=json.loads((ROOT/'dataset/dtg_prepared/HairDryerDark/transforms_train.json').read_text())['frames']
    record_list={r['frame']:r for r in json.loads((SOURCE/'results.json').read_text())}
    rows=[];input_hashes={}
    for i in calibration['trusted_frames']:
        assert i in allowed and not 24<=i%64<32
        path=SOURCE/f'{i:04d}.npz';a=np.load(path);m=a['inliers'];r=record_list[i];span=r['inlier_source_span']
        rows.append(dict(frame=i,rig=int('_right_' in frames[i]['file_path']),time=frames[i]['time'],check=False,
            rgb=a['rgb'][m].astype(np.float64),ir=a['ir'][m].astype(np.float64),confidence=a['confidence'][m].astype(np.float64),
            fit_spatial=np.ones(int(m.sum()),bool),original_beta=(np.array(r['affine_rgb_to_ir'])@S).reshape(6),
            original_weight=min(r['inliers'],128)/128/(r['median_inlier_residual']**2+.5**2)*min(span[0]/160,1)*min(span[1]/120,1)))
        input_hashes[str(i)]=hashlib.sha256(path.read_bytes()).hexdigest()
    # Exact supervised crop: 200 x 136 IR pixel centers, in image-edge coordinates.
    yy,xx=np.mgrid[40:176,48:248];xy=np.c_[xx.ravel()+.5,yy.ravel()+.5]
    sp=spatial_basis(xy,k)
    bx=basis(xy[:,0]/296,k);by=basis(xy[:,1]/216,k)
    dx=BSpline(knots(k),np.eye(k),3)(xy[:,0]/296,nu=1)/296
    dy=BSpline(knots(k),np.eye(k),3)(xy[:,1]/216,nu=1)/216
    sx=np.einsum('ni,nj->nij',by,dx).reshape(len(xy),k*k)
    sy=np.einsum('ni,nj->nij',dy,bx).reshape(len(xy),k*k)
    source_y,source_x=np.mgrid[:216,:296]
    ramp=torch.from_numpy(np.stack([source_x,source_y,np.ones_like(source_x)])[None].astype(np.float64))
    saved={};rigs={}
    from probe_nonlinear_observation import backward_affines
    for rig in [0,1]:
        rr=[r for r in rows if r['rig']==rig];data=flatten(rr,'fit')
        base=fit_affine_time(rr,True);pred=affine_prediction(base,data);A=design(data,k)
        C=fit_residual(A,data['rgb']-pred,data['weight'],k,space,time)
        fit_scores=dict(base_affine=scored(data,pred),spatial=scored(data,pred+A@C))
        del A
        bound=warp_audit(base,C,k)
        aff=backward_affines(base,np.arange(736)/735)
        coef=(basis(np.arange(736)/735)@C.reshape(48,-1)).reshape(736,k*k,2)
        min_det=np.inf;invalid=0;total=0;min_margin=np.inf;max_float_error=0.;max_ramp_error=0.
        analytic_derivative_error=0.
        for start in range(0,736,16):
            stop=min(start+16,736);length=stop-start
            def apply(matrix,coeff=coef[start:stop]):
                return (matrix@coeff.transpose(1,0,2).reshape(k*k,-1)).reshape(len(xy),length,2).transpose(1,0,2)
            delta=apply(sp)
            mapped=np.einsum('tij,nj->tni',aff[start:stop,:,:2],xy)+aff[start:stop,None,:,2]+delta
            jx=apply(sx)+aff[start:stop,None,:,0];jy=apply(sy)+aff[start:stop,None,:,1]
            determinant=jx[:,:,0]*jy[:,:,1]-jx[:,:,1]*jy[:,:,0]
            min_det=min(min_det,float(determinant.min()))
            inside=((mapped>=[.5,.5])&(mapped<=[295.5,215.5])).all(2)
            invalid+=int((~inside).sum());total+=inside.size
            min_margin=min(min_margin,float(np.minimum(mapped-[.5,.5],[295.5,215.5]-mapped).min()))
            fp=apply(sp.astype(np.float32),coef[start:stop].astype(np.float32))
            fp+=np.einsum('tij,nj->tni',aff[start:stop,:,:2].astype(np.float32),xy.astype(np.float32))+aff[start:stop,None,:,2].astype(np.float32)
            max_float_error=max(max_float_error,float(np.max(np.abs(fp-mapped))))
            if start in [0,128,256,384,512,640,720]:
                query=mapped[0]
                grid=torch.from_numpy((2*query/[296,216]-1).reshape(1,136,200,2))
                sample=F.grid_sample(ramp,grid,align_corners=False)[0].permute(1,2,0).numpy().reshape(-1,3)
                expected=np.c_[query-.5,np.ones(len(query))]
                if inside[0].all():max_ramp_error=max(max_ramp_error,float(np.max(np.abs(sample-expected))))
                eps=1e-3
                numeric=(spatial_basis(xy+[eps,0],k)-spatial_basis(xy-[eps,0],k))/(2*eps)
                analytic_derivative_error=max(analytic_derivative_error,float(np.max(np.abs(numeric-sx))))
        checks=(invalid==0 and min_det>0 and bound['sufficient_global_nonsingularity_pass'] and max_float_error<2e-4 and max_ramp_error<1e-9 and analytic_derivative_error<1e-9)
        rigs[rig]=dict(optimization_frames=len(rr),optimization_points=len(data['ir']),fit_scores=fit_scores,
            sufficient_bound=bound,full_crop_grid=dict(times=736,pixels_per_time=len(xy),evaluated_points=total,
                out_of_bounds_points=invalid,min_rgb_boundary_margin_px=min_margin,min_jacobian_det=min_det,
                max_float32_coordinate_error_px=max_float_error,max_grid_sample_ramp_error_px=max_ramp_error,
                max_analytic_spatial_basis_derivative_error=analytic_derivative_error,checks_passed=bool(checks)))
        saved[f'rig{rig}_affine_coefficients_float64']=base
        saved[f'rig{rig}_residual_coefficients_float64']=C.reshape(48,k,k,2)
        saved[f'rig{rig}_backward_affines_float32']=aff.astype(np.float32)
        saved[f'rig{rig}_residual_by_time_float32']=coef.astype(np.float32)
        print(json.dumps(dict(rig=rig,grid=rigs[rig]['full_crop_grid'])),flush=True)
    artifact=OUT/'operator.npz';np.savez_compressed(artifact,**saved)
    checks=all(r['full_crop_grid']['checks_passed'] for r in rigs.values())
    result=dict(format_version=1,operator='backward_affine_plus_tensor_product_cubic_residual',
        screened_candidate=chosen,screening_reductions=screening['mean_frame_median_reduction_percent'],
        official_test_or_main_validation_images_used=False,refit_on_all_trusted_optimization_matches=True,
        trusted_optimization_frames=[r['frame'] for r in rows],dropped_original_trusted_frames=[],
        spatial_basis_count=k,temporal_basis_count=48,image_size_wh=[296,216],crop_padding_xy=[48,40],
        coordinate_convention='Pixel centers have edge coordinates (index+0.5); grid_sample coordinate is 2*x/[296,216]-1, align_corners=False.',
        regularization=dict(amplitude_mean_square=.001,spatial_second_difference=space,temporal_second_difference=time),
        operator_valid_for_controlled_experiment=checks,applied_to_any_reconstruction_training=False,
        note='Held-match screening belongs to the separate pre-refit diagnostic. Refit fit-scores are optimization errors only. Full-crop validity is checked at all released timestamps; the sufficient derivative bound covers all image coordinates at those timestamps, not arbitrary intermediate times. These checks do not prove improved RGB reconstruction or physical camera calibration.',
        rigs=rigs,input_match_sha256=input_hashes,artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'deployment/probe_nonlinear_observation.py',screening_path,calibration_path]})
    (OUT/'protocol.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(operator_valid_for_controlled_experiment=checks,artifact=str(artifact),bytes=artifact.stat().st_size)))
    assert checks,'Do not use this observation operator until the failed geometric checks are resolved'


if __name__=='__main__':
    main()
