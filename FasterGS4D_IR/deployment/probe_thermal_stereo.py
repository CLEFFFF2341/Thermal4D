"""Held-optimization-time comparison of depth-aware versus 2D sensor models."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import least_squares

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/thermal_v2'


def basis(times,k=48):
    knots=np.r_[np.zeros(4),np.linspace(0,1,k-2)[1:-1],np.ones(4)]
    return BSpline.design_matrix(np.asarray(times),knots,3).toarray()


def smooth_map(records,fit_ids,query_ids):
    S=np.array([[148.,0,148.],[0,108.,108.],[0,0,1.]])
    Sinv=np.linalg.inv(S);identity=S[:2].reshape(6)
    rows=[records[i] for i in fit_ids]
    B=basis(np.array(fit_ids)/735)
    y=np.stack([(np.array(r['affine_rgb_to_ir'])@S).reshape(6)-identity for r in rows])
    initial=np.array([min(r['inliers'],128)/128/(r['median_inlier_residual']**2+.5**2)
                     *min(r['inlier_source_span'][0]/160,1)*min(r['inlier_source_span'][1]/120,1) for r in rows])
    initial/=initial.mean();weights=initial.copy();D=np.diff(np.eye(48),n=2,axis=0)
    anchors=np.array([[x,y,1.] for x in [-.6,0,.6] for y in [-.5,0,.5]])
    for _ in range(8):
        matrix=B.T@(weights[:,None]*B)+.001*len(rows)/48*(D.T@D)+1e-8*np.eye(48)
        coef=np.linalg.solve(matrix,B.T@(weights[:,None]*y))
        err=(B@coef-y).reshape(-1,2,3)@anchors.T
        err=np.sqrt(np.square(err).sum(1).mean(1))
        weights=initial*np.minimum(1.,2.5/np.maximum(err,1e-8))
    return (basis(np.array(query_ids)/735)@coef+identity).reshape(-1,2,3)@Sinv


def fit_affine(x,y):
    A=np.c_[(x-[148.,108.])/[148.,108.],np.ones(len(x))]
    w=np.ones(len(x))
    for _ in range(20):
        beta=np.linalg.lstsq(A*np.sqrt(w[:,None]),y*np.sqrt(w[:,None]),rcond=None)[0]
        err=np.linalg.norm(A@beta-y,axis=1)
        w=np.minimum(1.,1.5/np.maximum(err,1e-8))
    return beta


def project(parameters,xyz,intrinsics,adjust):
    fx,fy,cx,cy=intrinsics
    if adjust:
        fx*=np.exp(parameters[6]);fy*=np.exp(parameters[7]);cx+=parameters[8];cy+=parameters[9]
    K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    p,jac=cv2.projectPoints(np.ascontiguousarray(xyz),parameters[:3],parameters[3:6],K,None)
    jac=jac[:,:10 if adjust else 6].copy()
    if adjust:
        jac[:,6]*=fx;jac[:,7]*=fy
    return p[:,0],jac


def fit_rigid(xyz,ir,intrinsics,adjust):
    p0=np.zeros(10 if adjust else 6)
    bounds=np.array([.25]*3+[.5]*3+([.35,.35,60,60] if adjust else []))
    def residual(p):
        return (project(p,xyz,intrinsics,adjust)[0]-ir).reshape(-1)
    def jacobian(p):
        return project(p,xyz,intrinsics,adjust)[1]
    fit=least_squares(residual,p0,jac=jacobian,bounds=(-bounds,bounds),loss='soft_l1',f_scale=1.5,
                      x_scale='jac',max_nfev=250,ftol=1e-9,xtol=1e-9,gtol=1e-8)
    singular=np.linalg.svd(fit.jac,compute_uv=False)
    return fit.x,dict(parameters=fit.x.tolist(),success=bool(fit.success),status=int(fit.status),
        message=fit.message,nfev=fit.nfev,optimality=float(fit.optimality),cost=float(fit.cost),
        bound_fraction=(np.abs(fit.x)/bounds).tolist(),weighted_jacobian_condition=float(singular[0]/max(singular[-1],1e-15)))


def score(rows,model,subset):
    part=[r for r in rows if r['check']==(subset=='check') and r['points']]
    errors=np.concatenate([np.array(r['errors'][model]) for r in part])
    return dict(frames=len(part),points=len(errors),median_pixel_error=float(np.median(errors)),
        mean_frame_median=float(np.mean([np.median(r['errors'][model]) for r in part])),
        p90_frame_median=float(np.quantile([np.median(r['errors'][model]) for r in part],.9)),
        p90_pixel_error=float(np.quantile(errors,.9)))


def main():
    cv2.setNumThreads(1);cv2.setRNGSeed(0)
    source=OUT/'thermal_stereo_depth_v1'
    protocol=json.loads((source/'protocol.json').read_text())
    assert protocol['status']=='complete' and not protocol['official_test_or_main_validation_pixels_used']
    record_list=json.loads((OUT/'registration_alltrain_v1/results.json').read_text())
    records={r['frame']:r for r in record_list}
    intrinsics=[protocol['camera_intrinsics'][k] for k in ['fl_x','fl_y','cx','cy']]
    unit=protocol['training_camera_extent']
    rows=[];parameters={}
    models=['constant_affine','time_spline_affine','rigid_fixed_intrinsics','rigid_adjusted_intrinsics','rigid_constant_depth']
    for rig in [0,1]:
        frame_rows=[r for r in protocol['frames'] if r['rig']==rig]
        fit_ids=[r['frame'] for r in frame_rows if not r['check']]
        query_ids=[r['frame'] for r in frame_rows]
        samples={i:np.load(source/f'{i:04d}.npz') for i in query_ids}
        def joined(key):
            return np.concatenate([samples[i][key][samples[i]['accepted']] for i in fit_ids])
        rgb,ir,xyz=joined('rgb'),joined('ir'),joined('xyz_camera')/unit
        beta=fit_affine(rgb,ir)
        affines=smooth_map(records,fit_ids,query_ids)
        rigid,rigid_info=fit_rigid(xyz,ir,intrinsics,False)
        adjusted,adjusted_info=fit_rigid(xyz,ir,intrinsics,True)
        constant_depth=float(np.median(xyz[:,2]))
        plane=xyz/xyz[:,2:3]*constant_depth
        constant,constant_info=fit_rigid(plane,ir,intrinsics,True)
        # Audit the analytic projection Jacobian away from visibility boundaries.
        test=xyz[:20];_,jac=project(adjusted,test,intrinsics,True)
        numeric=[]
        for col in range(10):
            eps=1e-6;delta=np.zeros(10);delta[col]=eps
            numeric.append(((project(adjusted+delta,test,intrinsics,True)[0]-project(adjusted-delta,test,intrinsics,True)[0])/(2*eps)).reshape(-1))
        fd=float(np.max(np.abs(jac-np.stack(numeric,axis=1))))
        assert fd<1e-4,fd
        parameters[rig]=dict(rigid=rigid_info,adjusted=adjusted_info,constant_depth=constant_info,
            constant_depth_scene_units=constant_depth*unit,projection_jacobian_max_absolute_error=fd,affine_beta=beta.tolist())
        for n,row in enumerate(frame_rows):
            i=row['frame'];z=samples[i];valid=z['accepted'];a=z['rgb'][valid];b=z['ir'][valid];x=z['xyz_camera'][valid]/unit
            predictions={}
            if len(x):
                predictions['constant_affine']=np.c_[(a-[148.,108.])/[148.,108.],np.ones(len(a))]@beta
                predictions['time_spline_affine']=a@affines[n,:,:2].T+affines[n,:,2]
                predictions['rigid_fixed_intrinsics']=project(rigid,x,intrinsics,False)[0]
                predictions['rigid_adjusted_intrinsics']=project(adjusted,x,intrinsics,True)[0]
                predictions['rigid_constant_depth']=project(constant,x/x[:,2:3]*constant_depth,intrinsics,True)[0]
            errors={name:np.linalg.norm(predictions[name]-b,axis=1).tolist() if len(x) else [] for name in models}
            rows.append(dict(frame=i,rig=rig,check=row['check'],points=len(x),errors=errors))
        print(json.dumps(dict(rig=rig,fit_points=len(rgb),rigid_nfev=rigid_info['nfev'],adjusted_nfev=adjusted_info['nfev'],jacobian_error=fd)),flush=True)
    summary={name:{subset:score(rows,name,subset) for subset in ['fit','check']} for name in models}
    result=dict(official_test_or_main_validation_images_used=False,
        calibration_check='Optimization frames with source time index %64<8; 96 reconstruction-validation frames remain excluded.',
        protocol='Same quality-filtered correspondences are scored for every model. Constant affine and rigid models fit the other optimization points with 1.5px robust residual scale. The existing 48-knot affine-time model is refit only on noncheck frame matches with its already fixed .001 curvature penalty. Its upstream per-frame affine fits use their original matches; scoring uses the common depth-filtered subset.',
        geometry='X_IR = R(rig) X_RGB + t(rig); projection uses supplied rectified RGB intrinsics or fitted positive fx/fy and cx/cy. One fixed SE3 per rig. Rigid-constant-depth control keeps identical camera model/fit but removes the rendered depth variation.',
        parameter_units='Camera-space XYZ and translation use training camera extent as unit. Rotation uses radians; intrinsics parameters are log focal ratios and principal-point shifts in pixels.',
        bounds='Each rotation-vector component +/- .25rad, each translation component +/- .5 extent; adjusted log focal ratios +/- .35 and principal shifts +/-60px. These are broad diagnostic bounds, not measured calibration priors.',
        limitations='RoMa correspondences and RGB-model depth are not independently measured ground truth. The check is within the optimization set and assesses sensor mapping, not held-out reconstruction. Fixed extrinsics may not explain timing offsets, rolling shutter, incorrect original intrinsics/distortion, model-depth ambiguity or changing rigs. Correlated correspondences are not independent repeated experiments.',
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),source/'protocol.json',OUT/'registration_alltrain_v1/results.json']},
        parameters=parameters,summary=summary,frames=rows)
    (OUT/'thermal_stereo_diagnostic.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
