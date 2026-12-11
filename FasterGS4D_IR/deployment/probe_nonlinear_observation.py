"""CPU-only nested held-match comparison of affine and spatial observation maps."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from scipy import sparse
from scipy.interpolate import BSpline
from scipy.sparse.linalg import spsolve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/thermal_v2/nonlinear_observation_probe'
SOURCE=ROOT/'reports/thermal_v2/registration_alltrain_v1'
S=np.array([[148.,0,148.],[0,108.,108.],[0,0,1.]])
SI=np.linalg.inv(S)


def knots(k):
    return np.r_[np.zeros(4),np.linspace(0,1,k-2)[1:-1],np.ones(4)]


def basis(values,k=48):
    return BSpline.design_matrix(np.asarray(values),knots(k),3).toarray()


def robust_frame_affine(rgb,ir,confidence):
    A=np.c_[(rgb-[148.,108.])/[148.,108.],np.ones(len(rgb))]
    initial=confidence/confidence.mean();weights=initial.copy()
    for _ in range(8):
        C,_,rank,_=np.linalg.lstsq(A*np.sqrt(weights[:,None]),ir*np.sqrt(weights[:,None]),rcond=None)
        assert rank==3
        errors=np.linalg.norm(A@C-ir,axis=1)
        weights=initial*np.minimum(1.,2.5/np.maximum(errors,1e-8))
    span=np.ptp(rgb,axis=0)
    quality=min(len(rgb),128)/128/(np.median(errors)**2+.5**2)*min(span[0]/160,1)*min(span[1]/120,1)
    return C.T.reshape(6),quality


def fit_affine_time(rows,use_spatial_split):
    beta=[];quality=[]
    for r in rows:
        if use_spatial_split:
            select=r['fit_spatial']
            b,w=robust_frame_affine(r['rgb'][select],r['ir'][select],r['confidence'][select])
        else:
            b,w=r['original_beta'],r['original_weight']
        beta.append(b);quality.append(w)
    identity=S[:2].reshape(6)
    B=basis([r['time'] for r in rows]);y=np.stack(beta)-identity
    initial=np.array(quality);initial/=initial.mean();weights=initial.copy()
    D=np.diff(np.eye(48),n=2,axis=0)
    anchors=np.array([[x,y,1.] for x in [-.6,0,.6] for y in [-.5,0,.5]])
    for _ in range(8):
        C=np.linalg.solve(B.T@(weights[:,None]*B)+.001*len(rows)/48*(D.T@D)+1e-8*np.eye(48),B.T@(weights[:,None]*y))
        error=(B@C-y).reshape(-1,2,3)@anchors.T
        error=np.sqrt(np.square(error).sum(1).mean(1))
        weights=initial*np.minimum(1.,2.5/np.maximum(error,1e-8))
    return C


def backward_affines(C,times):
    forward=(basis(times)@C+S[:2].reshape(6)).reshape(-1,2,3)@SI
    return np.stack([cv2.invertAffineTransform(a) for a in forward])


def flatten(rows,subset):
    arrays=[];frame_ids=[];times=[];weights=[]
    for r in rows:
        choose=np.ones(len(r['rgb']),bool) if subset=='time' else (r['fit_spatial'] if subset=='fit' else ~r['fit_spatial'])
        if not choose.any():continue
        arrays.append(np.c_[r['ir'][choose],r['rgb'][choose]])
        frame_ids.extend([r['frame']]*int(choose.sum()));times.extend([r['time']]*int(choose.sum()))
        w=r['confidence'][choose];weights.extend(w/w.sum()/len(rows))
    a=np.concatenate(arrays)
    return dict(ir=a[:,:2],rgb=a[:,2:],frame=np.array(frame_ids),time=np.array(times),weight=np.array(weights))


def affine_prediction(C,data):
    unique,inverse=np.unique(data['time'],return_inverse=True)
    a=backward_affines(C,unique)[inverse]
    return np.einsum('nij,nj->ni',a[:,:,:2],data['ir'])+a[:,:,2]


def spatial_basis(xy,k):
    if k==0:
        return np.c_[np.ones(len(xy)),(xy[:,0]-148)/148,(xy[:,1]-108)/108]
    bx=basis(xy[:,0]/296,k);by=basis(xy[:,1]/216,k)
    return np.einsum('ni,nj->nij',by,bx).reshape(len(xy),k*k)


def design(data,k):
    bt=BSpline.design_matrix(data['time'],knots(48),3).tocsr()
    assert len(bt.data)==len(data['time'])*4
    sp=spatial_basis(data['ir'],k);q=sp.shape[1]
    index=(bt.indices.reshape(-1,4)[:,:,None]*q+np.arange(q)).reshape(-1)
    values=(bt.data.reshape(-1,4)[:,:,None]*sp[:,None,:]).reshape(-1)
    A=sparse.csr_matrix((values,index,np.arange(len(sp)+1)*4*q),shape=(len(sp),48*q))
    A.eliminate_zeros()
    if k:assert np.max(np.abs(np.asarray(A.sum(axis=1)).ravel()-1))<1e-12
    return A


def penalty(k,space,time):
    q=3 if k==0 else k*k
    dt=sparse.kron(sparse.csr_matrix(np.diff(np.eye(48),n=2,axis=0)),sparse.eye(q),format='csr')
    P=.001/(48*q)*sparse.eye(48*q,format='csr')+time/dt.shape[0]*(dt.T@dt)
    if k:
        dx=sparse.kron(sparse.eye(48*k),sparse.csr_matrix(np.diff(np.eye(k),n=2,axis=0)),format='csr')
        dy=sparse.kron(sparse.kron(sparse.eye(48),sparse.csr_matrix(np.diff(np.eye(k),n=2,axis=0))),sparse.eye(k),format='csr')
        P=P+space/dx.shape[0]*(dx.T@dx)+space/dy.shape[0]*(dy.T@dy)
    return P.tocsr()


def fit_residual(A,residual,initial,k,space,time):
    P=penalty(k,space,time);weights=initial.copy()
    for _ in range(6):
        At=A.T.multiply(weights)
        C=spsolve((At@A+P).tocsc(),At@residual)
        assert np.isfinite(C).all()
        error=np.linalg.norm(A@C-residual,axis=1)
        weights=initial*np.minimum(1.,1.5/np.maximum(error,1e-8))
    return C


def scored(data,prediction):
    errors=np.linalg.norm(prediction-data['rgb'],axis=1)
    per_frame=[]
    for frame in np.unique(data['frame']):
        e=errors[data['frame']==frame]
        per_frame.append(dict(frame=int(frame),points=len(e),median=float(np.median(e)),mean=float(e.mean()),p90=float(np.quantile(e,.9))))
    return dict(points=len(errors),frames=len(per_frame),median_pixel_error=float(np.median(errors)),
        mean_frame_median=float(np.mean([r['median'] for r in per_frame])),p90_pixel_error=float(np.quantile(errors,.9)),per_frame=per_frame)


def warp_audit(base,C,k):
    xy=np.array([[x,y] for y in np.linspace(40.5,175.5,16) for x in np.linspace(48.5,247.5,20)])
    sp=spatial_basis(xy,k)
    eps=1e-3
    sx=(spatial_basis(xy+[eps,0],k)-spatial_basis(xy-[eps,0],k))/(2*eps)
    sy=(spatial_basis(xy+[0,eps],k)-spatial_basis(xy-[0,eps],k))/(2*eps)
    times=np.arange(736)/735;aff=backward_affines(base,times)
    coef=(basis(times)@C.reshape(48,-1)).reshape(736,sp.shape[1],2)
    delta=np.einsum('nq,tqc->tnc',sp,coef)
    mapped=np.einsum('tij,nj->tni',aff[:,:,:2],xy)+aff[:,None,:,2]+delta
    dx=np.einsum('nq,tqc->tnc',sx,coef)+aff[:,None,:,0]
    dy=np.einsum('nq,tqc->tnc',sy,coef)+aff[:,None,:,1]
    determinant=dx[:,:,0]*dy[:,:,1]-dy[:,:,0]*dx[:,:,1]
    if k:
        grid=coef.reshape(736,k,k,2);z=knots(k)
        denom=np.array([z[i+4]-z[i+1] for i in range(k-1)])
        ddx=3*np.diff(grid,axis=2)/denom[None,None,:,None]/296
        ddy=3*np.diff(grid,axis=1)/denom[None,:,None,None]/216
        ax=np.max(np.abs(ddx),axis=(1,2));ay=np.max(np.abs(ddy),axis=(1,2))
    else:
        ax=np.abs(coef[:,1,:])/148;ay=np.abs(coef[:,2,:])/108
    upper=np.sqrt((ax*ax+ay*ay).sum(1))
    base_min=np.linalg.svd(aff[:,:,:2],compute_uv=False)[:,-1]
    return dict(sampled_times=736,sampled_crop_points_per_time=len(xy),sampled_min_jacobian_det=float(determinant.min()),
        sampled_fraction_outside_rgb=float(np.any((mapped<[.5,.5])|(mapped>[295.5,215.5]),axis=2).mean()),
        sampled_max_residual_px=float(np.linalg.norm(delta,axis=2).max()),
        sufficient_global_nonsingularity_margin=float(np.min(base_min-upper)),
        sufficient_global_nonsingularity_pass=bool(np.all(base_min>upper)),
        scope='Sampled crop coverage is not full-resolution certification. Positive sufficient margin bounds residual derivative Frobenius norm by base minimum singular value on the whole image domain at all 736 sampled timestamps; it does not certify the continuous interval between timestamps.')


def basis_audit():
    rng=np.random.default_rng(611)
    data=dict(ir=rng.uniform([.5,.5],[295.5,215.5],size=(53,2)),time=rng.uniform(0,1,53))
    gt=3*data['time']+2*(data['ir'][:,0]-148)/148-(data['ir'][:,1]-108)/108
    z=knots(48);t=np.array([z[i+1:i+4].mean() for i in range(48)])
    errors={}
    for k in [0,4,6]:
        if not k:
            C=np.stack([3*t,np.full(48,2.),np.full(48,-1.)],axis=1).reshape(-1)
        else:
            z=knots(k);g=np.array([z[i+1:i+4].mean() for i in range(k)])
            C=(3*t[:,None,None]+4*g[None,None,:]-2*g[None,:,None]-1).reshape(-1)
        error=float(np.max(np.abs(design(data,k)@C-gt)))
        assert error<1e-10,(k,error)
        errors[str(k)]=error
    return errors


def main():
    OUT.mkdir(exist_ok=False);cv2.setNumThreads(1)
    basis_errors=basis_audit()
    calibration=json.loads((ROOT/'reports/thermal_v2/observation_calibration.json').read_text())
    allowed=set(json.loads((SOURCE/'protocol.json').read_text())['allowed_indices'])
    assert len(allowed)==640 and not calibration['main_validation_or_test_images_used']
    metadata=json.loads((ROOT/'dataset/dtg_prepared/HairDryerDark/transforms_train.json').read_text())['frames']
    records={r['frame']:r for r in json.loads((SOURCE/'results.json').read_text())}
    rows=[];input_hashes={};dropped=[]
    for i in calibration['trusted_frames']:
        assert i in allowed and not 24<=i%64<32
        path=SOURCE/f'{i:04d}.npz';a=np.load(path);m=a['inliers']
        rgb=a['rgb'][m].astype(np.float64);ir=a['ir'][m].astype(np.float64);confidence=a['confidence'][m].astype(np.float64)
        spatial=((np.floor(ir[:,0]/24)+2*np.floor(ir[:,1]/24)).astype(np.int32)%4)!=0
        if i%64>=8 and spatial.sum()<15:
            dropped.append(i);continue
        r=records[i];span=r['inlier_source_span']
        rows.append(dict(frame=i,time=metadata[i]['time'],rig=int('_right_' in metadata[i]['file_path']),check=i%64<8,
            rgb=rgb,ir=ir,confidence=confidence,fit_spatial=spatial,
            original_beta=(np.array(r['affine_rgb_to_ir'])@S).reshape(6),
            original_weight=min(r['inliers'],128)/128/(r['median_inlier_residual']**2+.5**2)*min(span[0]/160,1)*min(span[1]/120,1)))
        input_hashes[str(i)]=hashlib.sha256(path.read_bytes()).hexdigest()
    models={'original_affine':{},'spatial_refit_affine':{}};coefficients={};bases={}
    specifications=[(0,0,t) for t in [.01,.1,1.]]+[(k,s,t) for k in [4,6] for s in [.01,.1,1.] for t in [.01,.1,1.]]
    for k,space,time in specifications:models[f'k{k}_s{space:g}_t{time:g}']={}
    for rig in [0,1]:
        rr=[r for r in rows if r['rig']==rig];fit_rows=[r for r in rr if not r['check']];time_rows=[r for r in rr if r['check']]
        data={s:flatten(time_rows if s=='time' else fit_rows,s) for s in ['fit','time','spatial']}
        original=fit_affine_time(fit_rows,False);base=fit_affine_time(fit_rows,True);bases[rig]=base
        coefficients[f'rig{rig}_original_affine']=original;coefficients[f'rig{rig}_spatial_refit_affine']=base
        predictions={s:affine_prediction(base,d) for s,d in data.items()}
        models['original_affine'][rig]={'time':scored(data['time'],affine_prediction(original,data['time']))}
        models['spatial_refit_affine'][rig]={s:scored(data[s],predictions[s]) for s in ['time','spatial']}
        for k in [0,4,6]:
            matrices={s:design(d,k) for s,d in data.items()}
            for kk,space,time in specifications:
                if kk!=k:continue
                name=f'k{k}_s{space:g}_t{time:g}'
                C=fit_residual(matrices['fit'],data['fit']['rgb']-predictions['fit'],data['fit']['weight'],k,space,time)
                coefficients[f'rig{rig}_{name}']=C
                models[name][rig]={s:scored(data[s],predictions[s]+matrices[s]@C) for s in ['time','spatial']}
                models[name][rig]['warp_audit']=warp_audit(base,C,k)
                print(json.dumps(dict(rig=rig,model=name,held_time=models[name][rig]['time']['mean_frame_median'],held_space=models[name][rig]['spatial']['mean_frame_median'])),flush=True)
            del matrices
    def summary(name,subset):
        frame_rows=sum([models[name][rig][subset]['per_frame'] for rig in [0,1]],[])
        return dict(frames=len(frame_rows),points=sum(r['points'] for r in frame_rows),
            mean_frame_median=float(np.mean([r['median'] for r in frame_rows])),
            p90_frame_median=float(np.quantile([r['median'] for r in frame_rows],.9)))
    summaries={name:{s:summary(name,s) for s in (['time'] if name=='original_affine' else ['time','spatial'])} for name in models}
    affine_names=['spatial_refit_affine']+[n for n in models if n.startswith('k0_')]
    nonlinear_names=[n for n in models if n.startswith(('k4_','k6_'))]
    best_affine=min(affine_names,key=lambda n:summaries[n]['time']['mean_frame_median'])
    best_nonlinear=min(nonlinear_names,key=lambda n:summaries[n]['time']['mean_frame_median'])
    reductions={s:100*(1-summaries[best_nonlinear][s]['mean_frame_median']/summaries[best_affine][s]['mean_frame_median']) for s in ['time','spatial']}
    screen=all(v>=10 for v in reductions.values())
    result=dict(official_test_or_main_validation_images_used=False,training_operator_modified=False,
        accepted_source_frames=len(rows),dropped_spatial_support_frames=dropped,
        split='Held times: optimization index %64<8. Held space at other times: (floor(IR_x/24)+2*floor(IR_y/24))%4==0.',
        units='Backward mapping error in RGB pixels; RoMa edge-coordinate convention retained.',
        inherited_selection='The original trusted-frame and affine-inlier gates used all matches before this nested split. This is conditional validation against a learned matcher, not independently calibrated correspondences.',
        objective='Frame-balanced, confidence-weighted residual fit with 1.5px Huber IRLS (6 steps); .001 mean-square coefficient prior and normalized squared second coefficient differences. Fixed 21 candidates.',
        analytic_affine_basis_reproduction_max_errors=basis_errors,
        best_affine_control=best_affine,best_nonlinear_candidate=best_nonlinear,
        mean_frame_median_reduction_percent=reductions,correspondence_screen_passed=screen,
        next_step='No automatic adoption. A screened candidate requires all-optimization refit, full-resolution warp checks and a separate reconstruction experiment after the current frozen pairs finish.',
        summaries=summaries,models=models,input_match_sha256=input_hashes,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'reports/thermal_v2/nonlinear_observation_design.md',ROOT/'reports/thermal_v2/observation_calibration.json',SOURCE/'protocol.json',SOURCE/'results.json']})
    np.savez_compressed(OUT/'candidate_coefficients.npz',**coefficients)
    (OUT/'result.json').write_text(json.dumps(result,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for prefix,color,label in [('k0_','#777','Affine residual'),('k4_','#009c91','4x4 spatial'),('k6_','#db8b2e','6x6 spatial')]:
        selected=[n for n in models if n.startswith(prefix)]
        axes[0].scatter([summaries[n]['time']['mean_frame_median'] for n in selected],[summaries[n]['spatial']['mean_frame_median'] for n in selected],c=color,label=label,s=36)
    control=summaries['spatial_refit_affine'];axes[0].scatter(control['time']['mean_frame_median'],control['spatial']['mean_frame_median'],marker='*',s=130,c='#25314f',label='Refit affine')
    for name,color,label in [(best_affine,'#25314f','Best affine control'),(best_nonlinear,'#009c91','Best spatial candidate')]:
        points=sorted(sum([models[name][rig]['time']['per_frame'] for rig in [0,1]],[]),key=lambda r:r['frame'])
        axes[1].plot([r['frame'] for r in points],[r['median'] for r in points],color=color,label=label,lw=1)
    axes[0].set_xlabel('Held-time mean frame-median error (pixels)');axes[0].set_ylabel('Held-space mean frame-median error (pixels)')
    axes[1].set_xlabel('Held optimization time');axes[1].set_ylabel('Median backward-map error (pixels)')
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=8,frameon=False)
    fig.suptitle('Observation-map structure: internal optimization correspondences only',fontsize=11)
    fig.savefig(OUT/'comparison.png',dpi=160);fig.savefig(OUT/'comparison.svg')
    print(json.dumps({k:result[k] for k in ['best_affine_control','best_nonlinear_candidate','mean_frame_median_reduction_percent','correspondence_screen_passed']},indent=2))


if __name__=='__main__':
    main()
