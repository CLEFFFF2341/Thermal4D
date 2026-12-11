"""Cross-validate a smooth time-varying RGB-to-IR observation map on train correspondences.

The check split is inside the 640 optimization views. The 96 reconstruction
validation images and official test images supply no matching/fitting targets.
"""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.interpolate import BSpline
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/thermal_v2'
source = OUT/'registration_alltrain_v1'
records = json.loads((source/'results.json').read_text())
allowed = set(json.loads((source/'protocol.json').read_text())['allowed_indices'])
assert {r['frame'] for r in records} == allowed and len(records)==len(allowed)==640
frames = json.loads((ROOT/'dataset/dtg_prepared/HairDryerDark/transforms_train.json').read_text())['frames']
S = np.array([[148.,0,148.],[0,108.,108.],[0,0,1.]])
Sinv = np.linalg.inv(S)
identity_beta = S[:2].reshape(6)
anchors = np.array([[x,y,1.] for x in [-.6,0,.6] for y in [-.5,0,.5]])
trusted,rejected = [],[]
for row in records:
    M = row['affine_rgb_to_ir']
    good = M is not None and row['inliers']>=20
    if good:
        M = np.array(M)
        singular = np.array(row['affine_singular_values'])
        span = np.array(row['inlier_source_span'])
        good = singular.min()>=.8 and singular.max()<=1.25 and np.linalg.det(M[:,:2])>0
        good &= span[0]>=80 and span[1]>=45 and row['median_inlier_residual']<=1.6
    if not good:
        rejected.append(row['frame']); continue
    i = row['frame']
    data = np.load(source/f'{i:04d}.npz')
    mask = data['inliers']
    item = dict(frame=i,rig=int('_right_' in frames[i]['file_path']),time=frames[i]['time'],
                beta=(M@S).reshape(6),rgb=data['rgb'][mask],ir=data['ir'][mask],
                check=i%64<8,
                weight=min(row['inliers'],128)/128/(row['median_inlier_residual']**2+.5**2)
                       *min(span[0]/160,1)*min(span[1]/120,1))
    trusted.append(item)
assert len(trusted)>200

def basis(t,k):
    knots = np.r_[np.zeros(4),np.linspace(0,1,k-2)[1:-1],np.ones(4)]
    return BSpline.design_matrix(np.asarray(t),knots,3).toarray()

def fit(rows,k,regularization):
    B = basis([r['time'] for r in rows],k)
    y = np.stack([r['beta']-identity_beta for r in rows])
    initial = np.array([r['weight'] for r in rows]); initial /= initial.mean()
    weights = initial.copy()
    D = np.diff(np.eye(k),n=2,axis=0)
    for _ in range(8):
        matrix = B.T@(weights[:,None]*B)+regularization*len(rows)/k*(D.T@D)+1e-8*np.eye(k)
        coef = np.linalg.solve(matrix,B.T@(weights[:,None]*y))
        error = (B@coef-y).reshape(-1,2,3)@anchors.T
        error = np.sqrt(np.square(error).sum(1).mean(1))
        weights = initial*np.minimum(1.,2.5/np.maximum(error,1e-8))
    return coef

def predict(coef,rows,k):
    return basis([r['time'] for r in rows],k)@coef+identity_beta

def evaluate(rows,betas):
    medians,all_errors = [],[]
    for row,beta in zip(rows,betas):
        M = beta.reshape(2,3)@Sinv
        error = np.linalg.norm(row['rgb']@M[:,:2].T+M[:,2]-row['ir'],axis=1)
        medians.append(float(np.median(error))); all_errors.append(error)
    all_errors = np.concatenate(all_errors)
    return dict(frames=len(rows),points=len(all_errors),mean_frame_median=float(np.mean(medians)),
                median_pixel_error=float(np.median(all_errors)),p90_frame_median=float(np.quantile(medians,.9)))

checks = [r for r in trusted if r['check']]
assert len(checks)>40
rows_by_rig = {rig:[r for r in trusted if r['rig']==rig] for rig in [0,1]}
identity_score = evaluate(checks,np.repeat(identity_beta[None],len(checks),axis=0))
constant = {rig:np.average(np.stack([r['beta'] for r in rows if not r['check']]),axis=0,
                              weights=[r['weight'] for r in rows if not r['check']]) for rig,rows in rows_by_rig.items()}
constant_score = evaluate(checks,np.stack([constant[r['rig']] for r in checks]))
candidates = []
for k in [12,24,48]:
    for reg in [.001,.01,.1,1.,10.]:
        coefs = {rig:fit([r for r in rows if not r['check']],k,reg) for rig,rows in rows_by_rig.items()}
        pred = np.stack([predict(coefs[r['rig']],[r],k)[0] for r in checks])
        candidates.append(dict(basis_count=k,regularization=reg,score=evaluate(checks,pred)))
best = min(candidates,key=lambda c:c['score']['mean_frame_median'])
k,reg = best['basis_count'],best['regularization']
final = {rig:fit(rows,k,reg) for rig,rows in rows_by_rig.items()}
predicted = []
for i,frame in enumerate(frames):
    rig = int('_right_' in frame['file_path'])
    beta = basis([frame['time']],k)@final[rig]+identity_beta
    predicted.append(beta.reshape(2,3)@Sinv)
predicted = np.stack(predicted)

def crop_invalid(padx,pady):
    corners = np.array([[padx+.5,pady+.5],[295.5-padx,pady+.5],[padx+.5,215.5-pady],[295.5-padx,215.5-pady]])
    failed = []
    for i in allowed:
        inv = cv2.invertAffineTransform(predicted[i])
        p = corners@inv[:,:2].T+inv[:,2]
        if not ((p >= [.5,.5]).all() and (p <= [295.5,215.5]).all()):
            failed.append(i)
    return failed

default_invalid = crop_invalid(40,32)
safe_crops = [(x,y) for x in [40,48,56,64,72] for y in [32,40,48,56] if not crop_invalid(x,y)]
safe_crop = max(safe_crops,key=lambda v:(296-2*v[0])*(216-2*v[1])) if safe_crops else None
result = dict(source_directory=str(source.relative_to(ROOT)),
              matching_revision='77f8d68803526dcddfd9b7a46bc76125bdc25f15',
              main_validation_or_test_images_used=False,
              interpretation='Errors are against withheld train-only feature correspondences, not independently measured physical calibration.',
              quality_gates=dict(min_inliers=20,min_span=[80,45],singular_range=[.8,1.25],max_median_inlier_error=1.6),
              trusted_frames=[r['frame'] for r in trusted],rejected_frames=rejected,
              calibration_check_frames=[r['frame'] for r in checks],
              calibration_check_rule='time_index % 64 < 8 within the 640 optimization views',
              identity_check=identity_score,constant_per_rig_check=constant_score,candidates=candidates,selected=best,
              refit_on_all_trusted_optimization_frames=True,
              normalized_affine_spline_coefficients={str(rig):coef.tolist() for rig,coef in final.items()},
              rgb_to_ir_pixel_center_affines=predicted.tolist(),
              default_crop_invalid_frames=default_invalid,safe_crop_padding_xy=safe_crop,
              sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                      [Path(__file__),ROOT/'deployment/probe_thermal_registration.py',source/'results.json',source/'protocol.json']})
(OUT/'observation_calibration.json').write_text(json.dumps(result,indent=2))
fig,axes = plt.subplots(2,2,figsize=(10,6),layout='constrained')
for rig,rows in rows_by_rig.items():
    indices = [i for i,f in enumerate(frames) if int('_right_' in f['file_path'])==rig]
    center = np.array([148.,108.,1.])
    raw = np.stack([r['beta'].reshape(2,3)[:,2]-center[:2] for r in rows])
    line = predicted[indices]@center-center[:2]
    for axis in [0,1]:
        ax = axes[rig,axis]
        ax.scatter([r['frame'] for r in rows],raw[:,axis],s=5,alpha=.4,label='trusted per-frame match fit')
        ax.plot(indices,line[:,axis],color='#df7038',label='smooth observation map')
        ax.set_title(f"Rig {rig} / {'horizontal' if axis==0 else 'vertical'} center displacement")
        ax.set_xlabel('Time index'); ax.set_ylabel('Pixels'); ax.grid(alpha=.2)
axes[0,0].legend(fontsize=8)
fig.suptitle('RGB to IR registration estimated only from optimization views')
fig.savefig(OUT/'observation_calibration.png',dpi=180)
fig.savefig(OUT/'observation_calibration.svg')
print(json.dumps({key:result[key] for key in ['identity_check','constant_per_rig_check','selected','safe_crop_padding_xy']},indent=2))
print(json.dumps(dict(trusted=len(trusted),check_frames=len(checks),default_crop_invalid_frames=len(default_invalid))))
