"""Train-only RGB/IR matching diagnostic; never auto-apply proposed registration."""
import json
import argparse
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
vendor = ROOT/'experiments/f1m/match_dependencies'
sys.path.insert(0,str(vendor/'RoMa'))
from romatch import roma_outdoor

parser = argparse.ArgumentParser()
parser.add_argument('--variant',choices=['native','gray','inverse','ensemble'],default='native')
parser.add_argument('--resolution',type=int,default=280)
parser.add_argument('--frames',type=int,nargs='+',default=[0,1,200,201,400,401,700,701])
parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
parser.add_argument('--all-train',action='store_true')
parser.add_argument('--tag')
args = parser.parse_args()

torch.set_num_threads(4)
torch.set_float32_matmul_precision('highest')
torch.manual_seed(0)
np.random.seed(0)
cv2.setRNGSeed(0)
model = roma_outdoor(device=args.device,amp_dtype=torch.float32 if args.device=='cpu' else torch.float16,coarse_res=args.resolution,upsample_preds=False,
                     use_custom_corr=False,
                     weights=torch.load(vendor/'assets/roma_outdoor.pth',map_location='cpu',weights_only=True),
                     dinov2_weights=torch.load(vendor/'assets/dinov2_vitl14_pretrain.pth',map_location='cpu',weights_only=True))
frames = json.loads((ROOT/'dataset/dtg_prepared/HairDryerDark/transforms_train.json').read_text())['frames']
allowed = set(json.loads((ROOT/'reports/thermal_v2/round3_prefix500_s0/protocol.json').read_text())['training_indices'])
out = ROOT/'reports/thermal_v2'/(f'registration_{args.tag}' if args.tag else f'registration_probe_{args.variant}_{args.resolution}')
out.mkdir(exist_ok=True)
(out/'protocol.json').write_text(json.dumps(dict(arguments=vars(args),allowed_indices=sorted(allowed),official_test_used=False),indent=2))
results = []
for idx in sorted(allowed) if args.all_train else args.frames:
    assert idx in allowed
    start = time.monotonic()
    frame = frames[idx]
    rgb = cv2.imread(str(ROOT/'dataset/dtg_prepared/HairDryerDark'/f"{frame['file_path']}.png"))[:,:,::-1]
    name = Path(frame['file_path']).name.replace('_rgb_','_thermal_')
    thermal_root = ROOT/'dataset/dtg/HairDryerDark/thermal'
    cam = json.loads((thermal_root/'camera'/f'{name}.json').read_text())
    f = cam['focal_length']/2
    cx,cy = np.array(cam['principal_point'])/2
    K = np.array([[f,cam['skew']/2,cx],[0,f*cam['pixel_aspect_ratio'],cy],[0,0,1.]])
    k1,k2,k3 = cam['radial_distortion']
    ir = cv2.imread(str(thermal_root/'images/2x'/f'{name}.png'))
    ir = cv2.undistort(ir,K,np.array([k1,k2,*cam['tangential_distortion'],k3]))[12:-12,12:-12,::-1].copy()
    rgb_gamma = np.uint8(np.round(255*(rgb/255)**.55))
    match_parts,confidence_parts = [],[]
    variants = ['gray','inverse'] if args.variant == 'ensemble' else [args.variant]
    for variant in variants:
        ir_matching = ir
        if variant != 'native':
            gray = cv2.cvtColor(ir,cv2.COLOR_RGB2GRAY)
            gray = cv2.createCLAHE(clipLimit=3.,tileGridSize=(8,8)).apply(gray)
            if variant == 'inverse':
                gray = 255-gray
            ir_matching = np.repeat(gray[:,:,None],3,axis=2)
        with torch.inference_mode():
            warp,certainty = model.match(Image.fromarray(rgb_gamma),Image.fromarray(ir_matching),device=args.device)
        match_parts.append(warp.reshape(-1,4).cpu().numpy())
        confidence_parts.append(certainty.reshape(-1).cpu().numpy())
    matches = np.concatenate(match_parts)
    confidence = np.concatenate(confidence_parts)
    a = (matches[:,:2]+1)*np.array([296,216])/2
    b = (matches[:,2:]+1)*np.array([296,216])/2
    valid = (confidence>.5) & (np.abs(matches)<.97).all(1)
    valid &= (a[:,0]>25)&(a[:,0]<270)&(a[:,1]>10)&(a[:,1]<205)
    # Keep one maximum-confidence observation per 8x8 RGB cell.
    candidates = np.flatnonzero(valid)
    ordered = candidates[np.argsort(-confidence[candidates])]
    picked,seen = [],set()
    for j in ordered:
        cell = tuple((a[j]/8).astype(int))
        if cell not in seen:
            picked.append(j); seen.add(cell)
    picked = np.array(picked,dtype=int)
    aa,bb = a[picked].astype(np.float32),b[picked].astype(np.float32)
    matrix,inliers = (None,None)
    if len(aa)>=8:
        matrix,inliers = cv2.estimateAffine2D(aa,bb,method=cv2.RANSAC,ransacReprojThreshold=3,maxIters=5000,confidence=.999,refineIters=10)
    accepted = np.zeros(len(aa),bool) if inliers is None else inliers[:,0].astype(bool)
    record = dict(frame=idx,high_confidence_pixels=int(valid.sum()),spatial_cells=len(picked),inliers=int(accepted.sum()),
                  preprocessing=args.variant,resolution=args.resolution,
                  affine_rgb_to_ir=None if matrix is None else matrix.tolist(),
                  median_confidence=float(np.median(confidence[picked])) if len(picked) else None,
                  elapsed=time.monotonic()-start,
                  automatic_acceptance=False,note='Requires visual/independent geometric validation; RGB-domain matcher is not assumed valid on IR.')
    if matrix is not None:
        record['affine_singular_values'] = np.linalg.svd(matrix[:,:2],compute_uv=False).tolist()
        record['inlier_source_span'] = np.ptp(aa[accepted],axis=0).tolist()
        record['inlier_target_span'] = np.ptp(bb[accepted],axis=0).tolist()
        record['median_correspondence_translation'] = np.median(bb[accepted]-aa[accepted],axis=0).tolist()
        residual = np.linalg.norm(aa[accepted]@matrix[:,:2].T+matrix[:,2]-bb[accepted],axis=1)
        record['median_inlier_residual'] = float(np.median(residual))
    np.savez_compressed(out/f'{idx:04d}.npz',rgb=aa,ir=bb,confidence=confidence[picked],inliers=accepted)
    # Inspect original pairs, tentative correspondences and inverse-warped overlay.
    pair = np.hstack([rgb_gamma,ir])
    for i in np.flatnonzero(accepted)[::max(1,int(accepted.sum())//45)]:
        p1 = tuple(np.rint(aa[i]).astype(int)); p2 = tuple(np.rint(bb[i]+[296,0]).astype(int))
        cv2.circle(pair,p1,2,(60,240,80),-1); cv2.circle(pair,p2,2,(60,240,80),-1)
        cv2.line(pair,p1,p2,(60,240,80),1)
    original = np.hstack([rgb_gamma,ir])
    if matrix is not None:
        aligned = cv2.warpAffine(ir,matrix,(296,216),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
        overlay = np.uint8(.5*rgb_gamma+.5*aligned)
    else:
        aligned,overlay = ir.copy(),rgb_gamma.copy()
    panel = np.vstack([original,pair,np.hstack([aligned,overlay])])
    if not args.all_train or idx in [0,1,100,200,201,300,400,401,500,608,700,701]:
        Image.fromarray(panel).save(out/f'{idx:04d}.jpg',quality=94)
    results.append(record)
    (out/'results.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(record),flush=True)
