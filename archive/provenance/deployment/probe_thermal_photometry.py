"""Train-only held-match test for framewise thermal photometric drift; no model edits."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/thermal_v2/thermal_photometry_probe'
THERMAL=ROOT/'dataset/dtg/HairDryerDark/thermal'
PREPARED=ROOT/'dataset/dtg_prepared/HairDryerDark'


def main():
    OUT.mkdir(exist_ok=False)
    cv2.setNumThreads(2);cv2.setRNGSeed(1737)
    frames=json.loads((PREPARED/'transforms_train.json').read_text())['frames']
    protocol=json.loads((ROOT/'reports/thermal_v2/round3_prefix500_s0/protocol.json').read_text())
    permitted=set(protocol['training_indices'])
    metadata=json.loads((THERMAL/'metadata.json').read_text())
    released_train=set(json.loads((THERMAL/'dataset.json').read_text())['train_ids'])
    cache={};image_records={}

    def read(i):
        assert i in permitted and not 24<=round(frames[i]['time']*735)%64<32
        if i in cache:
            return cache[i]
        name=Path(frames[i]['file_path']).name.replace('_rgb_','_thermal_')
        assert name in released_train
        path=THERMAL/'images/2x'/f'{name}.png'
        camera=json.loads((THERMAL/'camera'/f'{name}.json').read_text())
        f=camera['focal_length']/2;cx,cy=np.array(camera['principal_point'])/2
        K=np.array([[f,camera['skew']/2,cx],[0,f*camera['pixel_aspect_ratio'],cy],[0,0,1.]])
        k1,k2,k3=camera['radial_distortion']
        image=cv2.imread(str(path),cv2.IMREAD_COLOR)
        assert image is not None
        image=cv2.undistort(image,K,np.array([k1,k2,*camera['tangential_distortion'],k3]))[12:-12,12:-12,::-1]
        luminance=image.astype(np.float32)@np.array([.2126,.7152,.0722],np.float32)
        assert luminance.shape==(216,296)
        with Image.open(path) as png:
            image_records[i]=dict(name=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                mode=png.mode,size=list(png.size),png_metadata_keys=list(png.info),
                released_metadata=metadata[name],camera_metadata_keys=list(camera))
        cache[i]=luminance
        return luminance

    rows=[];matches={}
    for i in sorted(permitted):
        if i%32 not in (0,1):
            continue
        for gap in [2,8,16]:
            j=i+gap
            if j not in permitted:
                continue
            a,b=read(i),read(j)
            rig=int('_right_' in image_records[i]['name'])
            assert rig==int('_right_' in image_records[j]['name'])
            row=dict(source=i,target=j,gap=gap,rig=rig,accepted=False)
            mask=np.zeros(a.shape,np.uint8);mask[12:-12,12:-12]=255;mask[44:172,52:244]=0
            aa=cv2.equalizeHist(np.rint(a).astype(np.uint8));bb=cv2.equalizeHist(np.rint(b).astype(np.uint8))
            p=cv2.goodFeaturesToTrack(aa,500,.005,12,mask=mask)
            if p is None or len(p)<32:
                row['rejection']='too_few_border_corners';rows.append(row);continue
            q,s1,_=cv2.calcOpticalFlowPyrLK(aa,bb,p,None,winSize=(21,21),maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
            back,s2,_=cv2.calcOpticalFlowPyrLK(bb,aa,q,None,winSize=(21,21),maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
            p,q,back=p[:,0],q[:,0],back[:,0]
            keep=(s1[:,0]>0)&(s2[:,0]>0)&np.isfinite(q).all(1)&(np.linalg.norm(p-back,axis=1)<=.5)
            keep&=(q[:,0]>=6)&(q[:,0]<290)&(q[:,1]>=6)&(q[:,1]<210)
            p,q=p[keep],q[keep]
            row['fb_valid_points']=len(p)
            if len(p)<32:
                row['rejection']='too_few_fb_consistent_points';rows.append(row);continue
            H,inliers=cv2.findHomography(p,q,cv2.RANSAC,1.5)
            if H is None:
                row['rejection']='homography_failed';rows.append(row);continue
            p,q=p[inliers[:,0]>0],q[inliers[:,0]>0]
            records=[]
            for x,y in zip(p,q):
                patch_a=cv2.getRectSubPix(a,(9,9),tuple(map(float,x)))
                patch_b=cv2.getRectSubPix(b,(9,9),tuple(map(float,y)))
                if min(patch_a.std(),patch_b.std())<1.5:
                    continue
                na=patch_a-patch_a.mean();nb=patch_b-patch_b.mean()
                ncc=float((na*nb).sum()/max(np.linalg.norm(na)*np.linalg.norm(nb),1e-8))
                if ncc<.85:
                    continue
                records.append([*x,*y,float(patch_a[2:-2,2:-2].mean()),float(patch_b[2:-2,2:-2].mean()),ncc])
            record=np.asarray(records,np.float32).reshape(-1,7)
            row['photometric_invariant_matches']=len(record)
            if len(record)<24:
                row['rejection']='too_few_textured_high_ncc_matches';rows.append(row);continue
            fit=((record[:,0]//16+record[:,1]//16).astype(np.int32)%2)==0
            row.update(fit_points=int(fit.sum()),check_points=int((~fit).sum()))
            if min(fit.sum(),(~fit).sum())<12:
                row['rejection']='insufficient_disjoint_spatial_support';rows.append(row);continue
            x,y=record[:,4].astype(np.float64)/255,record[:,5].astype(np.float64)/255
            spread=float(np.std(x[fit])*255);row['fit_luminance_std_8bit']=spread
            if spread<4:
                row['rejection']='insufficient_luminance_range_for_gain';rows.append(row);continue
            result=least_squares(lambda z:z[0]*x[fit]+z[1]-y[fit],np.array([1.,0.]),
                bounds=([.25,-.5],[4.,.5]),loss='huber',f_scale=2/255,diff_step=1e-3)
            gain,offset=map(float,result.x)
            offset_only=float(np.median(y[fit]-x[fit]))
            check=~fit
            identity_error=np.abs(x[check]-y[check])*255
            offset_error=np.abs(x[check]+offset_only-y[check])*255
            affine_error=np.abs(gain*x[check]+offset-y[check])*255
            row.update(accepted=True,gain=gain,offset_8bit=offset*255,
                offset_only_8bit=offset_only*255,identity_check_mae=float(identity_error.mean()),
                offset_check_mae=float(offset_error.mean()),affine_check_mae=float(affine_error.mean()),
                check_reduction_percent=float(100*(1-affine_error.mean()/max(identity_error.mean(),1e-8))),
                bound_hit=bool(abs(gain-.25)<1e-3 or abs(gain-4)<1e-3 or abs(abs(offset)-.5)<1e-3))
            matches[f'{i:04d}_{j:04d}']=np.c_[record,fit.astype(np.float32)]
            rows.append(row)

    accepted=[r for r in rows if r['accepted']]
    groups={}
    for rig in [0,1]:
        for gap in [2,8,16]:
            selected=[r for r in rows if r['rig']==rig and r['gap']==gap]
            valid=[r for r in selected if r['accepted']]
            group=dict(attempted_pairs=len(selected),accepted_pairs=len(valid))
            if valid:
                weights=np.array([r['check_points'] for r in valid])
                for key in ['identity_check_mae','offset_check_mae','affine_check_mae']:
                    group[key]=float(np.average([r[key] for r in valid],weights=weights))
                group['affine_pooled_reduction_percent']=100*(1-group['affine_check_mae']/group['identity_check_mae'])
                group['median_absolute_gain_change']=float(np.median([abs(r['gain']-1) for r in valid]))
                group['median_absolute_offset_8bit']=float(np.median([abs(r['offset_8bit']) for r in valid]))
            groups[f'rig{rig}_gap{gap}']=group
    result=dict(official_test_used=False,main_validation_used=False,optimization_images_read=len(cache),
        attempted_pairs=len(rows),accepted_pairs=len(accepted),groups=groups,pairs=rows,image_records=image_records,
        settings=dict(source_time_stride=32,same_rig_gaps=[2,8,16],border_only=True,forward_backward_max_px=.5,
            homography_ransac_px=1.5,min_patch_std_8bit=1.5,min_patch_ncc=.85,spatial_checkerboard_cell=16,
            min_fit_and_check_points=12,min_fit_luminance_std_8bit=4,fit='Huber affine luminance; gain [0.25,4], offset [-127.5,127.5]'),
        note='Luminance is a pseudocolor coordinate, not temperature. Geometric/NCC filters and a border region favor stable correspondences but cannot prove constant material temperature. Improvement from a pairwise affine fit can reflect camera response, real thermal change, imperfect alignment, or selection bias; it does not establish AGC. Fits are checked on disjoint spatial matches, not main validation images. No model or training observation is changed.',
        input_metadata_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [THERMAL/'metadata.json',THERMAL/'dataset.json',PREPARED/'transforms_train.json']},
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    np.savez_compressed(OUT/'held_spatial_matches.npz',**matches)
    (OUT/'result.json').write_text(json.dumps(result,indent=2))
    fig,axes=plt.subplots(2,2,figsize=(10,6),layout='constrained')
    for rig,color in [(0,'#009c91'),(1,'#db8b2e')]:
        selected=[r for r in accepted if r['rig']==rig]
        if not selected:continue
        axes[0,0].scatter([r['source'] for r in selected],[r['gain'] for r in selected],s=13,color=color,label=f'Rig {rig}')
        axes[0,1].scatter([r['source'] for r in selected],[r['offset_8bit'] for r in selected],s=13,color=color)
        axes[1,0].scatter([r['identity_check_mae'] for r in selected],[r['affine_check_mae'] for r in selected],s=13,color=color)
        axes[1,1].scatter([r['gap']+(rig-.5)*.3 for r in selected],[r['check_reduction_percent'] for r in selected],s=13,color=color)
    if accepted:
        limit=max(max(r['identity_check_mae'],r['affine_check_mae']) for r in accepted)*1.05
        axes[1,0].plot([0,limit],[0,limit],color='#777',lw=1)
        axes[0,0].legend(frameon=False,fontsize=9)
    axes[0,0].axhline(1,color='#777',lw=1);axes[0,1].axhline(0,color='#777',lw=1);axes[1,1].axhline(0,color='#777',lw=1)
    for ax,title in zip(axes.flat,['Fitted relative gain','Fitted offset (8-bit luminance)','Held-match MAE: identity vs affine','Held-match MAE reduction (%)']):
        ax.set_title(title,fontsize=10);ax.grid(alpha=.2)
    axes[0,0].set_xlabel('Source time index');axes[0,1].set_xlabel('Source time index')
    axes[1,0].set_xlabel('Identity MAE');axes[1,0].set_ylabel('Affine MAE');axes[1,1].set_xlabel('Same-rig frame gap')
    fig.suptitle('Thermal photometry probe: optimization frames only; not temperature calibration',fontsize=11)
    fig.savefig(OUT/'diagnostic.png',dpi=160);fig.savefig(OUT/'diagnostic.svg')
    print(json.dumps({k:result[k] for k in ['optimization_images_read','attempted_pairs','accepted_pairs','groups']},indent=2))


if __name__=='__main__':
    main()
