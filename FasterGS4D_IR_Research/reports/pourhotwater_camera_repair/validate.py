"""Audit the actual staged camera interpolation, motion tails, and independent cross-camera matches."""
import json
import os

from prepare import (HERE, SOURCE, WORK, background_mask, collect, fit, interpolated, linearize,
                     physical, write_json, file_hash)
from verify_flow import epipolar_distance
import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def staged(manifest, fixed, f):
    other=json.loads((WORK/"dataset"/"alignment.json").read_bytes())
    assert set(manifest)==set(other)
    for k in set(manifest)-{"train","test"}:
        assert manifest[k]==other[k]
    assert os.path.samefile(SOURCE/"points3d.ply", WORK/"dataset"/"points3d.ply")
    p={}
    checked_links=0
    for split in ("train","test"):
        rows=manifest[split]; updated=other[split]
        assert len(updated)==len(rows)==808
        for a,b,c in zip(rows,updated,fixed[split],strict=True):
            assert {k:v for k,v in a.items() if k!="c2w"}=={k:v for k,v in b.items() if k!="c2w"}
            assert b["c2w"]==c["c2w"] and a["rgb"]==c["rgb"]
            assert os.path.samefile(SOURCE/"rgb"/a["rgb"],WORK/"dataset"/"rgb"/a["rgb"])
            checked_links+=1
        old=np.array([r["c2w"] for r in rows]); new=np.array([r["c2w"] for r in updated])
        rot=Rotation.from_matrix(np.linalg.inv(old[:,:3,:3])@new[:,:3,:3]).as_rotvec()
        shift=new[:,:3,3]-old[:,:3,3]
        p[split]=np.concatenate((rot,shift),axis=1)
    checks=[]; clip=[]
    for i,test in enumerate(manifest["test"]):
        same=[j for j,r in enumerate(manifest["train"]) if physical(r)==physical(test)]
        before=[j for j in same if j<=i]; after=[j for j in same if j>=i]
        if before and after:
            l,h=max(before),min(after)
            assert (l,h)==(i-1,i+1)
            interp=(p["train"][l]+p["train"][h])/2
        else:
            j=min(same,key=lambda j:abs(i-j))
            assert abs(i-j)==1 and i in (0,807)
            interp=p["train"][j]
            clip.append(dict(index=i,side=physical(test),neighbor_train_index=j))
        checks.append(np.abs(interp-p["test"][i]))
    maximum=np.max(checks,axis=0)
    assert np.max(maximum)<1e-6
    return dict(rgb_hardlinks_verified=checked_links,
                all_non_pose_fields_unchanged=True,seed_ply_same_file=True,
                test_interpolated_between_same_camera_neighbors=808-len(clip),
                test_boundary_held_constant=clip,max_rotvec_error_rad=float(maximum[:3].max()),
                max_center_delta_error_world=float(maximum[3:].max()),
                staged_manifest_sha256=file_hash(WORK/"dataset"/"alignment.json"))


def motion_tails(manifest, selected):
    train=manifest["train"]; f=train[0]["focal"]
    cam=np.array([r["c2w"] for r in train])
    edge=collect(manifest); a,b,_,xy,target,lag=edge
    hold=(np.arange(len(cam))//2)%8==4; seen=(~hold[a])&(~hold[b])
    trial=fit(cam,f,edge,seen,selected)
    trial=interpolated(trial,~hold,train,train)
    baseline=np.linalg.norm(linearize(cam,f,np.zeros((len(cam),3)),edge),axis=1)
    corrected=np.linalg.norm(linearize(cam,f,trial,edge),axis=1)
    speed=np.linalg.norm(xy-target,axis=1)
    rot=Rotation.from_matrix(cam[:,:3,:3])
    angle=np.degrees((rot[a].inv()*rot[b]).magnitude())
    ans={}
    for distance in (2,8,24):
        probes=(~seen)&(lag==distance)
        threshold=np.percentile(speed[probes],90)
        unique=np.unique(a[probes],return_index=True)[1]
        ang_cut=np.percentile(angle[probes][unique],90)
        buckets={"fastest_tenth":probes&(speed>=threshold),"others":probes&(speed<threshold),
                 "highest_camera_angular_speed_tenth":probes&(angle>=ang_cut)}
        ans[str(distance)]={}
        for group,m in buckets.items():
            up=corrected[m]-baseline[m]
            worst_id=np.flatnonzero(m)[np.argmax(up)]
            ans[str(distance)][group]=dict(tracks=int(m.sum()),motion_top_decile_cutoff_px=float(threshold),
                original_rotation_top_decile_cutoff_deg=float(ang_cut),
                before_median_px=float(np.median(baseline[m])),after_median_px=float(np.median(corrected[m])),
                before_p90_px=float(np.percentile(baseline[m],90)),after_p90_px=float(np.percentile(corrected[m],90)),
                fraction_worse_over_1px=float(np.mean(up>1)),fraction_worse_over_3px=float(np.mean(up>3)),
                max_regression_px=float(np.max(up)),worst_source_train_index=int(a[worst_id]),
                worst_destination_train_index=int(b[worst_id]))
    return ans


def cross(manifest, fixed):
    train=manifest["train"]; cameras=np.array([r["c2w"] for r in train]); updated=np.array([r["c2w"] for r in fixed["train"]])
    f=train[0]["focal"]; detector=cv2.SIFT_create(nfeatures=900)
    matcher=cv2.BFMatcher(cv2.NORM_L2); mask=background_mask()
    pairs=[]
    # All these physical-camera pairs were deliberately absent from collect(), where lag1 requires i%8 <= 1.
    for i in range(0,len(train)-1):
        if i%8 not in (3,6): continue
        assert physical(train[i])!=physical(train[i+1])
        images=[cv2.imread(str(SOURCE/"rgb"/train[k]["rgb"]),0) for k in (i,i+1)]
        (x,dx),(y,dy)=[detector.detectAndCompute(im,mask) for im in images]
        ab=matcher.knnMatch(dx,dy,k=2); ba=matcher.knnMatch(dy,dx,k=2)
        reverse={p.queryIdx:p.trainIdx for p,q in ba if p.distance<.79*q.distance}
        match=[p for p,q in ab if p.distance<.79*q.distance and reverse.get(p.trainIdx)==p.queryIdx]
        if len(match)<12: continue
        X=np.array([x[m.queryIdx].pt for m in match],np.float32); Y=np.array([y[m.trainIdx].pt for m in match],np.float32)
        # Deduplicate SIFT orientations at identical locations. Geometric selection uses neither candidate calibration.
        _,u=np.unique(np.rint(X*2).astype(int),axis=0,return_index=True); X=X[u];Y=Y[u]
        if len(X)<12: continue
        h,inlier=cv2.findHomography(X,Y,cv2.RANSAC,2.5,maxIters=1500)
        if h is None: continue
        X=X[inlier.ravel()>0];Y=Y[inlier.ravel()>0]
        if len(X)<10 or cv2.contourArea(cv2.convexHull(X))<800: continue
        orig=epipolar_distance(cameras[i],cameras[i+1],X,Y,f)
        changed=epipolar_distance(updated[i],updated[i+1],X,Y,f)
        if orig is None or changed is None: continue
        pairs.append(dict(index=i,destination=i+1,sift_matches=int(len(X)),
                          median_original_epipolar_px=orig,median_corrected_epipolar_px=changed))
    assert len(pairs)>10
    old=np.array([r["median_original_epipolar_px"] for r in pairs]);new=np.array([r["median_corrected_epipolar_px"] for r in pairs])
    return dict(source="opposite physical cameras from training at adjacent timestamps; independent, unmatched edge IDs",
                attempted_pairs=sum(i%8 in (3,6) for i in range(807)),usable_pairs=len(pairs),
                tracks=sum(r["sift_matches"] for r in pairs),
                median_of_original_pair_medians_px=float(np.median(old)),median_of_corrected_pair_medians_px=float(np.median(new)),
                pair_median_p90_original_px=float(np.percentile(old,90)),pair_median_p90_corrected_px=float(np.percentile(new,90)),
                pairs_improved=int(np.count_nonzero(new<old)),pairs=pairs)


def main():
    manifest=json.loads((SOURCE/"alignment.json").read_bytes())
    fixed=json.loads((HERE/"corrected_cameras.json").read_bytes())
    quality=json.loads((HERE/"quality.json").read_bytes())
    assert file_hash(HERE/"corrected_cameras.json")==quality["corrected_cameras_sha256"]
    result=dict(staging=staged(manifest,fixed,manifest["train"][0]["focal"]))
    result["independent_cross_camera"]=cross(manifest,fixed)
    print("cross", {k:v for k,v in result["independent_cross_camera"].items() if k!="pairs"},flush=True)
    result["motion_strata_on_withheld_train_frames"]=motion_tails(manifest,int(quality["method_selected"]))
    write_json(HERE/"validation.json",result)
    print("motion", result["motion_strata_on_withheld_train_frames"],flush=True)


if __name__=="__main__":
    main()
