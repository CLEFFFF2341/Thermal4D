"""Localize held-back training RGB in the recovered map and interpolate opposite-camera queries."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
from scipy.spatial.transform import Rotation
from plyfile import PlyData, PlyElement
import recover as r
import numpy as np
import cv2


def c2w(w2c):
    return np.linalg.inv(np.row_stack([w2c,[0.,0.,0.,1.]]))


def interp(A,B,u):
    out=np.eye(4)
    dr=Rotation.from_matrix(A[:3,:3].T@B[:3,:3]).as_rotvec()
    out[:3,:3]=A[:3,:3]@Rotation.from_rotvec(u*dr).as_matrix()
    out[:3,3]=(1-u)*A[:3,3]+u*B[:3,3]
    return out


def extent(centers):
    return float(np.max(np.linalg.norm(centers-centers.mean(0),axis=1))*1.1)


def percentile(a):
    return np.quantile(np.array(a),[.1,.5,.9]).tolist() if len(a) else []


def main(tag):
    root,db_path,images,models=r.dirs(tag)
    model=r.p.Reconstruction(models/"0")
    refs={r.names.index(im.name):im for im in model.images.values() if im.has_pose}
    others=sorted(set(range(808))-set(refs))
    r.extract(others,db_path,images,root)
    db=r.p.Database.open(db_path)
    desc={}
    pid_arrays={}
    pose={}
    for i,im in refs.items():
        desc[i]=db.read_descriptors(im.image_id).data.astype(np.float32)
        ids = np.array([int(pt.point3D_id) if pt.has_point3D() else -1 for pt in im.points2D],dtype=np.int64)
        keep=ids>=0
        desc[i]=desc[i][keep]
        pid_arrays[i]=ids[keep]
        pose[i]=c2w(im.cam_from_world().matrix())
    model_xyz={int(k):v.xyz for k,v in model.points3D.items()}
    K=np.array([[r.rows[0]["focal"],0,160.],[0,r.rows[0]["focal"],120.],[0,0,1.]])
    matches=cv2.BFMatcher(cv2.NORM_L2)
    results=[]
    held=[]
    for i in others:
        im=db.read_image_with_name(r.names[i])
        d=db.read_descriptors(im.image_id).data.astype(np.float32)
        xy=db.read_keypoints(im.image_id)[:,:2].copy()
        targets=[q for parity,n in ((i%2,4),(1-i%2,2)) for q in sorted((k for k in refs if k%2==parity),key=lambda k:abs(k-i))[:n]]
        votes={}
        for q in targets:
            pairs=matches.knnMatch(d,desc[q],k=2)
            for a,b in pairs:
                if a.distance>=.76*b.distance:
                    continue
                pid=int(pid_arrays[q][a.trainIdx])
                vote=votes.setdefault((a.queryIdx,pid),[0,1.])
                vote[0]+=1
                vote[1]=min(a.distance/max(1.,b.distance), vote[1])
        used_pixels=set()
        used_ids=set()
        xy_out=[]
        xyz_out=[]
        for (idx,pid),weight in sorted(votes.items(),key=lambda t:(-t[1][0],t[1][1])):
            pixel=tuple(np.round(xy[idx],1))
            if pid in used_ids or pixel in used_pixels:
                continue
            used_pixels.add(pixel)
            used_ids.add(pid)
            xy_out.append(xy[idx])
            xyz_out.append(model_xyz[pid])
        x=np.array(xy_out).reshape(-1,2)
        pts=np.array(xyz_out).reshape(-1,3)
        cell=np.floor(x/4).astype(np.int64)
        val=(cell[:,0]*29+cell[:,1]*71+cell[:,0]*cell[:,1])%7<2
        row=dict(index=i,tentative=len(x),validation=int(val.sum()),accepted=False)
        if np.sum(~val)>=8:
            cv2.setRNGSeed(5131)
            ok,rot,t,inliers=cv2.solvePnPRansac(pts[~val],x[~val], K,None,
                          reprojectionError=2.,iterationsCount=800,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
            if ok and len(inliers)>=12:
                ids=inliers.ravel()
                rot,t=cv2.solvePnPRefineLM(pts[~val][ids],x[~val][ids],K,None,rot,t)
                H=np.column_stack([cv2.Rodrigues(rot)[0],t])
                proj=(pts@H[:,:3].T+H[:,3])@K.T
                err=np.linalg.norm(proj[:,:2]/np.maximum(1e-6,proj[:,2:])-x,axis=1)
                accepted=bool(len(ids)/np.sum(~val)>.21)
                row.update(accepted=accepted, inliers=len(ids),inlier_fraction=len(ids)/np.sum(~val),
                           validation_median_px=float(np.median(err[val])) if val.any() else None,
                           validation_under_2px=int((err[val]<2).sum()))
                if accepted:
                    pose[i]=c2w(H)
                    held.extend(err[val].tolist())
        results.append(row)
    db.close()
    accepted=sorted(pose)
    published=np.array([r.rows[i]["c2w"] for i in accepted])
    sfm=np.array([pose[i] for i in accepted])
    world_scale=extent(published[:,:3,3])/extent(sfm[:,:3,3])
    for mat in pose.values():
        mat[:3,3]*=world_scale
    def interpolate(i,side,exclude=None):
        known=np.array([k for k in accepted if k%2==side and k!=exclude])
        j=int(np.clip(np.searchsorted(known,i)-1,0,len(known)-2))
        a,b=known[j:j+2]
        return interp(pose[a],pose[b],(i-a)/(b-a))
    # Only image names, timestamps and published shared intrinsics are copied for the test split.
    manifest=json.loads((r.DATA/"alignment.json").read_bytes())
    for i,row in enumerate(manifest["train"]):
        side=int("_right_" in row["rgb"])
        row["c2w"]=(pose[i] if i in pose else interpolate(i,side)).tolist()
    for i,row in enumerate(manifest["test"]):
        row["c2w"]=interpolate(i,int("_right_" in row["rgb"])).tolist()
    # Validation of the time interpolation using only independently localized training images.
    intr_error=[]
    for i in others:
        if i not in pose or i<2 or i>805:
            continue
        ip=interpolate(i,i%2,exclude=i)
        angle=Rotation.from_matrix(ip[:3,:3].T@pose[i][:3,:3]).magnitude()*180/np.pi
        intr_error.append([np.linalg.norm(ip[:3,3]-pose[i][:3,3]),angle])
    outdir=r.HERE/"dataset"
    outdir.mkdir(exist_ok=True)
    (outdir/"alignment.json").write_text(json.dumps(manifest,separators=(",",":"))+"\n", encoding="utf8")
    vertex=np.empty(model.num_points3D(),dtype=[(k,"f4") for k in ("x","y","z","nx","ny","nz")]+[(k,"u1") for k in ("red","green","blue")])
    pts=np.array([pt.xyz for pt in model.points3D.values()])*world_scale
    colors=np.array([pt.color for pt in model.points3D.values()])
    for j,k in enumerate("xyz"):
        vertex[k]=pts[:,j]
        vertex["n"+k]=0.
    for j,k in enumerate(("red","green","blue")):
        vertex[k]=colors[:,j]
    PlyData([PlyElement.describe(vertex,"vertex")],text=False).write(outdir/"points3d.ply")
    ready=root/"ready"
    ready.mkdir(exist_ok=True)
    for name in ("alignment.json","points3d.ply"):
        shutil.copyfile(outdir/name,ready/name)
    # A directory junction lets the unchanged renderer find the original images, without opening any query RGB here.
    if not (ready/"rgb").exists():
        env=dict(os.environ, RGB_SFM_IMAGE_LINK=str(ready/"rgb"), RGB_SFM_IMAGE_SOURCE=str(r.DATA/"rgb"))
        subprocess.run(["powershell","-NoProfile","-Command",
                        "New-Item -ItemType Junction -Path $env:RGB_SFM_IMAGE_LINK -Target $env:RGB_SFM_IMAGE_SOURCE -ErrorAction Stop | Out-Null"],
                       check=True, env=env)
    old_sep=[]
    new_sep=[]
    for i in range(0,807,2):
        a,b=[i,i+1]
        if a in pose and b in pose:
            new_sep.append(np.linalg.norm(pose[a][:3,3]-pose[b][:3,3]))
            old_sep.append(np.linalg.norm(np.array(r.rows[a]["c2w"])[:3,3]-np.array(r.rows[b]["c2w"])[:3,3]))
    registration=dict(keyframes=len(refs),other_train_images=len(others),localized_other=len(pose)-len(refs),
        total_train_localized=len(pose),test_images_read=0,training_fallback_interpolated=sorted(set(range(808))-set(pose)),
        normalized_camera_extent=extent(published[:,:3,3]),world_scale=world_scale,shared_cloud_size=len(vertex),
        validation_matches=len(held),validation_reproj_px_p10_p50_p90=percentile(held),
        validation_percent_lt_2px=float(np.mean(np.array(held)<2)),
        held_back_train_pose_interp_center_p10_p50_p90=percentile(np.array(intr_error)[:,0]),
        held_back_train_pose_interp_angle_deg_p10_p50_p90=percentile(np.array(intr_error)[:,1]),
        published_stereo_separation_p10_p50_p90=percentile(old_sep),recovered_stereo_separation_p10_p50_p90=percentile(new_sep),
        alignment_sha256=r.hashlib.sha256((outdir/"alignment.json").read_bytes()).hexdigest(),
        points_sha256=r.hashlib.sha256((outdir/"points3d.ply").read_bytes()).hexdigest())
    (r.HERE/"registration.json").write_text(json.dumps(dict(**registration,per_training_view=results),indent=2)+"\n",encoding="utf8")
    print(registration,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--tag",default="static_keyframes")
    main(cli.parse_args().tag)
