"""Localize official train views, interpolate each physical camera, and package identical geometry."""
import argparse
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
from collections import Counter
import geometry_sfm as sfm
from geometry_sfm import cv2, np, p, sha, read, save
from PIL import Image
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation


def project(views, query, exclude=None):
    samples = sorted((key[1], key) for key in views if key[0] == query[0] and key != exclude)
    times = [k[0] for k in samples]
    if len(times) < 2:
        raise ValueError(f"Need at least two localized training observations for {query[0]}")
    j = int(np.clip(np.searchsorted(times,query[1])-1,0,len(samples)-2))
    (ta,ka),(tb,kb) = samples[j:j+2]
    u = (query[1]-ta)/(tb-ta)
    a,b = views[ka],views[kb]
    out = np.eye(4)
    delta = Rotation.from_matrix(a[:3,:3].T @ b[:3,:3]).as_rotvec()
    out[:3,:3] = a[:3,:3] @ Rotation.from_rotvec(u*delta).as_matrix()
    out[:3,3] = (1-u)*a[:3,3]+u*b[:3,3]
    return out


def extent(arr):
    return float(np.max(np.linalg.norm(arr-arr.mean(axis=0),axis=1))*1.1)


def quantiles(values):
    return np.quantile(values,[.1,.5,.9]).tolist() if len(values) else []


def estimate_pose(xy, desc, refs, xyz, k):
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    votes = {}
    for other, pids in refs:
        if len(other)<2 or not len(desc):
            continue
        for pair in matcher.knnMatch(desc, other, k=2):
            if len(pair)!=2:
                continue
            a,b=pair
            if a.distance < .76*b.distance:
                key = a.queryIdx, int(pids[a.trainIdx])
                count,ratio = votes.get(key,(0,1.))
                votes[key] = count+1,min(ratio,a.distance/max(1.,b.distance))
    pixels, seen, selected = set(),set(),[]
    for (idx,pid), _ in sorted(votes.items(),key=lambda item:(-item[1][0],item[1][1])):
        pos=tuple(np.round(xy[idx],1))
        if pid not in seen and pos not in pixels:
            selected.append((idx,pid))
            seen.add(pid)
            pixels.add(pos)
    x=np.asarray([xy[i] for i,_ in selected]).reshape(-1,2)
    pts=np.asarray([xyz[pid] for _,pid in selected]).reshape(-1,3)
    cell=np.floor(x/4).astype(np.int64)
    val=(cell[:,0]*29+cell[:,1]*71+cell[:,0]*cell[:,1])%7<2
    result=dict(tentative=len(x),validation=int(val.sum()),accepted=False)
    if np.sum(~val)<8:
        return None,result,[]
    cv2.setRNGSeed(5131)
    ok,rot,t,ins=cv2.solvePnPRansac(pts[~val],x[~val],k,None,reprojectionError=2.,iterationsCount=800,
                                      confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not ok or len(ins)<12:
        return None,result,[]
    ids=ins.ravel()
    rot,t=cv2.solvePnPRefineLM(pts[~val][ids],x[~val][ids],k,None,rot,t)
    h=np.column_stack([cv2.Rodrigues(rot)[0],t])
    projected=(pts@h[:,:3].T+h[:,3])@k.T
    err=np.linalg.norm(projected[:,:2]/np.maximum(1e-6,projected[:,2:])-x,axis=1)
    result.update(inliers=len(ids),inlier_fraction=float(len(ids)/np.sum(~val)),validation_under_2px=int((err[val]<2).sum()),
                  validation_median_px=float(np.median(err[val])) if val.any() else None)
    result["accepted"] = result["inlier_fraction"]>.21
    return (np.linalg.inv(np.vstack([h,[0.,0.,0.,1.]])),result,err[val]) if result["accepted"] else (None,result,[])


def solve(scene, profile, data):
    rows=data["train"]
    byname={r["rgb"]:i for i,r in enumerate(rows)}
    images=sfm.WORK/scene/"sfm/train_images"
    folder=sfm.WORK/scene/"sfm"/profile
    mapped=sfm.map_keyframes(scene,profile)
    sides={r["side"] for r in rows}
    candidates=[r for r in mapped["models"] if set(r["per_side"])==sides and min(r["per_side"].values())>=2 and r["mixed_tracks"]>0]
    if not candidates:
        raise ValueError(f"No map connects all observed training cameras for {scene}/{profile}")
    chosen=max(candidates,key=lambda r:(len(r["registered"]),r["mixed_tracks"],r["points"]))
    model=p.Reconstruction(folder/"models"/str(chosen["model"]))
    refs={byname[im.name]:im for im in model.images.values() if im.has_pose}
    others=[i for i in range(len(rows)) if i not in refs]
    sfm.extract(data,[rows[i] for i in others],folder/"features.db",images,folder,profile.startswith("border"))
    db=p.Database.open(folder/"features.db")
    known, pose = {},{}
    for i,im in refs.items():
        ids=np.array([int(v.point3D_id) if v.has_point3D() else -1 for v in im.points2D],dtype=np.int64)
        keep=ids>=0
        known[i]=(db.read_descriptors(im.image_id).data.astype(np.float32)[keep],ids[keep])
        pose[i]=np.linalg.inv(np.vstack([im.cam_from_world().matrix(),[0.,0.,0.,1.]]))
    xyz={int(k):v.xyz for k,v in model.points3D.items()}
    evidence, validation = [],[]
    for i in others:
        row=rows[i]
        im=db.read_image_with_name(row["rgb"])
        desc=db.read_descriptors(im.image_id).data.astype(np.float32)
        xy=db.read_keypoints(im.image_id)[:,:2].copy()
        def nearest(s,n):
            ids=[k for k in refs if rows[k]["side"]==s]
            return sorted(ids,key=lambda k:abs(rows[k]["clock"]-row["clock"]))[:n]
        targets=nearest(row["side"],4)
        for s in sorted(sides-{row["side"]}):
            targets.extend(nearest(s,2))
        f=row["focal"]
        k=np.array([[f,0.,data["width"]/2],[0.,f,data["height"]/2],[0.,0.,1.]])
        h, stats, val=estimate_pose(xy,desc,[known[q] for q in targets],xyz,k)
        evidence.append(dict(index=i,**stats))
        if h is not None:
            pose[i]=h
            validation.extend(val)
    db.close()
    registered=sorted(pose)
    supplied=extent(np.array([rows[k]["published_center"] for k in registered]))
    recovered=extent(np.array([pose[k][:3,3] for k in registered]))
    scale=supplied/recovered if supplied>1e-8 and recovered>1e-8 else 1.
    for h in pose.values():
        h[:3,3]*=scale
    locations={(rows[i]["side"], rows[i]["clock"]):h for i,h in pose.items()}
    assert len(locations)==len(pose)
    notes=[]
    for i in others:
        if i not in pose:
            continue
        r=rows[i]
        q=r["side"],r["clock"]
        times=sorted(t for s,t in locations if s==q[0])
        if q[1]<=times[0] or q[1]>=times[-1]:
            continue
        est=project(locations,q,exclude=q)
        notes.append([np.linalg.norm(est[:3,3]-pose[i][:3,3]),np.rad2deg(Rotation.from_matrix(est[:3,:3].T@pose[i][:3,:3]).magnitude())])
    manifest=dict(width=data["width"],height=data["height"],train=[],test=[])
    for subset in ("train","test"):
        for row in data[subset]:
            q=row["side"],row["clock"]
            h=locations[q] if q in locations else project(locations,q)
            manifest[subset].append(dict(rgb=row["rgb"],thermal=row["thermal"],focal=row["focal"],timestamp=row["timestamp"],c2w=h.tolist()))
    point_list=list(model.points3D.values())
    pts=np.stack([pt.xyz for pt in point_list])*scale
    colors=np.stack([pt.color for pt in point_list])
    assert np.isfinite(pts).all()
    vertex=np.zeros(len(pts),dtype=[(k,"f4") for k in ("x","y","z","nx","ny","nz")]+[(k,"u1") for k in ("red","green","blue")])
    for j,k in enumerate("xyz"): vertex[k]=pts[:,j]
    for j,k in enumerate(("red","green","blue")): vertex[k]=colors[:,j]
    stats=dict(scene=scene,profile=profile,model=chosen["model"],train_keyframes=len(refs),localized_train=len(pose),
               train_frames=len(rows),test_frames=len(data["test"]),train_interpolated=[i for i in range(len(rows)) if i not in pose],
               mixed_tracks=chosen["mixed_tracks"],localized_by_side=dict(Counter(rows[i]["side"] for i in registered)),
               scale=scale,published_train_camera_extent=supplied,sfm_train_camera_extent=recovered,
               validation_matches=len(validation),validation_px_p10_p50_p90=quantiles(validation),
               validation_under_2px=float(np.mean(np.asarray(validation)<2)) if len(validation) else None,
               camera_interpolation_center_p10_p50_p90=quantiles([n[0] for n in notes]),
               camera_interpolation_degrees_p10_p50_p90=quantiles([n[1] for n in notes]),
               points=len(pts),training_pixels_used=[r["rgb"] for r in rows],test_pixels_for_geometry=0,thermal_pixels_for_geometry=0,
               per_training_pnp=evidence)
    return stats,manifest,vertex


def link(target,src):
    if target.exists():
        if not target.samefile(src) and sha(target)!=sha(src):
            raise ValueError(f"Conflicting materialized input at {target}")
    else:
        target.hardlink_to(src)


def junction(target,source):
    if not target.exists():
        if os.name == "nt":
            subprocess.run(["powershell","-NoProfile","-Command",
                "New-Item -ItemType Junction -Path $env:GEOM_JUNCTION -Target $env:GEOM_IMAGE_DIR -ErrorAction Stop | Out-Null"],
                env=dict(os.environ,GEOM_JUNCTION=str(target),GEOM_IMAGE_DIR=str(source)),check=True)
        else:
            target.symlink_to(source,target_is_directory=True)
    assert target.samefile(source)


def package(scene, data, manifest, vertex, stats):
    source=sfm.RAW/scene
    run=sfm.WORK/scene
    report=sfm.REPORT/scene
    report.mkdir(parents=True,exist_ok=True)
    temp=report/"points3d.tmp"
    PlyData([PlyElement.describe(vertex,"vertex")],text=False).write(temp)
    temp.replace(report/"points3d.ply")
    save(report/"alignment.json",manifest)
    save(report/"registration.json",stats)
    faster=run/"faster"
    dtg=run/"dtg"/scene
    faster.mkdir(parents=True,exist_ok=True)
    link(faster/"points3d.ply",report/"points3d.ply")
    link(faster/"alignment.json",report/"alignment.json")
    all_rows=manifest["train"]+manifest["test"]
    w,h=manifest["width"],manifest["height"]
    centers=np.vstack([np.column_stack([vertex[k] for k in "xyz"]),[np.array(r["c2w"])[:3,3] for r in manifest["train"]]])
    bounds=np.stack([centers.min(0),centers.max(0)])
    settings=dict(scale=1/np.linalg.norm(bounds[1]-bounds[0]),center=bounds.mean(axis=0).tolist(),bbox=bounds.tolist(),near=.01,far=100.)
    raw_hashes, image_hashes={},{}
    spec=importlib.util.spec_from_file_location("dtg_camera",sfm.ROOT.parent/"DTG/scene/utils.py")
    camera_module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(camera_module)
    max_error=0.
    source_hashes={}
    for band in ("rgb","thermal"):
        native=dtg/band
        (native/"camera").mkdir(parents=True,exist_ok=True)
        (faster/band).mkdir(parents=True,exist_ok=True)
        link(native/"points3D.ply",report/"points3d.ply")
        for name in ("dataset.json","metadata.json"):
            link(native/name,source/band/name)
            source_hashes[f"{band}/{name}"]=sha(source/band/name)
        save(native/"scene.json",settings)
        junction(native/"images",source/band/"images")
        for row in all_rows:
            n=row[band]
            pose=np.array(row["c2w"])
            camera=dict(orientation=pose[:3,:3].T.tolist(),position=pose[:3,3].tolist(),
                       focal_length=row["focal"]*2,principal_point=[w,h],image_size=[2*w,2*h],skew=0.,pixel_aspect_ratio=1.,
                       radial_distortion=[0.,0.,0.],tangential_distortion=[0.,0.])
            path=native/"camera"/(Path(n).stem+".json")
            save(path,camera)
            cam=camera_module.Camera.from_json(str(path))
            assert tuple(cam.image_size)==(2*w,2*h) and cam.focal_length==row["focal"]*2
            max_error=max(max_error, float(np.max(np.abs(cam.orientation.T-pose[:3,:3]))),float(np.max(np.abs(cam.position-pose[:3,3]))))
            orig=source/band/"images/1x"/n
            dest=faster/band/n
            source_key=f"{band}/{n}"
            raw_hashes[source_key]=sha(orig)
            train_copy=run/"sfm/train_images"/n
            if band=="rgb" and train_copy.is_file():
                link(dest,train_copy)
            elif not dest.exists():
                with Image.open(orig) as im:
                    assert im.size==(2*w,2*h)
                    im.resize((w,h)).convert("RGB").save(dest)
            # Verify true resized pixel content against each model's source even on retries.
            with Image.open(orig) as original,Image.open(dest) as rebuilt:
                assert np.array_equal(np.asarray(original.resize((w,h)).convert("RGB")),np.asarray(rebuilt))
            image_hashes[source_key]=sha(dest)
        assert sha(native/"points3D.ply")==sha(faster/"points3d.ply")
    assert max_error<5e-6
    save(report/"aligned_png_sha256.json",image_hashes)
    save(report/"source_png_sha256.json",raw_hashes)
    ready=dict(scene=scene,faster_dataset=str(faster),dtg_dataset=str(dtg),
               method="COLMAP calibrated train-RGB keyframes, PnP on remaining train RGB, same-physical-camera temporal interpolation",
               geometry_quality=stats.get("geometry_quality","prespecified train-registration and held-out-feature criteria passed"),
               profile=stats["profile"],width=w,height=h,train_frames=len(manifest["train"]),test_frames=len(manifest["test"]),
               registered_training_frames=stats["localized_train"],points=len(vertex),
               points_sha256=sha(faster/"points3d.ply"),alignment_sha256=sha(faster/"alignment.json"),
               registration_sha256=sha(report/"registration.json"),aligned_png_sha256=sha(report/"aligned_png_sha256.json"),
               source_png_sha256=sha(report/"source_png_sha256.json"),native_camera_roundtrip_max=max_error,
               native_pixel_agreement_images=len(image_hashes),source_split_and_metadata_sha256=source_hashes,
               geometry_test_pixels_read=0,geometry_thermal_pixels_read=0)
    save(report/"ready.json",ready)
    print(ready,flush=True)


def main(scene, profiles):
    ready=sfm.REPORT/scene/"ready.json"
    if ready.is_file():
        r=read(ready)
        assert r["scene"]==scene and sha(Path(r["faster_dataset"])/"alignment.json")==r["alignment_sha256"]
        assert sha(Path(r["dtg_dataset"])/"rgb/points3D.ply")==r["points_sha256"]
        print("Geometry already complete",scene,flush=True)
        return
    data=sfm.inputs(scene)
    failures=[]
    fallback=None
    for profile in profiles:
        try:
            stats,manifest,vertex=solve(scene,profile,data)
        except ValueError as e:
            failures.append(str(e))
            print("Map unable to connect cameras",profile,e,flush=True)
            continue
        save(sfm.REPORT/scene/(profile+"_registration_summary.json"),{k:v for k,v in stats.items() if k not in ("training_pixels_used","per_training_pnp")})
        # Sparse or one-sided tracks make time interpolation unreliable. Try denser matching on training views.
        coverage=stats["localized_train"]/len(data["train"])
        median=stats["validation_px_p10_p50_p90"][1] if stats["validation_matches"] else float("inf")
        if coverage<.90 or median>2.:
            failures.append(f"{profile}: {coverage:.3f} train localization, {median:.3f}px validation median")
            key=(coverage>=.90, round(coverage,2) if coverage<.90 else 1., -median, stats["mixed_tracks"])
            if fallback is None or key>fallback[0]:
                fallback=key,stats,manifest,vertex
            continue
        stats["geometry_quality"]="prespecified train-registration and held-out-feature criteria passed"
        stats["earlier_candidate_findings"]=failures
        package(scene,data,manifest,vertex,stats)
        return
    if fallback is not None:
        _,stats,manifest,vertex=fallback
        stats["geometry_quality"]="sensitivity: best connected train-only map after all standard profiles"
        stats["candidate_findings"]=failures
        package(scene,data,manifest,vertex,stats)
        return
    raise RuntimeError(f"No geometry ready for {scene}: {failures}")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene")
    cli.add_argument("--profiles",nargs="+",choices=("border12","full12","full6"),default=["border12","full12","full6"])
    cli.add_argument("--assess",choices=("border12","full12","full6"),help="Evaluate a train-only map without publishing or replacing a dataset")
    args=cli.parse_args()
    if args.assess:
        stats,_,_=solve(args.scene,args.assess,sfm.inputs(args.scene))
        save(sfm.REPORT/args.scene/(args.assess+"_registration_summary.json"),
             {k:v for k,v in stats.items() if k not in ("training_pixels_used","per_training_pnp")})
    else:
        main(args.scene,args.profiles)
