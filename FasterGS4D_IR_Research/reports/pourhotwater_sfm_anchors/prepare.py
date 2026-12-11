"""Training-only dense stereo in the world system of the RGB-only COLMAP reconstruction."""
from concurrent.futures import ThreadPoolExecutor
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data/generalization_20261124/PourHotWater"
SFM = ROOT / ".runtime/pourhotwater_rgb_sfm/static_keyframes/models/0"
WORK = ROOT / ".runtime/pourhotwater_sfm_stereo"
if os.name == "nt":
    dll = Path(sys.prefix)/"Library/bin"
    dll_handle = os.add_dll_directory(str(dll))
    os.environ["PATH"] = str(dll)+os.pathsep+os.environ["PATH"]
sys.path.insert(0,str(ROOT/".runtime/rgb_pycolmap"))
import cv2
import numpy as np
from plyfile import PlyData, PlyElement
import pycolmap
from scipy.spatial import cKDTree

cv2.setNumThreads(1)
WIDTH, HEIGHT, PLANES = 320, 240, 112


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load_cameras():
    global cloud, poses, K, Kinv, names, pairs
    # Only filenames establish membership. All intrinsics, poses and points below come from SfM.
    names = [r["rgb"] for r in json.loads((DATA/"alignment.json").read_bytes())["train"]]
    ids = {n:i for i,n in enumerate(names)}
    rec = pycolmap.Reconstruction(SFM)
    cloud = np.array([point.xyz for point in rec.points3D.values()])
    poses, K, Kinv = {}, {}, {}
    for im in rec.images.values():
        i = ids[im.name]
        poses[i] = im.cam_from_world().inverse().matrix()
        camera = rec.cameras[im.camera_id]
        assert camera.width == WIDTH and camera.height == HEIGHT and camera.model_name == 'PINHOLE'
        K[i] = camera.calibration_matrix()
        K[i][:2,2] -= .5
        Kinv[i] = np.linalg.inv(K[i])
    pairs = [(i,i+1) for i in sorted(poses) if "_left_" in names[i] and i+1 in poses and "_right_" in names[i+1]]
    assert len(pairs) >= 50 and len(pairs)*2 == len(poses)


@lru_cache(maxsize=150)
def rgb(i):
    assert i in poses
    image = cv2.imread(str(DATA/"rgb"/names[i]))
    assert image.shape == (HEIGHT,WIDTH,3)
    return cv2.cvtColor(image,cv2.COLOR_BGR2RGB)


# Project, unproject, depth sweep and photometry use the existing rgb_anchors estimator.
def project(xyz, i):
    cam = (xyz - poses[i][:,3]) @ poses[i][:,:3]
    q = cam @ K[i].T
    uv = q[:, :2] / np.maximum(q[:, 2:], 1e-8)
    ok = ((cam[:, 2] > .2) & (uv[:, 0] > 2) & (uv[:, 0] < WIDTH - 3)
          & (uv[:, 1] > 2) & (uv[:, 1] < HEIGHT - 3))
    return uv.astype(np.float32), cam[:, 2], ok


def unproject(uv, z, i):
    directions = np.column_stack([uv, np.ones(len(uv))]) @ Kinv[i].T
    return (directions * z[:, None]) @ poses[i][:,:3].T + poses[i][:,3]


def depth_map(i, j):
    # A planar homography avoids horizontal-rectification assumptions with these strongly converging cameras.
    R = poses[j][:,:3].T @ poses[i][:,:3]
    t = poses[j][:,:3].T @ (poses[i][:,3] - poses[j][:,3])
    origin = K[j] @ R @ Kinv[i]
    delta = K[j] @ np.outer(t, [0., 0., 1.]) @ Kinv[i]
    _, depth, visible = project(cloud, i)
    near, far = np.quantile(depth[visible], [.015, .985]) * [.78, 1.20]
    inv = np.linspace(1/far, 1/near, PLANES)
    left, right = (cv2.cvtColor(rgb(index), cv2.COLOR_RGB2GRAY) for index in (i, j))
    # Local brightness normalization reduces exposure dependence without sacrificing edges.
    def features(gray):
        val = gray.astype(np.float32)
        high = val - cv2.boxFilter(val, -1, (9, 9))
        local_scale = cv2.boxFilter(np.abs(high), -1, (9, 9)) + 8
        return np.stack([gray, np.clip(128 + 38 * high/local_scale, 0, 255).astype(np.uint8),
                         np.full_like(gray, 255)], axis=-1)
    src, dst = features(left), features(right)
    costs = np.empty((PLANES, HEIGHT, WIDTH), np.uint8)
    for k, depth_inv in enumerate(inv):
        warped = cv2.warpPerspective(dst, origin + depth_inv * delta, (WIDTH, HEIGHT),
                                     flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        diff = cv2.absdiff(src, warped)
        cost = cv2.addWeighted(diff[:,:,0], .35, diff[:,:,1], .65, 0)
        cost[warped[:,:,2] < 254] = 160
        costs[k] = cv2.boxFilter(cost, -1, (5, 5))
    where = np.argmin(costs, axis=0)
    best = np.take_along_axis(costs, where[None], axis=0)[0]
    below = np.take_along_axis(costs, np.maximum(0, where-1)[None], axis=0)[0].astype(np.float32)
    above = np.take_along_axis(costs, np.minimum(PLANES-1, where+1)[None], axis=0)[0].astype(np.float32)
    offset = np.clip(.5*(below-above)/np.maximum(1., below+above-2.*best), -.5, .5)
    # Require another depth separated by at least four steps to have noticeably higher patch cost.
    for k in range(PLANES):
        costs[k][np.abs(where-k) <= 3] = 255
    second = np.min(costs, axis=0)
    ok = (where > 0) & (where < PLANES - 1) & (best < 30) & (second.astype(int) - best >= 3)
    return (1/(inv[where]+offset*(inv[1]-inv[0]))).astype(np.float32), ok, best


def photo(xyz, ref, j):
    uv, _, inside = project(xyz, j)
    # remap supports at most 32766 destination rows, so split long point lists.
    colors = []
    for subset in np.array_split(uv, 1+len(uv)//16000):
        colors.append(cv2.remap(rgb(j), subset.reshape(-1, 1, 2), None, cv2.INTER_LINEAR)[:,0])
    errors = np.abs(np.vstack(colors).astype(np.int16) - ref).mean(axis=1)
    errors[~inside] = 255
    return errors


def validation_frame(i, *, other, slot):
    which = ("_left_" in names[i]) != other
    candidates = [j for j in poses if ("_left_" in names[j]) == which and abs(j-i)>5]
    # Fixed disjoint temporal bins keep the quality check independent of point acceptance.
    lo,hi,desired = ((6,22,12),(23,48,36))[slot]
    valid = [j for j in candidates if lo <= abs(j-i) <= hi]
    return min(valid,key=lambda j:(abs(abs(j-i)-desired),-j))


def collect_pair(pair):
    i,j = pair
    depths = {i:depth_map(i,j), j:depth_map(j,i)}
    result = []
    for a,b in ((i,j),(j,i)):
        depth,ok,cost = depths[a]
        reverse,reverse_ok,_ = depths[b]
        y,x = np.nonzero(ok)
        uv = np.column_stack([x,y])
        z = depth[y,x]
        xyz = unproject(uv,z,a)
        target, target_z, visible = project(xyz,b)
        bx = np.rint(target[:,0]).astype(int).clip(0,WIDTH-1)
        by = np.rint(target[:,1]).astype(int).clip(0,HEIGHT-1)
        back = unproject(target,reverse[by,bx],b)
        cycle = np.linalg.norm(project(back,a)[0]-uv,axis=1)
        dz = np.abs(reverse[by,bx]-target_z)/np.maximum(.1,target_z)
        colors = rgb(a)[y,x].astype(np.int16)
        stereo = photo(xyz,colors,b)
        same = photo(xyz,colors,validation_frame(a,other=False,slot=0))
        cross = photo(xyz,colors,validation_frame(a,other=True,slot=0))
        gray = cv2.cvtColor(rgb(a),cv2.COLOR_RGB2GRAY)
        grad = cv2.blur(np.hypot(cv2.Sobel(gray,cv2.CV_32F,1,0,scale=1/8),
                                 cv2.Sobel(gray,cv2.CV_32F,0,1,scale=1/8)),(5,5))[y,x]
        keep = np.flatnonzero(visible & reverse_ok[by,bx] & (dz<.015) & (cycle<1.25) & (stereo<22)
                              & (same<17) & (cross<22) & (grad>1.5))
        score = cost[y,x]+stereo+.5*(same+cross)+5*cycle-.15*np.minimum(grad,30)
        image_cell = (y//3)*((WIDTH+2)//3)+x//3
        ranked = keep[np.argsort(score[keep],kind="stable")]
        _,unique = np.unique(image_cell[ranked],return_index=True)
        selected = ranked[unique]
        result.append(dict(xyz=xyz[selected].astype(np.float32),rgb=colors[selected].astype(np.uint8),
                           index=np.full(len(selected),a,np.int16),uv=uv[selected].astype(np.int16),
                           z=z[selected],stereo=stereo[selected],same=same[selected],cross=cross[selected],
                           grad=grad[selected],cycle=cycle[selected],quality=score[selected].astype(np.float32)))
    return result


def match():
    WORK.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = [row for pair in pool.map(collect_pair,pairs) for row in pair]
    points = {k:np.concatenate([r[k] for r in results]) for k in results[0]}
    xyz,ids = points["xyz"], points["index"]
    d,neighbors = cKDTree(xyz).query(xyz,k=10,workers=2)
    beyond_pair = np.abs(ids[neighbors]-ids[:,None])>=6
    distance = np.min(np.where(beyond_pair,d,np.inf),axis=1)
    radius = np.maximum(.015, points["z"]/K[pairs[0][0]][0,0]*2.5)
    mask = distance < radius
    points = {k:v[mask] for k,v in points.items()}
    order = np.argsort(points["quality"],kind="stable")
    # A scale-adaptive voxel grid represents the scene without repeatedly seeding the same surface.
    lo,hi = np.median(points["z"])/K[pairs[0][0]][0,0]*np.array([.1,12.])
    for _ in range(18):
        width = (lo+hi)/2
        _,unique = np.unique(np.floor(points["xyz"][order]/width).astype(np.int32),axis=0,return_index=True)
        if len(unique)>55000: lo = width
        else: hi = width
    selected = order[unique]
    out = {k:v[selected] for k,v in points.items()}
    assert len(out["xyz"]) > 30000 and np.isfinite(out["xyz"]).all()
    np.savez_compressed(WORK/"selected.npz",**out)
    checks = []
    for a in sorted(set(out["index"])):
        sel = out["index"]==a
        xyz,colour,uv = out["xyz"][sel],out["rgb"][sel].astype(np.int16),out["uv"][sel]
        _,base_depth,visible = project(cloud,a)
        flat = unproject(uv,np.full(len(uv),np.median(base_depth[visible])),a)
        for other in (False,True):
            ref = validation_frame(a,other=other,slot=1)
            native = photo(xyz,colour,ref)
            dummy = photo(flat,colour,ref)
            both = (native<255)&(dummy<255)
            checks.extend(zip([other]*int(both.sum()),native[both],dummy[both],out["grad"][sel][both]))
    checked = np.asarray(checks)
    def metrics(sel):
        g = checked[sel]
        return dict(samples=len(g),mean_mae_rgb_codes=g[:,1:3].mean(0).tolist(),
                    median_mae_rgb_codes=np.median(g[:,1:3],axis=0).tolist(),
                    fraction_under_16=(g[:,1:3]<16).mean(0).tolist())
    info = dict(source="Independently registered training-RGB SfM; no published extrinsics or backup cloud.",
                keyframes=len(poses),rgb_sha256={names[i]:sha(DATA/"rgb"/names[i]) for i in sorted(poses)},
                sparse_model_sha256={p.name:sha(p) for p in SFM.glob("*.bin")},sparse_points=len(cloud),
                initially_accepted=len(mask),confirmed_other_pair=int(mask.sum()),kept=len(selected),native_voxel_width=width,
                median_depth_raw_world_units=float(np.median(out["z"])),
                median_adjacent_camera_baseline=float(np.median([np.linalg.norm(poses[a][:,3]-poses[b][:,3]) for a,b in pairs])),
                median_gradient_rgb_codes_per_pixel=float(np.median(out["grad"])),
                high_gradient_fraction=float(np.mean(out["grad"]>=12)),
                high_frequency_coverage_per_side={s:int(np.sum((out["grad"]>=12)&(out["index"]%2==p)))
                                                  for p,s in enumerate(("left","right"))},
                cycle_error_px_p50_p95=np.quantile(out["cycle"],[.5,.95]).tolist(),
                acceptance_color_mae_medians={k:float(np.median(out[k])) for k in ("stereo","same","cross")},
                unseen_temporal_bin_training_view=dict(columns=["dense_stereo","constant_median_depth"],
                    same_side=metrics(checked[:,0]==0),other_side=metrics(checked[:,0]==1),
                    high_gradient=metrics(checked[:,3]>=12)),
                selects_sha256=sha(WORK/"selected.npz"))
    (WORK/"match.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")
    print("selected",len(selected),info["cycle_error_px_p50_p95"],info["unseen_temporal_bin_training_view"], flush=True)


def export(dataset):
    target_rows = json.loads((dataset/"alignment.json").read_bytes())["train"]
    assert [r["rgb"] for r in target_rows] == names
    refs = sorted(poses)
    raw = np.stack([poses[i] for i in refs])
    tgt = np.stack([target_rows[i]["c2w"] for i in refs])[:,:3,:4]
    relative = tgt[:,:,:3] @ raw[:,:,:3].transpose(0,2,1)
    u,_,v = np.linalg.svd(relative.mean(0))
    rotation = u@v
    assert np.linalg.det(rotation)>0
    src = raw[:,:,3] @ rotation.T
    dst = tgt[:,:,3]
    a,b = src-src.mean(0),dst-dst.mean(0)
    scale = (a*b).sum()/(a*a).sum()
    translation = dst.mean(0)-scale*src.mean(0)
    errors = np.linalg.norm(scale*src+translation-dst,axis=1)
    assert scale>0 and np.quantile(errors,.99)<.005*scale and np.max(np.abs(relative-rotation))<.005
    raw_points = np.load(WORK/"selected.npz",allow_pickle=False)
    result = json.loads((WORK/"match.json").read_bytes())
    assert result["selects_sha256"] == sha(WORK/"selected.npz")
    base = PlyData.read(dataset/"points3d.ply")["vertex"].data
    extras = np.zeros(len(raw_points["xyz"]),dtype=base.dtype)
    xyz = scale*raw_points["xyz"]@rotation.T+translation
    for n,col in enumerate("xyz"): extras[col]=xyz[:,n]
    for n,col in enumerate(("red","green","blue")): extras[col]=raw_points["rgb"][:,n]
    vertex = np.concatenate((base,extras))
    path = HERE/"points3d.ply"
    PlyData([PlyElement.describe(vertex,"vertex")],text=False).write(path)
    result.update(sfm_dataset=str(dataset),alignment_sha256=sha(dataset/"alignment.json"),
                  sparse_ply_sha256=sha(dataset/"points3d.ply"),sparse_points_in_target=len(base),
                  similarity_scale=float(scale),similarity_rotation=rotation.tolist(),similarity_translation=translation.tolist(),
                  keyframe_center_error_p99=float(np.quantile(errors,.99)),output_points=len(vertex),ply_sha256=sha(path))
    assert np.array_equal(PlyData.read(path)["vertex"].data,vertex)
    (HERE/"geometry.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("exported",len(vertex),path,scale,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["match","export"])
    parser.add_argument("--dataset",type=Path,default=ROOT/"reports/pourhotwater_rgb_sfm/dataset")
    args=parser.parse_args()
    load_cameras()
    if args.stage=="match": match()
    else: export(args.dataset)
