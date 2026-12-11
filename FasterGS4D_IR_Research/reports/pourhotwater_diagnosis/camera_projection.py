"""Trace the native rasterizers' camera maps on each view, without rerendering or training."""
import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
if sys.platform == "win32":
    dll = Path(sys.prefix) / "Library/bin"
    dll_handle = os.add_dll_directory(str(dll))
    os.environ["PATH"] = str(dll) + os.pathsep + os.environ["PATH"]

import numpy as np
from plyfile import PlyData
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DTG = ROOT.parent / "DTG"
FASTER = ROOT.parent / "FasterGS4D_DTG_Aligned/src"
REPORT = ROOT / "reports/generalization_20261124"
sys.path.insert(0, str(ROOT / "deployment"))
from gaussian_cpu_geometry import load_model


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


spec = importlib.util.spec_from_file_location("dtg_graphics", DTG / "utils/graphics_utils.py")
graphics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(graphics)
# Extract this actual function without importing the full CUDA framework.
utils = FASTER / "Cameras/utils.py"
invert_def, = [node for node in ast.parse(utils.read_bytes()).body
               if isinstance(node, ast.FunctionDef) and node.name == "invert_3d_affine"]
namespace = {"np":np, "torch":torch}
exec(compile(ast.Module(body=[invert_def], type_ignores=[]), str(utils), "exec"), namespace)
invert = namespace["invert_3d_affine"]


def inside(uv, depth):
    # uv uses integer pixel centers, with the first pixel edge at -0.5.
    return ((depth > .2) & (uv[:, 0] >= -.5) & (uv[:, 0] < 319.5)
            & (uv[:, 1] >= -.5) & (uv[:, 1] < 239.5))


def faster_projection(xyz_h, row):
    w2c = invert(np.array(row["c2w"])).astype(np.float32)
    cam = xyz_h @ w2c[:3].T
    z = cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = cam[:, :2] / z[:, None] * np.float32(row["focal"]) + np.array([159.5,119.5], np.float32)
    return uv, z, w2c


def dtg_projection(xyz_h, camera):
    assert camera["principal_point"] == [320,240] and camera["image_size"] == [640,480]
    orientation = np.asarray(camera["orientation"], np.float32)
    position = np.asarray(camera["position"], np.float32)
    rotation = orientation.T
    translation = -position @ rotation
    w2c = graphics.getWorld2View2(rotation, translation)
    fovx = graphics.focal2fov(camera["focal_length"], 640)
    fovy = graphics.focal2fov(camera["focal_length"], 480)
    proj = graphics.getProjectionMatrix(.01, 100., fovx, fovy).numpy()
    # DTG multiplies the transposed camera/projection matrices; the CUDA kernel
    # divides by w+1e-7, maps NDC to a pixel index, and samples at integer indices.
    full = w2c.T @ proj.T
    hom = xyz_h @ full
    uv = graphics.ndc2pix(hom[:, :2] / (hom[:, 3:]+np.float32(1e-7)), np.array([320,240], np.float32))
    return uv, hom[:, 3], w2c


def image_geometry(scene):
    raw = ROOT.parent/"dataset/dtg"/scene/"rgb"
    data = ROOT/"data/generalization_20261124"/scene
    manifest = read(data/"alignment.json")
    splits, meta = read(raw/"dataset.json"), read(raw/"metadata.json")
    orig_cloud = ROOT/"output/generalization_20261124"/scene/"dtg/input.ply"
    cloud = data/"points3d.ply"
    assert sha(orig_cloud) == sha(cloud) == read(REPORT/scene/"data/validation.json")["initial_ply_sha256"]
    vertices = PlyData.read(cloud)["vertex"].data
    points = np.column_stack([vertices["x"],vertices["y"],vertices["z"],np.ones(len(vertices),np.float32)])
    assert manifest["width"] == 320 and manifest["height"] == 240
    n = len(manifest["test"])
    projection = {}
    for subset, split_key in (("train","train_ids"), ("test","val_ids")):
        selected = set(splits[split_key])
        identities = [i for i in splits["ids"] if i in selected]
        assert identities == [Path(row["rgb"]).stem for row in manifest[subset]]
        observations = unavailable = mask_diff = 0
        far_ids = np.zeros(len(points),bool)
        sum_squared_offsets = max_offset = max_w2c_difference = max_far_in_frustum = 0.
        for i,(ident,row) in enumerate(zip(identities,manifest[subset],strict=True)):
            cam = read(raw/"camera"/(ident+".json"))
            assert row["focal"] == cam["focal_length"]/2 and row["timestamp"] == meta[ident]["warp_id"]/n == i/n
            uv1,z1,w1 = dtg_projection(points, cam)
            uv2,z2,w2 = faster_projection(points, row)
            mask1,mask2 = inside(uv1,z1), inside(uv2,z2) & (z2 <= 100)
            mask_diff += int(np.count_nonzero(mask1 != mask2))
            visible = mask1 & mask2
            offsets = np.linalg.norm((uv1[visible]-uv2[visible]).astype(float),axis=1)
            observations += len(offsets)
            sum_squared_offsets += float(np.sum(offsets**2))
            max_offset = max(max_offset,float(np.max(offsets)))
            max_w2c_difference = max(max_w2c_difference,float(np.max(np.abs(w1-w2))))
            unavailable += int(np.count_nonzero(mask1 & (z2 > 100)))
            far_ids |= mask1 & (z2 > 100)
            max_far_in_frustum = max(max_far_in_frustum,float(np.max(z2[mask1])))
        projection[subset]=dict(views=n,common_in_image_point_observations=observations,
                                max_w2c_element_delta=max_w2c_difference,
                                rms_projection_delta_pixels=math.sqrt(sum_squared_offsets/observations),
                                max_projection_delta_pixels=max_offset,
                                differing_center_frustum_decisions=mask_diff,
                                dtg_visible_centers_beyond_faster_far=unavailable,
                                distinct_in_image_seed_centers_beyond_faster_far=int(np.count_nonzero(far_ids)),
                                maximum_in_image_seed_depth=max_far_in_frustum)
    return manifest, points, dict(cloud=sha(cloud),manifest=sha(data/"alignment.json")), projection


def support(manifest, points):
    train, test = manifest["train"], manifest["test"]
    stats = {"same_time_other_camera":[],"adjacent_time_same_camera":[]}
    for i,row in enumerate(test):
        uv,z,_ = faster_projection(points,row)
        valid = inside(uv,z) & (z<=100)
        def compare(ref):
            other_uv,depth,_ = faster_projection(points,ref)
            overlap = inside(other_uv,depth) & (depth<=100) & valid
            shift = np.linalg.norm(other_uv[overlap] - uv[overlap], axis=1)
            cr,ct=np.asarray(ref["c2w"]),np.asarray(row["c2w"])
            rotation=np.rad2deg(np.arccos(np.clip((np.sum(cr[:3,:3]*ct[:3,:3])-1)/2,-1,1)))
            return [np.count_nonzero(overlap)/np.count_nonzero(valid),np.median(shift),
                    np.quantile(shift,.95),rotation,np.linalg.norm(cr[:3,3]-ct[:3,3])]
        side = row["rgb"].rsplit("_",3)[-3]
        assert side in ("left","right") and train[i]["rgb"].rsplit("_",3)[-3]!=side
        stats["same_time_other_camera"].append(compare(train[i]))
        neighbors = [j for j in (i-1,i+1) if 0<=j<len(train)]
        assert all(train[j]["rgb"].rsplit("_",3)[-3]==side for j in neighbors)
        stats["adjacent_time_same_camera"].append(np.mean([compare(train[j]) for j in neighbors],axis=0))
    out = {}
    for k,values in stats.items():
        a=np.asarray(values)
        def distribution(data):
            return dict(zip(("min","median","p95","max"),np.quantile(data,[0.,.5,.95,1.]).tolist()))
        by_side={}
        for side in ("left","right"):
            idx=[i for i,row in enumerate(test) if row["rgb"].rsplit("_",3)[-3]==side]
            sub=a[idx]
            worst=np.argmax(sub[:,1])
            by_side[side]=dict(frames=len(idx),median_point_displacement_pixels=distribution(sub[:,1]),
                               center_distance_world=distribution(sub[:,4]),rotation_degrees=distribution(sub[:,3]),
                               frustum_overlap=distribution(sub[:,0]),worst_index=int(idx[worst]))
        out[k]=dict(frustum_overlap_mean=float(a[:,0].mean()),frustum_overlap_median=float(np.median(a[:,0])),
                    median_across_views_of_median_point_displacement_pixels=float(np.median(a[:,1])),
                    pooled_view_median_displacements=distribution(a[:,1]),per_view_p95_displacements=distribution(a[:,2]),
                    by_side=by_side)
    return out


def learned_depth(scene, manifest):
    rec = read(REPORT/scene/"faster/refine.json")
    path = ROOT/"artifacts/generalization_20261124"/scene/"faster/refined/final.pt"
    mod = load_model(path,rec["checkpoint_sha256"])
    views=manifest["train"]+manifest["test"]
    c2ws=np.asarray([r["c2w"] for r in views])
    centers=c2ws[:,:3,3]
    reference=np.mean(centers,axis=0)
    camera_radius=np.max(np.linalg.norm(centers-reference,axis=1))
    # Conditional means are linear in time. Bound their Euclidean camera distance
    # over every admissible time before testing the few possible far-plane cases.
    mt=mod["means_t"].astype(float)
    sigma=np.sqrt(mod["temporal_variance"].astype(float))
    half=np.sqrt(-2.*np.log(.05))*sigma
    lo=np.maximum(-mt,-half)
    hi=np.minimum(max(r["timestamp"] for r in views)-mt,half)
    distance_bound=np.maximum(*[np.linalg.norm(mod["means"]-reference+t[:,None]*mod["velocity"],axis=1) for t in (lo,hi)])+camera_radius
    possibly_far=np.flatnonzero(mod["valid"] & (lo<=hi) & (mod["opacity"]>=1/255) & (distance_bound>=99.99))
    ids=possibly_far
    beyond=0
    frames=0
    for row in views:
        t=np.float32(row["timestamp"])
        dt=t-mod["means_t"][ids]
        marginal=np.exp(-.5*dt**2/mod["temporal_variance"][ids])
        active=(marginal>=.05)&(mod["opacity"][ids]*marginal>=1/255)
        used=ids[active]
        xyz=mod["means"][used]+(t-mod["means_t"][used])[:,None]*mod["velocity"][used]
        w2c=invert(np.asarray(row["c2w"])).astype(np.float32)
        depth=xyz@w2c[2,:3]+w2c[2,3]
        if np.any(depth>100):
            frames+=1
            beyond+=int(np.count_nonzero(depth>100))
    return dict(weights_sha256=rec["checkpoint_sha256"],gaussians=len(mt),possibly_far_ids=len(ids),
                depth_above_100_among_temporally_active_centers=beyond,views_with_any_far_centers=frames,
                train_test_camera_poses=len(views),camera_radius_bound=camera_radius)


if __name__=="__main__":
    torch.set_num_threads(1)
    native=FASTER/"Methods/FasterGS4D/FasterGS4DCudaBackend/FasterGS4DCudaBackend/rasterization/include/kernels_forward.cuh"
    standard=DTG/"submodules/standard-gaussian-rasterization/cuda_rasterizer"
    paths=[utils,FASTER/"Datasets/DTGAligned.py",FASTER/"Datasets/Base.py",FASTER/"Datasets/utils.py",
           FASTER/"Methods/FasterGS4D/Renderer.py",FASTER/"Cameras/Perspective.py",native,
           DTG/"scene/hyper_loader.py",DTG/"scene/cameras.py",DTG/"scene/utils.py",DTG/"utils/camera_utils.py",
           DTG/"utils/graphics_utils.py",standard/"auxiliary.h",standard/"forward.cu",
           ROOT/"deployment/gaussian_cpu_geometry.py",Path(__file__)]
    out={"implementations_sha256":{str(p):sha(p) for p in paths},"scenes":{}}
    for scene in ("PourHotWater","Heatingtable"):
        manifest,points,inputs,projection=image_geometry(scene)
        out["scenes"][scene]=dict(inputs=inputs,seed_points=len(points),projection=projection,
                                  train_test_visibility=support(manifest,points),
                                  learned_far_plane=learned_depth(scene,manifest))
        print(scene,out["scenes"][scene],flush=True)
    (HERE/"camera_projection.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")
