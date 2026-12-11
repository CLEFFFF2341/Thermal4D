"""Build RGB stereo seeds in the published world coordinates, using training cameras only."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
if os.name == "nt":
    dll = Path(sys.prefix) / "Library/bin"
    dll_handle = os.add_dll_directory(str(dll))
    os.environ["PATH"] = str(dll) + os.pathsep + os.environ["PATH"]
import cv2
import numpy as np
from plyfile import PlyData, PlyElement

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data/generalization_20261124/PourHotWater"
HEIGHT, WIDTH = 240, 320
PLANES = 112
cv2.setNumThreads(1)
rows = json.loads((DATA / "alignment.json").read_bytes())["train"]
assert len(rows) == 808 and all(r["timestamp"] == i / 808 for i, r in enumerate(rows))
ply = PlyData.read(DATA / "points3d.ply")
initial = ply["vertex"].data
cloud = np.column_stack([initial[k] for k in "xyz"])
poses = np.stack([r["c2w"] for r in rows])
K = np.zeros((len(rows), 3, 3))
K[:, 0, 0] = K[:, 1, 1] = [r["focal"] for r in rows]
K[:, 0, 2] = (WIDTH - 1) / 2
K[:, 1, 2] = (HEIGHT - 1) / 2
K[:, 2, 2] = 1
Kinv = np.linalg.inv(K)
yy, xx = np.mgrid[:HEIGHT, :WIDTH].astype(np.float32)
hashes = {}


@lru_cache(maxsize=32)
def rgb(i):
    path = DATA / "rgb" / rows[i]["rgb"]
    raw = path.read_bytes()
    hashes[path.name] = hashlib.sha256(raw).hexdigest()
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    assert frame.shape == (HEIGHT, WIDTH, 3)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def project(xyz, i):
    cam = (xyz - poses[i, :3, 3]) @ poses[i, :3, :3]
    q = cam @ K[i].T
    uv = q[:, :2] / np.maximum(q[:, 2:], 1e-8)
    ok = ((cam[:, 2] > .2) & (uv[:, 0] > 2) & (uv[:, 0] < WIDTH - 3)
          & (uv[:, 1] > 2) & (uv[:, 1] < HEIGHT - 3))
    return uv.astype(np.float32), cam[:, 2], ok


def unproject(uv, z, i):
    directions = np.column_stack([uv, np.ones(len(uv))]) @ Kinv[i].T
    return (directions * z[:, None]) @ poses[i, :3, :3].T + poses[i, :3, 3]


def depth_map(i, j):
    # A planar homography avoids horizontal-rectification assumptions with these strongly converging cameras.
    R = poses[j, :3, :3].T @ poses[i, :3, :3]
    t = poses[j, :3, :3].T @ (poses[i, :3, 3] - poses[j, :3, 3])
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


def collect(i):
    j = i-1
    assert ("_left_" in rows[i]["rgb"]) != ("_left_" in rows[j]["rgb"])
    depth, ok, cost = depth_map(i, j)
    reverse, reverse_ok, _ = depth_map(j, i)
    y, x = np.nonzero(ok)
    uv = np.column_stack([x, y])
    xyz = unproject(uv, depth[y,x], i)
    rep, dest_depth, inside = project(xyz, j)
    bx = np.clip(np.rint(rep[:,0]).astype(int), 0, WIDTH-1)
    by = np.clip(np.rint(rep[:,1]).astype(int), 0, HEIGHT-1)
    depth_err = np.abs(reverse[by,bx] - dest_depth) / np.maximum(.1, dest_depth)
    world_back = unproject(rep, reverse[by,bx],j)
    back_uv, _, _ = project(world_back, i)
    cycle = np.linalg.norm(uv-back_uv, axis=1).astype(np.float32)
    # Neighbor ±1 cross-camera demonstrates valid geometry even with simultaneous object and camera motion.
    colors = rgb(i)[y,x].astype(np.int16)
    match = photo(xyz, colors, j)
    cross = photo(xyz, colors, i+1)
    valid = inside & reverse_ok[by,bx] & (depth_err < .015) & (cycle < 1.5) & (match < 22) & (cross < 24)
    if not np.any(valid):
        raise ValueError(f"No consistent source points at {i}")
    x,y,xyz,colors,match,cross,depth_err = [a[valid] for a in (x,y,xyz,colors,match,cross,depth_err)]
    # Persistence gate across different times and views. A disjoint wider reference measures reprojection.
    same_side = i+12 if i+12 < len(rows) else i-12
    other_side = i+13 if i+13 < len(rows) else i-13
    past = i-11 if i>=11 else i+15
    same_err, other_err, past_err = [photo(xyz, colors, q) for q in (same_side, other_side, past)]
    persistent = (same_err < 17) & (np.minimum(other_err, past_err) < 20)
    quality = match + cross + cost[y,x] + 300*depth_err
    # Limit each image cell to one surface sample; preserve both stable and locally supported layers.
    cell = (y//5)*((WIDTH+4)//5) + x//5
    order = np.lexsort((quality, cell, ~persistent))
    _, first = np.unique(cell[order] + (~persistent[order]) * WIDTH * HEIGHT, return_index=True)
    sel = order[first]
    xyz, colors, x, y, persistent, quality = [a[sel] for a in (xyz, colors, x, y, persistent, quality)]
    uv = np.column_stack([x,y])
    return dict(xyz=xyz.astype(np.float32), rgb=colors.astype(np.uint8), uv=uv.astype(np.int16),
                index=np.full(len(sel), i, np.int16), stable=persistent, cost=quality.astype(np.float32),
                cycle=cycle[valid][sel])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    indices = [i for start in range(0, len(rows)-1, 16) for i in (start+5, start+6) if i < len(rows)-1]
    with ThreadPoolExecutor(max_workers=4) as pool:
        groups = list(pool.map(collect, indices))
    merged = {key: np.concatenate([g[key] for g in groups]) for key in groups[0]}
    # Static samples in the same 3.5 cm world-space cell use their best-supported observation.
    order = np.argsort(merged["cost"], kind="stable")
    src = order[merged["stable"][order]]
    world = np.floor(merged["xyz"][src]/.035).astype(np.int32)
    _, keep = np.unique(world, axis=0, return_index=True)
    static = src[keep]
    dynamic = order[~merged["stable"][order]]
    sel = np.concatenate([static, dynamic])
    out = {k:v[sel] for k,v in merged.items()}
    out["timestamp"] = np.asarray([rows[i]["timestamp"] for i in out["index"]], dtype=np.float32)
    xyz, colors = out["xyz"], out["rgb"]
    assert np.isfinite(xyz).all() and len(static)>0
    np.savez_compressed(HERE/"anchors.npz", **out)
    # A plain PLY can be used by the stock loader; only the persistent subset belongs to this static cloud.
    extra = np.zeros(len(static), dtype=initial.dtype)
    for col, name in enumerate("xyz"):
        extra[name] = xyz[:len(static),col]
    for col, name in enumerate(("red","green","blue")):
        extra[name] = colors[:len(static),col]
    PlyData([PlyElement.describe(np.concatenate([initial,extra]), "vertex")], text=False).write(HERE/"static_init.ply")
    evidence = {}
    for name in ("stable","local"):
        records = []
        for frame in np.unique(out["index"]):
            mask = (out["index"]==frame) & (out["stable"]==(name=="stable"))
            if not mask.any():
                continue
            pts, col, uv = xyz[mask], colors[mask], out["uv"][mask]
            # Hold out an independent *training* camera/time from depth estimation and persistence screening.
            k = int(frame+25 if frame+25<len(rows) else frame-25)
            a, z, vis = project(pts,k)
            _, depths, visible_cloud = project(cloud,int(frame))
            plain = unproject(uv,np.full(len(uv),np.median(depths[visible_cloud])),int(frame))
            b, _, altvis = project(plain,k)
            common = vis & altvis
            if common.any():
                records.append(np.stack([photo(pts,col,k)[common],photo(plain,col,k)[common]],axis=1))
        pair = np.concatenate(records)
        evidence[name] = dict(viewable_samples=len(pair), median_mae_codes=np.median(pair,axis=0).tolist(),
                              mean_mae_codes=pair.mean(axis=0).tolist(),
                              fraction_mae_under_16=(pair<16).mean(axis=0).tolist())
    result = dict(scene="PourHotWater",image_source="training RGB only",frames_used_for_stereo=indices,
                  num_source_views=len(indices), input_train_png_sha256=dict(sorted(hashes.items())),
                  original_points=len(initial),original_ply_sha256=sha(DATA/"points3d.ply"),
                  anchor_count=len(sel),stable_count=len(static),local_count=len(dynamic),
                  combined_static_ply_points=len(initial)+len(static),roundtrip_px_p50_p95=np.quantile(out["cycle"],[.5,.95]).tolist(),
                  independent_plus_or_minus_25_training_view=dict(columns=["stereo","median_scene_depth"],groups=evidence),
                  npz_sha256=sha(HERE/"anchors.npz"), ply_sha256=sha(HERE/"static_init.ply"))
    (HERE/"geometry.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print({k:v for k,v in result.items() if k not in ("input_train_png_sha256","frames_used_for_stereo")},flush=True)


if __name__=="__main__":
    main()
