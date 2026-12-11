"""Build time-local Gaussian seeds from the alternating cameras' training RGB only."""
import argparse
from functools import lru_cache
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time

import cv2
import numpy as np
from plyfile import PlyData


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STEP = 5
H, W = 240, 320
SIZE = (W + 256, H + 96)
ORIGINAL_GENERATOR = "8dfb6618be1758a278d4c6f85bd6c1b8bb437d1e443e83d1a83f8fad07306daf"
Y, X = np.mgrid[:H, :W].astype(np.float32)
UV = np.stack([X, Y], axis=-1)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
    temp.replace(path)


def destination(scene):
    return ROOT / "artifacts/dynamic_foreground_20261208/native" / scene / "seed_cloud.npz"


def camera(row):
    f = row["focal"]
    return np.array([[f, 0., W/2], [0., f, H/2], [0., 0., 1.]]), np.asarray(row["c2w"])


def stereo(row, other, rgb, neighbor, near, far, wider_canvas=False):
    """Return the source-camera depth where calibrated stereo passes a left/right check."""
    k, c = camera(row)
    k2, c2 = camera(other)
    rel = np.linalg.inv(c2) @ c
    r1, r2, p1, p2, *_ = cv2.stereoRectify(k, None, k2, None, (W, H), rel[:3, :3], rel[:3, 3],
                                            flags=cv2.CALIB_ZERO_DISPARITY)
    if abs(p2[0, 3]) < abs(p2[1, 3]):
        raise ValueError("The training cameras require vertical stereo rectification")
    f = float((k[0, 0] + k2[0, 0]) * .5)
    baseline_f = -float(p2[0, 3] / p2[0, 0]) * f
    min_d, max_d = sorted([baseline_f / near, baseline_f / far])
    # SGBM discards a full search interval at each rectified image's horizontal edge.
    # The two directions can have disjoint valid footprints on a wide physical baseline.
    pad = int(np.ceil(max(abs(min_d), abs(max_d)))) + 24
    canvas = (max(SIZE[0], W+2*pad), SIZE[1]) if wider_canvas else SIZE
    centers = [r[:, 2] / r[2, 2] for r in (r1, r2)]
    fx, fy = np.mean(centers, axis=0)[:2] * f
    rect = np.array([[f, 0., canvas[0]/2-fx], [0., f, canvas[1]/2-fy], [0., 0., 1.]])
    h1, h2 = rect @ r1 @ np.linalg.inv(k), rect @ r2 @ np.linalg.inv(k2)
    im1 = cv2.warpPerspective(rgb, h1, canvas)
    im2 = cv2.warpPerspective(neighbor, h2, canvas)
    low = int(np.floor(min_d - 3))
    width = 16 * int(np.ceil((max_d + 3 - low) / 16))
    def disparity(first, second, start):
        matcher = cv2.StereoSGBM_create(minDisparity=start, numDisparities=width, blockSize=5,
             P1=8*3*25, P2=32*3*25, uniquenessRatio=8, speckleWindowSize=36,
             speckleRange=2, disp12MaxDiff=1, preFilterCap=31, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        return matcher.compute(first, second).astype(np.float32) / 16
    forward = disparity(im1, im2, low)
    reverse_lo = -low-width+1
    backward = disparity(im2, im1, reverse_lo)
    ur = cv2.perspectiveTransform(UV, h1).astype(np.float32)
    d = cv2.remap(forward, ur, None, cv2.INTER_NEAREST, borderValue=low-1)
    target = ur.copy()
    target[..., 0] -= d
    rev = cv2.remap(backward, target, None, cv2.INTER_NEAREST, borderValue=reverse_lo-1)
    back_to_native = cv2.perspectiveTransform(target, np.linalg.inv(h2))
    photo = cv2.remap(neighbor, back_to_native, None, cv2.INTER_LINEAR).astype(np.float32)
    photometric = cv2.blur(np.abs(photo - rgb).mean(axis=2), (3, 3))
    valid = (d > low-1) & (rev > reverse_lo-1) & (np.abs(rev+d) <= 1.5) & (photometric < 23)
    valid &= (back_to_native[..., 0] >= 3) & (back_to_native[..., 0] < W-3)
    valid &= (back_to_native[..., 1] >= 3) & (back_to_native[..., 1] < H-3)
    rays = np.stack([(X-k[0, 2])/f, (Y-k[1, 2])/f, np.ones_like(X)], axis=-1)
    depth = baseline_f / np.where(np.abs(d) > .1, d, 1) / (rays @ r1[2])
    valid &= (depth >= near) & (depth <= far)
    if not wider_canvas and pad > (SIZE[0]-W)//2 and valid.mean() < .02:
        return stereo(row, other, rgb, neighbor, near, far, wider_canvas=True)
    return np.where(valid, depth, np.nan)


def change_score(world, target, others):
    """Brightness change at the same 3D position in longer-baseline same-camera frames."""
    scores = []
    for row, image in others:
        k, c = camera(row)
        cam = (world - c[:3, 3]) @ c[:3, :3]
        q = cam @ k.T
        pix = (q[..., :2] / np.maximum(q[..., 2:], .01)).astype(np.float32)
        valid = (q[..., 2] > 0) & (pix[..., 0] >= 2) & (pix[..., 0] < W-2)
        valid &= (pix[..., 1] >= 2) & (pix[..., 1] < H-2)
        warp = cv2.remap(image, pix, None, cv2.INTER_LINEAR)
        score = cv2.blur(np.abs(warp.astype(np.float32)-target).mean(axis=2), (3, 3))
        scores.append(np.where(valid, score, 0))
    return np.maximum.reduce(scores)


def prepare(scene, verify=False):
    out = destination(scene)
    receipt = HERE / scene / "cloud.json"
    if receipt.is_file() and out.is_file():
        previous = json.loads(receipt.read_bytes())
        if (previous["generator_sha256"] not in (digest(Path(__file__)), ORIGINAL_GENERATOR)
                or previous["cloud_sha256"] != digest(out)):
            raise ValueError("Existing cloud differs from the registered experiment")
        if not verify:
            return
    started = time.monotonic()
    geom = ROOT / "reports/dtg_cross_scene/geometry" / scene
    ready = json.loads((geom / "ready.json").read_bytes())
    data = ROOT / ".runtime/dtg_cross_scene" / scene / "faster"
    assert digest(data / "alignment.json") == ready["alignment_sha256"]
    assert digest(data / "points3d.ply") == ready["points_sha256"]
    rows = json.loads((data / "alignment.json").read_bytes())["train"]
    assert all(rows[i]["timestamp"] < rows[i+1]["timestamp"] for i in range(len(rows)-1))
    hashes = json.loads((geom / "aligned_png_sha256.json").read_bytes())
    train_names = {r["rgb"] for r in rows}
    opened = set()
    @lru_cache(maxsize=12)
    def rgb(i):
        name = rows[i]["rgb"]
        path = data / "rgb" / name
        assert name in train_names and digest(path) == hashes["rgb/" + name]
        opened.add(name)
        return cv2.imread(str(path), cv2.IMREAD_COLOR)
    base = PlyData.read(data / "points3d.ply")["vertex"]
    base_xyz = np.column_stack([base[s] for s in "xyz"])
    cv2.setNumThreads(3)
    rng = np.random.default_rng(937)
    pts, stats = [], []
    anchors = np.unique([*range(0, len(rows), STEP), len(rows)-1])
    for i in anchors:
        row = rows[i]
        target = rgb(i)
        k, c = camera(row)
        same_side = lambda j: ("_left_" in rows[j]["rgb"].lower()) == ("_left_" in row["rgb"].lower())
        opposite = [j for j in (i-1, i+1) if 0 <= j < len(rows)]
        assert all(not same_side(j) for j in opposite)
        base_z = ((base_xyz - c[:3, 3]) @ c[:3, :3])[:, 2]
        near, far = np.quantile(base_z[base_z > .2], [.02, .98]) * [.55, 1.6]
        depths = [stereo(row, rows[j], target, rgb(j), near, far) for j in opposite]
        z = depths[0]
        if len(depths) == 2:
            second = depths[1]
            good = np.abs(z-second) < .14 * np.minimum(z, second)
            z = np.where(good, (z+second)/2, np.nan)
        accepted = np.isfinite(z)
        safe = np.where(accepted, z, near)
        xyz = np.stack([(X-W/2)/k[0,0]*safe, (Y-H/2)/k[1,1]*safe, safe], axis=-1) @ c[:3, :3].T + c[:3, 3]
        nearby = [j for j in (i-10, i+10) if 0 <= j < len(rows)]
        assert all(same_side(j) for j in nearby)
        motion = change_score(xyz, target, [(rows[j], rgb(j)) for j in nearby])
        edge = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY).astype(np.float32)
        edge = cv2.magnitude(cv2.Sobel(edge, -1, 1, 0), cv2.Sobel(edge, -1, 0, 1))
        # Equal opportunity across screen tiles. Give locally moving/high-contrast surfaces
        # first choice, and keep modest coverage of the remaining confident stereo support.
        score = np.minimum(35, motion) + .10*np.minimum(80, edge) + rng.uniform(0, 9, (H, W))
        score[~accepted] = -1
        tiles = score.reshape(H//8, 8, W//8, 8).transpose(0,2,1,3).reshape(-1,64)
        idx = np.argmax(tiles, axis=1)
        ids = np.flatnonzero(tiles.max(axis=1) >= 0)
        y = ids//(W//8)*8 + idx[ids]//8
        x = ids%(W//8)*8 + idx[ids]%8
        dynamic = motion[y,x] >= 7
        keep = dynamic | (rng.random(len(y)) < .28)
        x, y, dynamic = x[keep], y[keep], dynamic[keep]
        point_sigma = safe[y,x] / k[0,0] * 3.0
        sigma_t = np.where(dynamic, .026, .085)
        pts.append(np.column_stack([xyz[y,x], target[y,x,::-1], np.full(len(y),row["timestamp"]), point_sigma,sigma_t]))
        stats.append(dict(index=int(i), rgb=row["rgb"], stereo_fraction=float(accepted.mean()),
                          seeds=len(x), changing=int(dynamic.sum())))
        if i % 60 == 0:
            print(scene, i, stats[-1], flush=True)
    a = np.concatenate(pts).astype(np.float32)
    if len(a) < 1000 or not np.isfinite(a).all():
        raise ValueError("Insufficient finite stereo support")
    out.parent.mkdir(parents=True, exist_ok=True)
    cache = BytesIO()
    np.savez_compressed(cache, xyz=a[:,:3], rgb=a[:,3:6].astype(np.uint8), timestamp=a[:,6], sigma_xyz=a[:,7], sigma_time=a[:,8])
    if receipt.is_file():
        assert hashlib.sha256(cache.getvalue()).hexdigest() == digest(out) == previous["cloud_sha256"]
        print("All stereo seed arrays reproduce byte-for-byte", flush=True)
        return
    out.write_bytes(cache.getvalue())
    save_json(receipt, dict(scene=scene, count=len(a), frames=stats, verified_train_rgb=len(opened),
              test_rgb_read=0, IR_read=0, generator_sha256=digest(Path(__file__)), cloud_sha256=digest(out),
              geometry_sha256=digest(geom/"ready.json"), baseline_points_sha256=ready["points_sha256"],
              alignment_sha256=ready["alignment_sha256"], seconds=time.monotonic()-started))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene")
    parser.add_argument("--verify", action="store_true", help="Recompute and compare a previously frozen cloud")
    args = parser.parse_args()
    prepare(args.scene, args.verify)
