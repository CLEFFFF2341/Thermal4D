"""Render aligned HairDryerDark RGB and learned thermal radiance on the CPU."""
import argparse
import json
import os
from pathlib import Path
import time

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from PIL import Image

from build_gaussian_cpu_blend import blend, sha, DLL, RECEIPT
from gaussian_cpu_geometry import load_model, temporal_gate

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 320, 240


def _quad_covariance(left, packed, right):
    """left^T C right for a symmetric 3x3 matrix in upper-triangle order."""
    a, b, c = left.T
    x, y, z = right.T
    xx, xy, xz, yy, yz, zz = packed.T
    return ((a*xx + b*xy + c*xz)*x
            + (a*xy + b*yy + c*yz)*y
            + (a*xz + b*yz + c*zz)*z)


def project(model, row):
    t, focal = np.float32(row["timestamp"]), np.float32(row["focal"])
    pose = np.asarray(row["c2w"], np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all() or not focal > 0:
        raise ValueError("Invalid DTG pinhole camera")
    rotation = pose[:3, :3].T
    translation = (-rotation @ pose[:3, 3]).astype(np.float32)
    rotation = rotation.astype(np.float32)
    live, opacity = temporal_gate(model, t)
    ids = np.flatnonzero(live)
    xyz = model["means"][ids] + (t-model["means_t"][ids])[:, None]*model["velocity"][ids]
    camera = xyz @ rotation.T + translation
    visible = (camera[:, 2] >= .2) & (camera[:, 2] <= 100.)
    ids, camera = ids[visible], camera[visible]
    z = camera[:, 2]
    xy = camera[:, :2] / z[:, None]
    size = np.array([WIDTH, HEIGHT], np.float32)
    center = size * .5
    clipped = np.clip(xy, (-.15*size-center)/focal, (1.15*size-center)/focal)
    j = (focal/z)[:, None]
    jx = j*(rotation[0] - clipped[:, :1]*rotation[2])
    jy = j*(rotation[1] - clipped[:, 1:]*rotation[2])
    cov = model["covariance"][ids]
    a = _quad_covariance(jx, cov, jx) + .3
    b = _quad_covariance(jx, cov, jy)
    c = _quad_covariance(jy, cov, jy) + .3
    det = a*c - b*b
    center2d = xy*focal + center
    amp = opacity[ids]
    # Exclude footprints whose native tile-bounding box is entirely offscreen.
    radius = np.maximum(np.sqrt(np.maximum(0, np.column_stack((a, c)) *
                                           (2*np.log(amp*255))[:, None])) - .5, 0)
    keep = ((det >= 1e-6) & (a > 0) & (c > 0)
            & np.all(center2d+radius > 0, axis=1)
            & np.all(center2d-radius < size, axis=1))
    selected = np.flatnonzero(keep)
    order = selected[np.argsort(z[selected], kind="stable")]
    params = np.column_stack((center2d[order], c[order]/det[order], -b[order]/det[order],
                              a[order]/det[order], amp[order]))
    return ids[order], params, pose[:3, 3].astype(np.float32)


def _rgb_sh(model, ids, position):
    direction = model["means"][ids] - position
    distance = np.linalg.norm(direction, axis=1)
    if np.any(distance == 0):
        raise ValueError("A potentially visible native SH direction is undefined")
    x, y, z = (direction/distance[:, None]).T
    result = .5 + .28209479177387814*model["sh0"][ids, 0]
    terms = [-.48860251190291987*y, .48860251190291987*z, -.48860251190291987*x]
    if model["sh_degree"] >= 2:
        xx, yy, zz = x*x, y*y, z*z
        terms.extend((1.0925484305920792*x*y, -1.0925484305920792*y*z,
                      .94617469575755997*zz-.31539156525251999,
                      -1.0925484305920792*x*z, .54627421529603959*(xx-yy)))
    if model["sh_degree"] == 3:
        terms.extend((y*(.59004358992664352*yy-1.7701307697799304*xx), 2.8906114426405538*x*y*z,
                      y*(.45704579946446572-2.2852289973223288*zz),
                      z*(1.865881662950577*zz-1.1195289977703462),
                      x*(.45704579946446572-2.2852289973223288*zz), 1.4453057213202769*z*(xx-yy),
                      x*(1.7701307697799304*yy-.59004358992664352*xx)))
    rest = model["shrest"][ids]
    for index, term in enumerate(terms):
        result += term[:, None]*rest[:, index]
    return np.maximum(0, result)


def render_view(model, row):
    started = time.monotonic()
    ids, params, position = project(model, row)
    rgb = _rgb_sh(model, ids, position)
    thermal = np.maximum(0, .5 + .28209479177387814*model["thermal_dc"][ids, 0])
    image, trans = blend(params, np.column_stack((rgb, thermal)), np.zeros(6, np.float32), HEIGHT, WIDTH)
    if not np.isfinite(image).all() or not np.isfinite(trans).all():
        raise ArithmeticError("Nonfinite CPU raster output")
    np.clip(image, 0, 1, out=image)
    info = dict(projected=len(ids), mean_transmittance=float(np.mean(trans)), seconds=time.monotonic()-started)
    return image[:, :, :3].copy(), image[:, :, 3:].copy(), info


def to_png_codes(image):
    return (np.clip(image, 0, 1)*255 + .5).astype(np.uint8)


def compare_native(rgb, native_path):
    with Image.open(native_path) as image:
        reference = np.asarray(image.convert("RGB"))
    diff = np.abs(to_png_codes(rgb).astype(np.int16) - reference)
    mean, large = float(diff.mean()), float(np.mean(diff > 2))
    return dict(mean_code_difference=mean, fraction_over_two=large, max_code_difference=int(diff.max()),
                native_sha256=sha(native_path), passed=mean <= .25 and large <= .001)


def split_paths(split):
    if split == "official":
        aligned = ROOT.parent/"FasterGS4D_DTG_Aligned"
        run = json.loads((aligned/"deployment/ir_run.json").read_text())
        if run["iterations"] != 30000 or run["thermal_weight"] != .1 or run["test_views"] != 736:
            raise ValueError("Unexpected official IR model")
        path = Path(run["model_path"])/"checkpoints/final.pt"
        checkpoint = dict(path=str(path), sha256=sha(path))
        native = Path(json.loads((ROOT/"reports/diagnosis/ir01_fixed_regions.json").read_text())["inputs"]["renders"])
        manifest = aligned/"data/HairDryerDark/alignment.json"
    else:
        run = json.loads((ROOT/f"reports/val_ir_s{split[-1]}/run.json").read_text())
        if split not in ("seed0","seed1") or run["name"] != f"val_ir_s{split[-1]}" or run["iterations"] != 30000:
            raise ValueError("Unexpected internal IR model")
        checkpoint, native = run["checkpoint"], Path(run["evaluation_path"])/"renders"
        manifest = ROOT/"data/validation/alignment.json"
    return checkpoint, native, manifest


def calibrate(args):
    checkpoint, native, manifest = split_paths(args.split)
    kernel = ROOT/"src/Methods/FasterGS4D/FasterGS4DCudaBackend/FasterGS4DCudaBackend/rasterization/include"
    dependencies = [Path(__file__), Path(__file__).with_name("gaussian_cpu_geometry.py"),
                    Path(__file__).with_name("gaussian_cpu_blend.cpp"), Path(__file__).with_name("build_gaussian_cpu_blend.py"),
                    DLL, RECEIPT, kernel/"kernels_forward.cuh", kernel/"sh_utils.cuh", kernel/"rasterization_config.h"]
    rows = json.loads(manifest.read_text())["test"]
    model = load_model(checkpoint["path"], checkpoint["sha256"])
    audit = []
    for index in range(0, len(rows), len(rows)//4):
        rgb, _, info = render_view(model, rows[index])
        audit.append(dict(index=index, **info, **compare_native(rgb, native/f"{index:05d}.png")))
    result = dict(split=args.split, checkpoint_sha256=checkpoint["sha256"], manifest_sha256=sha(manifest),
                  sources={str(p): sha(p) for p in dependencies}, frames=audit)
    result["pass"] = all(row["passed"] for row in audit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(audit), flush=True)
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("seed0", "seed1", "official"), required=True)
    parser.add_argument("--out", required=True, type=Path)
    raise SystemExit(calibrate(parser.parse_args()))
