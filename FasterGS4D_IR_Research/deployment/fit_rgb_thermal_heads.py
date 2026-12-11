"""Learn two independent thermal DC fields on a frozen, RGB-only FasterGS4D model."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import time

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from fit_gaussian_ir_consensus import C0, read_bound, train_pairs
from gaussian_cpu_adjoint import backproject
from gaussian_cpu_render import ROOT, HEIGHT, WIDTH, blend, project
from gaussian_rgb_base import load_rgb, rgb_paths, verified_calibration
from train_ir_detail_filter import sha


ARMS = ("candidate", "wrongtime")
UPDATES = 4
RIDGE = 0.1
PROTOCOL = ROOT / "reports/RGB_THERMAL_ALTERNATION_PROTOCOL_zh.md"
REPORTS = ROOT / "reports/rgb_thermal_alternation_20261118"
WEIGHTS = ROOT / "artifacts/rgb_thermal_alternation"


def update(colors, response, support):
    """Projected diagonal-majorization step for bounded foreground colors."""
    correction = (response - RIDGE * (colors.astype(np.float64) - .5)) / (support[:, None] + RIDGE)
    return np.clip(colors + correction, 0., 1.).astype(np.float32)


def channels_by_head(channels):
    return dict(zip(ARMS, channels.reshape(2, 3).sum(axis=1).tolist(), strict=True))


def single_pass(model, pairs, colors, inputs, with_adjoint):
    n = len(colors)
    response = np.zeros((n, 6), np.float64) if with_adjoint else None
    support = np.zeros(n, np.float64) if with_adjoint else None
    square_error = np.zeros(6, np.float64)
    for i, (row, _, _, shifted) in enumerate(pairs, 1):
        target = np.dstack((read_bound(row["thermal"], inputs), read_bound(shifted, inputs)))
        ids, splats, _ = project(model, row)
        predicted, _ = blend(splats, colors[ids], np.zeros(6, np.float32), HEIGHT, WIDTH)
        residual = target - predicted
        square_error += np.einsum("hwc,hwc->c", residual, residual, dtype=np.float64)
        if with_adjoint:
            force, mass, _ = backproject(splats, residual)
            response[ids] += force
            support[ids] += mass
        if i % 128 == 0 or i == len(pairs):
            print(f"  {i}/{len(pairs)} training views", flush=True)
    diff = colors.astype(np.float64) - .5
    penalty = RIDGE * np.einsum("ij,ij->j", diff, diff)
    record = dict(squared_error=channels_by_head(square_error), objective=channels_by_head(square_error+penalty))
    pixels = len(pairs)*HEIGHT*WIDTH*3
    record["training_psnr_db"] = {arm: -10*np.log10(error/pixels) for arm,error in record["squared_error"].items()}
    if not all(np.isfinite(list(record[key].values())).all() for key in record):
        raise ArithmeticError("Nonfinite thermal fit statistic")
    if with_adjoint:
        if not np.isfinite(response).all() or not np.isfinite(support).all() or np.any(support < 0):
            raise ArithmeticError("Invalid accumulated visibility weights")
        record["visible_gaussians"] = int(np.count_nonzero(support))
        colors = update(colors, response, support)
    return colors, record


def bindings(split, manifest):
    base = verified_calibration(split)
    check = ROOT / "reports/gaussian_cpu_adjoint_20261118/verification.json"
    adjoint = json.loads(check.read_bytes())
    if adjoint["returncode"] != 0 or adjoint["bindings_unchanged"] is not True:
        raise ValueError("Adjoint has not passed the independent finite-dimensional check")
    files = dict(base["sources"])
    files.update({str((ROOT / p).resolve()): d for p,d in adjoint["bindings_sha256"].items()})
    for file in (Path(__file__).resolve(), Path(__file__).with_name("fit_gaussian_ir_consensus.py"),
                 Path(__file__).with_name("train_ir_detail_filter.py"), Path(__file__).with_name("prepare_ir_wrongtime.py"),
                 ROOT/f"reports/gaussian_rgb_base_20261118/{split}.json",
                 ROOT/f"reports/gaussian_rgb_base_20261118/{split}_process.json", PROTOCOL, manifest, check):
        files[str(file)] = sha(file)
    if any(sha(p) != d for p,d in files.items()):
        raise ValueError("Training dependency differs from its numerical calibration")
    return files


def fit(split):
    started = time.monotonic()
    utc = datetime.now(timezone.utc).isoformat()
    folder = WEIGHTS / split / "heads"
    receipt = REPORTS / split / "heads.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    checkpoint, _, manifest = rgb_paths(split)
    files = bindings(split, manifest)
    pairs = train_pairs(manifest, split)
    model = load_rgb(split)
    n = len(model["means"])
    if np.any(model["thermal_dc"]):
        raise ValueError("Thermal color fields require the neutral RGB-only initialization")
    colors = np.full((n, 6), .5, np.float32)
    digests, history = {}, []
    for i in range(UPDATES + 1):
        print(f"{split} measuring heat objective after {i}/{UPDATES} updates", flush=True)
        colors, record = single_pass(model, pairs, colors, digests, i < UPDATES)
        record["completed_updates"] = i
        if history and any(record["objective"][arm] > history[-1]["objective"][arm] * (1+1.e-6) for arm in ARMS):
            raise ArithmeticError("Objective increased beyond roundoff for a projected majorization step")
        history.append(record)
        print(f"  training PSNR dB {record['training_psnr_db']}", flush=True)
    if len(digests) != len(pairs) or any(sha(p) != d for p,d in files.items()):
        raise ValueError("Incomplete training-heat set or changed calibrated files")
    folder.mkdir(parents=True, exist_ok=True)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    hashes = {}
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        for index, arm in enumerate(ARMS):
            raw = ((colors[:, 3*index:3*index+3] - .5) / C0)[:, None, :]
            native = np.maximum(0, .5 + C0*raw)
            np.testing.assert_allclose(native[:,0], colors[:,3*index:3*index+3], atol=1e-7, rtol=0)
            staged = Path(temp) / f"{arm}.npz"
            np.savez_compressed(staged, thermal_dc=raw)
            hashes[arm] = sha(staged)
            dest = folder / staged.name
            if dest.exists():
                if sha(dest) != hashes[arm]:
                    raise FileExistsError(f"Existing thermal head differs: {dest}")
            else:
                staged.rename(dest)
    inputs = [dict(row=i,camera=camera,original_frame=frame,wrong_frame=(frame+368)%736,
                   thermal=row["thermal"],wrong_thermal=shifted) for i,(row,camera,frame,shifted) in enumerate(pairs)]
    record = dict(schema="rgb_thermal_alternation.heads.v1", status="complete", split=split,
                  point_count=n, checkpoint_path=checkpoint["path"], checkpoint_sha256=checkpoint["sha256"],
                  manifest_path=str(manifest), manifest_sha256=sha(manifest), optimization_views=len(pairs),
                  arms=ARMS, inputs=inputs, inputs_sha256=digests, source_sha256=files, protocol_sha256=sha(PROTOCOL),
                  weights_dir=str(folder.resolve()), weights_sha256=hashes, field="thermal_dc[N,1,3]",
                  updates=UPDATES, ridge=RIDGE, history=history, pid=os.getpid(), threads=1,
                  started_utc=utc, finished_utc=datetime.now(timezone.utc).isoformat(), seconds=time.monotonic()-started)
    with receipt.open("x", encoding="utf8") as f:
        json.dump(record, f, indent=2, allow_nan=False)
    print(f"Saved independent thermal heads for {n} Gaussians", flush=True)


def self_check():
    splats = np.array([[4.,4.1,.35,.04,.52,.8], [4.8,3.9,.51,-.1,.5,.6]], np.float32)
    truth = np.array([[.9,.1,.2,.1,.8,.6],[.1,.3,.8,.6,.2,.5]], np.float32)
    dense, _ = blend(splats,np.eye(2,dtype=np.float32),np.zeros(2,np.float32),8,9)
    dense = dense.reshape(-1,2).astype(np.float64)
    target, _ = blend(splats,truth,np.zeros(6,np.float32),8,9)
    x = np.full((2,6),.5,np.float32)
    losses = []
    for _ in range(UPDATES+1):
        predicted, _ = blend(splats,x,np.zeros(6,np.float32),8,9)
        residual = target-predicted
        losses.append(np.sum(residual.astype(np.float64)**2) + RIDGE*np.sum((x.astype(np.float64)-.5)**2))
        force,mass,_ = backproject(splats,residual)
        np.testing.assert_allclose(dense.T@residual.reshape(-1,6),force,atol=1e-10)
        np.testing.assert_allclose(dense.sum(axis=0),mass,atol=1e-10)
        x = update(x,force,mass)
    assert np.all(np.diff(losses)<0) and not np.array_equal(x[:,:3],x[:,3:])
    unsupported = update(np.full((1,6),.5,np.float32),np.zeros((1,6)),np.zeros(1))
    np.testing.assert_array_equal(unsupported, .5)
    return dict(passed=True, independent_channels=True, toy_objective=losses)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--split", choices=("seed0","seed1","official"))
    mode.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        print(json.dumps(self_check(),allow_nan=False))
    else:
        fit(args.split)
