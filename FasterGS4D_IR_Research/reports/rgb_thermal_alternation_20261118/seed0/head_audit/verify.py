"""Independently verify the seed0 heat-only fit from training rows and saved parameters."""
from datetime import datetime
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ARMS = ("candidate", "wrongtime")


def digest(path):
    h = sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def verify():
    report = HERE.parent
    headfile = report / "heads.json"
    head = read_json(headfile)
    proc = report / "process/heads"
    launched, exited = [read_json(proc / name) for name in ("launch.json", "exit.json")]
    assert all(exited[k] == v for k, v in launched.items())
    assert exited["actual_exit_code"] == 0 and exited["pid"] == head["pid"] and head["threads"] == 1
    assert exited["command"][-3:] == ["deployment/fit_rgb_thermal_heads.py", "--split", "seed0"]
    for kind in ("stdout", "stderr"):
        path = proc / f"{kind}.log"
        assert path == Path(exited[kind]) and digest(path) == exited[kind + "_sha256"]
    assert (proc / "stderr.log").stat().st_size == 0
    timestamps = [datetime.fromisoformat(q.replace("Z", "+00:00")) for q in
                  (exited["started_utc"], head["started_utc"], head["finished_utc"], exited["finished_utc"])]
    assert timestamps == sorted(timestamps)
    assert head["schema"] == "rgb_thermal_alternation.heads.v1" and head["status"] == "complete"
    assert head["split"] == "seed0" and head["updates"] == 4 and head["ridge"] == .1
    assert tuple(head["arms"]) == ARMS
    for path, wanted in head["source_sha256"].items():
        assert digest(path) == wanted, path
    for key in ("checkpoint", "manifest"):
        assert digest(head[key + "_path"]) == head[key + "_sha256"]
    assert head["checkpoint_sha256"] == read_json(ROOT / "reports/gaussian_rgb_base_20261118/seed0.json")["checkpoint_sha256"]

    manifest = read_json(head["manifest_path"])
    rows = manifest["train"]
    assert (manifest["width"], manifest["height"]) == (320, 240)
    assert len(rows) == head["optimization_views"] == 644
    identities = {}
    cameras = {}
    expected_frames = [i for i in range(736) if i % 16 not in (6, 9)]
    for t, row in zip(expected_frames, rows, strict=True):
        path = Path(row["thermal"])
        camera = "right" if t % 2 else "left"
        assert re.fullmatch("Hair_dryer_dark_" + camera + "_thermal_" + f"{t:04d}" + r"\.png", path.name)
        assert abs(row["timestamp"] - t / 736) < 1e-12
        identities[camera, t] = path
        cameras[camera] = cameras.get(camera, 0) + 1
    assert cameras == {"left": 322, "right": 322}
    ref = {Path(f): d for f, d in head["inputs_sha256"].items()}
    assert set(ref) == set(identities.values())
    for path, wanted in ref.items():
        assert digest(path) == wanted, path
    targets, shifted_targets = [], []
    for k, (item, (camera, t)) in enumerate(zip(head["inputs"], identities, strict=True)):
        other = (t + 368) % 736
        assert (item["row"], item["camera"], item["original_frame"], item["wrong_frame"]) == (k, camera, t, other)
        right, wrong = Path(item["thermal"]), Path(item["wrong_thermal"])
        assert (right, wrong) == (identities[camera, t], identities[camera, other])
        assert right != wrong
        targets.append(right)
        shifted_targets.append(wrong)
    assert sorted(targets) == sorted(shifted_targets) and len(set(targets)) == 644
    history = head["history"]
    assert [v["completed_updates"] for v in history] == list(range(5))
    assert all(h["visible_gaussians"] == history[0]["visible_gaussians"] for h in history[:-1])
    n = head["point_count"]
    folder = ROOT / "artifacts/rgb_thermal_alternation/seed0/heads"
    assert folder == Path(head["weights_dir"])
    colors, params, series = {}, {}, {}
    for arm in ARMS:
        path = folder / f"{arm}.npz"
        oid = digest(path)
        assert oid == head["weights_sha256"][arm]
        with np.load(path, allow_pickle=False) as blob:
            assert blob.files == ["thermal_dc"]
            dc = blob["thermal_dc"]
        assert dc.shape == (n, 1, 3) and dc.dtype == np.float32 and np.isfinite(dc).all()
        color = np.float32(.5) + np.float32(.28209479177387814) * dc[:, 0]
        assert np.isfinite(color).all() and 0 <= color.min() and color.max() <= 1
        colors[arm] = color
        sse = np.array([v["squared_error"][arm] for v in history])
        objective = np.array([v["objective"][arm] for v in history])
        psnr = -10 * np.log10(sse / (len(rows) * manifest["height"] * manifest["width"] * 3))
        np.testing.assert_allclose(psnr, [v["training_psnr_db"][arm] for v in history], rtol=0, atol=2e-12)
        assert (np.diff(objective) < 0).all() and (np.diff(sse) < 0).all()
        assert objective[0] == sse[0]
        penalty = .1 * np.square(color.astype(np.float64) - .5).sum()
        assert math.isclose(penalty, objective[-1] - sse[-1], rel_tol=1e-7)
        params[arm] = dict(sha256=oid, bytes=path.stat().st_size, shape=list(dc.shape), dtype=str(dc.dtype),
                           penalty_from_native_color=penalty, nonneutral_points=int(np.any(dc != 0, axis=2).sum()),
                           color_min=float(color.min()), color_max=float(color.max()))
        series[arm] = dict(sse=sse.tolist(), objective=objective.tolist(), pooled_heat_psnr_db=psnr.tolist())
    delta = np.abs(colors["candidate"] - colors["wrongtime"])
    different = np.any(delta != 0, axis=1)
    visible = history[0]["visible_gaussians"]
    assert 0 < different.sum() <= visible <= n
    return dict(status="verified", source_receipt_sha256=digest(headfile),
                audited_sources=len(head["source_sha256"]), checkpoint_sha256=head["checkpoint_sha256"],
                manifest_sha256=head["manifest_sha256"], training_rows=len(rows), unique_optimization_heat_files=len(ref),
                rows_by_camera=cameras, closed_involutive_shift=368, heldout_images_read=0,
                process=dict(pid=exited["pid"], actual_exit_code=exited["actual_exit_code"],
                             started_utc=exited["started_utc"], finished_utc=exited["finished_utc"],
                             elapsed_seconds=(timestamps[-1]-timestamps[0]).total_seconds(),
                             file_sha256={p.name: digest(p) for p in sorted(proc.iterdir())}),
                visible_points=visible, points=n, visible_fraction=visible/n, params=params, history=series,
                native_colors_differ_on_points=int(different.sum()),
                mean_abs_color_difference_over_different_points=float(delta[different].mean(dtype=np.float64)),
                max_abs_color_difference=float(delta.max()))


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, allow_nan=False))
