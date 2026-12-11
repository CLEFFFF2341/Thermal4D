"""Render six fitted RGB SH0 updates on a fixed IR-trained scene; export and reopen the native candidate."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from PIL import Image

import gaussian_cpu_geometry as geometry
import gaussian_cpu_render as renderer
import render_gaussian_ir_consensus as native
from build_gaussian_cpu_blend import blend, sha

ROOT = renderer.ROOT
METHOD = "registered_ir_structure"
ARMS = ("candidate", "raw_ir", "wrongtime", "rgb_orientation", "isotropic", "rgb_pixel")
GROUPS = ("cpu_base", *ARMS)
CHECKPOINT = {
    "seed0": "f58e92344906b0b9c811901022a8350c723ed472d760255ff25c42106aeb94ef",
    "seed1": "94f03ef32df3ee958643796ceebaad67a7ec1b0cf1bfdc8f7e9a80e6ac67917d",
    "official": "ab22577f0bb7a6f1ce2898ab26fa551d4c3ff6f50d6f07fc6854a2e53cca0f0a",
}


def read(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def load_updates(base, weights, digests):
    if set(digests) != set(ARMS):
        raise ValueError("Expected exactly the six registered SH0 proposals")
    models = {"cpu_base": base}
    for arm in ARMS:
        with (weights / f"{arm}.npz").open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digests[arm]:
                raise ValueError(f"Fitted parameter SHA mismatch for {arm}")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as data:
                if data.files != ["delta_sh0"]:
                    raise ValueError(f"Unexpected NPZ fields for {arm}")
                delta = data["delta_sh0"]
        sh0 = base["sh0"]
        if delta.dtype != np.float32 or delta.shape != sh0.shape or not np.isfinite(delta).all():
            raise ValueError(f"Expected finite native FP32 [N,1,3] SH0 offsets for {arm}")
        with np.errstate(over="raise", invalid="raise"):
            updated = np.add(sh0, delta, dtype=np.float32)
        updated.setflags(write=False)
        models[arm] = dict(base, sh0=updated)
    return models


def reopen_candidate(models, path, expected_sha):
    # Only RGB SH0 differs in the verified archive. Project with its reopened
    # geometry and evaluate its reopened SH coefficients in every test view.
    loaded = geometry.load_model(path, expected_sha)
    if not np.array_equal(loaded["sh0"], models["candidate"]["sh0"]):
        raise ValueError("Published candidate's SH0 differs from the fitted native tensor")
    models["candidate"] = loaded


def render_groups(models, row):
    ids, params, camera = renderer.project(models["candidate"], row)
    features = np.column_stack([renderer._rgb_sh(models[g], ids, camera) for g in GROUPS])
    image, trans = blend(params, features, np.zeros(features.shape[1], np.float32), renderer.HEIGHT, renderer.WIDTH)
    if not np.isfinite(image).all() or not np.isfinite(trans).all():
        raise ArithmeticError("Nonfinite SH0 render")
    np.clip(image, 0, 1, out=image)
    return dict(zip(GROUPS, np.split(image, len(GROUPS), axis=2), strict=True)), len(ids)


def bind(split, report, weights, pred_root):
    fit_path, calibration_path = report/"training.json", report/"base_calibration.json"
    fit, fit_sha = read(fit_path)
    calibration, cal_sha = read(calibration_path)
    checkpoint, native_dir, manifest = renderer.split_paths(split)
    data, manifest_sha = read(manifest)
    n_train, n = (736, 736) if split == "official" else (644, 92)
    if (fit["schema"] != METHOD+".training.v1" or fit["status"] != "complete" or fit["split"] != split
            or set(fit["arms"]) != set(ARMS) or len(fit["arms"]) != len(ARMS)
            or set(fit["weights_sha256"]) != set(ARMS) or fit["optimization_views"] != n_train
            or fit["checkpoint_sha256"] != CHECKPOINT[split] or checkpoint["sha256"] != CHECKPOINT[split]
            or Path(fit["checkpoint_path"]).resolve() != Path(checkpoint["path"]).resolve()
            or Path(fit["manifest_path"]).resolve() != manifest.resolve() or fit["manifest_sha256"] != manifest_sha
            or Path(fit["weights_dir"]).resolve() != weights.resolve()
            or (data["width"], data["height"], len(data["train"]), len(data["test"])) != (320, 240, n_train, n)):
        raise ValueError("SH0 fit, native IR checkpoint or view manifest identity differs")
    if "base_calibration_sha256" in fit:
        if (fit["base_calibration_sha256"] != cal_sha
                or Path(fit["base_calibration"]).resolve() != calibration_path.resolve()):
            raise ValueError("Fitter used a different baseline calibration")
    elif fit["source_sha256"].get(str(calibration_path)) != cal_sha:
        raise ValueError("Training receipt does not bind the baseline calibration")
    if (calibration["pass"] is not True or calibration["split"] != split
            or calibration["checkpoint_sha256"] != checkpoint["sha256"] or calibration["manifest_sha256"] != manifest_sha
            or [r["index"] for r in calibration["frames"]] != list(range(0, n, n//4))):
        raise ValueError("Independent four-view CPU calibration mismatch")
    for r in calibration["frames"]:
        if (r["passed"] is not True or not 0 <= r["mean_code_difference"] <= .25
                or not 0 <= r["fraction_over_two"] <= .001
                or sha(native_dir/f"{r['index']:05d}.png") != r["native_sha256"]):
            raise ValueError("Four-view CPU calibration failed or the native PNG changed")
    if sorted(p.name for p in native_dir.glob("*.png")) != [f"{i:05d}.png" for i in range(n)]:
        raise ValueError("Missing native IR-model reference images")
    sources = {p: sha(Path(p)) for p in calibration["sources"]}
    if sources != calibration["sources"]:
        raise ValueError("Calibrated CPU render sources changed")
    for p in (Path(__file__).resolve(), Path(native.__file__).resolve()):
        sources[str(p)] = sha(p)
    return dict(checkpoint=checkpoint, manifest=str(manifest), manifest_sha256=manifest_sha,
                fit_receipt=str(fit_path), fit_receipt_sha256=fit_sha,
                calibration=str(calibration_path), calibration_sha256=cal_sha, sources_sha256=sources,
                point_count=fit["point_count"], weights_root=str(weights), weights_sha256=fit["weights_sha256"],
                native_render_root=str(native_dir), pred_root=str(pred_root)), data["test"]


def run(split):
    started = time.monotonic()
    report = ROOT / f"reports/{METHOD}_20261118/{split}"
    artifacts = ROOT / f"artifacts/{METHOD}/{split}"
    weights, destination = artifacts/"weights", artifacts/"candidate/final.pt"
    pred_root = ROOT / f"output/{METHOD}_20261118/{split}"
    receipt = report / "render/render.json"
    if receipt.exists() or destination.parent.exists() or pred_root.exists():
        raise FileExistsError("Expected fresh render receipt, candidate and predictions for this split")
    result = dict(schema=METHOD+".render.v1", split=split, started_utc=datetime.now(timezone.utc).isoformat(),
                  pid=os.getpid(), status="running", quality_claims_allowed=False, frames=[])
    receipt.parent.mkdir(exist_ok=True, parents=True)
    with receipt.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    try:
        binding, rows = bind(split, report, weights, pred_root)
        result.update(binding)
        ckpt = binding["checkpoint"]
        base = geometry.load_model(ckpt["path"], ckpt["sha256"])
        if len(base["means"]) != binding["point_count"]:
            raise ValueError("Gaussian count differs from fit")
        models = load_updates(base, weights, binding["weights_sha256"])
        export = native.export_candidate(Path(ckpt["path"]), ckpt["sha256"], models["candidate"]["sh0"], destination)
        reopen_candidate(models, destination, export["sha256"])
        result.update(candidate_checkpoint=export, candidate_rendered_from_reopened_final=True)
        pred_root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=pred_root.parent) as tmp:
            stage = Path(tmp)/"frames"
            for group in GROUPS:
                (stage/group).mkdir(parents=True)
            for i, row in enumerate(rows):
                tick = time.monotonic()
                filename = f"{i:05d}.png"
                images, count = render_groups(models, row)
                audit = renderer.compare_native(images["cpu_base"], Path(binding["native_render_root"])/filename)
                pngs = {}
                for group, image in images.items():
                    path = stage/group/filename
                    Image.fromarray(renderer.to_png_codes(image)).save(path)
                    pngs[group] = sha(path)
                result["frames"].append(dict(index=i, filename=filename, manifest_rgb_identity=row["rgb"],
                                             timestamp=row["timestamp"], native_audit=audit, png_sha256=pngs,
                                             projected=count, seconds=time.monotonic()-tick))
                if (i+1) % 32 == 0 or i+1 == len(rows):
                    print(f"{split} rendered {i+1}/{len(rows)}", flush=True)
            stage.rename(pred_root)
        failed = [f["index"] for f in result["frames"] if not f["native_audit"]["passed"]]
        result.update(cpu_native_failed_indices=failed, quality_claims_allowed=not failed,
                      status="cpu_native_gate_failed" if failed else "complete")
        return int(bool(failed))
    except BaseException as error:
        result.update(status="failed", error=dict(type=type(error).__name__, message=str(error)))
        raise
    finally:
        result.update(elapsed_seconds=time.monotonic()-started, finished_utc=datetime.now(timezone.utc).isoformat())
        temp = receipt.with_suffix(".json.tmp")
        temp.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        temp.replace(receipt)


def self_check():
    import importlib.util
    import zipfile
    fixture_path = ROOT/"reports/gaussian_center_update_20261118/verify_render.py"
    spec = importlib.util.spec_from_file_location("synthetic_native_checkpoint", fixture_path)
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    with tempfile.TemporaryDirectory(dir=ROOT/".runtime") as tmp:
        folder = Path(tmp)
        source = folder/"base.pt"
        tensors = fixture.checkpoint(source)
        base_sha = sha(source)
        base = geometry.load_model(source, base_sha)
        weights, dest = folder/"weights", folder/"candidate/final.pt"
        weights.mkdir()
        deltas, hashes = {}, {}
        for i, arm in enumerate(ARMS, start=1):
            delta = np.arange(-4, 5, dtype=np.float32).reshape(3,1,3) * (.02*i)
            path = weights/f"{arm}.npz"
            np.savez(path, delta_sh0=delta)
            deltas[arm], hashes[arm] = delta, sha(path)
        models = load_updates(base, weights, hashes)
        exported = native.export_candidate(source, base_sha, models["candidate"]["sh0"], dest)
        reopen_candidate(models, dest, exported["sha256"])
        assert Path(models["candidate"]["sh0"].filename) == dest
        images, _ = render_groups(models, dict(c2w=np.eye(4).tolist(), timestamp=0., focal=40.))
        errors = {}
        for arm in GROUPS:
            changed = dict(tensors)
            if arm in deltas:
                changed["_sh_coefficients_0"] = tensors["_sh_coefficients_0"] + deltas[arm]
            direct, _ = fixture.dense_reference(changed, tensors["_spatial_means"])
            errors[arm] = float(np.max(np.abs(images[arm] - direct)))
            assert errors[arm] < 5e-6
        assert all(not np.array_equal(images[a], images["cpu_base"]) for a in ARMS)
        before, after = source.read_bytes(), dest.read_bytes()
        possible = np.zeros(len(before), bool)
        at = exported["sh0_payload_offset"]
        possible[at:at + base["sh0"].nbytes] = True
        for offset in exported["sh0_crc_offsets"]:
            possible[offset:offset+4] = True
        assert np.array_equal(np.frombuffer(before,np.uint8)[~possible], np.frombuffer(after,np.uint8)[~possible])
        with zipfile.ZipFile(dest) as z:
            assert z.testzip() is None
        del models, base
    return dict(passed=True, scope="Synthetic PyTorch-compatible ZIP and an independent dense FP64 pinhole renderer",
                groups=list(GROUPS), max_abs_rgb_difference_by_group=errors, candidate_reopened=True,
                only_sh0_and_crc_bytes_changed=True, archive_crc_check_passed=True,
                source_sha256={p.name: sha(p) for p in (Path(__file__), Path(native.__file__), Path(geometry.__file__),
                               Path(renderer.__file__), fixture_path, renderer.DLL)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--split", choices=CHECKPOINT)
    mode.add_argument("--self-check", action="store_true")
    parser.add_argument("--out", type=Path, help="Optional new synthetic self-check receipt")
    args = parser.parse_args()
    if args.self_check:
        record = self_check()
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("x", encoding="utf-8") as stream:
                json.dump(record, stream, indent=2, allow_nan=False)
                stream.write("\n")
        print(json.dumps(record))
    else:
        if args.out:
            parser.error("--out only applies to the synthetic self-check")
        raise SystemExit(run(args.split))
