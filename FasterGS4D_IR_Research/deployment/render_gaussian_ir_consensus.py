"""Render four learned Gaussian color updates and export the candidate as a native final.pt."""
import argparse
import binascii
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import sys
import time
import zipfile

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from PIL import Image

import gaussian_cpu_geometry as geometry
import gaussian_cpu_render as renderer
from build_gaussian_cpu_blend import blend, sha

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("uniform", "rgb_only", "candidate", "wrongtime")
GROUPS = ("cpu_base", "uniform_update", "rgb_only", "candidate", "wrongtime")
SH0 = "gaussians._sh_coefficients_0"


def load_updates(model, weights, digests):
    models = {"cpu_base": model}
    if set(digests) != set(ARMS):
        raise ValueError("Expected four fitted weight hashes")
    for arm, group in zip(ARMS, GROUPS[1:], strict=True):
        path = weights / f"{arm}.npz"
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digests[arm]:
                raise ValueError(f"Fit receipt and {arm} weight file differ")
            f.seek(0)
            with np.load(f, allow_pickle=False) as saved:
                if saved.files != ["delta_sh0"]:
                    raise ValueError(f"Unexpected fields for {arm}")
                delta = saved["delta_sh0"]
        if delta.dtype != np.float32 or delta.shape != model["sh0"].shape or not np.isfinite(delta).all():
            raise ValueError(f"Invalid {arm} SH0 update")
        with np.errstate(over="raise", invalid="raise"):
            models[group] = dict(model, sh0=np.add(model["sh0"], delta, dtype=np.float32))
    return models


def render_groups(models, row):
    ids, params, camera = renderer.project(models["cpu_base"], row)
    features = np.column_stack([renderer._rgb_sh(models[group], ids, camera) for group in GROUPS])
    image, trans = blend(params, features, np.zeros(features.shape[1], np.float32), renderer.HEIGHT, renderer.WIDTH)
    if not np.isfinite(image).all() or not np.isfinite(trans).all():
        raise ArithmeticError("Nonfinite Gaussian rasterization")
    np.clip(image, 0, 1, out=image)
    return dict(zip(GROUPS, np.split(image, len(GROUPS), axis=2), strict=True)), len(ids)


def _sh0_entry(archive, shape):
    names = archive.namelist()
    header, = [n for n in names if n.endswith("/data.pkl")]
    prefix = header.rsplit("/", 1)[0]
    if len(set(names)) != len(names) or archive.getinfo(header).file_size > 1 << 20 or archive.read(prefix + "/byteorder") != b"little":
        raise ValueError("Invalid native checkpoint directory or byte order")
    state = geometry._MetadataReader(io.BytesIO(archive.read(header))).load()["model_state_dict"]
    layout = state[SH0]
    if (layout.shape != shape or layout.offset != 0 or layout.strides != (3, 3, 1)
            or layout.storage[1] != int(np.prod(shape)) or any(
                isinstance(v, geometry._TensorLayout) and v.storage[0] == layout.storage[0]
                for k, v in state.items() if k != SH0)):
        raise ValueError("Expected one complete, unaliased, contiguous RGB SH0 storage")
    entry = archive.getinfo(f"{prefix}/data/{layout.storage[0]}")
    if (entry.compress_type != zipfile.ZIP_STORED or entry.file_size != layout.storage[1] * 4
            or entry.compress_size != entry.file_size or entry.flag_bits & 1):
        raise ValueError("Invalid native SH0 ZIP storage")
    return entry


def _locate_patch(f, archive, entry):
    """Find the stored payload and CRC fields while preserving PyTorch's original alignment and ZIP64 records."""
    f.seek(entry.header_offset)
    local = f.read(30)
    name_size, extra_size = struct.unpack_from("<HH", local, 26)
    if local[:4] != b"PK\x03\x04" or f.read(name_size) != entry.filename.encode("ascii"):
        raise ValueError("Local and central ZIP names differ")
    payload = f.tell() + extra_size
    crc_offsets = []
    local_crc, = struct.unpack_from("<I", local, 14)
    if not entry.flag_bits & 8 or local_crc != 0:
        crc_offsets.append(entry.header_offset + 14)
    if entry.flag_bits & 8:
        descriptor = payload + entry.file_size
        f.seek(descriptor)
        crc_offsets.append(descriptor + (4 if f.read(4) == b"PK\x07\x08" else 0))
    f.seek(archive.start_dir)
    for _ in archive.infolist():
        pos = f.tell()
        central = f.read(46)
        if central[:4] != b"PK\x01\x02":
            raise ValueError("Invalid ZIP central directory header")
        name_size, extra_size, comment_size = struct.unpack_from("<HHH", central, 28)
        if f.read(name_size) == entry.filename.encode("ascii"):
            crc_offsets.append(pos + 16)
            break
        f.seek(extra_size + comment_size, 1)
    else:
        raise ValueError("SH0 central directory entry not found")
    for pos in crc_offsets:
        f.seek(pos)
        if f.read(4) != struct.pack("<I", entry.CRC):
            raise ValueError("SH0 CRC mismatch in native ZIP metadata")
    return payload, crc_offsets


def export_candidate(source, source_sha, expected, destination):
    """Copy the original archive byte-for-byte, then change only the SH0 payload and its CRC fields."""
    if expected.dtype != np.float32 or expected.ndim != 3 or expected.shape[1:] != (1, 3):
        raise ValueError("Expected updated FP32 [N,1,3] SH0")
    destination.parent.mkdir(parents=True, exist_ok=False)
    temp = destination.with_suffix(".partial")
    copied = hashlib.sha256()
    with source.open("rb") as src, temp.open("xb") as dst:
        while block := src.read(4 << 20):
            copied.update(block)
            dst.write(block)
    if copied.hexdigest() != source_sha:
        raise ValueError("Export base checkpoint digest mismatch")
    new_data = memoryview(np.ascontiguousarray(expected, dtype="<f4")).cast("B")
    crc = binascii.crc32(new_data)
    with temp.open("r+b") as f:
        with zipfile.ZipFile(f) as archive:
            entry = _sh0_entry(archive, expected.shape)
            payload, crc_offsets = _locate_patch(f, archive, entry)
        f.seek(payload)
        f.write(new_data)
        for offset in crc_offsets:
            f.seek(offset)
            f.write(struct.pack("<I", crc))
    verified = {}
    with zipfile.ZipFile(source) as original, zipfile.ZipFile(temp) as updated:
        if original.namelist() != updated.namelist():
            raise ValueError("Export changed native ZIP directory")
        for name in original.namelist():
            with original.open(name) as old, updated.open(name) as new:
                old_hash = hashlib.file_digest(old, "sha256").hexdigest()
                new_hash = hashlib.file_digest(new, "sha256").hexdigest()
            expected_hash = hashlib.sha256(new_data).hexdigest() if name == entry.filename else old_hash
            if new_hash != expected_hash:
                raise ValueError(f"Candidate checkpoint failed entry verification: {name}")
            verified[name] = new_hash
    digest = sha(temp)
    loaded = geometry.load_model(temp, digest)
    if not np.array_equal(loaded["sh0"], expected):
        raise ValueError("Reopened native checkpoint has different Gaussian RGB coefficients")
    del loaded
    temp.rename(destination)
    return dict(path=str(destination), sha256=digest, bytes=destination.stat().st_size, base_sha256=source_sha,
                sh0_entry=entry.filename, sh0_payload_offset=payload, sh0_crc_offsets=crc_offsets,
                original_crc32=f"{entry.CRC:08x}", updated_crc32=f"{crc:08x}", member_sha256=verified,
                load_model_sh0_equal=True, torch_runtime_tested=False)


def bind(args):
    fit = json.loads(args.fit_receipt.read_bytes())
    checkpoint, native, manifest = renderer.split_paths(args.split)
    manifest_hash = sha(manifest)
    if (fit["status"] != "complete" or fit["split"] != args.split
            or fit["checkpoint_sha256"] != checkpoint["sha256"] or fit["manifest_sha256"] != manifest_hash):
        raise ValueError("Fit receipt does not match the requested native checkpoint and split")
    calibration_path = ROOT / f"reports/gaussian_cpu_render_20261118/{args.split}.json"
    calibration = json.loads(calibration_path.read_bytes())
    if (calibration["pass"] is not True or calibration["split"] != args.split
            or calibration["checkpoint_sha256"] != checkpoint["sha256"] or calibration["manifest_sha256"] != manifest_hash):
        raise ValueError("Independent CPU renderer calibration has not passed for this model and split")
    sources = {p: sha(Path(p)) for p in calibration["sources"]}
    if sources != calibration["sources"]:
        raise ValueError("Calibrated renderer or native kernels have changed")
    sources[str(Path(__file__).resolve())] = sha(Path(__file__))
    data = json.loads(manifest.read_bytes())
    expected = (736, 736) if args.split == "official" else (644, 92)
    if ((len(data["train"]), len(data["test"])) != expected or (data["width"], data["height"]) != (320, 240)
            or {p.name for p in native.glob("*.png")} != {f"{i:05d}.png" for i in range(expected[1])}):
        raise ValueError("Native render file set or manifest dimensions differ")
    for frame in calibration["frames"]:
        if sha(native / f"{frame['index']:05d}.png") != frame["native_sha256"]:
            raise ValueError("Native baseline image changed since calibration")
    binding = dict(checkpoint=checkpoint, manifest=str(manifest), manifest_sha256=manifest_hash,
                   fit_receipt=str(args.fit_receipt), fit_receipt_sha256=sha(args.fit_receipt),
                   weights_root=str(args.weights), weights_sha256=fit["weights_sha256"],
                   calibration=str(calibration_path), calibration_sha256=sha(calibration_path), sources_sha256=sources,
                   native_render_root=str(native), pred_root=str(args.pred_root))
    return binding, data["test"], native


def run(args):
    started = time.monotonic()
    now = datetime.now(timezone.utc)
    args.out.mkdir(parents=True, exist_ok=True)
    report = args.out / "render.json"
    with report.open("x", encoding="utf-8") as f:
        f.write("{}\n")
    result = dict(schema="gaussian_ir_consensus.render.v1", split=args.split, status="running",
                  pid=os.getpid(), started_utc=now.isoformat(), quality_claims_allowed=False, frames=[])
    try:
        binding, rows, native = bind(args)
        result.update(binding)
        if any((args.pred_root / g).exists() for g in GROUPS):
            raise FileExistsError("A prediction group already exists")
        checkpoint = binding["checkpoint"]
        models = load_updates(geometry.load_model(checkpoint["path"], checkpoint["sha256"]),
                              args.weights, binding["weights_sha256"])
        run_id = f"gaussian_ir_consensus_{args.split}_candidate_{now:%Y%m%dT%H%M%SZ}_{os.getpid()}"
        destination = ROOT / "output/FasterGS4D" / run_id / "checkpoints/final.pt"
        result["candidate_checkpoint"] = export_candidate(Path(checkpoint["path"]), checkpoint["sha256"],
                                                         models["candidate"]["sh0"], destination)
        for group in GROUPS:
            (args.pred_root / group).mkdir(parents=True)
        for i, row in enumerate(rows):
            start = time.monotonic()
            filename = f"{i:05d}.png"
            images, count = render_groups(models, row)
            audit = renderer.compare_native(images["cpu_base"], native / filename)
            hashes = {}
            for group, image in images.items():
                path = args.pred_root / group / filename
                Image.fromarray(renderer.to_png_codes(image)).save(path)
                hashes[group] = sha(path)
            result["frames"].append(dict(index=i, manifest_rgb_identity=row["rgb"], timestamp=row["timestamp"],
                                         filename=filename, native_audit=audit, png_sha256=hashes,
                                         projected=count, seconds=time.monotonic()-start))
            if (i+1) % 32 == 0:
                print(f"Rendered {i+1}/{len(rows)}", flush=True)
        failed = [r["index"] for r in result["frames"] if not r["native_audit"]["passed"]]
        result.update(cpu_native_failed_indices=failed, quality_claims_allowed=not failed,
                      status="cpu_native_gate_failed" if failed else "complete")
        return 1 if failed else 0
    except BaseException as error:
        result.update(status="failed", error=dict(type=type(error).__name__, message=str(error)))
        raise
    finally:
        result.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-started)
        temp = report.with_suffix(".json.tmp")
        temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("seed0", "seed1", "official"), required=True)
    for arg in ("--fit-receipt", "--weights", "--out", "--pred-root"):
        parser.add_argument(arg, required=True, type=lambda value: Path(value).resolve())
    raise SystemExit(run(parser.parse_args()))
