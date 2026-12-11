"""Render independently projected Gaussian center updates and export the candidate final.pt."""
import argparse
import binascii
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import time
import zipfile

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from PIL import Image

import gaussian_cpu_geometry as geometry
import gaussian_cpu_render as renderer
import render_gaussian_ir_consensus as previous
from build_gaussian_cpu_blend import blend, sha

ROOT = renderer.ROOT
ARMS = ("rgb_only", "candidate", "wrongtime", "curvature_only")
GROUPS = ("cpu_base", *ARMS)
MEANS = "gaussians._spatial_means"


def load_updates(base, weights, digests):
    if set(digests) != set(ARMS):
        raise ValueError("Expected a digest for each registered center-update arm")
    models = {"cpu_base": base}
    for arm in ARMS:
        path = weights / f"{arm}.npz"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digests[arm]:
                raise ValueError(f"Weight digest mismatch for {arm}")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as data:
                if data.files != ["delta_means"]:
                    raise ValueError(f"Unexpected weight fields for {arm}")
                delta = data["delta_means"]
        if delta.dtype != np.float32 or delta.shape != base["means"].shape or not np.isfinite(delta).all():
            raise ValueError(f"Expected finite FP32 center updates matching the base for {arm}")
        with np.errstate(over="raise", invalid="raise"):
            means = np.add(base["means"], delta, dtype=np.float32)
        means.setflags(write=False)
        models[arm] = dict(base, means=means)
    return models


def render_groups(models, row):
    images, counts = {}, {}
    for group in GROUPS:
        model = models[group]
        ids, params, camera = renderer.project(model, row)
        rgb = renderer._rgb_sh(model, ids, camera)
        image, trans = blend(params, rgb, np.zeros(3, np.float32), renderer.HEIGHT, renderer.WIDTH)
        if not np.isfinite(image).all() or not np.isfinite(trans).all():
            raise ArithmeticError(f"Nonfinite raster output for {group}")
        images[group] = np.clip(image, 0, 1, out=image)
        counts[group] = len(ids)
    return images, counts


def tensor_storages(value):
    if isinstance(value, geometry._TensorLayout):
        yield value.storage[0]
    elif isinstance(value, dict):
        for item in value.values():
            yield from tensor_storages(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from tensor_storages(item)


def means_entry(archive, shape):
    names = archive.namelist()
    header, = (n for n in names if n.endswith("/data.pkl"))
    prefix = header.rsplit("/", 1)[0]
    if (len(set(names)) != len(names) or archive.getinfo(header).file_size > 1 << 20
            or archive.read(prefix + "/byteorder") != b"little"):
        raise ValueError("Unexpected native ZIP metadata")
    metadata = geometry._MetadataReader(io.BytesIO(archive.read(header))).load()
    layout = metadata["model_state_dict"][MEANS]
    if (not isinstance(layout, geometry._TensorLayout) or layout.shape != shape or layout.offset != 0
            or layout.strides != (3, 1) or layout.storage[1] != int(np.prod(shape))
            or sum(key == layout.storage[0] for key in tensor_storages(metadata)) != 1):
        raise ValueError("Expected one unaliased contiguous spatial means storage")
    entry = archive.getinfo(f"{prefix}/data/{layout.storage[0]}")
    if (entry.compress_type != zipfile.ZIP_STORED or entry.file_size != layout.storage[1] * 4
            or entry.compress_size != entry.file_size or entry.flag_bits & 1):
        raise ValueError("Invalid native spatial means ZIP entry")
    return entry


def export_candidate(source, source_sha, expected, destination):
    if (expected.dtype != np.float32 or expected.ndim != 2 or expected.shape[1] != 3
            or not np.isfinite(expected).all()):
        raise ValueError("Expected finite FP32 [N,3] updated means")
    destination.parent.mkdir(parents=True, exist_ok=False)
    temp = destination.with_suffix(".partial")
    copied = hashlib.sha256()
    with source.open("rb") as src, temp.open("xb") as dst:
        while block := src.read(4 << 20):
            copied.update(block)
            dst.write(block)
    if copied.hexdigest() != source_sha:
        raise ValueError("Export checkpoint base digest mismatch")
    data = memoryview(np.ascontiguousarray(expected, dtype="<f4")).cast("B")
    crc = binascii.crc32(data)
    with temp.open("r+b") as stream:
        with zipfile.ZipFile(stream) as archive:
            entry = means_entry(archive, expected.shape)
            offset, crcs = previous._locate_patch(stream, archive, entry)
        stream.seek(offset)
        stream.write(data)
        for pos in crcs:
            stream.seek(pos)
            stream.write(struct.pack("<I", crc))
    members = {}
    with zipfile.ZipFile(source) as original, zipfile.ZipFile(temp) as updated:
        if original.namelist() != updated.namelist():
            raise ValueError("Native ZIP member directory changed")
        for name in original.namelist():
            with original.open(name) as old, updated.open(name) as new:
                old_hash = hashlib.file_digest(old, "sha256").hexdigest()
                new_hash = hashlib.file_digest(new, "sha256").hexdigest()
            if new_hash != (hashlib.sha256(data).hexdigest() if name == entry.filename else old_hash):
                raise ValueError(f"Unexpected native ZIP member contents for {name}")
            members[name] = new_hash
    digest = sha(temp)
    loaded = geometry.load_model(temp, digest)
    if not np.array_equal(loaded["means"], expected):
        raise ValueError("Reopened final checkpoint spatial means differ")
    del loaded  # Release the Windows file mappings before publishing the verified archive.
    temp.rename(destination)
    return dict(path=str(destination), sha256=digest, base_sha256=source_sha, bytes=destination.stat().st_size,
                means_entry=entry.filename, means_payload_offset=offset, means_crc_offsets=crcs,
                original_crc32=f"{entry.CRC:08x}", updated_crc32=f"{crc:08x}", member_sha256=members,
                load_model_means_equal=True, torch_runtime_tested=False)


def bind(args):
    binding, rows, native = previous.bind(args)
    raw = args.fit_receipt.read_bytes()
    fit = json.loads(raw)
    experiment = getattr(args, "experiment", "gaussian_center_update")
    if experiment == "center_mixture":
        if (fit.get("schema") != "center_mixture.training.v1" or fit["calibration_views"] != 64
                or fit["optimization_views"] != (736 if args.split == "official" else 644)):
            raise ValueError("Expected the fitted center-mixture training receipt for this split")
    elif experiment != "gaussian_center_update" or fit.get("schema") is not None or "proposal_indices" in fit:
        raise ValueError("Expected the original full-data Gaussian center-update training receipt")
    if (hashlib.sha256(raw).hexdigest() != binding["fit_receipt_sha256"]
            or set(fit["arms"]) != set(ARMS) or len(fit["arms"]) != len(ARMS)
            or Path(fit["weights_dir"]).resolve() != args.weights
            or Path(fit["checkpoint_path"]).resolve() != Path(binding["checkpoint"]["path"]).resolve()
            or Path(fit["manifest_path"]).resolve() != Path(binding["manifest"]).resolve()):
        raise ValueError("Center fit receipt and render inputs disagree")
    binding["point_count"] = fit["point_count"]
    binding["sources_sha256"][str(Path(__file__).resolve())] = sha(Path(__file__))
    return binding, rows, native


def run(args):
    start = time.monotonic()
    now = datetime.now(timezone.utc)
    args.out.mkdir(parents=True, exist_ok=True)
    report = args.out / "render.json"
    experiment = getattr(args, "experiment", "gaussian_center_update")
    result = dict(schema=f"{experiment}.render.v1", split=args.split, status="running",
                  pid=os.getpid(), started_utc=now.isoformat(), quality_claims_allowed=False, frames=[])
    with report.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    try:
        binding, rows, native = bind(args)
        result.update(binding)
        if any((args.pred_root / g).exists() for g in GROUPS):
            raise FileExistsError("A prediction group already exists")
        checkpoint = binding["checkpoint"]
        base = geometry.load_model(checkpoint["path"], checkpoint["sha256"])
        if len(base["means"]) != binding["point_count"]:
            raise ValueError("Model and fit point counts differ")
        models = load_updates(base, args.weights, binding["weights_sha256"])
        run_id = f"{experiment}_{args.split}_candidate_{now:%Y%m%dT%H%M%SZ}_{os.getpid()}"
        destination = ROOT / "output/FasterGS4D" / run_id / "checkpoints/final.pt"
        result["candidate_checkpoint"] = export_candidate(Path(checkpoint["path"]), checkpoint["sha256"],
                                                         models["candidate"]["means"], destination)
        for group in GROUPS:
            (args.pred_root / group).mkdir(parents=True)
        for i, row in enumerate(rows):
            frame_start = time.monotonic()
            name = f"{i:05d}.png"
            images, counts = render_groups(models, row)
            audit = renderer.compare_native(images["cpu_base"], native / name)
            hashes = {}
            for group, image in images.items():
                path = args.pred_root / group / name
                Image.fromarray(renderer.to_png_codes(image)).save(path)
                hashes[group] = sha(path)
            result["frames"].append(dict(index=i, filename=name, manifest_rgb_identity=row["rgb"],
                                         timestamp=row["timestamp"], native_audit=audit, png_sha256=hashes,
                                         projected=counts, seconds=time.monotonic()-frame_start))
            if (i + 1) % 32 == 0:
                print(f"Rendered {i + 1}/{len(rows)}", flush=True)
        failed = [frame["index"] for frame in result["frames"] if not frame["native_audit"]["passed"]]
        result.update(cpu_native_failed_indices=failed, quality_claims_allowed=not failed,
                      status="cpu_native_gate_failed" if failed else "complete")
        return int(bool(failed))
    except BaseException as error:
        result.update(status="failed", error=dict(type=type(error).__name__, message=str(error)))
        raise
    finally:
        result.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-start)
        temp = report.with_suffix(".json.tmp")
        temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("gaussian_center_update", "center_mixture"), default="gaussian_center_update")
    parser.add_argument("--split", choices=("seed0", "seed1", "official"), required=True)
    for arg in ("--fit-receipt", "--weights", "--out", "--pred-root"):
        parser.add_argument(arg, required=True, type=lambda value: Path(value).resolve())
    raise SystemExit(run(parser.parse_args()))
