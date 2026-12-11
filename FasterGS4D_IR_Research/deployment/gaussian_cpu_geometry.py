"""Read hash-bound FasterGS4D final checkpoints and precompute time-slice geometry.

Returned point IDs are the original row numbers. Arrays are float32 and read-only
except for the boolean quaternion validity mask, which is also read-only.
The packed conditional covariance order is xx,xy,xz,yy,yz,zz. SH and thermal DC
remain unactivated, in checkpoint layout. Temporal gating precedes camera culling.
"""
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import io
import math
from pathlib import PurePosixPath, PureWindowsPath
import pickle
import struct
import zipfile

import numpy as np


MIN_QUATERNION_NORM_SQUARED = np.float32(1e-8)
MIN_ALPHA = np.float32(1.0 / 255.0)
MIN_MARGINAL = np.float32(0.05)
CHUNK = 32768


@dataclass(frozen=True)
class _TensorLayout:
    storage: tuple
    offset: int
    shape: tuple
    strides: tuple


def _tensor_layout(storage, offset, shape, strides, *unused):
    return _TensorLayout(storage, offset, shape, strides)


class _MetadataReader(pickle.Unpickler):
    # Same restricted metadata approach as cpu_lpips_opencv.MetadataReader,
    # with inert pathlib values for the training-output directory. No Torch or
    # OpenCV imports, model constructors, device allocations, or archive extraction.
    def find_class(self, module, name):
        allowed = {
            ("collections", "OrderedDict"): OrderedDict,
            ("torch", "FloatStorage"): "float32",
            ("torch._utils", "_rebuild_tensor_v2"): _tensor_layout,
            ("pathlib", "WindowsPath"): PureWindowsPath,
            ("pathlib", "PosixPath"): PurePosixPath,
        }
        if (module, name) not in allowed:
            raise ValueError(f"Unsupported checkpoint pickle global {module}.{name}")
        return allowed[module, name]

    def persistent_load(self, ref):
        if (type(ref) is not tuple or len(ref) != 5 or ref[:2] != ("storage", "float32")
                or type(ref[2]) is not str or not ref[2].isascii() or not ref[2].isdecimal()
                or type(ref[4]) is not int or ref[4] <= 0):
            raise ValueError("Unsupported checkpoint storage")
        return ref[2], ref[4]


def _map_storage(stream, archive, prefix, layout, shape):
    if not isinstance(layout, _TensorLayout) or layout.shape != shape or layout.offset != 0:
        raise ValueError(f"Expected a full tensor of shape {shape}")
    key, size = layout.storage
    strides = tuple(math.prod(shape[i + 1:]) for i in range(len(shape)))
    if size != math.prod(shape) or layout.strides != strides:
        raise ValueError(f"Unexpected contiguous layout for storage {key}")
    info = archive.getinfo(f"{prefix}/data/{key}")
    if (info.compress_type != zipfile.ZIP_STORED or info.flag_bits & 1
            or info.file_size != 4 * size or info.compress_size != info.file_size):
        raise ValueError(f"Unexpected ZIP storage {key}")
    stream.seek(info.header_offset)
    header = stream.read(30)
    if len(header) != 30 or header[:4] != b"PK\x03\x04":
        raise ValueError("Invalid ZIP local header")
    name_size, extra_size = struct.unpack_from("<HH", header, 26)
    if stream.read(name_size) != info.filename.encode("ascii"):
        raise ValueError("ZIP local and central names differ")
    return np.memmap(stream, dtype="<f4", mode="r", offset=stream.tell() + extra_size, shape=shape)


def _read_arrays(path, expected_sha256, *, rgb_only=False):
    with open(path, "rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected_sha256:
            raise ValueError(f"Checkpoint SHA-256 mismatch: {digest}")
        with zipfile.ZipFile(stream) as archive:
            names = archive.namelist()
            header, = (n for n in names if n.endswith("/data.pkl"))
            prefix = header.rsplit("/", 1)[0]
            if (len(names) != len(set(names)) or archive.getinfo(header).file_size > 1 << 20
                    or archive.read(f"{prefix}/byteorder") != b"little"):
                raise ValueError("Unexpected checkpoint metadata")
            metadata = _MetadataReader(io.BytesIO(archive.read(header))).load()
            state = metadata["model_state_dict"]
            degree = metadata["SH_DEGREE"]
            n, xyz = state["gaussians._spatial_means"].shape
            if type(degree) is not int or degree not in (1, 2, 3) or n < 1 or xyz != 3:
                raise ValueError("Unsupported checkpoint dimensions")
            schema = {
                "means": ("_spatial_means", (n, 3)), "means_t": ("_temporal_means", (n, 1)),
                "sh0": ("_sh_coefficients_0", (n, 1, 3)),
                "shrest": ("_sh_coefficients_rest", (n, (degree + 1) ** 2 - 1, 3)),
                "thermal_dc": ("thermal_dc", (n, 1, 3)),
                "log_xyz": ("_spatial_scales", (n, 3)), "log_t": ("_temporal_scales", (n, 1)),
                "left": ("_left_isoclinic_rotations", (n, 4)),
                "right": ("_right_isoclinic_rotations", (n, 4)),
                "logit": ("_opacities", (n, 1)),
            }
            if rgb_only:
                del schema["thermal_dc"]
                if (metadata.get("num_iterations_trained") != 30000 or degree != 3
                        or set(state) != {"gaussians." + key for key, _ in schema.values()}
                        or not all(isinstance(v, _TensorLayout) for v in state.values())):
                    raise ValueError("Expected the nine-tensor, SH3, 30k pure RGB checkpoint schema")
                keys = {v.storage[0] for v in state.values()}
                stored = {name for name in names if name.startswith(prefix + "/data/")}
                if len(keys) != len(state) or stored != {prefix + "/data/" + key for key in keys}:
                    raise ValueError("Pure RGB tensor storage is aliased, missing, or unexpected")
            arrays = {name: _map_storage(stream, archive, prefix, state["gaussians." + key], shape)
                      for name, (key, shape) in schema.items()}
            if rgb_only:
                arrays["thermal_dc"] = np.zeros((n, 1, 3), dtype=np.float32)
                arrays["thermal_dc"].setflags(write=False)
            return arrays, degree


def _rotation(left, right, valid):
    # Row-major expansion from kernels_forward.cuh:81-86. For masked points,
    # substitution of the unit quaternion only keeps the unused output finite.
    normalized = []
    for q in (left, right):
        norm_sq = np.sum(q * q, axis=1)
        if not np.isfinite(norm_sq).all():
            raise ValueError("Nonfinite quaternion norm")
        usable = norm_sq >= MIN_QUATERNION_NORM_SQUARED
        valid &= usable
        q = q / np.sqrt(np.where(usable, norm_sq, np.float32(1)))[:, None]
        q[~usable] = (1, 0, 0, 0)
        normalized.append(q.T)
    (a, b, c, d), (p, q, r, s) = normalized
    rows = [
        [a*p-b*q-c*r-d*s, -a*q-b*p+c*s-d*r, -a*r-b*s-c*p+d*q, -a*s+b*r-c*q-d*p],
        [a*q+b*p+c*s-d*r, a*p-b*q+c*r+d*s, a*s-b*r-c*q-d*p, -a*r-b*s+c*p-d*q],
        [a*r-b*s+c*p+d*q, -a*s-b*r-c*q+d*p, a*p+b*q-c*r+d*s, a*q-b*p-c*s-d*r],
        [a*s+b*r-c*q+d*p, a*r-b*s-c*p-d*q, -a*q+b*p-c*s-d*r, a*p+b*q+c*r-d*s],
    ]
    return np.stack([np.column_stack(row) for row in rows], axis=1)


def load_model(path, expected_sha256, *, rgb_only=False):
    """Load a fixed IR checkpoint or, explicitly, a 30k pure RGB checkpoint.

    rgb_only accepts exactly the nine RGB tensors and supplies a separate read-only
    zero thermal DC array. RGB archives contain no learned thermal coefficients.
    Index all results by the unchanged Gaussian ID.

    means and velocity have shape [N,3], covariance [N,6], means_t,
    temporal_variance, opacity and valid [N], sh0/thermal_dc [N,1,3],
    shrest [N,(sh_degree+1)**2-1,3]. Camera-independent finite arithmetic
    follows native FP32 formulas without requiring identical GPU FMA rounding.
    """
    arrays, degree = _read_arrays(path, expected_sha256, rgb_only=rgb_only)
    n = len(arrays["means"])
    result = {k: arrays[k] for k in ("means", "sh0", "shrest", "thermal_dc")}
    result.update(means_t=arrays["means_t"][:, 0], sh_degree=degree,
                  velocity=np.empty((n, 3), np.float32), covariance=np.empty((n, 6), np.float32),
                  temporal_variance=np.empty(n, np.float32), opacity=np.empty(n, np.float32),
                  valid=np.ones(n, dtype=bool))
    for start in range(0, n, CHUNK):
        at = slice(start, min(start + CHUNK, n))
        for name, arr in arrays.items():
            if not np.isfinite(arr[at]).all():
                raise ValueError(f"Nonfinite {name} in checkpoint rows {at}")
        with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
            rot = _rotation(arrays["left"][at], arrays["right"][at], result["valid"][at])
            variance = np.exp(2 * np.column_stack((arrays["log_xyz"][at], arrays["log_t"][at])))
            scaled = rot * variance[:, None, :]
            cross = np.sum(scaled[:, :3] * rot[:, 3:4], axis=2)
            var_t = np.sum(scaled[:, 3] * rot[:, 3], axis=1)
            if np.any(var_t <= 0):
                raise ValueError(f"Nonpositive temporal variance in rows {at}")
            inv_t = np.reciprocal(var_t)
            result["temporal_variance"][at] = var_t
            result["velocity"][at] = cross * inv_t[:, None]
            for col, (i, j) in enumerate(((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))):
                sigma = np.sum(scaled[:, i] * rot[:, j], axis=1)
                result["covariance"][at, col] = sigma - cross[:, i] * cross[:, j] * inv_t
            logit = arrays["logit"][at, 0]
            e = np.exp(-np.abs(logit))
            result["opacity"][at] = np.where(logit >= 0, 1 / (1 + e), e / (1 + e))
    for value in result.values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    return result


def temporal_gate(model, timestamp):
    """Return (active, effective_opacity), each [N], before camera or pixel culling."""
    t = np.float32(timestamp)
    if not np.isfinite(t) or t.ndim:
        raise ValueError("Expected a finite scalar timestamp")
    with np.errstate(under="ignore"):
        delta = t - model["means_t"]
        marginal = np.exp(-np.float32(0.5) * delta * delta * np.reciprocal(model["temporal_variance"]))
    opacity = model["opacity"] * marginal
    active = model["valid"] & (model["opacity"] >= MIN_ALPHA) & (marginal >= MIN_MARGINAL) & (opacity >= MIN_ALPHA)
    return active, opacity
