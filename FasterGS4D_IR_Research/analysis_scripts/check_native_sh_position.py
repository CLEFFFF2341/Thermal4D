"""Identify installed native SH position semantics with four synthetic Gaussians.

CPU preflight imports no Torch. GPU execution is explicit, forward-only, and uses
the existing installed binary; no build, training, model, or image input.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import sys

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_key] = "2"
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PREFIX = ROOT.parent / "FasterGS4D_IR/.conda/nerficg"
NATIVE = PREFIX / "Lib/site-packages/FasterGS4DCudaBackend/_C.cp311-win_amd64.pyd"
EXPECTED_NATIVE_SHA = "a6f3241896769cee804dcdcac7b87c08a7cd75f1e2410fd389e28ef8263ff042"
BACKEND = ROOT / "src/Methods/FasterGS4D/FasterGS4DCudaBackend/FasterGS4DCudaBackend"
PLAN = ROOT / "reports/NATIVE_SH_POSITION_CHECK_PLAN.md"
C0, C1 = 0.28209479177387814, 0.48860251190291987
CONTRACT = {"ratio_abs_tolerance": 1e-4, "minimum_hypothesis_separation": .02,
            "other_hypothesis_minimum_error": .01, "alpha_minimum": .05,
            "alpha_maximum": .99, "repeat_rgb_abs_tolerance": 1e-6,
            "repeat_ratio_abs_tolerance": 1e-5, "control_reference_tolerance": 1e-6,
            "repeats": 2, "width": 64, "height": 64, "device_index": 0}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def bindings():
    paths = [Path(__file__).resolve(), PLAN, NATIVE,
             BACKEND / "torch_bindings/rasterization.py",
             ROOT / "src/Methods/FasterGS4D/Renderer.py"]
    paths += [BACKEND / "rasterization/include" / name for name in
              ("kernels_forward.cuh", "kernels_backward.cuh", "sh_utils.cuh")]
    return {str(path): sha_bytes(path.read_bytes()) for path in paths}


def array_digest(arrays):
    return {name: sha_bytes(str((value.shape, value.dtype.str)).encode() + value.tobytes())
            for name, value in arrays.items()}


def rotation(left, right):
    a, b, c, d = np.asarray(left, np.float64) / np.linalg.norm(left.astype(np.float64))
    p, q, r, s = np.asarray(right, np.float64) / np.linalg.norm(right.astype(np.float64))
    L = np.array([[a, -b, -c, -d], [b, a, -d, c],
                  [c, d, a, -b], [d, -c, b, a]])
    R = np.array([[p, -q, -r, -s], [q, p, s, -r],
                  [r, -s, p, q], [s, r, -q, p]])
    return L @ R


def fixture(name, timestamp, coupled, active_bases, pixel):
    # Equal quaternions make a rotation in the x/time plane; no eigensolver.
    quat = [math.cos(math.pi / 8), 0., 0., -math.sin(math.pi / 8)] if coupled else [1., 0., 0., 0.]
    arrays = {"spatial_means": [[0., 0., 3.]], "temporal_means": [[0.]],
              "spatial_scales": [[math.log(.12)] * 3], "temporal_scales": [[math.log(1.4)]],
              "left_isoclinic_rotations": [quat], "right_isoclinic_rotations": [quat],
              "opacities": [[math.log(4.)]], "sh_coefficients_0": [[[0., 0., -.25 / C0]]],
              "sh_coefficients_rest": [[[0., 0., 0.], [0., 0., 0.], [0., -.2 / C1, 0.]]],
              "w2c": np.eye(4), "cam_position": [0., 0., 0.], "bg_color": [0., 0., 0.]}
    arrays = {key: np.ascontiguousarray(value, dtype=np.float32) for key, value in arrays.items()}
    R = rotation(arrays["left_isoclinic_rotations"][0], arrays["right_isoclinic_rotations"][0])
    scales = np.exp(np.r_[arrays["spatial_scales"][0], arrays["temporal_scales"][0]].astype(np.float64))
    sigma = (R * (scales ** 2)[None, :]) @ R.T
    b = float(sigma[3, 3])
    velocity = sigma[:3, 3] / b
    Q = sigma[:3, :3] - np.outer(sigma[:3, 3], sigma[:3, 3]) / b
    raw = arrays["spatial_means"][0].astype(np.float64)
    conditional = raw + velocity * timestamp

    def color(position):
        rgb = .5 + C0 * arrays["sh_coefficients_0"][0, 0].astype(np.float64)
        if active_bases > 1:
            direction = position / np.linalg.norm(position)
            rgb = rgb - C1 * direction[0] * arrays["sh_coefficients_rest"][0, 2]
        return rgb

    raw_color, conditional_color = color(raw), color(conditional)
    projected = [48 * conditional[0] / conditional[2] + 32,
                 48 * conditional[1] / conditional[2] + 32]
    require(np.linalg.eigvalsh(Q).min() > 0 and b > 0, "Synthetic covariance is not SPD")
    require(max(abs(projected[0] - pixel[1]), abs(projected[1] - pixel[0])) < 1,
            "Fixed observation pixel is not near the synthetic projected center")
    expected = {"raw_color": raw_color.tolist(), "conditional_color": conditional_color.tolist(),
                "raw_ratio_G_over_R": float(raw_color[1] / raw_color[0]),
                "conditional_ratio_G_over_R": float(conditional_color[1] / conditional_color[0]),
                "blue_over_red": float(raw_color[2] / raw_color[0]),
                "raw_position": raw.tolist(), "conditional_position": conditional.tolist(),
                "velocity": velocity.tolist(), "temporal_variance": b, "conditional_covariance": Q.tolist(),
                "time_gate": math.exp(-timestamp ** 2 / (2 * b)), "projected_pixel_xy": projected}
    return {"name": name, "timestamp": timestamp, "active_bases": active_bases,
            "pixel_yx": pixel, "arrays": arrays, "expected": expected}


def cpu_preflight():
    cases = [fixture("moving_off_center", .5, True, 4, [32, 40]),
             fixture("at_time_center", 0., True, 4, [32, 32]),
             fixture("zero_velocity", .5, False, 4, [32, 32]),
             fixture("dc_only", .5, True, 1, [32, 40])]
    for case in cases:
        expected = case["expected"]
        gap = abs(expected["raw_ratio_G_over_R"] - expected["conditional_ratio_G_over_R"])
        if case["name"] == "moving_off_center":
            require(gap >= CONTRACT["minimum_hypothesis_separation"], "Hypotheses not identifiable")
        else:
            require(gap <= CONTRACT["control_reference_tolerance"], "Negative control references differ")
        require(expected["time_gate"] > .5, "Synthetic time gate too weak")
    return cases


def gpu_probe(result, cases):
    import torch  # Explicit --gpu only; never reached by CPU preflight.
    require(Path(sys.prefix).resolve() == PREFIX.resolve(), "Unexpected Python environment")
    native = importlib.import_module("FasterGS4DCudaBackend._C")
    require(Path(native.__file__).resolve() == NATIVE.resolve(), "Unexpected loaded native module")
    require(sha_bytes(Path(native.__file__).read_bytes()) == EXPECTED_NATIVE_SHA, "Native binary mismatch")
    torch.cuda.set_device(CONTRACT["device_index"])
    torch.cuda.init()
    result["gpu_used"] = True
    result["runtime"] = {"torch": torch.__version__, "cuda": torch.version.cuda,
                         "device": torch.cuda.get_device_name(0), "native_module": native.__file__}

    def rng_digest():
        return {"python": sha_bytes(pickle.dumps(random.getstate())),
                "numpy": sha_bytes(pickle.dumps(np.random.get_state())),
                "torch_cpu": sha_bytes(torch.get_rng_state().numpy().tobytes()),
                "torch_cuda_0": sha_bytes(torch.cuda.get_rng_state(0).cpu().numpy().tobytes())}

    rng_before = rng_digest()
    result["rng_before"] = rng_before
    result["cases"] = []
    try:
        for case in cases:
            arrays = case["arrays"]
            tensors = {key: torch.from_numpy(value.copy()).to("cuda:0") for key, value in arrays.items()}
            before = array_digest(arrays)
            record = {key: case[key] for key in ("name", "timestamp", "active_bases", "pixel_yx", "expected")}
            record.update({"input_sha256_before": before, "renders": []})
            result["cases"].append(record)
            for repeat in range(CONTRACT["repeats"]):
                with torch.no_grad():
                    output = native.forward(*(tensors[key] for key in list(arrays)[:9]),
                        tensors["w2c"], tensors["cam_position"], tensors["bg_color"],
                        case["active_bases"], 64, 64, 48., 48., 32., 32., .1, 100., case["timestamp"])
                image = output[0].detach().cpu().numpy()
                require(image.shape == (3, 64, 64) and np.isfinite(image).all(), "Invalid native image")
                y, x = case["pixel_yx"]
                rgb = image[:, y, x].astype(np.float64)
                alpha = float(rgb[0] / case["expected"]["raw_color"][0])
                ratio = float(rgb[1] / rgb[0]) if rgb[0] != 0 else None
                record["renders"].append({"repeat": repeat, "native_rgb": rgb.tolist(),
                    "effective_alpha_from_constant_red": alpha, "ratio_G_over_R": ratio,
                    "ratio_B_over_R": float(rgb[2] / rgb[0]) if rgb[0] != 0 else None,
                    "image_sha256": sha_bytes(image.tobytes()),
                    "raw_prediction_abs_error": abs(ratio - case["expected"]["raw_ratio_G_over_R"]) if ratio is not None else None,
                    "conditional_prediction_abs_error": abs(ratio - case["expected"]["conditional_ratio_G_over_R"]) if ratio is not None else None})
                require(CONTRACT["alpha_minimum"] <= alpha <= CONTRACT["alpha_maximum"],
                        "Fixed pixel lacks valid alpha support; no alternate pixel/view allowed")
            after = array_digest({key: value.detach().cpu().numpy() for key, value in tensors.items()})
            record["input_sha256_after"] = after
            record["inputs_unchanged"] = before == after == array_digest(arrays)
            require(record["inputs_unchanged"], "Native forward changed synthetic inputs")
            first, second = record["renders"]
            require(max(abs(a - b) for a, b in zip(first["native_rgb"], second["native_rgb"])) <= CONTRACT["repeat_rgb_abs_tolerance"], "Repeat RGB instability")
            require(abs(first["ratio_G_over_R"] - second["ratio_G_over_R"]) <= CONTRACT["repeat_ratio_abs_tolerance"], "Repeat ratio instability")
            for observed in record["renders"]:
                require(abs(observed["ratio_B_over_R"] - case["expected"]["blue_over_red"]) <= CONTRACT["ratio_abs_tolerance"], "Constant-color ratio failed")
                if case["name"] != "moving_off_center":
                    require(max(observed["raw_prediction_abs_error"], observed["conditional_prediction_abs_error"]) <= CONTRACT["ratio_abs_tolerance"], "Negative control failed")
        moving = result["cases"][0]["renders"]
        raw = all(x["raw_prediction_abs_error"] <= CONTRACT["ratio_abs_tolerance"] and x["conditional_prediction_abs_error"] >= CONTRACT["other_hypothesis_minimum_error"] for x in moving)
        conditional = all(x["conditional_prediction_abs_error"] <= CONTRACT["ratio_abs_tolerance"] and x["raw_prediction_abs_error"] >= CONTRACT["other_hypothesis_minimum_error"] for x in moving)
        require(raw != conditional, "Native behavior does not uniquely match either hypothesis")
        result["identified_position_semantics"] = "raw_spatial_mean" if raw else "conditional_mean_at_timestamp"
    finally:
        result["rng_after"] = rng_digest()
        result["rng_unchanged"] = result["rng_after"] == rng_before
    require(result["rng_unchanged"], "Native forward consumed RNG")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpu-only", action="store_true")
    mode.add_argument("--gpu", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.gpu and args.out is None:
        parser.error("--gpu requires --out for the complete receipt")
    if args.out is not None and args.out.exists():
        raise FileExistsError("Refusing to overwrite an existing receipt")
    result = {"schema": "native_sh_position.synthetic.v1", "all_passed": False,
              "gpu_requested": args.gpu, "gpu_used": False, "contract": CONTRACT,
              "model_or_real_images_loaded": False, "compiled_or_replaced_backend": False,
              "optimizer_or_backward_used": False, "identified_position_semantics": None}
    initial = None
    try:
        initial = bindings()
        result["source_and_native_sha256_before"] = initial
        require(initial[str(NATIVE)] == EXPECTED_NATIVE_SHA, "Unexpected native binary on disk")
        cases = cpu_preflight()
        result["cpu_fixture_checks_passed"] = True
        result["synthetic_cases"] = [{key: case[key] for key in ("name", "timestamp", "active_bases", "pixel_yx", "expected")} for case in cases]
        if args.gpu:
            gpu_probe(result, cases)
        else:
            require("torch" not in sys.modules, "CPU mode imported Torch")
        result["all_passed"] = True
    except Exception as error:
        result["error"] = {"type": type(error).__name__, "message": str(error)}
    finally:
        if initial is not None:
            try:
                result["source_and_native_sha256_after"] = bindings()
                result["source_and_native_unchanged"] = initial == result["source_and_native_sha256_after"]
                if not result["source_and_native_unchanged"]:
                    result["all_passed"] = False
            except Exception as error:
                result["all_passed"] = False
                result["binding_finalization_error"] = str(error)
    result["scope"] = "installed native forward SH location only" if args.gpu else "CPU preflight only; native semantics unmeasured"
    if args.out is not None:
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
    summary = {key: result[key] for key in ("all_passed", "gpu_used", "scope", "identified_position_semantics")}
    summary["expected_ratios"] = {x["name"]: [x["expected"]["raw_ratio_G_over_R"], x["expected"]["conditional_ratio_G_over_R"]] for x in result.get("synthetic_cases", [])}
    if "error" in result:
        summary["error"] = result["error"]
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
