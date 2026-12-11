"""Frozen synthetic autograd/native bridge checks; --prepare never imports Torch.

Only this script's five artificial fixtures are accepted. No image/model reader,
optimizer, compiler, fallback fixture, tolerance adjustment, or training entry.
GPU execution requires separately frozen metadata and the successful CPU receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import pickle
import random
import sys
import traceback

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_key] = "2"
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PREFIX = ROOT.parent / "FasterGS4D_IR/.conda/nerficg"
PYTHON = PREFIX / "python.exe"
BACKEND = ROOT / "src/Methods/FasterGS4D/FasterGS4DCudaBackend/FasterGS4DCudaBackend"
WRAPPER = BACKEND / "torch_bindings/rasterization.py"
NATIVE = PREFIX / "Lib/site-packages/FasterGS4DCudaBackend/_C.cp311-win_amd64.pyd"
PLAN = ROOT / "reports/CONDITIONAL_SH_OPERATOR_PLAN.md"
PROTOTYPE = ROOT / "prototypes/conditional_sh.py"
CPU_DIR = ROOT / "reports/conditional_sh_operator_cpu_attempt1"
CPU_RESULT = CPU_DIR / "result.json"
CPU_PROCESS = CPU_DIR / "process.json"
CPU_SOURCE = CPU_DIR / "check_cpu.py"
EXPECTED = {
    str(PLAN): "61865123ddbf6a21ef45876eaaf10317f85d42922ff4053d520840a5b450ceff",
    str(PROTOTYPE): "a25390f4a9dd97dfb42f3026fd127d5b9555afb3df949e261c1842ef136da0da",
    str(NATIVE): "a6f3241896769cee804dcdcac7b87c08a7cd75f1e2410fd389e28ef8263ff042",
    str(CPU_RESULT): "706a3b0a98cfb85c72cc84abeacefaa9ca5f52a6cdb562548acebebbff34d79d",
    str(CPU_SOURCE): "a614e3ef42dc6303a7abcf1086eaeb7b238c6b79dfa39aa59807cd3e20b8f949",
}
PARAMETERS = ("spatial_means", "temporal_means", "spatial_scales", "temporal_scales",
              "left_isoclinic_rotations", "right_isoclinic_rotations", "opacities",
              "sh_coefficients_0", "sh_coefficients_rest")
ROUTES = ("native_raw", "raw_bridge", "conditional_full", "geometry_only", "color_only")
C0 = 0.28209479177387814
CONTRACT = {"forward_atol": 5e-6, "gradient_atol": 2e-5, "gradient_rtol": 2e-4,
            "repeat_count": 2, "fixture_count": 5, "route_count": 5,
            "forward_count": 50, "backward_count": 50, "gpu": 0,
            "color_boundary_margin": .1, "minimum_nonzero_response": 1e-8,
            "density_count_exact": True}


def require(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(str((value.shape, value.dtype.str)).encode() + value.tobytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def same_path(left, right, cwd=ROOT):
    def resolve(value):
        p = Path(value)
        return (p if p.is_absolute() else Path(cwd) / p).resolve()
    return resolve(left) == resolve(right)


def source_bindings():
    paths = [Path(__file__).resolve(), PLAN, PROTOTYPE, WRAPPER, NATIVE,
             CPU_SOURCE, CPU_RESULT, CPU_PROCESS, ROOT / "analysis_scripts/audit_sh_direction_cpu.py"]
    paths += [BACKEND / "rasterization/include" / name for name in
              ("kernels_forward.cuh", "kernels_backward.cuh", "sh_utils.cuh", "rasterization_config.h")]
    return {str(p.resolve()): sha(p) for p in paths}


def verify_cpu_receipt():
    for path, expected in EXPECTED.items():
        require(sha(path) == expected, "Frozen prerequisite changed: " + path)
    result, process = read_json(CPU_RESULT), read_json(CPU_PROCESS)
    require(result.get("complete") is True and result.get("gpu_used") is False
            and result.get("cuda_initialized") is False and result.get("real_data_read") is False,
            "CPU receipt incomplete or outside synthetic CPU scope")
    checks = result.get("checks", [])
    require(len(checks) == 50 and all(x.get("passed") is True for x in checks), "CPU checks not all 50 passed")
    before, after = result["source_sha256_before"], result["source_sha256_after"]
    require(before == after, "CPU source changed during execution")
    for path, value in before.items():
        require(sha(path) == value, "CPU input no longer matches receipt: " + path)
    for path in (PLAN, PROTOTYPE, CPU_SOURCE):
        require(str(path.resolve()) in before, "Required source absent from CPU receipt")
    command = process.get("command", [])
    require(process.get("actual_exit_code") == 0 and bool(process.get("cwd")) and same_path(process["cwd"], ROOT),
            "CPU actual process did not exit zero in this checkout")
    require(len(command) == 8 and same_path(command[0], PYTHON)
            and command[1:3] == ["-B", "-u"] and same_path(command[3], CPU_SOURCE)
            and command[4] == "--plan" and same_path(command[5], PLAN)
            and command[6:] == ["--plan-sha256", EXPECTED[str(PLAN)]], "CPU process command does not bind frozen source/plan")
    require(process.get("started_utc") and process.get("finished_utc"), "Missing CPU actual process timestamps")


def numpy_rotation(left, right):
    """Independent full matrix product; no candidate expanded covariance rows."""
    a, b, c, d = left / np.linalg.norm(left)
    p, q, r, s = right / np.linalg.norm(right)
    lmat = np.array([[a, -b, -c, -d], [b, a, -d, c], [c, d, a, -b], [d, -c, b, a]])
    rmat = np.array([[p, -q, -r, -s], [q, p, s, -r], [r, -s, p, q], [s, r, -q, p]])
    return lmat @ rmat


def standard_basis(x, y, z):
    """Homogeneous real SH0--3, independent of the candidate's reduced polynomials."""
    return [x * 0 + C0, -.4886025119029199*y, .4886025119029199*z, -.4886025119029199*x,
            1.0925484305920792*x*y, -1.0925484305920792*y*z,
            .31539156525252005*(2*z*z-x*x-y*y), -1.0925484305920792*x*z,
            .5462742152960396*(x*x-y*y), -.5900435899266435*y*(3*x*x-y*y),
            2.890611442640554*x*y*z, -.4570457994644658*y*(4*z*z-x*x-y*y),
            .3731763325901154*z*(2*z*z-3*x*x-3*y*y),
            -.4570457994644658*x*(4*z*z-x*x-y*y), 1.445305721320277*z*(x*x-y*y),
            -.5900435899266435*x*(x*x-3*y*y)]


def fixture_expectations(arrays, timestamp, active_bases):
    a = {k: np.asarray(v, np.float64) for k, v in arrays.items()}
    records = []
    for i, raw in enumerate(a["spatial_means"]):
        rotation = numpy_rotation(a["left_isoclinic_rotations"][i], a["right_isoclinic_rotations"][i])
        variance = np.exp(2*np.r_[a["spatial_scales"][i], a["temporal_scales"][i]])
        sigma = (rotation * variance[None, :]) @ rotation.T
        velocity = sigma[:3, 3] / sigma[3, 3]
        delta = timestamp - a["temporal_means"][i, 0]
        conditional = raw + velocity * delta
        colors = {}
        coeff = np.concatenate((a["sh_coefficients_0"][i], a["sh_coefficients_rest"][i]))
        for mode, position in (("raw", raw), ("conditional", conditional)):
            direction = position / np.linalg.norm(position)
            basis = np.asarray(standard_basis(*direction))[:active_bases]
            colors[mode] = (.5 + (basis[:, None] * coeff[:active_bases]).sum(0)).tolist()
        records.append({"velocity": velocity.tolist(), "conditional_position": conditional.tolist(),
                        "conditional_depth": float(conditional[2]), "colors": colors,
                        "projected_xy": (48*conditional[:2]/conditional[2] + 32).tolist(),
                        "time_gate": float(np.exp(-delta*delta/(2*sigma[3, 3])))})
    return records


def fixtures():
    """Fixed exact float32 arrays and sparse exact pixel cotangent, no random draws."""
    base = {
        "spatial_means": [[.15, -.10, 3.]], "temporal_means": [[.125]],
        "spatial_scales": [[-1.35, -1.15, -1.5]], "temporal_scales": [[-.05]],
        "left_isoclinic_rotations": [[.9, .15, -.22, -.30]],
        "right_isoclinic_rotations": [[.8, -.19, .12, .31]], "opacities": [[math.log(.7/.3)]],
        "sh_coefficients_0": [[[(.55-.5)/C0, (.7-.5)/C0, (.35-.5)/C0]]],
        "sh_coefficients_rest": [[[(-1 if (k+c)%2 else 1)*.006*(1+k%5)*(1+.3*c)
                                    for c in range(3)] for k in range(15)]],
        "w2c": np.eye(4).tolist(), "cam_position": [0., 0., 0.], "bg_color": [0., 0., 0.]}
    result = []
    for name in ("nonzero_motion", "at_time_center", "zero_velocity", "negative_overone_blend", "dc_only"):
        arrays = {k: np.asarray(v, np.float32).copy() for k, v in base.items()}
        timestamp = .125 if name == "at_time_center" else .375
        active = 1 if name == "dc_only" else 16
        if name == "zero_velocity":
            for key in ("left_isoclinic_rotations", "right_isoclinic_rotations"):
                arrays[key] = np.asarray([[1., 0., 0., 0.]], np.float32)
        if name == "negative_overone_blend":
            for key in PARAMETERS:
                arrays[key] = np.repeat(arrays[key], 2, axis=0)
            arrays["spatial_means"] = np.asarray([[.10, -.05, 2.8], [.13, -.02, 3.4]], np.float32)
            arrays["opacities"] = np.asarray([[math.log(.65/.35)], [math.log(.55/.45)]], np.float32)
            arrays["sh_coefficients_0"] = np.asarray([[[(-.4-.5)/C0, (2.4-.5)/C0, (.55-.5)/C0]]]*2, np.float32)
        entries = [[c, y, x, float(np.float32((c+1)/54.))]
                   for c in range(3) for y in (30, 32, 34) for x in (30, 32, 34)]
        cotangent = np.zeros((3, 64, 64), np.float32)
        for c, y, x, value in entries:
            cotangent[c, y, x] = value
        require(abs(float(np.abs(cotangent).sum(dtype=np.float64))-1) <= 1e-7, "Cotangent not L1 normalized")
        result.append({"name": name, "timestamp": timestamp, "active_bases": active,
                       "arrays": {k: v.tolist() for k, v in arrays.items()},
                       "array_sha256": {k: digest(v) for k, v in arrays.items()},
                       "cotangent": {"shape": [3, 64, 64], "entries_cyx_value": entries,
                                     "sha256": digest(cotangent), "l1_norm": float(np.abs(cotangent).sum(dtype=np.float64))},
                       "settings": {"width": 64, "height": 64, "focal_x": 48., "focal_y": 48.,
                                    "center_x": 32., "center_y": 32., "near_plane": .1, "far_plane": 100.},
                       "independent_float64_expectations": fixture_expectations(arrays, timestamp, active)})
    return result


def prepare(out):
    verify_cpu_receipt()
    require(not out.exists(), "Preparation output already exists; preserve previous attempts")
    metadata = {"schema": "conditional_sh_native.v1", "synthetic_only": True,
                "real_data_read": False, "contract": CONTRACT, "routes": list(ROUTES),
                "output_directory": str(out.resolve()), "python": str(PYTHON.resolve()),
                "cwd": str(ROOT), "fixtures": fixtures(), "source_sha256": source_bindings(),
                "cpu_result_path": str(CPU_RESULT), "cpu_process_path": str(CPU_PROCESS),
                "expected_call_counts": {"forward": 50, "backward": 50},
                "execution_note": "Freeze this metadata and checker before GPU execution. No quality data."}
    require("torch" not in sys.modules, "Preparation imported Torch")
    out.mkdir(parents=True)
    write_json(out / "metadata.json", metadata)
    print(json.dumps({"prepared": str(out / "metadata.json"), "sha256": sha(out / "metadata.json"),
                      "torch_imported": False, "forward_count": 0, "backward_count": 0}))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def independent_reference_dc(torch, p, case):
    """Float64 CPU full L@R/covariance plus homogeneous SH reference.

    This does not import or call any prototype helper. Native g_DC is applied
    to this DC output exactly once; its C0 cancels the encoding's 1/C0.
    """
    if case["active_bases"] == 1:
        return ((.5 + C0*p["sh_coefficients_0"] - .5) / C0)
    left = p["left_isoclinic_rotations"]
    right = p["right_isoclinic_rotations"]
    a, b, c, d = (left / torch.linalg.vector_norm(left, dim=1, keepdim=True)).unbind(1)
    u, v, w, z = (right / torch.linalg.vector_norm(right, dim=1, keepdim=True)).unbind(1)
    stack = lambda rows: torch.stack([torch.stack(row, dim=1) for row in rows], dim=1)
    lmat = stack([[a, -b, -c, -d], [b, a, -d, c], [c, d, a, -b], [d, -c, b, a]])
    rmat = stack([[u, -v, -w, -z], [v, u, z, -w], [w, -z, u, v], [z, w, -v, u]])
    rotation = lmat @ rmat
    variance = torch.exp(2*torch.cat((p["spatial_scales"], p["temporal_scales"]), dim=1))
    sigma = (rotation * variance[:, None, :]) @ rotation.transpose(1, 2)
    velocity = sigma[:, :3, 3] / sigma[:, 3:4, 3]
    position = p["spatial_means"] + velocity * (case["timestamp"] - p["temporal_means"])
    camera = torch.tensor(case["arrays"]["cam_position"], dtype=torch.float64)
    vector = position-camera
    direction = vector / torch.linalg.vector_norm(vector, dim=1, keepdim=True)
    basis = torch.stack(standard_basis(*direction.unbind(1)), dim=1)
    coeff = torch.cat((p["sh_coefficients_0"], p["sh_coefficients_rest"]), dim=1)
    color = .5 + (basis[:, :, None]*coeff).sum(dim=1)
    return ((color-.5)/C0).unsqueeze(1)


def record_check(result, name, passed, **details):
    result["checks"].append({"name": name, "passed": bool(passed), **details})


def compare(result, name, actual, reference, forward=False, exact=False):
    actual, reference = np.asarray(actual, np.float64), np.asarray(reference, np.float64)
    require(actual.shape == reference.shape, "Comparison shape mismatch: " + name)
    difference = np.abs(actual-reference)
    limit = (np.zeros_like(reference) if exact else
             np.full_like(reference, CONTRACT["forward_atol"]) if forward else
             CONTRACT["gradient_atol"] + CONTRACT["gradient_rtol"]*np.abs(reference))
    finite = np.isfinite(actual).all() and np.isfinite(reference).all()
    record_check(result, name, finite and bool((difference <= limit).all()),
                 max_absolute_error=float(difference.max(initial=0)) if finite else None,
                 max_tolerance_excess=float(np.maximum(difference-limit, 0).max(initial=0)) if finite else None,
                 violation_count=int((difference > limit).sum()), elements=int(reference.size),
                 tolerance="exact" if exact else "5e-6" if forward else "2e-5 + 2e-4 * abs(reference)")


def gpu_run(result, metadata, archive, gpu):
    import torch  # Only explicit execution enters here, after all source gates.
    require(Path(sys.executable).resolve() == PYTHON.resolve(), "Wrong Python executable")
    wrapper = load_module("conditional_sh_native_wrapper_frozen", WRAPPER)
    candidate = load_module("conditional_sh_candidate_frozen", PROTOTYPE)
    native = wrapper._C
    require(Path(native.__file__).resolve() == NATIVE.resolve() and sha(native.__file__) == EXPECTED[str(NATIVE)],
            "Unexpected actual native binary")
    torch.cuda.set_device(gpu)
    torch.cuda.init()
    device = torch.device("cuda", gpu)
    result["gpu_used"] = True
    result["runtime"] = {"torch": torch.__version__, "cuda": torch.version.cuda,
                         "device": torch.cuda.get_device_name(gpu), "device_index": gpu,
                         "native_module": native.__file__, "python": sys.executable}

    def rng():
        return {"python": hashlib.sha256(pickle.dumps(random.getstate())).hexdigest(),
                "numpy": hashlib.sha256(pickle.dumps(np.random.get_state())).hexdigest(),
                "torch_cpu": digest(torch.get_rng_state().numpy()),
                "torch_cuda": digest(torch.cuda.get_rng_state(gpu).cpu().numpy())}

    result["rng_before"] = rng()
    try:
        for case in metadata["fixtures"]:
            name = case["name"]
            initial = {k: np.asarray(v, np.float32) for k, v in case["arrays"].items()}
            cotangent = np.zeros(tuple(case["cotangent"]["shape"]), np.float32)
            for c, y, x, value in case["cotangent"]["entries_cyx_value"]:
                cotangent[c, y, x] = value
            require(digest(cotangent) == case["cotangent"]["sha256"], "Cotangent hash mismatch")
            for k, a in initial.items():
                require(digest(a) == case["array_sha256"][k], "Fixture array hash mismatch")
                archive[name+"__input__"+k] = a
            archive[name+"__cotangent"] = cotangent
            calls = {}
            for repeat in range(CONTRACT["repeat_count"]):
                for route in ROUTES:
                    key = f"{name}__repeat{repeat}__{route}"
                    # Each call owns all leaves, constants, and density storage.
                    tensors = {k: torch.tensor(v.copy(), dtype=torch.float32, device=device,
                                               requires_grad=k in PARAMETERS) for k, v in initial.items()}
                    p = {k: tensors[k] for k in PARAMETERS}
                    dens = torch.zeros((2, len(initial["spatial_means"])), dtype=torch.float32, device=device)
                    upstream = torch.tensor(cotangent.copy(), device=device)
                    before = {k: digest(v.detach().cpu().numpy()) for k, v in tensors.items()}
                    archive[key+"__density_before"] = dens.cpu().numpy().copy()
                    if route == "native_raw":
                        dc, rest, bases = p["sh_coefficients_0"], p["sh_coefficients_rest"], case["active_bases"]
                    else:
                        dc = candidate.dc_coefficients(*(p[k] for k in PARAMETERS[:6]),
                                                       p["sh_coefficients_0"], p["sh_coefficients_rest"],
                                                       tensors["cam_position"], case["timestamp"], case["active_bases"],
                                                       "raw" if route == "raw_bridge" else "conditional")
                        if route == "geometry_only":
                            dc = dc.detach().requires_grad_(True)
                        rest = torch.empty((len(dc), 0, 3), dtype=torch.float32, device=device)
                        bases = 1
                    dc_before = dc.detach().cpu().numpy().copy()
                    archive[key+"__dc_input"] = dc_before
                    settings = wrapper.RasterizerSettings(tensors["w2c"], tensors["cam_position"],
                                tensors["bg_color"], bases, **case["settings"], timestamp=case["timestamp"])
                    geometry = [p[k].detach() if route == "color_only" else p[k] for k in PARAMETERS[:7]]
                    image = wrapper.diff_rasterize(*geometry, dc, rest, dens, settings)
                    result["forward_count"] += 1
                    archive[key+"__image"] = image.detach().cpu().numpy().copy()
                    loss = (image*upstream).sum()
                    requested = tuple(p.values()) if route == "native_raw" else (*p.values(), dc)
                    try:
                        grads = torch.autograd.grad(loss, requested, allow_unused=True, retain_graph=False,
                                                    create_graph=False, materialize_grads=False)
                    except Exception:
                        # Preserve even a partially written native buffer if backward raises.
                        archive[key+"__density_after_failed_backward"] = dens.detach().cpu().numpy().copy()
                        result["failed_call"] = {"fixture": name, "repeat": repeat, "route": route,
                                                 "npz_prefix": key, "stage": "autograd.grad"}
                        raise
                    result["backward_count"] += 1
                    torch.cuda.synchronize(gpu)
                    dc_grad = grads[7] if route == "native_raw" else grads[-1]
                    flags = {k: g is None for k, g in zip(PARAMETERS, grads[:9])}
                    flags["dc"] = dc_grad is None
                    values = {k: np.zeros_like(initial[k]) if g is None else g.detach().cpu().numpy().copy()
                              for k, g in zip(PARAMETERS, grads[:9])}
                    values["dc"] = np.zeros_like(dc_before) if dc_grad is None else dc_grad.detach().cpu().numpy().copy()
                    for k, g in values.items():
                        archive[key+"__gradient__"+k] = g
                    density = dens.detach().cpu().numpy().copy()
                    archive[key+"__density_after"] = density
                    after = {k: digest(v.detach().cpu().numpy()) for k, v in tensors.items()}
                    unchanged = before == after and np.array_equal(dc_before, dc.detach().cpu().numpy())
                    record_check(result, key+"/inputs_unchanged", unchanged)
                    record_check(result, key+"/no_leaf_grad_accumulation", all(t.grad is None for t in p.values()))
                    record_check(result, key+"/finite", all(np.isfinite(a).all() for a in
                                 [archive[key+"__image"], density, dc_before, *values.values()]))
                    objective = float(loss.detach().cpu())
                    record_check(result, key+"/cotangent_support", math.isfinite(objective)
                                 and objective > CONTRACT["minimum_nonzero_response"])
                    record_check(result, key+"/all_primitives_visible", bool((density[0] > 0).all()))
                    record_check(result, key+"/dc_gradient_present", dc_grad is not None)
                    record = {"fixture": name, "repeat": repeat, "route": route, "npz_prefix": key,
                              "gradient_is_none": flags, "input_sha256_before": before,
                              "input_sha256_after": after, "inputs_unchanged": unchanged,
                              "objective": objective if math.isfinite(objective) else None, "native_active_bases": bases,
                              "autograd_grad_calls": 1}
                    result["calls"].append(record)
                    calls[(repeat, route)] = {"image": archive[key+"__image"], "gradients": values,
                                              "none": flags, "density": density, "dc": dc_before}
                    if route == "geometry_only":
                        record_check(result, key+"/sh_graph_detached", flags["sh_coefficients_0"] and flags["sh_coefficients_rest"])
                    if route == "color_only":
                        oracle_p = {k: torch.tensor(v.astype(np.float64), dtype=torch.float64,
                                                   requires_grad=True) for k, v in initial.items() if k in PARAMETERS}
                        reference_dc = independent_reference_dc(torch, oracle_p, case)
                        oracle = torch.autograd.grad(reference_dc, tuple(oracle_p.values()),
                                  grad_outputs=torch.tensor(values["dc"].astype(np.float64)), allow_unused=True)
                        result["cpu_reference_vjp_count"] += 1
                        archive[key+"__reference_dc_float64"] = reference_dc.detach().numpy()
                        compare(result, key+"/reference_dc", dc_before, reference_dc.detach().numpy(), forward=True)
                        record["reference_gradient_is_none"] = {k: g is None for k, g in zip(oracle_p, oracle)}
                        for k, g in zip(oracle_p, oracle):
                            expected = np.zeros_like(initial[k], np.float64) if g is None else g.detach().numpy()
                            archive[key+"__reference_gradient__"+k] = expected
                            compare(result, key+"/independent_color_vjp/"+k, values[k], expected)
                        record_check(result, key+"/opacity_color_unused", flags["opacities"])
                        if case["active_bases"] == 1:
                            record_check(result, key+"/dc_only_unused", all(flags[k] for k in PARAMETERS if k != "sh_coefficients_0"))
                        else:
                            record_check(result, key+"/high_order_color_response", bool(np.any(values["sh_coefficients_rest"] != 0)))
                            if name == "at_time_center":
                                record_check(result, key+"/time_center_temporal_color_response",
                                             bool((np.abs(values["temporal_means"]) > 1e-8).any()))
                            if name == "zero_velocity":
                                record_check(result, key+"/zero_velocity_rotation_color_response",
                                             bool(any((np.abs(values[k]) > 1e-8).any() for k in PARAMETERS[4:6])))
                    if name == "negative_overone_blend":
                        if route != "native_raw":
                            color = .5 + C0*dc_before[:, 0]
                            record_check(result, key+"/color_margins", bool((color[:, 0] < -.1).all()
                                         and (color[:, 1] > 1.1).all() and (color[:, 2] > .1).all()))
                        record_check(result, key+"/negative_red_zero_dc_gradient", bool((values["dc"][:, :, 0] == 0).all()))
                        record_check(result, key+"/positive_and_overone_dc_gradient", bool((values["dc"][:, :, 1:] > 1e-8).all()))
                        if route != "geometry_only":
                            record_check(result, key+"/negative_red_zero_sh_gradient", bool((values["sh_coefficients_0"][:, :, 0] == 0).all()
                                         and (values["sh_coefficients_rest"][:, :, 0] == 0).all()))
                            record_check(result, key+"/positive_and_overone_sh_gradient", bool((values["sh_coefficients_0"][:, :, 1:] > 1e-8).all()))
                        record_check(result, key+"/overone_image_unclamped", bool((archive[key+"__image"][1] > 1).any()))
            # Comparisons use actual per-call gradients, including their recorded None status.
            for repeat in range(2):
                native, bridge, full, geom, color = (calls[(repeat, route)] for route in ROUTES)
                prefix = f"{name}/repeat{repeat}"
                compare(result, prefix+"/raw_bridge_forward", bridge["image"], native["image"], forward=True)
                for label, decomposed in (("geometry_only", geom), ("color_only", color)):
                    compare(result, prefix+"/conditional_forward/"+label, decomposed["image"], full["image"], forward=True)
                    compare(result, prefix+"/conditional_dc_gradient/"+label, decomposed["gradients"]["dc"], full["gradients"]["dc"])
                for k in PARAMETERS:
                    compare(result, prefix+"/raw_bridge_gradient/"+k, bridge["gradients"][k], native["gradients"][k])
                    compare(result, prefix+"/full_equals_geometry_plus_color/"+k, full["gradients"][k],
                            geom["gradients"][k]+color["gradients"][k])
                for label, actual, ref in (("raw", bridge, native), ("conditional_geom", geom, full), ("conditional_color", color, full)):
                    compare(result, prefix+"/density_count/"+label, actual["density"][0], ref["density"][0], exact=True)
                    compare(result, prefix+"/density_score/"+label, actual["density"][1], ref["density"][1])
            for route in ROUTES:
                first, second = calls[(0, route)], calls[(1, route)]
                prefix = name+"/repeat/"+route
                compare(result, prefix+"/image", second["image"], first["image"], forward=True)
                record_check(result, prefix+"/none_flags", second["none"] == first["none"])
                for k in (*PARAMETERS, "dc"):
                    compare(result, prefix+"/gradient/"+k, second["gradients"][k], first["gradients"][k])
                compare(result, prefix+"/density_count", second["density"][0], first["density"][0], exact=True)
                compare(result, prefix+"/density_score", second["density"][1], first["density"][1])
    finally:
        result["rng_after"] = rng()
        result["rng_unchanged"] = result["rng_before"] == result["rng_after"]
        record_check(result, "rng_unchanged", result["rng_unchanged"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--metadata-sha256")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.prepare:
        require(args.gpu is None and args.metadata is None and args.metadata_sha256 is None,
                "--prepare cannot be mixed with execution arguments")
        prepare(out)
        return 0
    require(args.metadata and args.metadata_sha256 and args.gpu == CONTRACT["gpu"],
            "Execution requires --metadata, --metadata-sha256 and --gpu 0")
    require(not (out / "result.json").exists() and not (out / "raw_arrays.npz").exists(), "Never overwrite previous results")
    out.mkdir(parents=True, exist_ok=True)
    result = {"schema": "conditional_sh_native_result.v1", "complete": False, "all_passed": False,
              "synthetic_only": True, "real_data_read": False, "gpu_used": False,
              "forward_count": 0, "backward_count": 0, "cpu_reference_vjp_count": 0,
              "metadata_path": str(args.metadata.resolve()),
              "metadata_sha256": args.metadata_sha256, "contract": CONTRACT, "calls": [], "checks": [],
              "inputs_unchanged": False, "rng_unchanged": False, "argv": sys.argv,
              "cwd": str(Path.cwd().resolve()), "python": sys.executable}
    archive = {}
    try:
        require(Path.cwd().resolve() == ROOT, "Execution must run in frozen checkout root")
        require(sha(args.metadata) == args.metadata_sha256, "Frozen metadata SHA mismatch")
        metadata = read_json(args.metadata)
        verify_cpu_receipt()
        require(metadata.get("schema") == "conditional_sh_native.v1" and metadata.get("synthetic_only") is True
                and metadata.get("real_data_read") is False, "Wrong metadata scope")
        require(metadata["contract"] == CONTRACT and metadata["routes"] == list(ROUTES)
                and metadata["fixtures"] == fixtures(), "Fixture/contract changed after registration")
        require(same_path(metadata["output_directory"], out) and same_path(metadata["python"], PYTHON)
                and same_path(metadata["cwd"], ROOT), "Metadata execution identity mismatch")
        require(same_path(metadata["cpu_result_path"], CPU_RESULT) and same_path(metadata["cpu_process_path"], CPU_PROCESS)
                and metadata["expected_call_counts"] == {"forward": 50, "backward": 50}, "Prerequisite/call count mismatch")
        result["source_sha256_before"] = source_bindings()
        require(result["source_sha256_before"] == metadata["source_sha256"], "Frozen source binding mismatch")
        gpu_run(result, metadata, archive, args.gpu)
        result["complete"] = result["forward_count"] == 50 and result["backward_count"] == 50 and len(result["calls"]) == 50
        record_check(result, "exact_call_counts", result["complete"])
        record_check(result, "exact_cpu_reference_vjp_count", result["cpu_reference_vjp_count"] == 10)
    except Exception:
        result["error"] = traceback.format_exc()
    finally:
        try:
            result["source_sha256_after"] = source_bindings()
            unchanged = result.get("source_sha256_before") == result["source_sha256_after"]
            record_check(result, "source_unchanged", unchanged)
            record_check(result, "metadata_unchanged", sha(args.metadata) == args.metadata_sha256)
        except Exception:
            result["finalization_error"] = traceback.format_exc()
        result["inputs_unchanged"] = len(result["calls"]) == 50 and all(x["inputs_unchanged"] for x in result["calls"])
        result["all_passed"] = (result["complete"] and "error" not in result and "finalization_error" not in result
                                and all(x["passed"] for x in result["checks"]))
        np.savez_compressed(out / "raw_arrays.npz", **archive)
        result["raw_arrays_path"] = str(out / "raw_arrays.npz")
        result["raw_arrays_sha256"] = sha(out / "raw_arrays.npz")
        result["artifacts"] = [{"path": result["raw_arrays_path"], "sha256": result["raw_arrays_sha256"],
                                "bytes": (out / "raw_arrays.npz").stat().st_size}]
        result["failed_checks"] = [x["name"] for x in result["checks"] if not x["passed"]]
        write_json(out / "result.json", result)
    print(json.dumps({k: result[k] for k in ("complete", "all_passed", "forward_count", "backward_count", "failed_checks")}))
    if not result["all_passed"]:
        if "error" in result:
            print(result["error"], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
