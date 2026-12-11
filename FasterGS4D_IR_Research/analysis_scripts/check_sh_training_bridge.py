"""Installed renderer call-boundary and three-update SH/FusedAdam checks.

CPU uses methods compiled from the installed Renderer AST with a capture-only
rasterizer. GPU uses one frozen synthetic fixture, never a dataset or model.
Both phases require a frozen plan, fresh output, and successful prior receipts.
"""
from __future__ import annotations

import argparse
import ast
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
import types

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_name] = "2"
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
PLAN = ROOT / "reports/CONDITIONAL_SH_TRAINING_INTEGRATION_PLAN.md"
INSTALLED = ROOT / "src/Methods/FasterGS4D"
STAGED = ROOT / "prototypes/sh_training_integration"
MANIFEST = STAGED / "manifest.json"
PREFIX = ROOT.parent / "FasterGS4D_IR/.conda/nerficg"
PYTHON = PREFIX / "python.exe"
BACKEND = INSTALLED / "FasterGS4DCudaBackend/FasterGS4DCudaBackend"
WRAPPER = BACKEND / "torch_bindings/rasterization.py"
ADAM = BACKEND / "torch_bindings/adam.py"
NATIVE = PREFIX / "Lib/site-packages/FasterGS4DCudaBackend/_C.cp311-win_amd64.pyd"
NATIVE_SHA = "a6f3241896769cee804dcdcac7b87c08a7cd75f1e2410fd389e28ef8263ff042"
NATIVE_DIR = ROOT / "reports/conditional_sh_native_attempt1"
SCALE_DIR = ROOT / "reports/conditional_sh_scale_attempt1"
SCALE_CHECKER = ROOT / "analysis_scripts/check_conditional_sh_scale.py"
PARAMETERS = ("spatial_means", "temporal_means", "spatial_scales", "temporal_scales",
              "left_isoclinic_rotations", "right_isoclinic_rotations", "opacities",
              "sh_coefficients_0", "sh_coefficients_rest")
MODES = ("native", "raw_bridge", "conditional")
C0 = .28209479177387814
CONTRACT = {"modes": list(MODES), "gpu_active_bases": [1, 1, 4], "gpu": 0,
            "gpu_forward_count": 9, "gpu_backward_count": 9, "gpu_optimizer_steps": 9,
            "learning_rates": [0.0025, 0.000125], "eps": 1e-15,
            "betas": [.9, .999], "forward_atol": 5e-6, "atol": 2e-5, "rtol": 2e-4,
            "fixture": "nonzero_motion", "cpu_active_bases": [1, 4, 9, 16],
            "inference_scale_modifiers": [1., .5, 0.], "warmup_comparison": "bitwise"}


def require(ok, message):
    if not bool(ok):
        raise AssertionError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(array):
    array = np.ascontiguousarray(array)
    return hashlib.sha256(str((array.shape, array.dtype.str)).encode()+array.tobytes()).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def binding(paths):
    return {str(Path(p).resolve()): sha(p) for p in paths}


def process_tail(process, script):
    command = process.get("command", [])
    require(process.get("actual_exit_code") == 0 and bool(process.get("cwd"))
            and Path(process["cwd"]).resolve() == ROOT, "Missing successful actual process/cwd")
    require(len(command) >= 4 and Path(command[0]).resolve() == PYTHON
            and command[1:3] == ["-B", "-u"] and Path(command[3]).resolve() == script.resolve(),
            "Actual process interpreter/entrypoint differs")
    require(process.get("started_utc") and process.get("finished_utc"), "Missing process timestamps")
    return command[4:]


def prerequisites(plan_sha):
    require(sha(PLAN) == plan_sha, "Plan SHA mismatch")
    require(sha(NATIVE) == NATIVE_SHA, "Installed native binary differs")
    manifest = read(MANIFEST)
    require(manifest["mode_default"] == "native" and manifest["modes"] == list(MODES)
            and len(manifest["files"]) == 3, "Wrong staged integration manifest")
    files = []
    names = set()
    for entry in manifest["files"]:
        source, target = Path(entry["source"]).resolve(), Path(entry["target"]).resolve()
        names.add(target.name)
        require(source.parent == STAGED and target.parent == INSTALLED and source.name == target.name,
                "Manifest target/source escaped integration paths")
        require(sha(source) == sha(target) == entry["sha256"]
                and source.stat().st_size == target.stat().st_size == entry["bytes"], "Installed source differs from staged bytes")
        files.extend([source, target])
    require(names == {"Renderer.py", "SHRendering.py", "ConditionalSH.py"}, "Missing installed source")
    # Reuse successful frozen receipt verifiers, not their rendering functions.
    old = load_module("_bridge_prior_scale_gate", SCALE_CHECKER)
    prior = {**old.cpu_gate(), **old.engineering_gate(NATIVE_DIR)}
    scale, process = read(SCALE_DIR / "result.json"), read(SCALE_DIR / "process.json")
    require(scale["schema"] == "conditional_sh_scale.run.v1" and scale["complete"] is True
            and scale["forward_count"] == scale["backward_count"] == 2
            and scale["inputs_unchanged"] and scale["rng_unchanged"]
            and not scale["optimizer_used"] and not scale["quality_evaluated"]
            and not scale["gt_or_ir_image_access"], "Scale engineering receipt incomplete")
    require(scale["source_sha256_before"] == scale["source_sha256_after"]
            and scale["bound_sha256_before"] == scale["bound_sha256_after"], "Scale source mutation")
    old.check_files(scale["source_sha256_before"])
    tail = process_tail(process, SCALE_CHECKER)
    require(len(tail) == 8 and tail[0] == "run" and tail[1] == "--metadata"
            and Path(tail[2]).resolve() == Path(scale["metadata_path"]).resolve()
            and tail[3:5] == ["--metadata-sha256", scale["metadata_sha256"]]
            and tail[5] == "--out" and Path(tail[6]).resolve() == SCALE_DIR and tail[7] == "--gpu",
            "Scale actual process metadata/output mismatch")
    scale_meta = read(scale["metadata_path"])
    require(sha(scale["metadata_path"]) == scale["metadata_sha256"]
            and scale_meta["bound_sha256"] == scale["bound_sha256_before"], "Scale metadata differs")
    # Do not open the real recovery/data files listed in old scale metadata.
    prior.update(scale["source_sha256_before"])
    prior.update(binding([SCALE_DIR/"result.json", SCALE_DIR/"process.json", scale["metadata_path"]]))
    prior.update(binding([SCRIPT, PLAN, MANIFEST, WRAPPER, ADAM, NATIVE, SCALE_CHECKER, *files]))
    metadata = read(NATIVE_DIR / "metadata.json")
    fixture = next(x for x in metadata["fixtures"] if x["name"] == CONTRACT["fixture"])
    return prior, fixture


def gpu_cpu_gate(args, current):
    require(args.cpu_result and args.cpu_process and args.cpu_result_sha256,
            "GPU phase requires CPU result/process and result SHA")
    require(sha(args.cpu_result) == args.cpu_result_sha256, "CPU result SHA mismatch")
    cpu = read(args.cpu_result)
    require(cpu["schema"] == "sh_training_bridge.v1" and cpu["phase"] == "cpu"
            and cpu["complete"] and cpu["all_passed"] and cpu["inputs_unchanged"] and cpu["rng_unchanged"]
            and cpu["forward_count"] == cpu["backward_count"] == 0 and cpu["cuda_initialized"] is False
            and cpu["checks"] and all(x["passed"] for x in cpu["checks"]), "New CPU bridge checks not successful")
    require(cpu["source_sha256_before"] == cpu["source_sha256_after"] == current,
            "CPU bridge source differs from GPU execution")
    tail = process_tail(read(args.cpu_process), SCRIPT)
    require(len(tail) == 6 and tail[:4] == ["--phase", "cpu", "--plan-sha256", args.plan_sha256]
            and tail[4] == "--out" and Path(tail[5]).resolve() == args.cpu_result.resolve().parent
            and args.cpu_result.name == "result.json" and args.cpu_process.resolve().parent == args.cpu_result.resolve().parent,
            "CPU actual process phase/plan/output differs")
    extra = [args.cpu_result, args.cpu_process]
    for artifact in cpu["artifacts"]:
        p = Path(artifact["path"]).resolve()
        require(p.parent == args.cpu_result.resolve().parent and p.stat().st_size == artifact["bytes"]
                and sha(p) == artifact["sha256"], "CPU artifact differs")
        extra.append(p)
    return binding(extra)


def check(result, name, ok, **details):
    result["checks"].append({"name": name, "passed": bool(ok), **details})


def compare(result, name, actual, ref, exact=False, forward=False):
    a, b = np.asarray(actual), np.asarray(ref)
    require(a.shape == b.shape, "Comparison shapes differ: "+name)
    finite = np.isfinite(a).all() and np.isfinite(b).all()
    diff = np.abs(a.astype(np.float64)-b.astype(np.float64))
    limit = 5e-6 if forward else 2e-5+2e-4*np.abs(b.astype(np.float64))
    ok = a.dtype == b.dtype and a.tobytes() == b.tobytes() if exact else bool((diff <= limit).all())
    check(result, name, finite and ok, bitwise=exact,
          max_absolute_error=float(diff.max(initial=0)) if finite else None)


def installed_helper():
    package = types.ModuleType("_installed_sh_bridge")
    package.__path__ = [str(INSTALLED)]
    sys.modules[package.__name__] = package
    return load_module(package.__name__+".SHRendering", INSTALLED / "SHRendering.py")


def renderer_class(torch, helper, rasterize, settings):
    """Compile actual installed methods; omit Framework imports/constructor only."""
    tree = ast.parse((INSTALLED / "Renderer.py").read_text(encoding="utf-8"))
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "FasterGS4DRenderer")
    defaults = [kw for deco in cls.decorator_list if isinstance(deco, ast.Call) for kw in deco.keywords
                if kw.arg == "RGB_SH_MODE"]
    require(len(defaults) == 1 and ast.literal_eval(defaults[0].value) == "native", "Installed mode default changed")
    cls.decorator_list, cls.bases, cls.keywords = [], [], []
    cls.body = [x for x in cls.body if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef)) and x.name != "__init__"]
    tree = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), cls], type_ignores=[])
    env = {"torch": torch, "math": math, "Framework": types.SimpleNamespace(RendererError=RuntimeError),
           "prepare_rgb_sh": helper.prepare_rgb_sh, "validate_rgb_sh_mode": helper.validate_rgb_sh_mode,
           "diff_rasterize": rasterize, "extract_settings": settings, "rgb_to_sh0": lambda x: (x-.5)/C0}
    exec(compile(ast.fix_missing_locations(tree), str(INSTALLED / "Renderer.py"), "exec"), env)
    return env["FasterGS4DRenderer"], env


def tensors_from_fixture(torch, fixture, device="cpu", train_geometry=False):
    return {k: torch.tensor(v, dtype=torch.float32, device=device,
                           requires_grad=(k in PARAMETERS and (train_geometry or k in PARAMETERS[7:])))
            for k, v in fixture["arrays"].items()}


def gaussians(torch, t, active=16):
    return types.SimpleNamespace(spatial_means=t["spatial_means"], temporal_means=t["temporal_means"],
              raw_spatial_scales=t["spatial_scales"], raw_temporal_scales=t["temporal_scales"],
              raw_left_isoclinic_rotations=t["left_isoclinic_rotations"],
              raw_right_isoclinic_rotations=t["right_isoclinic_rotations"], raw_opacities=t["opacities"],
              sh_coefficients_0=t["sh_coefficients_0"], sh_coefficients_rest=t["sh_coefficients_rest"],
              active_sh_bases=active, thermal_dc=torch.full_like(t["sh_coefficients_0"], .2, requires_grad=True),
              densification_info=torch.zeros((2, len(t["spatial_means"])), device=t["spatial_means"].device))


def rng_state(torch, gpu=False):
    state = {"python": hashlib.sha256(pickle.dumps(random.getstate())).hexdigest(),
             "numpy": hashlib.sha256(pickle.dumps(np.random.get_state())).hexdigest(),
             "torch_cpu": digest(torch.get_rng_state().numpy())}
    if gpu:
        state["cuda_0"] = digest(torch.cuda.get_rng_state(0).cpu().numpy())
    return state


def cpu_phase(result, fixture, archive):
    import torch
    helper = installed_helper()
    require(not torch.cuda.is_initialized(), "CPU phase initialized CUDA")
    t = tensors_from_fixture(torch, fixture, train_geometry=True)
    before = {k: digest(v.detach().numpy()) for k, v in t.items()}
    result["rng_before"] = rng_state(torch)
    captures, helper_calls, prototype_calls = [], [], []
    original_prepare, original_dc = helper.prepare_rgb_sh, helper.dc_coefficients
    def spy_dc(*args, **kwargs):
        prototype_calls.append(args)
        return original_dc(*args, **kwargs)
    helper.dc_coefficients = spy_dc
    sentinel = torch.tensor([[[-.3, .2, 1.4], [.5, 2., -.1]],
                             [[.1, .4, .9], [1.1, -.4, .7]],
                             [[.2, -.2, 1.2], [.3, .6, .8]]])
    def capture(**kwargs):
        captures.append(kwargs)
        return sentinel.clone()
    def settings(view, bases, bg):
        return types.SimpleNamespace(active_sh_bases=bases, bg_color=bg, timestamp=view.timestamp,
                                     cam_position=view.position, w2c=view.w2c)
    cls, env = renderer_class(torch, helper, capture, settings)
    def spy_prepare(*args, **kwargs):
        helper_calls.append(args)
        return original_prepare(*args, **kwargs)
    env["prepare_rgb_sh"] = spy_prepare
    renderer = cls()
    renderer.model = types.SimpleNamespace(gaussians=gaussians(torch, t), training=True)
    g = renderer.model.gaussians
    view = types.SimpleNamespace(position=t["cam_position"], timestamp=fixture["timestamp"], w2c=t["w2c"],
                                 camera=types.SimpleNamespace(background_color=t["bg_color"]))
    check(result, "legacy_missing_mode_is_native", renderer._rgb_sh_mode() == "native")
    renderer.RGB_SH_MODE = "invalid"
    try:
        renderer.render_image_training(view, False, t["bg_color"])
    except ValueError:
        check(result, "unknown_mode_rejected_before_rasterizer", not captures)
    else:
        check(result, "unknown_mode_rejected_before_rasterizer", False)

    def args_for(mode, bases, scales=None, dc=None, rest=None):
        return (t["spatial_means"], t["temporal_means"], *(scales or (t["spatial_scales"], t["temporal_scales"])),
                t["left_isoclinic_rotations"], t["right_isoclinic_rotations"],
                t["sh_coefficients_0"] if dc is None else dc, t["sh_coefficients_rest"] if rest is None else rest,
                t["cam_position"], fixture["timestamp"], bases, mode)

    for mode in MODES:
        renderer.RGB_SH_MODE = mode
        for bases in (1, 4, 9, 16):
            g.active_sh_bases = bases
            calls_before = len(prototype_calls)
            sh0, rest, native_bases = original_prepare(*args_for(mode, bases))
            bypass = mode == "native" or bases == 1
            check(result, f"helper/{mode}/{bases}/identity_or_bridge",
                  (sh0 is t["sh_coefficients_0"] and rest is t["sh_coefficients_rest"] and native_bases == bases
                   and len(prototype_calls) == calls_before) if bypass else
                  (rest.shape == (1, 0, 3) and native_bases == 1 and len(prototype_calls) == calls_before+1))
            if not bypass:
                expected = original_dc(*args_for(mode, bases)[:-1], "raw" if mode == "raw_bridge" else "conditional")
                check(result, f"helper/{mode}/{bases}/exact_frozen_operator", torch.equal(sh0, expected))
            for density_enabled in (False, True):
                prefix = f"training/{mode}/{bases}/density{int(density_enabled)}"
                image, density = renderer.render_image_training(view, density_enabled, t["bg_color"])
                call = captures[-1]
                check(result, prefix+"/coefficients", torch.equal(call["sh_coefficients_0"], sh0)
                      and torch.equal(call["sh_coefficients_rest"], rest)
                      and call["rasterizer_settings"].active_sh_bases == native_bases)
                if bypass:
                    check(result, prefix+"/original_coefficient_identity", call["sh_coefficients_0"] is t["sh_coefficients_0"]
                          and call["sh_coefficients_rest"] is t["sh_coefficients_rest"] and call["sh_coefficients_rest"].requires_grad)
                check(result, prefix+"/geometry_identity", all(call[k] is t[k] for k in PARAMETERS[:7]))
                check(result, prefix+"/density", density is call["densification_info"]
                      and density.numel() == (2 if density_enabled else 0)
                      and (not density_enabled or (torch.count_nonzero(density) == 0 and density.data_ptr() != g.densification_info.data_ptr())))
                check(result, prefix+"/unclamped_CHW", torch.equal(image, sentinel))
        for dynamic in (False, True):
            g.thermal_dc = torch.tensor([[[.2, .3, .4], [.05, -.04, .02], [.03, .08, -.06], [.1, .04, .07]]]
                                       if dynamic else [[[.2, .3, .4]]], requires_grad=True)
            nhelpers, nprototype = len(helper_calls), len(prototype_calls)
            renderer.render_image_training(view, True, t["bg_color"], thermal=True)
            call = captures[-1]
            tm = fixture["timestamp"]
            expected = ((g.thermal_dc*torch.tensor([1., 2*tm-1, math.sin(math.pi*tm), math.sin(2*math.pi*tm)])[None, :, None]).sum(1, keepdim=True)
                        if dynamic else g.thermal_dc)
            prefix = f"thermal/{mode}/dynamic{int(dynamic)}"
            check(result, prefix+"/DC_only_and_no_RGB_helper", call["rasterizer_settings"].active_sh_bases == 1
                  and len(helper_calls) == nhelpers and len(prototype_calls) == nprototype and torch.equal(call["sh_coefficients_0"], expected))
            check(result, prefix+"/full_rest_detached", call["sh_coefficients_rest"].shape == t["sh_coefficients_rest"].shape
                  and not call["sh_coefficients_rest"].requires_grad
                  and call["sh_coefficients_rest"].data_ptr() == t["sh_coefficients_rest"].data_ptr())
        renderer.model.training = False
        g.active_sh_bases = 16
        for scale in (1., .5, 0.):
            renderer.SCALE_MODIFIER = scale
            for diffuse in (False, True):
                for specular in (False, True):
                    renderer.RENDER_DIFFUSE, renderer.RENDER_SPECULAR = diffuse, specular
                    effective_scales = tuple(t[k]+math.log(max(scale, 1e-6)) for k in PARAMETERS[2:4])
                    effective_dc = t["sh_coefficients_0"] if diffuse else torch.full_like(t["sh_coefficients_0"], -.5/C0)
                    effective_rest = t["sh_coefficients_rest"] if specular else torch.zeros_like(t["sh_coefficients_rest"])
                    expected = original_prepare(*args_for(mode, 16, effective_scales, effective_dc, effective_rest))
                    for to_chw in (False, True):
                        prefix = f"inference/{mode}/scale{scale}/diffuse{int(diffuse)}/specular{int(specular)}/chw{int(to_chw)}"
                        output = renderer.render_image(view, to_chw=to_chw)["rgb"]
                        call = captures[-1]
                        check(result, prefix+"/effective_geometry_and_color", all(torch.equal(call[k], v) for k, v in zip(PARAMETERS[2:4], effective_scales))
                              and torch.equal(call["sh_coefficients_0"], expected[0]) and torch.equal(call["sh_coefficients_rest"], expected[1])
                              and call["rasterizer_settings"].active_sh_bases == expected[2] and call["densification_info"].numel() == 0)
                        check(result, prefix+"/helper_receives_effective_inputs", helper_calls[-1][2] is call["spatial_scales"]
                              and helper_calls[-1][3] is call["temporal_scales"] and torch.equal(helper_calls[-1][6], effective_dc)
                              and torch.equal(helper_calls[-1][7], effective_rest))
                        expected_image = sentinel.clamp(0, 1) if to_chw else sentinel.clamp(0, 1).permute(1, 2, 0)
                        check(result, prefix+"/layout_and_final_clamp", torch.equal(output, expected_image))
        renderer.model.training = True
    after = {k: digest(v.detach().numpy()) for k, v in t.items()}
    result["input_sha256_before"], result["input_sha256_after"] = before, after
    result["inputs_unchanged"] = before == after
    result["rng_after"] = rng_state(torch)
    result["rng_unchanged"] = result["rng_before"] == result["rng_after"]
    result["cuda_initialized"] = torch.cuda.is_initialized()
    result["capture_call_count"] = len(captures)
    result["cpu_scope"] = "Installed Renderer AST call boundary; capture rasterizer, no native rendering"
    archive["capture_sentinel"] = sentinel.numpy()
    for k, v in t.items():
        archive["fixture__"+k] = v.detach().numpy()
    check(result, "inputs_unchanged", result["inputs_unchanged"])
    check(result, "rng_unchanged", result["rng_unchanged"])
    check(result, "cpu_only", not result["cuda_initialized"] and "Framework" not in sys.modules)


def gpu_phase(result, fixture, archive):
    import torch
    helper = installed_helper()
    wrapper = load_module("_training_bridge_native_wrapper", WRAPPER)
    adam_module = load_module("_training_bridge_native_adam", ADAM)
    require(Path(wrapper._C.__file__).resolve() == NATIVE and sha(wrapper._C.__file__) == NATIVE_SHA
            and adam_module._C is wrapper._C, "Actual native module differs")
    torch.cuda.set_device(0)
    torch.cuda.init()
    result["gpu_used"] = True
    result["runtime"] = {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}
    result["rng_before"] = rng_state(torch, True)
    captured = []
    def real_capture(**kwargs):
        captured.append(kwargs)
        return wrapper.diff_rasterize(**kwargs)
    def native_settings(view, active_bases, bg):
        return wrapper.RasterizerSettings(view.w2c, view.position, bg, active_bases,
                                          **fixture["settings"], timestamp=view.timestamp)
    renderer_type, _ = renderer_class(torch, helper, real_capture, native_settings)
    cotangent = np.zeros(tuple(fixture["cotangent"]["shape"]), np.float32)
    for c, y, x, value in fixture["cotangent"]["entries_cyx_value"]:
        cotangent[c, y, x] = value
    require(digest(cotangent) == fixture["cotangent"]["sha256"], "Frozen cotangent differs")
    archive["cotangent"] = cotangent
    calls = {}
    immutable_checks = []
    for mode in MODES:
        t = tensors_from_fixture(torch, fixture, device="cuda:0")
        renderer = renderer_type()
        renderer.RGB_SH_MODE = mode
        renderer.model = types.SimpleNamespace(gaussians=gaussians(torch, t), training=True)
        view = types.SimpleNamespace(position=t["cam_position"], timestamp=fixture["timestamp"], w2c=t["w2c"])
        parameters = [t[k] for k in PARAMETERS[7:]]
        optimizer = adam_module.FusedAdam([{"params": [p], "lr": lr} for p, lr in zip(parameters, CONTRACT["learning_rates"])],
                                         lr=CONTRACT["learning_rates"][0], eps=CONTRACT["eps"])
        require(all(tuple(g["betas"]) == (.9, .999) and g["eps"] == 1e-15 for g in optimizer.param_groups), "Adam defaults differ")
        immutable_before = {k: digest(v.detach().cpu().numpy()) for k, v in t.items() if k not in PARAMETERS[7:]}
        for k, v in t.items():
            archive[mode+"__initial__"+k] = v.detach().cpu().numpy().copy()
        for step, bases in enumerate(CONTRACT["gpu_active_bases"], 1):
            prefix = f"{mode}__step{step}"
            optimizer.zero_grad(set_to_none=True)
            check(result, prefix+"/zero_grad_none", all(p.grad is None for p in parameters))
            for k in PARAMETERS[7:]:
                archive[prefix+"__before__"+k] = t[k].detach().cpu().numpy().copy()
            renderer.model.gaussians.active_sh_bases = bases
            image, density = renderer.render_image_training(view, True, t["bg_color"])
            result["forward_count"] += 1
            call = captured[-1]
            sh0, rest, active = call["sh_coefficients_0"], call["sh_coefficients_rest"], call["rasterizer_settings"].active_sh_bases
            archive[prefix+"__density_before"] = density.cpu().numpy().copy()
            check(result, prefix+"/fresh_density", density is call["densification_info"] and not torch.count_nonzero(density))
            if bases == 1:
                check(result, prefix+"/warmup_coefficient_identity", sh0 is t["sh_coefficients_0"]
                      and rest is t["sh_coefficients_rest"] and active == 1)
            archive[prefix+"__image"] = image.detach().cpu().numpy().copy()
            loss = (image*torch.tensor(cotangent, device="cuda:0")).sum()
            loss.backward()
            result["backward_count"] += 1
            none = {k: t[k].grad is None for k in PARAMETERS[7:]}
            record = {"mode": mode, "step": step, "active_bases": bases, "native_active_bases": active,
                      "npz_prefix": prefix, "gradient_is_none": none, "adam": {},
                      "immutable_sha256_before": immutable_before}
            result["calls"].append(record)
            check(result, prefix+"/full_coefficient_gradients_present", not any(none.values())
                  and all(t[k].grad.shape == t[k].shape for k in PARAMETERS[7:]))
            for k in PARAMETERS[7:]:
                archive[prefix+"__gradient__"+k] = np.zeros_like(fixture["arrays"][k], dtype=np.float32) if none[k] else t[k].grad.detach().cpu().numpy().copy()
            archive[prefix+"__density_after"] = density.cpu().numpy().copy()
            if bases == 1:
                check(result, prefix+"/warmup_rest_gradient_zero_tensor", not none[PARAMETERS[8]]
                      and not np.any(archive[prefix+"__gradient__"+PARAMETERS[8]]))
            else:
                check(result, prefix+"/SH4_rest_gradient_nonzero", not none[PARAMETERS[8]]
                      and bool(np.any(archive[prefix+"__gradient__"+PARAMETERS[8]] != 0)))
            optimizer.step()
            result["optimizer_step_count"] += 1
            torch.cuda.synchronize(0)
            state_summary = {}
            for k in PARAMETERS[7:]:
                p = t[k]
                state = optimizer.state[p]
                archive[prefix+"__parameter__"+k] = p.detach().cpu().numpy().copy()
                for field in ("exp_avg", "exp_avg_sq"):
                    archive[prefix+"__"+field+"__"+k] = state[field].detach().cpu().numpy().copy()
                state_summary[k] = {"step": state["step"], "gradient_is_none": none[k]}
                check(result, prefix+"/adam_clock/"+k, type(state["step"]) is int and state["step"] == step)
            if bases == 1:
                check(result, prefix+"/warmup_rest_moments_zero", all(not np.any(archive[prefix+"__"+field+"__"+PARAMETERS[8]])
                      for field in ("exp_avg", "exp_avg_sq")))
            raw_values = {k[len(prefix)+2:]: v for k, v in archive.items() if k.startswith(prefix+"__")}
            check(result, prefix+"/finite", all(np.isfinite(v).all() for v in raw_values.values()))
            immutable_after = {k: digest(v.detach().cpu().numpy()) for k, v in t.items() if k not in PARAMETERS[7:]}
            unchanged = immutable_before == immutable_after
            immutable_checks.append(unchanged)
            check(result, prefix+"/geometry_camera_unchanged", unchanged)
            objective = float(loss.detach().cpu())
            record.update(adam=state_summary, objective=objective if math.isfinite(objective) else None,
                          immutable_sha256_after=immutable_after)
            calls[(mode, step)] = raw_values
    for step in (1, 2, 3):
        native = calls[("native", step)]
        for mode in (("raw_bridge", "conditional") if step < 3 else ("raw_bridge",)):
            actual = calls[(mode, step)]
            for name in native:
                compare(result, f"comparison/{mode}/step{step}/{name}", actual[name], native[name],
                        exact=step < 3, forward=name == "image")
    result["inputs_unchanged"] = len(immutable_checks) == 9 and all(immutable_checks)
    result["inputs_unchanged_scope"] = "Fixed geometry/camera/cotangent; two SH parameter groups intentionally updated"
    result["rng_after"] = rng_state(torch, True)
    result["rng_unchanged"] = result["rng_before"] == result["rng_after"]
    result["cuda_initialized"] = torch.cuda.is_initialized()
    check(result, "rng_unchanged", result["rng_unchanged"])
    check(result, "exact_native_and_optimizer_call_counts", result["forward_count"] == result["backward_count"] == result["optimizer_step_count"] == 9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu-result", type=Path)
    parser.add_argument("--cpu-process", type=Path)
    parser.add_argument("--cpu-result-sha256")
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    out = args.out.resolve()
    require(not out.exists(), "Fresh output directory required")
    out.mkdir(parents=True)
    result = {"schema": "sh_training_bridge.v1", "phase": args.phase, "complete": False, "all_passed": False,
              "synthetic_only": True, "real_data_read": False, "quality_evaluated": False, "gpu_used": False,
              "plan_path": str(PLAN), "plan_sha256": args.plan_sha256, "contract": CONTRACT,
              "forward_count": 0, "backward_count": 0, "optimizer_step_count": 0,
              "inputs_unchanged": False, "rng_unchanged": False, "checks": [], "calls": [],
              "cwd": str(Path.cwd().resolve()), "argv": sys.argv, "python": sys.executable}
    archive, sources = {}, {}
    try:
        require(Path.cwd().resolve() == ROOT and Path(sys.executable).resolve() == PYTHON, "Wrong checkout/interpreter")
        sources, fixture = prerequisites(args.plan_sha256)
        if args.phase == "gpu":
            require(args.gpu == 0, "GPU phase requires --gpu 0")
            sources.update(gpu_cpu_gate(args, sources))
            result.update(cpu_result_path=str(args.cpu_result.resolve()), cpu_process_path=str(args.cpu_process.resolve()),
                          cpu_result_sha256=args.cpu_result_sha256, cpu_process_sha256=sha(args.cpu_process))
        else:
            require(args.gpu is None and args.cpu_result is None and args.cpu_process is None and args.cpu_result_sha256 is None,
                    "CPU phase cannot accept GPU/prerequisite override arguments")
        result["source_sha256_before"] = dict(sources)
        result["fixture_metadata_path"] = str(NATIVE_DIR / "metadata.json")
        result["fixture_metadata_sha256"] = sha(NATIVE_DIR / "metadata.json")
        (cpu_phase if args.phase == "cpu" else gpu_phase)(result, fixture, archive)
        result["complete"] = True
    except Exception:
        result["error"] = traceback.format_exc()
    finally:
        try:
            result["source_sha256_after"] = binding(sources)
            check(result, "source_unchanged", bool(sources) and result.get("source_sha256_before") == result["source_sha256_after"])
        except Exception:
            result["finalization_error"] = traceback.format_exc()
        artifact = out / "raw_arrays.npz"
        np.savez_compressed(artifact, **archive)
        result["artifacts"] = [{"path": str(artifact), "sha256": sha(artifact), "bytes": artifact.stat().st_size}]
        result["failed_checks"] = [c["name"] for c in result["checks"] if not c["passed"]]
        result["all_passed"] = (result["complete"] and "error" not in result and "finalization_error" not in result
                                and bool(result["checks"]) and not result["failed_checks"]
                                and result["inputs_unchanged"] and result["rng_unchanged"])
        (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("phase", "complete", "all_passed", "forward_count", "backward_count", "failed_checks")}))
    if "error" in result:
        print(result["error"], file=sys.stderr)
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
