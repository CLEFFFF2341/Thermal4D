"""Replay one captured DTG backward on the original GPU operator, without an optimizer update."""
from contextlib import ExitStack, nullcontext
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import random
import runpy
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "memory_code"))
sys.path.insert(0, str(HERE.parent))
from remat import rematerialize
from backward_entry import raster_backward as replace_raster_adjoint
from diff_gaussian_rasterization import _RasterizeGaussians
from scene.deformation import multiemb_thermal_deform_network
from scene.gaussian_model import GaussianModel
from utils import extra_utils


class Finished(Exception):
    pass


def numeric(value):
    if isinstance(value, list):
        return [numeric(v) for v in value]
    return value if np.isfinite(value) else str(value)


def summary(t, row=None):
    if t is None or not t.numel():
        return None
    t = t.detach()
    bad = ~torch.isfinite(t)
    result = dict(shape=list(t.shape), nonfinite=int(bad.sum()))
    if result["nonfinite"]:
        result["first_bad_indices"] = bad.nonzero()[:8].cpu().tolist()
    if row is not None and t.ndim and t.shape[0] > row:
        result["point_value"] = numeric(t[row].cpu().tolist())
    return result


def compare_gradients(native, candidate, point):
    if native is None or not native.numel():
        return None
    native = native.detach()
    candidate = candidate.detach()
    finite = native.isfinite() & candidate.isfinite()
    delta = torch.where(finite, candidate - native, 0).double()
    result = dict(nonfinite_to_finite=int((~native.isfinite() & candidate.isfinite()).sum()),
                finite_to_nonfinite=int((native.isfinite() & ~candidate.isfinite()).sum()),
                finite_count=int(finite.sum()), different_finite=int(delta.count_nonzero()),
                max_absolute_difference=float(delta.abs().max()),
                rms_finite_difference=float(torch.linalg.vector_norm(delta) / finite.sum().clamp_min(1).sqrt()))
    if delta.ndim and len(delta) > point:
        delta[point] = 0
        result["max_finite_abs_difference_excluding_fault_row"] = float(delta.abs().max())
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    cli.add_argument("binary", type=Path, nargs="?", help="Candidate adjoint to test against the recorded launch")
    cli.add_argument("--snapshot", type=Path, default=ROOT / "output/pourhotwater_sfm_dtg/base/nonfinite_17622_backward.pth")
    cli.add_argument("--launch", type=Path, default=HERE.parent / "process/attempt_04/launch.json")
    cli.add_argument("--split-position", action="store_true", help="Isolate CUDA covariance, projection and SH position adjoints on failed calls")
    options = cli.parse_args()
    dest = options.destination.resolve()
    binary = options.binary.resolve(strict=True) if options.binary else None
    dest.mkdir(parents=True, exist_ok=False)
    report_path = dest / "evidence.json"
    snapshot = options.snapshot.resolve(strict=True)
    launch = json.loads(options.launch.read_bytes())
    recorded_binary = Path(launch["raster_adjoint"]).resolve(strict=True) if launch.get("raster_adjoint") else None
    detail = json.loads(snapshot.with_suffix(".json").read_bytes())
    iteration = detail["iteration"]
    point = detail["invalid"]["xyz/0"]["first_flat_indices"][0] // 3
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), int(launch["cpu_affinity"], 0)):
        raise ctypes.WinError(ctypes.get_last_error())

    with snapshot.open("rb") as f:
        signature = hashlib.file_digest(f, "sha256").hexdigest()
    fault = torch.load(snapshot, weights_only=False)
    assert fault["detail"] == detail and fault["pre_camera_draw_rng"]["iteration"] == iteration
    rng = fault["pre_camera_draw_rng"]
    native = fault["native"]
    report = dict(snapshot_sha256=signature, iteration=iteration, point=point, forward=[], raster_backward=[],
                  backward_binary=None if binary is None else str(binary),
                  canonical={name: native[i][point].detach().cpu().tolist() for name, i in
                             (("xyz", 1), ("logscale", 7), ("rotation", 8), ("opacity_rgb", 9),
                              ("opacity_thermal", 10), ("modality_logits", 11))})
    if binary:
        with binary.open("rb") as f:
            report["backward_binary_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    if recorded_binary:
        with recorded_binary.open("rb") as f:
            report["baseline_binary_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    report["source_launch"] = str(options.launch.resolve())
    original_load, original_restore = torch.load, GaussianModel.restore
    original_forward, original_backward = _RasterizeGaussians.forward, _RasterizeGaussians.backward
    tensor_backward, autograd_grad = torch.Tensor.backward, torch.autograd.grad
    phase = ["forward"]
    names = ("means3D", "means2D", "SH", "colors", "opacity", "scales", "rotation", "covariance")

    class ConicAllocation(TorchDispatchMode):
        def __init__(self, count):
            super().__init__()
            self.count = count
            self.tensor = None

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func == torch.ops.aten.zeros.default and list(args[0]) == [self.count, 2, 2]:
                assert self.tensor is None
                self.tensor = result
            return result

    class NoSave:
        def save_for_backward(self, *args):
            pass

    def native_geometry(buffer, count):
        offset = 0
        result = {}
        assert buffer.data_ptr() % 128 == 0
        for field, width, dtype in (("depth", 1, torch.float32), ("clamped", 3, torch.uint8),
                                    ("internal_radii", 1, torch.int32), ("means2D", 2, torch.float32),
                                    ("covariance3D", 6, torch.float32), ("conic_opacity", 4, torch.float32),
                                    ("colors", 3, torch.float32), ("tiles_touched", 1, torch.int32)):
            offset = (offset + 127) // 128 * 128
            bytewidth = width * dtype.itemsize
            start = offset + point * bytewidth
            result[field] = numeric(buffer[start:start + bytewidth].view(dtype).cpu().tolist())
            offset += count * bytewidth
        return result

    def load_checkpoint(file, *args, **kwargs):
        if isinstance(file, (str, Path)) and Path(file) == snapshot:
            return native, iteration - 1
        return original_load(file, *args, **kwargs)

    def restore(model, params, opts):
        original_restore(model, params, opts)
        for name, idx in (("xyz_gradient_accum_rgb", 17), ("xyz_gradient_accum_th", 18),
                          ("denom_rgb", 19), ("denom_th", 20)):
            setattr(model, name, params[idx])
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch_cpu"])
        torch.cuda.set_rng_state_all(rng["torch_cuda"])

    def neighbors(points, count):
        d, i = fault["cached_neighbor_sq_dist"], fault["cached_neighbor_indices"]
        assert d.shape == i.shape == (len(points), count) and len(points) == fault["knn_prev_count"]
        return d, i.cpu().numpy()

    def forward(ctx, *args):
        ctx.replay_call = len(report["forward"])
        view = ctx.replay_call // 2
        inputs, settings = args[:-1], args[-1]
        color, radii = original_forward(ctx, *args)
        without = list(args)
        without[4] = without[4].clone()
        without[4][point] = 0
        altered, _ = original_forward(NoSave(), *without)
        color_delta = (color - altered).abs()
        report["forward"].append(dict(call=ctx.replay_call, frame=detail["frame_no_list"][view],
              modality=("thermal" if ctx.replay_call % 2 else "rgb"),
              inputs={k: summary(t, point) for k, t in zip(names, inputs, strict=True)},
              point_radius=int(radii[point]), image=summary(color), image_min=float(color.detach().min()),
              image_max=float(color.detach().max()), viewmatrix=settings.viewmatrix.detach().cpu().tolist(),
              projection=settings.projmatrix.detach().cpu().tolist(), camera_center=settings.campos.detach().cpu().tolist(),
              pixel_test=dict(measured_pixels_changed=int((color_delta != 0).any(dim=0).sum()),
                              max_abs_channel_delta=float(color_delta.max())),
              tan_fov=[float(settings.tanfovx), float(settings.tanfovy)]))
        return color, radii

    def raster_backward(ctx, image_grad, radii_grad):
        count = len(ctx.saved_tensors[1])
        info = report["forward"][ctx.replay_call]
        if "native_geometry" not in info:
            info["native_geometry"] = native_geometry(ctx.saved_tensors[7], count)
        # Use the very same forward buffers and image adjoint for both native repeats and the correction.
        # Repeats quantify the non-bitwise CUDA atomic reductions independently of the code change.
        if binary:
            baseline = original_backward(ctx, image_grad, radii_grad)
            baseline_repeat = original_backward(ctx, image_grad, radii_grad)
        with (replace_raster_adjoint(binary) if binary else nullcontext()), ConicAllocation(count) as observe:
            grads = original_backward(ctx, image_grad, radii_grad)
        report["raster_backward"].append(dict(call=ctx.replay_call, phase=phase[0], image_gradient=summary(image_grad),
               image_gradient_max=float(image_grad.detach().abs().max()),
               conic_adjoint=None if observe.tensor is None else dict(
                   point=numeric(observe.tensor[point].detach().cpu().tolist()),
                   nonzero_other_entries=int(observe.tensor.count_nonzero()), nonfinite=int((~observe.tensor.isfinite()).sum())),
               gradients={k: summary(t, point) for k, t in zip(names, grads[:-1], strict=True)}))
        if binary:
            for label, variant in (("native_repeat_delta", baseline_repeat), ("correction_delta", grads)):
                report["raster_backward"][-1][label] = {
                    k: compare_gradients(first, second, point) for k, first, second in
                    zip(names, baseline[:-1], variant[:-1], strict=True)}
        if options.split_position and (not grads[0][point].isfinite().all() or
                                       (binary is not None and not baseline[0][point].isfinite().all())):
            # Keep original visible point lists, tile ranges, pixel adjoint, opacity and rendered colors.
            # Only preprocessing's three independent position-adjoint paths are selected here.
            from diff_gaussian_rasterization import _C
            colors, means, scales, rotations, cov, radii, sh, geom, bins, image = ctx.saved_tensors
            settings = ctx.raster_settings
            constant_projection = torch.zeros_like(settings.projmatrix)
            constant_projection[3, 3] = 1
            flat_covariance = torch.zeros((count, 6), device=means.device, dtype=means.dtype)
            empty_sh = torch.empty(0, device=means.device, dtype=means.dtype)
            tests = (("all_control", cov, settings.projmatrix, sh),
                     ("covariance_only", cov, constant_projection, empty_sh),
                     ("screen_position_only", flat_covariance, settings.projmatrix, empty_sh),
                     ("sh_position_only", flat_covariance, constant_projection, sh),
                     ("all_three_disabled", flat_covariance, constant_projection, empty_sh))
            split = {}
            with (replace_raster_adjoint(binary) if binary else nullcontext()):
                for name, use_cov, proj, use_sh in tests:
                    result = _C.rasterize_gaussians_backward(
                        settings.bg, means, radii, colors, scales, rotations, settings.scale_modifier, use_cov,
                        settings.viewmatrix, proj, settings.tanfovx, settings.tanfovy, image_grad, use_sh,
                        settings.sh_degree, settings.campos, geom, ctx.num_rendered, bins, image, False)
                    split[name] = {key: numeric(result[i][point].detach().cpu().tolist()) for key, i in
                                   (("mean2D", 0), ("colors", 1), ("opacity", 2), ("mean3D", 3), ("cov3D", 4))}
            report["raster_backward"][-1]["isolated_position_paths"] = split
        return grads

    def grad(*args, **kwargs):
        phase[0] = "modality_rgb" if phase[0] == "forward" else "modality_thermal"
        return autograd_grad(*args, **kwargs)

    def backward(loss, *args, **kwargs):
        frame = sys._getframe(1)
        if frame.f_code.co_name != "scene_reconstruction":
            return tensor_backward(loss, *args, **kwargs)
        ctx = frame.f_locals
        assert ctx["iteration"] == iteration and ctx["frame_no_list"] == detail["frame_no_list"]
        phase[0] = "total"
        report["frames"] = ctx["frame_no_list"]
        report["components"] = {key: float(ctx[key].detach()) for key in detail["components"]}
        report["captured_components"] = detail["components"]
        report["same_components"] = {k: report["components"][k] == v for k, v in detail["components"].items()}
        report["route_point"] = ctx["s_hard"][point].detach().cpu().tolist()
        tensor_backward(loss, *args, **kwargs)
        model = ctx["gaussians"]
        report["final_parameter_gradients"] = {}
        for group in model.optimizer.param_groups:
            for i, parameter in enumerate(group["params"]):
                g = parameter.grad
                if g is not None:
                    report["final_parameter_gradients"][f"{group['name']}/{i}"] = summary(g, point)
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
        raise Finished

    command = launch["command"]
    args = command[command.index("-s"):]
    args[args.index("--start_checkpoint") + 1] = str(snapshot)
    args[args.index("--model_path") + 1] = str(dest / "model")
    sys.argv = ["train.py", *args]
    with ExitStack() as stack:
        for obj, name, replacement in ((torch, "load", load_checkpoint), (GaussianModel, "restore", restore),
                                      (extra_utils, "o3d_knn", neighbors), (torch.Tensor, "backward", backward),
                                      (torch.autograd, "grad", grad),
                                      (_RasterizeGaussians, "forward", staticmethod(forward)),
                                      (_RasterizeGaussians, "backward", staticmethod(raster_backward))):
            stack.enter_context(patch.object(obj, name, replacement))
        stack.enter_context(rematerialize(multiemb_thermal_deform_network))
        if recorded_binary is not None:
            stack.enter_context(replace_raster_adjoint(recorded_binary))
        try:
            runpy.run_path("train.py", run_name="__main__")
        except Finished:
            print("Single-step replay completed:", report_path)


if __name__ == "__main__":
    main()
