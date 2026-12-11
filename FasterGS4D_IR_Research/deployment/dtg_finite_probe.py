"""Observe the native training update and stop at its first nonfinite gradient or state."""
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch


def finite_rows(named, recorded_second_moments=()):
    buckets = {}
    for name, tensor in named:
        if tensor is not None and tensor.numel():
            buckets.setdefault((tensor.device,tensor.dtype),[]).append((name,tensor.detach()))
    invalid = {}
    for items in buckets.values():
        norms = torch.stack(torch._foreach_norm([t for _,t in items],float("inf")))
        flagged = ~torch.isfinite(norms)
        if recorded_second_moments:
            recorded = torch.tensor([n in recorded_second_moments for n,_ in items],device=norms.device)
            flagged &= ~recorded | torch.isnan(norms)
        for i in torch.where(flagged)[0].cpu().tolist():
            name, t = items[i]
            bad = ~torch.isfinite(t)
            finite = t[~bad]
            invalid[name] = dict(shape=list(t.shape),bad_elements=int(bad.sum()),nan=int(torch.isnan(t).sum()),
                                 positive_infinity=int(torch.isposinf(t).sum()),negative_infinity=int(torch.isneginf(t).sum()),
                                 first_flat_indices=bad.reshape(-1).nonzero()[:5,0].cpu().tolist(),
                                 finite_min=finite.min().item() if finite.numel() else None,
                                 finite_max=finite.max().item() if finite.numel() else None)
    return invalid


def install(model_dir, probe_raster=False):
    model_dir = Path(model_dir)
    choose, backward, step = np.random.choice, torch.Tensor.backward, torch.optim.Adam.step
    pre_draw_rng = {}
    raster_bounds = []
    raster_calls = []
    recorded_second_moments = set()
    stats = dict(forward=0,backward=0,adam=0,check_seconds_including_cuda_synchronization=0.0,
                 rng_snapshot_seconds=0.0,raster_probe_dispatch_seconds=0.0,raster_probe_calls=0,
                 first_step=None,last_step=None)
    def reconstruction(frame):
        while frame is not None and frame.f_code.co_name!="scene_reconstruction":
            frame = frame.f_back
        return frame
    def observe_choice(*args,**kwargs):
        frame = sys._getframe(1)
        if frame.f_code.co_name == "scene_reconstruction":
            began = time.perf_counter()
            raster_bounds.clear()
            raster_calls.clear()
            pre_draw_rng.update(iteration=frame.f_locals["iteration"],python=random.getstate(),numpy=np.random.get_state(),
                                torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state_all())
            stats["rng_snapshot_seconds"] += time.perf_counter()-began
        return choose(*args,**kwargs)

    def verify(frame,stage,named):
        with torch.no_grad():
            began = time.perf_counter()
            invalid = finite_rows(named,recorded_second_moments if stage=="adam" else ())
            stats[stage] += 1
            stats["check_seconds_including_cuda_synchronization"] += time.perf_counter()-began
            stats["last_step"]=frame.f_locals["iteration"]
            if stats["first_step"] is None:
                stats["first_step"]=stats["last_step"]
            if not invalid:
                return
            ctx = frame.f_locals
            iteration = ctx["iteration"]
            gaussians = ctx["gaussians"]
            components = {key:float(ctx[key]) for key in ("loss","loss_rgb","loss_thermal","loss_prior","loss_reg") if key in ctx}
            detail = dict(iteration=iteration,stage=stage,components={k:v if np.isfinite(v) else str(v) for k,v in components.items()},
                          invalid=invalid,frame_no_list=list(map(int,ctx["frame_no_list"])),routing_stage=ctx["routing_stage"])
            if stage=="adam" and all(n.endswith("/exp_avg_sq") and d["positive_infinity"]==d["bad_elements"]
                                     for n,d in invalid.items()):
                # Shared full-precision Adam can overflow its square while weights and training stay finite.
                # Keep the native behavior, record the first +Inf for each group, and keep checking for NaNs.
                recorded_second_moments.update(invalid)
                with (model_dir/"adam_second_moment_overflow.jsonl").open("a",encoding="utf8") as output:
                    output.write(json.dumps(detail)+"\n")
                return
            if raster_bounds:
                values = torch.stack([norm for _,norm in raster_bounds]).cpu().tolist()
                detail["raster_tensor_max_abs"] = [
                    [name,val if np.isfinite(val) else str(val)]
                    for (name,_),val in zip(raster_bounds,values,strict=True)]
            fault = model_dir/f"nonfinite_{iteration}_{stage}"
            fault.with_suffix(".json").write_text(json.dumps(detail,indent=2),encoding="utf8")
            # Native state here is for debugging this iteration, including its current LR and SH degree.
            torch.save(dict(native=gaussians.capture(),pre_camera_draw_rng=pre_draw_rng,detail=detail,
                            cached_neighbor_sq_dist=ctx["neighbor_sq_dist"],cached_neighbor_indices=ctx["neighbor_indices"].cpu(),
                            knn_prev_count=ctx["prev_num_pts"]),fault.with_suffix(".pth"))
            raise FloatingPointError(f"Nonfinite native {stage} at step {iteration}: {list(invalid)}")

    def named_params(gaussians):
        deformation = {id(p):n for n,p in gaussians._deformation.named_parameters()}
        for g in gaussians.optimizer.param_groups:
            for i, p in enumerate(g["params"]):
                yield f"{g['name']}/{deformation.get(id(p),i)}", p

    def observe_backward(loss,*args,**kwargs):
        frame = sys._getframe(1)
        if frame.f_code.co_name!="scene_reconstruction":
            return backward(loss,*args,**kwargs)
        ctx = frame.f_locals
        tensors = [(k,ctx[k]) for k in ("loss","loss_rgb","loss_thermal","loss_reg","loss_prior","s_soft","s_hard",
                                         "viewspace_grad_rgb","viewspace_grad_th") if k in ctx]
        verify(frame,"forward",tensors)
        result = backward(loss,*args,**kwargs)
        names = [(n,p.grad) for n,p in named_params(ctx["gaussians"])]
        names.extend((f"viewspace_{i}",p.grad) for i,p in enumerate(ctx["viewspace_point_tensor_list"]))
        verify(frame,"backward",names)
        return result

    def observe_step(optimizer,*args,**kwargs):
        frame = reconstruction(sys._getframe(1))
        result=step(optimizer,*args,**kwargs)
        if frame is not None:
            tensors = []
            for name, p in named_params(frame.f_locals["gaussians"]):
                tensors.append((name,p))
                for key in ("exp_avg","exp_avg_sq"):
                    tensors.append((name+"/"+key,optimizer.state.get(p,{}).get(key)))
            verify(frame,"adam",tensors)
        return result

    np.random.choice = observe_choice
    torch.Tensor.backward = observe_backward
    torch.optim.Adam.step = observe_step
    # Collect extra boundary information around the previously observed global-step onset.
    if probe_raster:
        from diff_gaussian_rasterization import GaussianRasterizer as raster
        forward = raster.forward
        def boundary(name,tensor):
            began = time.perf_counter()
            with torch.no_grad():
                raster_bounds.append((name,torch.linalg.vector_norm(tensor.detach(),ord=float("inf"))))
            stats["raster_probe_dispatch_seconds"] += time.perf_counter()-began
            stats["raster_probe_calls"] += 1
        def observe_raster(module,*args,**kwargs):
            it = pre_draw_rng.get("iteration",0)
            if it < 18750 or it > 18950:
                return forward(module,*args,**kwargs)
            key = f"raster{len(raster_calls)}"
            raster_calls.append(key)
            for name,t in kwargs.items():
                if isinstance(t,torch.Tensor) and t.numel() and t.is_floating_point():
                    boundary(f"{key}/in/{name}",t)
                    if t.requires_grad:
                        t.register_hook(lambda g, n=f"{key}/grad/{name}": boundary(n,g))
            result = forward(module,*args,**kwargs)
            boundary(f"{key}/out/rgb_or_thermal",result[0])
            if result[0].requires_grad:
                result[0].register_hook(lambda g: boundary(f"{key}/grad/image",g))
            return result
        raster.forward=observe_raster
    def finish():
        (model_dir/"finite_probe_runtime.json").write_text(json.dumps(stats,indent=2),encoding="utf8")
    return finish
