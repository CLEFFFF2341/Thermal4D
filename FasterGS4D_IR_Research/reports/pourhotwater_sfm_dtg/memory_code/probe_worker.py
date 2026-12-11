"""Bounded A/A/B probe inside the native loop. No shortened hyperparameter schedule."""
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import time
from unittest.mock import patch

import torch
from scene.deformation import multiemb_thermal_deform_network

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from remat import rematerialize


class CapturedFinalCheckpoint(Exception):
    pass


def main():
    mode, entry, start_text, end_text = sys.argv[1:5]
    del sys.argv[1:5]
    sys.argv[0] = entry
    start, end = int(start_text), int(end_text)
    model = Path(sys.argv[sys.argv.index("--model_path")+1]).resolve()
    root = model.parent
    if mode not in ("original","remat") or not (root/"probe_request.json").is_file():
        raise ValueError("Expected a probe-created isolated output")
    src = Path(sys.argv[sys.argv.index("--start_checkpoint")+1]).resolve()
    assert src.parent == root/"input" and src.name == f"chkpnt{start}.pth"
    capture_at = {int(k) for k in json.loads((root/"probe_request.json").read_bytes())["checkpoints"]}
    assert capture_at <= set(range(start+1,end+1)) and end in capture_at
    base_backward, real_replace = torch.Tensor.backward, os.replace
    steps = []
    started = time.perf_counter()
    first_backward = None

    def backward(tensor, *args, **kwargs):
        nonlocal first_backward
        frame = sys._getframe(1)
        if frame.f_code.co_name != "scene_reconstruction" or Path(frame.f_code.co_filename).name != "train.py":
            return base_backward(tensor, *args, **kwargs)
        context = frame.f_locals
        step = context["iteration"]
        assert step == start+1+len(steps)
        if first_backward is None:
            torch.cuda.synchronize()
            first_backward = time.perf_counter()
        route = context["s_hard"].detach().cpu().numpy().argmax(axis=1).astype("uint8")
        item = dict(step=step, stage=context["routing_stage"], frames=[v.frame_no for v in context["viewpoint_cams"]],
                    points=len(route), routing_sha256=hashlib.sha256(route.tobytes()).hexdigest(),
                    loss=float(tensor.detach()), rgb_loss=float(context["loss_rgb"].detach()),
                    thermal_loss=float(context["loss_thermal"].detach()))
        assert len(item["frames"]) == 4
        steps.append(item)
        result = base_backward(tensor, *args, **kwargs)
        if step in capture_at:
            data = {}
            groups = context["gaussians"].optimizer.param_groups
            for g in groups:
                for j,p in enumerate(g["params"]):
                    data[f"grad/{g['name']}/{j}"] = p.grad.detach().cpu() if p.grad is not None else None
            for j,p in enumerate(context["viewspace_point_tensor_list"]):
                data[f"screen/total/{j}"] = p.grad.detach().cpu()
            for key in ("viewspace_grad_rgb", "viewspace_grad_th"):
                x = context[key]
                data["screen/"+key] = x.detach().cpu() if x is not None else None
            for key in ("s_hard", "s_soft", "loss_rgb", "loss_thermal", "loss"):
                data["forward/"+key] = context[key].detach().cpu()
            for key in ("images_rgb", "images_thermal"):
                for j,im in enumerate(context[key]):
                    data[f"prediction/{key}/{j}"] = im.detach().cpu()
            torch.save(data, root/f"gradients_{step}.pt")
        return result

    def stop_after_durable_rng_file(source, destination, *args, **kwargs):
        result = real_replace(source, destination, *args, **kwargs)
        if Path(destination).resolve() == model/f"chkpnt{end}.rng.pt":
            raise CapturedFinalCheckpoint
        return result

    torch.cuda.reset_peak_memory_stats()
    with (rematerialize(multiemb_thermal_deform_network) if mode == "remat" else nullcontext()), \
            patch.object(torch.Tensor,"backward",backward), patch.object(os,"replace",stop_after_durable_rng_file):
        try:
            runpy.run_path(entry, run_name="__main__")
        except CapturedFinalCheckpoint:
            assert len(steps) == end - start
        else:
            raise RuntimeError("Expected to stop only after the durable terminal checkpoint of the probe")
    torch.cuda.synchronize()
    now = time.perf_counter()
    receipt = dict(mode=mode,start_step=start,end_step=end,steps=steps,seconds_including_loading=now-started,
                   seconds_from_first_backward_including_probe=now-first_backward,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                   inactive_split_peak_bytes=torch.cuda.memory_stats()["inactive_split_bytes.all.peak"])
    (root/"probe.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
