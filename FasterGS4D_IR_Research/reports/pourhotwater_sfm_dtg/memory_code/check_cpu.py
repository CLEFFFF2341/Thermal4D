"""CPU comparison of the actual two-modality DTG deformation heads over four synthetic views."""
from contextlib import nullcontext
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DTG = ROOT.parent / "DTG"
if os.name == "nt":
    dll = Path(sys.prefix) / "Library/bin"
    handle = os.add_dll_directory(str(dll))
    os.environ["PATH"] = str(dll) + os.pathsep + os.environ["PATH"]
sys.path.insert(0, str(DTG))
import torch
from arguments import ModelHiddenParams
from utils.modality_routing import compute_modality_routing
from remat import rematerialize


def compare(deform_type, cfg, use_remat, stage):
    torch.manual_seed(812)
    n = 61
    m = deform_type(cfg.defor_depth, cfg.net_width, cfg.min_embeddings, cfg.max_embeddings, cfg.total_num_frames, args=cfg)
    with torch.no_grad():
        m.weight.normal_(0, .04)
        m.offsets.fill_(.0002)
    def value(*dims):
        return torch.randn(n, *dims).requires_grad_()
    x = [value(3), value(3), value(4), value(1), value(1)]
    sh, th, emb, temb, logits = value(16,3), value(16,3), value(32), value(32), value(3)
    pc = SimpleNamespace(get_embedding=emb, get_thermal_embedding=temb)
    if stage in ("B", "C"):
        route, soft = compute_modality_routing(logits, tau=1., hard=True)
    elif stage == "A":
        soft = torch.zeros_like(logits)
        soft[:,0] = 1
        route = soft
    else:
        soft = logits.detach().softmax(-1)
        route = torch.zeros_like(soft).scatter_(1, soft.argmax(-1, keepdim=True), 1.)
    screens = [value(3) for _ in range(4)]
    targets = [value(3).detach() for _ in range(4)]
    rgb, thermal, outputs = [], [], []
    steps = {"A":501, "B":2501, "C":10001, "D":20001}
    with (rematerialize(deform_type) if use_remat else nullcontext()), patch.object(torch.Tensor, "cuda", lambda t: t):
        for frame, (v, target) in enumerate(zip(screens,targets,strict=True)):
            y = m(*x,torch.full((n,1), (frame+1)/5),0,pc,None,None,sh,th,
                  iter=steps[stage],num_down_emb_c=81,num_down_emb_f=81)
            outputs.extend(z.detach() for z in y[:7])
            # Differentiable stand-in for the CUDA rasterizer, exercising both
            # per-modality screen gradients before the final joint backward.
            color = (y[0] + y[1] + y[2][:,:3] + y[5].mean(1) + y[3] + v) * route[:,[0,1]].sum(1,keepdim=True)
            heat = (y[0] + y[1] + y[2][:,:3] + y[6].mean(1) + y[4] + v) * route[:,[0,2]].sum(1,keepdim=True)
            rgb.append((color-target).abs())
            thermal.append((heat-target).abs())
        rgb_loss, ir_loss = torch.stack(rgb).mean(), torch.stack(thermal).mean()
        per_band = []
        if stage in ("C","D"):
            for loss in (rgb_loss, ir_loss):
                per_band.extend(torch.autograd.grad(loss, screens, retain_graph=True))
        total = rgb_loss + ir_loss + .001 * soft.square().mean()
        total.backward()
    grads = [p.grad for p in [*m.parameters(), *x, sh, th, emb, temb, logits, *screens]]
    return [*outputs, route, soft, total, *per_band, *grads, torch.get_rng_state()]


def main():
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location("tested_dtg_deform", DTG/"scene/deformation.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    parser = argparse.ArgumentParser()
    hidden = ModelHiddenParams(parser)
    cfg = hidden.extract(parser.parse_args([]))
    launched = ROOT/"reports/pourhotwater_sfm_dtg/process/attempt_01/launch.json"
    for key, value in json.loads(launched.read_bytes())["effective_config"]["ModelHiddenParams"].items():
        setattr(cfg, key, value)
    result = {}
    for stage in ("A","B","C","D"):
        direct = compare(mod.multiemb_thermal_deform_network, cfg, False, stage)
        replay = compare(mod.multiemb_thermal_deform_network, cfg, True, stage)
        assert all(a is b if a is None or b is None else torch.equal(a,b) for a,b in zip(direct,replay,strict=True))
        result[stage] = {"items_checked": len(direct), "all_exact": True}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
