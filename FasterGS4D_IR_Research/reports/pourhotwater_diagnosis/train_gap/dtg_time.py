"""Frozen DTG with one-frame changes to selected deformation outputs on seen cameras.

From the research root, run the same Python as the native DTG renderer:
python -B ../DTG/deployment/run.py <absolute path to this script>
"""
import copy
import hashlib
import inspect
import io
from pathlib import Path
import sys
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
FIT = HERE.parent / "fit"
sys.path.insert(0, str(FIT))
import probe
from render import pin
from run_center_mixture_split import read, sha, write

DTG = probe.DTG
CONDITIONS = ("nominal", "sh_only", "non_sh_only", "rgb_opacity_only", "spatial_only", "all_neighbor")


def as_rgb(raw):
    with Image.open(io.BytesIO(raw)) as image:
        assert image.mode == "RGB" and image.size == (320, 240)
        return np.asarray(image)


def psnr(pred, gt):
    mse = np.mean(np.square(pred.astype(np.float64) - gt))
    return float(10 * np.log10(255**2 / mse))


def pixel_delta(a, b):
    return float(np.abs(a.astype(np.int16)-b).mean())


class Swap:
    def __init__(self, model):
        self.model = model
        self.mode = "nominal"
        self.nominal = None
        self.calls = 0

    def hook(self, module, args, kwargs, result):
        assert not torch.is_grad_enabled() and len(result) == 8
        assert args[6] is None and args[7] is self.model and args[8] is args[9] is None
        assert kwargs == dict(iter=30000, num_down_emb_c=81, num_down_emb_f=81)
        self.calls += 1
        if self.mode == "nominal":
            self.nominal = result
        elif self.mode == "sh_only":
            return (*self.nominal[:5], result[5], *self.nominal[6:])
        elif self.mode == "non_sh_only":
            return (*result[:5], self.nominal[5], *result[6:])
        elif self.mode == "rgb_opacity_only":
            return (*self.nominal[:3], result[3], *self.nominal[4:])
        elif self.mode == "spatial_only":
            return (*result[:3], *self.nominal[3:])


def run(arm, train, held, time_field, forward):
    assert arm == "dtg" and time_field == "time"
    context = inspect.getclosurevars(forward).nonlocals
    model, pipe, hidden = (context[key] for key in ("gaussians", "pipe", "hyper"))
    assert not pipe.convert_SHs_python and not pipe.compute_cov3D_python
    deform = model._deformation
    assert not torch.is_grad_enabled()
    before = {k: v._version for k, v in deform.named_parameters()}
    swap = Swap(model)
    table = read(FIT / "per_view.json")
    rows = [r for r in table if r["split"] == "train"]
    summary = []
    offset_rows = []
    parity_targets = probe.TARGETS[:50]
    archive_path = FIT / "native_train_rgb.zip"
    assert sha(archive_path) == read(FIT / "result.json")["training_predictions_zip_sha256"]
    offsets = deform.offsets.detach().reshape(-1)
    effective_offset = float(offsets[offsets != 0].mean()) if (offsets != 0).any() else 0.0
    archive = zipfile.ZipFile(archive_path)
    with archive, deform.register_forward_hook(swap.hook, with_kwargs=True):
        for i in probe.TARGETS:
            row = rows[i]
            assert i == row["index"] and Path(train[i].image_name).stem == Path(row["rgb"]).stem
            gt_raw = (probe.JOB.data / "rgb" / row["rgb"]).read_bytes()
            assert hashlib.sha256(gt_raw).hexdigest() == row["gt_sha256"]
            gt = as_rgb(gt_raw)
            swap.mode = "nominal"
            nominal = probe.codes(forward(train[i]))
            ref = archive.read(f"dtg/{i:05d}.png")
            assert hashlib.sha256(ref).hexdigest() == row["prediction_sha256"]["dtg"]
            np.testing.assert_array_equal(nominal, as_rgb(ref))
            assert abs(psnr(nominal, gt)-row["psnr"]["dtg"]) < 1e-5
            for j in (i-1,i+1):
                view = copy.copy(train[i])
                view.time = train[j].time
                outputs = {"nominal": nominal}
                for mode in CONDITIONS[1:]:
                    swap.mode = mode
                    outputs[mode] = probe.codes(forward(view))
                interaction = (outputs["all_neighbor"].astype(np.int16) - outputs["sh_only"]
                               - outputs["non_sh_only"] + nominal)
                summary.append(dict(frame=i, side=row["side"], neighbor=j,
                                    psnr={k: psnr(v, gt) for k,v in outputs.items()},
                                    mean_abs_change_8bit={k: pixel_delta(v, nominal) for k,v in outputs.items()},
                                    interaction_mean_abs_8bit=float(np.abs(interaction).mean())))
                if i in parity_targets:
                    offset_rows.append(dict(frame=i, offset=j-i, psnr=psnr(outputs["all_neighbor"], gt),
                                            nominal=psnr(nominal,gt), change=pixel_delta(outputs["all_neighbor"],nominal)))
            if i in parity_targets:
                for delta in (-4,-3,-2,2,3,4):
                    view = copy.copy(train[i])
                    view.time = train[i+delta].time
                    swap.mode = "all_neighbor"
                    shifted = probe.codes(forward(view))
                    offset_rows.append(dict(frame=i, offset=delta, psnr=psnr(shifted,gt),
                                            nominal=psnr(nominal,gt), change=pixel_delta(shifted,nominal)))
    expected_calls = len(probe.TARGETS)*(1+2*(len(CONDITIONS)-1)) + len(parity_targets)*6
    assert len(summary) == 104 and len(offset_rows) == 400 and swap.calls == expected_calls
    assert before == {k: v._version for k,v in deform.named_parameters()}
    keys = ("no_coarse_deform","no_fine_deform","no_c2f_temporal_embedding","use_coarse_temporal_embedding",
            "no_dc","no_do","no_dr","no_ds","use_anneal","change_thermal_geo","min_embeddings",
            "max_embeddings","c2f_temporal_iter","gaussian_embedding_dim","thermal_embedding_dim")
    flags = {k:getattr(hidden,k) for k in keys}
    flags.update(cam_no=None, selected_offset=effective_offset, cam_offset_values=offsets.cpu().tolist(),
                 canonical_input="shared checkpoint means/scales/rotations/opacities/SH and learned Gaussian embeddings",
                 embedding_source="pc.get_embedding and pc.get_thermal_embedding",
                 routing="stage D: hard argmax of checkpoint modality logits; shared and RGB classes contribute to RGB",
                 routing_counts=torch.bincount(model._logit_modality.detach().argmax(-1),minlength=3).cpu().tolist(),
                 render_uses_deformed_rgb_sh=not pipe.convert_SHs_python,
                 effective_fine_embeddings=deform.int_lininterp(30000, hidden.min_embeddings,hidden.max_embeddings,hidden.c2f_temporal_iter),
                 rgb_sh_output_index=5, rgb_splat_inputs_from_non_sh_outputs=["means","scale","rotation","rgb_opacity"],
                 thermal_outputs_and_extras="unused by RGB rasterization")
    def reduce(subset):
        p = {k:float(np.mean([r["psnr"][k] for r in subset])) for k in CONDITIONS}
        return dict(neighbors=len(subset), mean_frame_psnr_db=p,
                    loss_vs_nominal_db={k:p["nominal"]-v for k,v in p.items()},
                    mean_abs_change_8bit={k:float(np.mean([r["mean_abs_change_8bit"][k] for r in subset])) for k in CONDITIONS},
                    non_sh_changes_image_more_than_sh=sum(r["mean_abs_change_8bit"]["non_sh_only"]>r["mean_abs_change_8bit"]["sh_only"] for r in subset),
                    mean_abs_interaction_8bit=float(np.mean([r["interaction_mean_abs_8bit"] for r in subset])))
    evidence = probe.JOB.report.parent / "dtg"
    loaded = read(evidence / "train.json")["model_sha256"]
    files = [DTG/"gaussian_renderer/__init__.py",DTG/"scene/deformation.py",DTG/"render.py",
             FIT/"per_view.json",FIT/"probe.py",Path(__file__).resolve(),probe.JOB.manifest]
    for name in ("point_cloud/iteration_30000/point_cloud.ply","point_cloud/iteration_30000/deformation.pth","cfg_args"):
        path = probe.JOB.output / "dtg" / name
        assert loaded[str(path)] == sha(path)
        files.append(path)
    steps = {}
    for delta in range(1,5):
        group = [r for r in offset_rows if abs(r["offset"])==delta]
        steps[delta] = dict(pairs=len(group),psnr=float(np.mean([r["psnr"] for r in group])),
                            nominal=float(np.mean([r["nominal"] for r in group])),
                            psnr_loss=float(np.mean([r["nominal"]-r["psnr"] for r in group])),
                            mean_abs_change_8bit=float(np.mean([r["change"] for r in group])))
    write(HERE / "dtg_time.json", dict(scene="PourHotWater",seed=0,step=30000,split="train",gpu=torch.cuda.get_device_name(),
          fixed_targets=list(probe.TARGETS),nominal_archived_frames_pixel_exact=52,all_no_grad=True,forward_calls=swap.calls,
          flags=flags,sha256={str(path):sha(path) for path in files},all=reduce(summary),
          by_camera={s:reduce([r for r in summary if r["side"]==s]) for s in ("left","right")},
          by_direction={s:reduce([r for r in summary if np.sign(r["neighbor"]-r["frame"])==d]) for s,d in (("minus",-1),("plus",1))},
          full_time_shift_balanced_50=steps, shift_targets=list(parity_targets), rows=summary,
          offset_rows=offset_rows))


if __name__ == "__main__":
    pin()
    with patch.object(probe, "sample", run):
        probe.dtg()
