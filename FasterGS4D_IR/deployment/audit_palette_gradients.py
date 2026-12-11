"""Check the real CUDA-renderer + palette adjoint and checkpoint reload."""
import json
import argparse
import sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import Framework
from Implementations import Datasets
from Methods.FasterGS4D.Thermal import load_targets
from Optim.Losses.DSSIM import fused_dssim

parser = argparse.ArgumentParser()
parser.add_argument('--run',type=Path,default=Path('reports/thermal_v2/round4_palette_smoke_s0'))
args = parser.parse_args()
sys.argv = [sys.argv[0]]
Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
run = ROOT/args.run
checkpoint = run/'prefix.train'
arguments = json.loads((run/'protocol.json').read_text())['arguments']
padx,pady = arguments.get('ir_crop_x',40),arguments.get('ir_crop_y',32)
trainer = torch.load(checkpoint,weights_only=False)
dataset = Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE,path=Framework.config.DATASET.PATH)
view = dataset.data['train'][100]  # optimization frame, outside validation blocks
assert not 24 <= round(view.timestamp*735)%64 < 32
target = load_targets(dataset.dataset_path,'dataset/dtg/HairDryerDark/thermal')[view.frame_idx].to(trainer.model.gaussians.spatial_means)/255
coefficient = trainer.model.gaussians.thermal_dc
assert coefficient.shape[2] == 1 and trainer.model.thermal_palette.shape == (256,3)
original = coefficient.detach().clone()
direction = torch.zeros_like(coefficient)
direction[:,0,0] = 1.
def loss():
    prediction,_ = trainer.renderer.render_image_training(view,False,view.camera.background_color,thermal=True)
    a,b = prediction[:,pady:-pady,padx:-padx],target[:,pady:-pady,padx:-padx]
    return .8*(a-b).abs().mean()+.2*fused_dssim(a,b)
value = loss()
gradient, = torch.autograd.grad(value,coefficient)
analytic = float((gradient*direction).sum())
rgb_before = trainer.renderer.render_image_inference(view,to_chw=True)['rgb']
checks = []
with torch.no_grad():
    for eps in [.01,.003,.001]:
        coefficient.copy_(original+eps*direction)
        plus = float(loss())
        coefficient.copy_(original-eps*direction)
        minus = float(loss())
        numeric = (plus-minus)/(2*eps)
        checks.append(dict(epsilon=eps,finite_difference=numeric,analytic=analytic,relative_error=abs(numeric-analytic)/max(abs(numeric),abs(analytic),1e-6)))
    rgb_perturbed = trainer.renderer.render_image_inference(view,to_chw=True)['rgb']
    coefficient.copy_(original)
result = dict(checkpoint=str(checkpoint),frame=view.frame_idx,head_shape=list(coefficient.shape),
              loss=float(value.detach()),finite_differences=checks,
              rgb_max_change_from_ir_head_only=float((rgb_before-rgb_perturbed).abs().max()))
if hasattr(trainer.model,'thermal_observation_affines'):
    import numpy as np
    import torch.nn.functional as F
    from Methods.FasterGS4D.ResearchV5 import normalized_inverse
    # Independent analytic example: RGB pixel (80,100) must appear at IR (97,91).
    affine = np.array([[1.,0,17.],[0,1.,-9.]])
    theta = torch.from_numpy(normalized_inverse(affine)).to(coefficient)
    impulse = torch.zeros((1,1,216,296),device=coefficient.device)
    impulse[0,0,100,80] = 1.
    grid = F.affine_grid(theta[None],impulse.shape,align_corners=False)
    translated = F.grid_sample(impulse,grid,align_corners=False)
    peak = np.unravel_index(int(translated.argmax()),translated.shape)[-2:]
    result['known_translation_peak_yx'] = [int(v) for v in peak]
    result['known_translation_peak_value'] = float(translated.max())
    assert peak == (91,97) and result['known_translation_peak_value']>.999
(run/'gradient_audit.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
assert min(c['relative_error'] for c in checks)<.03
assert result['rgb_max_change_from_ir_head_only']<1e-7
Framework.teardown()
