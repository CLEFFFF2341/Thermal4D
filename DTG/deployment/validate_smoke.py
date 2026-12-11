"""Verify checkpoint and PLY/deformation reload yield matching RGB/thermal renders."""
from argparse import ArgumentParser
import json
from pathlib import Path
import torch
from torchvision.utils import save_image
from arguments import ModelParams, OptimizationParams, PipelineParams, ModelHiddenParams
from utils.params_utils import merge_hparams
from utils.python_config import load_python_config
from scene import Scene, GaussianModel
from gaussian_renderer import render

parser = ArgumentParser()
mp, op, pp, hp = ModelParams(parser), OptimizationParams(parser), PipelineParams(parser), ModelHiddenParams(parser)
args = parser.parse_args([])
args = merge_hparams(args, load_python_config('arguments/MeetingRoom/HairDryerDark_smoke.py'))
args.source_path = str(Path('data/HairDryerDark').resolve())
args.model_path = 'output/hairdryer_dark_smoke_compatible'
args.resolution = 2
model = Path(args.model_path)
params, iteration = torch.load(model / 'chkpnt600.pth', map_location='cuda', weights_only=False)
assert iteration == 600
gaussians = GaussianModel(args.sh_degree, hp.extract(args))
scene = Scene(mp.extract(args), gaussians, load_iteration=600, shuffle=False,
              duration=736, loader='nerfies', opt=op.extract(args))
# PLY carries coefficients but no active degree. At 600 steps only degree 0
# is active; the normal loader assumes a final model (degree 3 at >=3000).
gaussians.active_sh_degree = params[0]
from_checkpoint = GaussianModel(args.sh_degree, hp.extract(args))
from_checkpoint._deformation = from_checkpoint._deformation.cuda()
from_checkpoint.restore(params, op.extract(args))
assert len(scene.getTrainCameras()) == len(scene.getTestCameras()) == 736
errors = []
with torch.no_grad():
    for index in [0,368,735]:
        camera = scene.getTestCameras()[index]
        assert (camera.image_width, camera.image_height) == (320,240)
        common = dict(iter=600, num_down_emb_c=args.min_embeddings,
                      num_down_emb_f=args.min_embeddings, modality_stage='D')
        background = torch.zeros(3, device='cuda')
        first = render(camera, gaussians, pp.extract(args), background, **common)
        second = render(camera, from_checkpoint, pp.extract(args), background, **common)
        for modality in ['rgb','thermal']:
            a, b = first['render_'+modality], second['render_'+modality]
            assert torch.isfinite(a).all() and torch.isfinite(b).all()
            error = (a-b).abs().max().item()
            assert error < 1e-5, (index, modality, error)
            errors.append({'frame':index,'modality':modality,'max_abs_difference':error})
            save_image(a, model / f'reload_{index}_{modality}.png')
            test_dir = model / f'test/ours_600/test_{modality}'
            (test_dir / 'renders').mkdir(parents=True, exist_ok=True)
            (test_dir / 'gt').mkdir(exist_ok=True)
            save_image(a, test_dir / 'renders' / f'{index:05d}.png')
            gt = camera.original_image if modality == 'rgb' else camera.thermal_image
            save_image(gt[:3], test_dir / 'gt' / f'{index:05d}.png')
report = {'iteration':600,'gaussians':len(gaussians.get_xyz),'reload_comparison':errors,
          'train_pairs':736,'test_pairs':736,'resolution':[320,240]}
Path('deployment/smoke_validation.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
