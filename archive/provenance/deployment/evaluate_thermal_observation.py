"""Inspect observation fit on optimization/validation images, never official test."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import Framework
from Implementations import Datasets
from Methods.FasterGS4D.Thermal import load_targets
from Optim.Losses.DSSIM import fused_dssim


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    args = parser.parse_args()
    sys.argv = [sys.argv[0]]
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml', require_custom_config=True)
    dataset = Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE, path=Framework.config.DATASET.PATH)
    views = {v.frame_idx:v for v in dataset.data['train']}
    targets = load_targets(dataset.dataset_path, 'dataset/dtg/HairDryerDark/thermal')
    for run in args.runs:
        assert (run/'complete.json').exists()
        protocol = json.loads((run/'protocol.json').read_text())
        config = protocol['arguments']
        px,py = config.get('ir_crop_x',40),config.get('ir_crop_y',32)
        subsets = {'optimization':protocol['training_indices'], 'validation':protocol['validation_indices']}
        trainer = torch.load(run/'prefix.train',weights_only=False)
        trainer.model.eval()
        results = {}
        with torch.no_grad():
            for subset,indices in subsets.items():
                rows = []
                for i in indices:
                    v = views[i]
                    prediction,_ = trainer.renderer.render_image_training(v,False,v.camera.background_color,thermal=True)
                    prediction = prediction[:,py:-py,px:-px].clamp(0,1)
                    target = targets[i,:,py:-py,px:-px].to(prediction)/255
                    error = prediction-target
                    rows.append(dict(frame=i,psnr=float(-10*error.square().mean().clamp_min(1e-12).log10()),
                                     mae=float(error.abs().mean()*255),ssim=float(1-fused_dssim(prediction,target))))
                results[subset] = {k:float(np.mean([r[k] for r in rows])) for k in ('psnr','mae','ssim')}
                results[subset]['frames'] = rows
        record = dict(run=str(run),completed_steps=trainer.model.num_iterations_trained,
                      crop_padding_xy=[px,py],official_test_used=False,
                      note='Pseudocolor observation metrics, not temperature accuracy. All optimization and main-validation views are evaluated.',
                      subsets=results)
        (run/'observation_metrics.json').write_text(json.dumps(record,indent=2))
        print(json.dumps({k:{m:v for m,v in r.items() if m!='frames'} for k,r in results.items()}),flush=True)
        del trainer
        torch.cuda.empty_cache()
    Framework.teardown()


if __name__ == '__main__':
    main()
