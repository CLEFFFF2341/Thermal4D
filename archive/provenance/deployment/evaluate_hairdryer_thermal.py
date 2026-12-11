"""Score the trained auxiliary appearance on the official held-out thermal views."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

run = Path(sys.argv.pop(1)).resolve()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import Framework
from Implementations import Methods, Datasets
from Methods.FasterGS4D.Thermal import load_targets

Framework.setup(config_path=str(run/"training_config.yaml"), require_custom_config=True)
cfg = Framework.config
ds = Datasets.get_dataset(dataset_type=cfg.GLOBAL.DATASET_TYPE,path=cfg.DATASET.PATH).test()
model = Methods.get_model(method=cfg.GLOBAL.METHOD_TYPE,checkpoint=str(run/"checkpoints/final.pt")).eval()
renderer = Methods.get_renderer(method=cfg.GLOBAL.METHOD_TYPE,model=model)
gt = load_targets(ds.dataset_path,cfg.TRAINING.THERMAL_ROOT,evaluation=True)
scores = []
with torch.no_grad():
    for view in ds:
        pred,_ = renderer.render_image_training(view,False,view.camera.background_color,thermal=True)
        mse = (pred.clamp(0,1).mul(255).round()-gt[view.frame_idx].to(pred)).square().mean().item()
        scores.append(float(10*np.log10(255**2/mse)))
(run/"test_30000/thermal_metric.json").write_text(json.dumps(dict(views=len(scores),mean_psnr=np.mean(scores)),indent=2))
