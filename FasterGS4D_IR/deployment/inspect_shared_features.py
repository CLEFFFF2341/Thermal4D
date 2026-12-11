"""Render declared validation/train frames; no official test access."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import Framework
from Implementations import Datasets
from Methods.FasterGS4D.Thermal import load_targets


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--frames', type=int, nargs='+', default=[24,152,280,408,536,664,728])
    args = p.parse_args()
    sys.argv = [sys.argv[0]]
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml', require_custom_config=True)
    dataset = Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE, path=Framework.config.DATASET.PATH)
    trainer = torch.load(args.run/'prefix.train', weights_only=False)
    trainer.model.eval()
    views = {v.frame_idx:v for v in dataset.data['train']}
    targets = load_targets(dataset.dataset_path, 'dataset/dtg/HairDryerDark/thermal')
    have_thermal = bool(trainer.shared_feature_thermal)
    headers = ['RGB reference, gamma .55','RGB render, gamma .55','IR reference'] + (['IR render'] if have_thermal else [])
    canvas = Image.new('RGB', (296*len(headers), 240*len(args.frames)+30), '#171b23')
    draw = ImageDraw.Draw(canvas)
    for j, header in enumerate(headers):
        draw.text((j*296+5,8), header, fill='white')
    out = args.run/'diagnostics'
    out.mkdir(exist_ok=True)
    with torch.no_grad():
        for k, i in enumerate(args.frames):
            view = views[i]
            pred = trainer.renderer.render_image_inference(view, to_chw=True)['rgb']
            ir = targets[i].to(pred)/255
            tensors = [view.rgb, pred, ir]
            if have_thermal:
                thermal,_ = trainer.renderer.render_image_training(view, False, view.camera.background_color, thermal=True)
                tensors.append(thermal.clamp(0,1))
            for j,tensor in enumerate(tensors):
                a = tensor.clamp(0,1).cpu().permute(1,2,0).numpy()
                Image.fromarray(np.uint8(np.round(255*a))).save(out/f'{i:04d}_{j}.png')
                if j < 2:
                    a = a**.55
                canvas.paste(Image.fromarray(np.uint8(np.round(255*a))), (296*j,30+240*k))
            draw.text((5,250+240*k),f't={i}, original training split',fill='white')
    canvas.save(out/'contact_sheet.jpg',quality=94)
    print(json.dumps({'contact_sheet':str(out/'contact_sheet.jpg')}))
    Framework.teardown()


if __name__ == '__main__':
    main()
