"""Evaluate saved PNGs one pair at a time, with explicit LPIPS conventions."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
import lpips
from utils.loss_utils import ssim
from utils.image_utils import psnr

parser = argparse.ArgumentParser()
parser.add_argument('--model', required=True)
parser.add_argument('--iteration', type=int, default=30000)
args = parser.parse_args()
model = Path(args.model)
directory = model / 'test' / f'ours_{args.iteration}'
metric = lpips.LPIPS(net='vgg').cuda().eval()
rows = []
with torch.no_grad():
    for path in tqdm(sorted((directory / 'renders').glob('*.png'))):
        def load(p):
            return torch.from_numpy(np.array(Image.open(p).convert('RGB')).copy()).permute(2,0,1).float().cuda().contiguous()[None]/255
        pred, gt = load(path), load(directory / 'gt' / path.name)
        rows.append({'image':path.name, 'PSNR':psnr(pred,gt).mean().item(),
                     'SSIM':ssim(pred,gt)[0].item(),
                     'LPIPS_VGG_normalized':metric(pred*2-1,gt*2-1).item(),
                     'LPIPS_VGG_upstream_0_1':metric(pred,gt).item()})
    identity = metric(gt*2-1,gt*2-1).item()
assert rows and all(np.isfinite(r[k]) for r in rows for k in r if k!='image')
result = {k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='image'}
result.update(count=len(rows), lpips_identity=identity,
              protocol='PNG8, mean per-frame PSNR/SSIM; LPIPS v0.1 VGG, both input conventions reported')
(model/'metrics_streaming.json').write_text(json.dumps(result,indent=2))
(model/'metrics_per_frame.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(result,indent=2))
