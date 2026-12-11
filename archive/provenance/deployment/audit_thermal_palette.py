"""Train-only diagnostic: is the released pseudocolor a known 1D palette?"""
import json
import hashlib
import struct
from pathlib import Path
import cv2
import numpy as np

root = Path(__file__).resolve().parents[1]
prepared = root/'dataset/dtg_prepared/HairDryerDark'
thermal = root/'dataset/dtg/HairDryerDark/thermal'
frames = json.loads((prepared/'transforms_train.json').read_text())['frames']
ids = json.loads((root/'reports/thermal_v2/round3_prefix500_s0/protocol.json').read_text())['training_indices']
selected = ids[::16]
pixels = []
for i in selected:
    name = Path(frames[i]['file_path']).name.replace('_rgb_','_thermal_')
    im = cv2.imread(str(thermal/'thermal_for_colmap/input'/f'{name}.png'))
    assert im is not None
    pixels.append(im[::8,::8,::-1].reshape(-1,3))
x = np.concatenate(pixels).astype(np.float32)
palettes = {}
for name in ['INFERNO','MAGMA','PLASMA','JET','HOT','TURBO','VIRIDIS','PINK']:
    lut = cv2.applyColorMap(np.arange(256,dtype=np.uint8)[:,None],getattr(cv2,'COLORMAP_'+name)).reshape(256,3)[:,::-1].astype(np.float32)
    errors = []
    for block in np.array_split(x,32):
        d = np.maximum((block*block).sum(1)[:,None]+(lut*lut).sum(1)[None]-2*(block@lut.T),0)
        errors.append(np.sqrt(d.min(1)/3))
    e = np.concatenate(errors)
    palettes[name] = dict(mean_channel_rmse=float(e.mean()),median_channel_rmse=float(np.median(e)),p95=float(np.quantile(e,.95)),fraction_below_2=float((e<=2).mean()))
# Fit on half the sampled optimization frames, audit on the other half.
# Luminance is an ordinal color coordinate, not calibrated temperature.
fit = np.concatenate(pixels[::2]).astype(np.float32)
check = np.concatenate(pixels[1::2]).astype(np.float32)
weights = np.array([.2126,.7152,.0722],np.float32)
fit_y = fit@weights
bins = np.rint(fit_y).clip(0,255).astype(np.int32)
counts = np.bincount(bins,minlength=256)
valid = counts>0
coords = np.arange(256)
lut = np.stack([np.interp(coords,coords[valid],np.bincount(bins,weights=fit[:,c],minlength=256)[valid]/counts[valid]) for c in range(3)],1)
check_y = check@weights
approx = np.stack([np.interp(check_y,coords,lut[:,c]) for c in range(3)],1)
error = np.sqrt(((approx-check)**2).mean(1))
custom = dict(fit_frame_indices=selected[::2],check_frame_indices=selected[1::2],
              check_pixels=len(check),covered_bins=int(valid.sum()),
              mean_channel_rmse=float(error.mean()),median_channel_rmse=float(np.median(error)),
              p95=float(np.quantile(error,.95)),fraction_below_2=float((error<=2).mean()),
              note='Learned RGB palette as a function of luminance; coordinate is not physical temperature.')
np.save(root/'reports/thermal_v2/train_only_thermal_palette.npy',lut.astype(np.float32)/255)
sfm = thermal/'thermal_for_colmap/sparse/0'
result = dict(training_frame_indices=selected,sampled_pixels=len(x),image_format='native 640x480 RGB uint8 PNG, unrectified',
              palette_fits_8bit_units=palettes,learned_palette_check=custom,
              packaged_thermal_sfm={s:struct.unpack('<Q',(sfm/(s+'.bin')).read_bytes()[:8])[0] for s in ['cameras','images','points3D']},
              published_point_clouds_identical=(thermal/'points3D.bin').read_bytes()==(thermal.parent/'rgb/points3D.bin').read_bytes(),
              source='https://arxiv.org/html/2609.24531v1',
              source_note='Section 4 states RGB COLMAP geometry is assigned to synchronized thermal frames. Equal camera files are not evidence of pixel alignment.')
(root/'reports/thermal_v2/palette_data_audit.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!='training_frame_indices'},indent=2))
