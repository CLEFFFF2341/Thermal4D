"""Inspect train-only observation alignment; this is not a reconstruction result."""
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/thermal_v2'
calibration = json.loads((OUT/'observation_calibration.json').read_text())
frames = json.loads((ROOT/'dataset/dtg_prepared/HairDryerDark/transforms_train.json').read_text())['frames']
allowed = set(json.loads((OUT/'registration_alltrain_v1/protocol.json').read_text())['allowed_indices'])
selection = [0,100,200,300,400,500,608,700]
canvas = Image.new('RGB',(1184,30+240*len(selection)),'#181d27')
draw = ImageDraw.Draw(canvas)
for col,label in enumerate(['RGB reference (gamma .55)','Original IR','IR mapped onto RGB grid','50/50 overlay for alignment']):
    draw.text((296*col+5,8),label,fill='white')
for row,i in enumerate(selection):
    assert i in allowed
    frame = frames[i]
    rgb = cv2.imread(str(ROOT/'dataset/dtg_prepared/HairDryerDark'/f"{frame['file_path']}.png"))[:,:,::-1]
    rgb = np.uint8(np.round(255*(rgb/255)**.55))
    name = Path(frame['file_path']).name.replace('_rgb_','_thermal_')
    thermal_root = ROOT/'dataset/dtg/HairDryerDark/thermal'
    cam = json.loads((thermal_root/'camera'/f'{name}.json').read_text())
    f = cam['focal_length']/2
    cx,cy = np.array(cam['principal_point'])/2
    K = np.array([[f,cam['skew']/2,cx],[0,f*cam['pixel_aspect_ratio'],cy],[0,0,1.]])
    k1,k2,k3 = cam['radial_distortion']
    ir = cv2.imread(str(thermal_root/'images/2x'/f'{name}.png'))
    ir = cv2.undistort(ir,K,np.array([k1,k2,*cam['tangential_distortion'],k3]))[12:-12,12:-12,::-1].copy()
    M = np.array(calibration['rgb_to_ir_pixel_center_affines'][i])
    # Convert RoMa's center convention (i+.5) to OpenCV's integer pixel centers.
    M[:,2] += M[:,:2]@np.array([.5,.5])-.5
    aligned = cv2.warpAffine(ir,M,(296,216),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    overlay = np.uint8(.5*rgb+.5*aligned)
    for col,im in enumerate([rgb,ir,aligned,overlay]):
        canvas.paste(Image.fromarray(im),(296*col,30+240*row))
    draw.text((5,248+240*row),f't={i}; optimization images; black IR border = outside sensor field of view',fill='white')
canvas.save(OUT/'observation_alignment.jpg',quality=94)
print(OUT/'observation_alignment.jpg')
