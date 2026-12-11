"""Build paired, identically exposed render comparison plates from saved test PNGs."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'output/FasterGS4D'
RGB = BASE / 'fastergs4d_hairdryer_dark_2026-11-03-15-08-07/test_30000'
IR = BASE / 'fastergs4d_hairdryer_ir_2026-11-03-19-43-41/test_30000'
OUT = ROOT / 'reports/hairdryer_rgb_ir_comparison'
OUT.mkdir(parents=True, exist_ok=True)
font_path = 'C:/Windows/Fonts/msyh.ttc'
font = ImageFont.truetype(font_path, 20)
small = ImageFont.truetype(font_path, 16)
title = ImageFont.truetype(font_path, 26)
frames = json.loads((ROOT/'dataset/dtg_prepared/HairDryerDark/transforms_test.json').read_text())['frames']
a = json.loads((RGB/'regions.json').read_text())
b = json.loads((IR/'regions.json').read_text())
cases = {v['frame']: v for v in a['cases']}
other = {v['frame']: v for v in b['cases']}
chosen = [100, 300, 600, 735]

def images(t):
    i = next(i for i, f in enumerate(frames) if round(f['time']*735) == t)
    gt = Image.open(RGB/'rgb_gt'/f'{i:05}.png').convert('RGB')
    assert np.array_equal(np.asarray(gt), np.asarray(Image.open(IR/'rgb_gt'/f'{i:05}.png')))
    return [gt, Image.open(RGB/'rgb'/f'{i:05}.png').convert('RGB'), Image.open(IR/'rgb'/f'{i:05}.png').convert('RGB')]

def brighten(im):
    return Image.fromarray(np.uint8(255*(np.asarray(im).astype(float)/255)**0.55))

def plate(selection, crop, filename, gamma=True):
    cell_w = 355
    image_h = 240 if crop else 259
    row_h = image_h + 40
    canvas = Image.new('RGB', (1113, 133+row_h*len(selection)), '#f4f5f7')
    d = ImageDraw.Draw(canvas)
    d.text((20, 10), '吹风机局部放大对比' if crop else '同帧渲染对比 · 绿色框为吹风机局部', font=title, fill='#151b25')
    d.text((20, 49), ('统一提亮：输出 = 255 × (输入/255)^0.55；仅用于查看，指标按原图计算' if gamma else '原始亮度；未经提亮'), font=small, fill='#465063')
    for j, label in enumerate(['真实图像 GT', '纯 RGB', 'RGB + 红外监督']):
        d.text((20+j*(cell_w+10), 85), label, font=font, fill='#151b25')
    for row, t in enumerate(selection):
        y = 126+row*row_h
        rgb_err, ir_err = cases[t]['edge_mae'], other[t]['edge_mae']
        change = (ir_err/rgb_err-1)*100
        d.text((20,y), f'帧 {t:03d}  |  局部边缘 MAE：{rgb_err:.2f} → {ir_err:.2f}（{change:+.1f}%，越低越好）', font=small, fill='#293346')
        box = cases[t]['box']
        for col, im in enumerate(images(t)):
            if gamma:
                im = brighten(im)
            if crop:
                x1,y1,x2,y2 = box
                im = im.crop((max(0,x1-8), max(0,y1-8), min(im.width,x2+8), min(im.height,y2+8)))
                im.thumbnail((cell_w, image_h), Image.Resampling.NEAREST)
                # Enlarge without smoothing, preserving the original pixel structure.
                scale = min(cell_w/im.width, image_h/im.height)
                im = im.resize((round(im.width*scale),round(im.height*scale)), Image.Resampling.NEAREST)
            else:
                ImageDraw.Draw(im).rectangle(box, outline='#50f090', width=1)
                im = im.resize((cell_w,image_h), Image.Resampling.NEAREST)
            px = 20+col*(cell_w+10)
            d.rectangle((px,y+30,px+cell_w-1,y+30+image_h-1),fill='#16191f')
            canvas.paste(im,(px+(cell_w-im.width)//2,y+30+(image_h-im.height)//2))
    canvas.save(OUT/filename)

plate(chosen, False, 'overview_brightened.png')
plate(chosen, True, 'details_brightened.png')
plate(list(cases), True, 'all_8_details_brightened.png')
plate(chosen, False, 'overview_original.png', gamma=False)
comparison = {k: {'rgb':a['summary'][k], 'rgb_ir':b['summary'][k], 'mae_change_percent':100*(b['summary'][k]['mae']/a['summary'][k]['mae']-1)} for k in a['summary']}
(OUT/'region_comparison.json').write_text(json.dumps(comparison,indent=2))
print(OUT)
print(json.dumps({k: round(v['mae_change_percent'],2) for k,v in comparison.items()}))
