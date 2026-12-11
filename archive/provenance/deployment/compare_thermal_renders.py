"""Side-by-side actual renders at predeclared validation times and dryer boxes."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]/'reports/thermal_v2'
p=argparse.ArgumentParser()
p.add_argument('--runs',nargs='+',required=True)
p.add_argument('--labels',nargs='+',required=True)
p.add_argument('--out',required=True)
args=p.parse_args()
assert len(args.runs)==len(args.labels)
boxes=json.loads((ROOT/'validation_regions.json').read_text())['boxes']
frames=[24,152,280,408,536,664,728]
columns=len(args.runs)+1
full=Image.new('RGB',(296*columns,30+240*len(frames)),'#171b23')
roi=Image.new('RGB',(296*columns,30+360*len(frames)),'#171b23')
for canvas in (full,roi):
    for col,label in enumerate(['RGB reference']+args.labels):
        ImageDraw.Draw(canvas).text((296*col+5,8),label,fill='white')
def gamma(image):
    return Image.fromarray(np.uint8(np.round(255*(np.array(image)/255)**.55)))
for row,i in enumerate(frames):
    reference=Image.open(ROOT/args.runs[0]/'diagnostics'/f'{i:04d}_0.png').convert('RGB')
    images=[reference]
    for run in args.runs:
        assert (ROOT/run/'complete.json').exists()
        candidate=Image.open(ROOT/run/'diagnostics'/f'{i:04d}_0.png').convert('RGB')
        assert np.array_equal(np.array(reference),np.array(candidate))
        images.append(Image.open(ROOT/run/'diagnostics'/f'{i:04d}_1.png').convert('RGB'))
    box=tuple(boxes[str(i)])
    for col,im in enumerate(images):
        full.paste(gamma(im),(296*col,30+240*row))
        crop=gamma(im.crop(box))
        crop=crop.resize((crop.width*3,crop.height*3),Image.Resampling.NEAREST)
        roi.paste(crop,(296*col+(296-crop.width)//2,30+360*row))
    ImageDraw.Draw(full).text((5,250+240*row),f't={i}; held-out reconstruction validation; identical gamma .55',fill='white')
    ImageDraw.Draw(roi).text((5,360+360*row),f't={i}; fixed dryer box {box}; gamma .55, 3x nearest-neighbor display',fill='white')
full.save(ROOT/(args.out+'_full.jpg'),quality=96)
roi.save(ROOT/(args.out+'_dryer.jpg'),quality=96)
print(str(ROOT/(args.out+'_full.jpg')))
print(str(ROOT/(args.out+'_dryer.jpg')))
