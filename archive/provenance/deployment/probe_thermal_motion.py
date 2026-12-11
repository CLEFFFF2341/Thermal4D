"""Train-only optical-flow feasibility diagnostic; no reconstruction changes."""
import json
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/thermal_v2/motion_probe'
OUT.mkdir(exist_ok=False)
cv2.setNumThreads(4)
cv2.setRNGSeed(0)
frames=json.loads((ROOT/'dataset/dtg_prepared/HairDryerDark/transforms_train.json').read_text())['frames']
allowed=set(json.loads((ROOT/'reports/thermal_v2/round3_prefix500_s0/protocol.json').read_text())['training_indices'])
calibration=json.loads((ROOT/'reports/thermal_v2/observation_calibration.json').read_text())
matrices=np.asarray(calibration['rgb_to_ir_pixel_center_affines'])
# OpenCV integer pixel centers versus registration centers at i+.5.
matrices[:,:,2] += np.einsum('nij,j->ni',matrices[:,:,:2],np.array([.5,.5]))-.5
H,W=216,296
grid=np.stack(np.meshgrid(np.arange(W),np.arange(H)),axis=-1).astype(np.float32)


def affine_points(points,M):
    return points@M[:,:2].T+M[:,2]


def sample(image,points):
    return cv2.remap(image,points[...,0].astype(np.float32),points[...,1].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)


@lru_cache(maxsize=6)
def load(i):
    assert i in allowed
    frame=frames[i]
    rgb=cv2.imread(str(ROOT/'dataset/dtg_prepared/HairDryerDark'/f"{frame['file_path']}.png"))[:,:,::-1].copy()
    name=Path(frame['file_path']).name.replace('_rgb_','_thermal_')
    base=ROOT/'dataset/dtg/HairDryerDark/thermal'
    cam=json.loads((base/'camera'/f'{name}.json').read_text())
    f=cam['focal_length']/2
    cx,cy=np.asarray(cam['principal_point'])/2
    K=np.array([[f,cam['skew']/2,cx],[0,f*cam['pixel_aspect_ratio'],cy],[0,0,1.]])
    k1,k2,k3=cam['radial_distortion']
    ir=cv2.imread(str(base/'images/2x'/f'{name}.png'))
    ir=cv2.undistort(ir,K,np.array([k1,k2,*cam['tangential_distortion'],k3]))[12:-12,12:-12,::-1].copy()
    rgb_gray=cv2.cvtColor(np.uint8(np.round(255*(rgb/255)**.55)),cv2.COLOR_RGB2GRAY)
    ir_gray=cv2.createCLAHE(clipLimit=3.,tileGridSize=(8,8)).apply(cv2.cvtColor(ir,cv2.COLOR_RGB2GRAY))
    return rgb,ir,rgb_gray,ir_gray


def flow(a,b):
    solver=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return solver.calc(a,b,None)


def metrics(error,masks):
    return {name:dict(mae=float(error[m].mean()) if m.any() else None,count=int(m.sum())) for name,m in masks.items()}


selection=[0,1,100,101,200,201,300,301,392,393,500,501,608,609,700,701]
records=[]
panels=[]
for i in selection:
    for gap in (2,8):
        j=i+gap
        assert i in allowed and j in allowed and i%2==j%2
        rgb1,ir1,r1,t1=load(i)
        rgb2,ir2,r2,t2=load(j)
        rf=flow(r1,r2)
        tf=flow(t1,t2)
        tb=flow(t2,t1)
        p=affine_points(grid,matrices[i])
        q=p+sample(tf,p)
        rgbq=affine_points(q,cv2.invertAffineTransform(matrices[j]))
        residual=sample(tf,p)+sample(tb,q)
        fb=np.linalg.norm(residual,axis=-1)
        inside=lambda a:(a[...,0]>=1)&(a[...,0]<W-2)&(a[...,1]>=1)&(a[...,1]<H-2)
        valid=inside(p)&inside(q)&inside(rgbq)&(fb<1.)
        valid&=(grid[...,0]>=48)&(grid[...,0]<W-48)&(grid[...,1]>=40)&(grid[...,1]<H-40)
        y=np.einsum('hwc,c->hw',rgb1,np.array([.2126,.7152,.0722]))
        edges=cv2.dilate(cv2.Canny(cv2.GaussianBlur(rgb1,(3,3),0),20,45),np.ones((3,3),np.uint8))>0
        masks={'valid':valid,'dark':valid&(y<=16),'dark_edge':valid&(y<=16)&edges}
        methods={
            'zero':rgb2,
            'rgb_DIS':sample(rgb2,grid+rf),
            'ir_DIS_calibrated':sample(rgb2,rgbq)}
        record=dict(source=i,target=j,gap=gap,accepted_pixels=int(valid.sum()),
                    median_fb_error=float(np.median(fb[valid])) if valid.any() else None,
                    photometric={name:metrics(np.abs(im.astype(float)-rgb1).mean(2),masks) for name,im in methods.items()})
        records.append(record)
        if i%2==0 and gap==8:
            pred=methods['ir_DIS_calibrated']
            display=[rgb1,rgb2,pred]
            row=Image.new('RGB',(W*4,H+24),'#171b23')
            for k,im in enumerate(display):
                row.paste(Image.fromarray(np.uint8(np.round(255*(im/255)**.55))),(W*k,0))
            overlay=np.uint8(np.round(255*(rgb1/255)**.55))
            for yy in range(44,176,12):
                for xx in range(52,244,12):
                    if valid[yy,xx]:
                        dest=tuple(np.rint(rgbq[yy,xx]).astype(int))
                        cv2.arrowedLine(overlay,(xx,yy),dest,(80,250,120),1,tipLength=.25)
            row.paste(Image.fromarray(overlay),(W*3,0))
            ImageDraw.Draw(row).text((4,H+3),f't={i} -> {j}: source RGB / target RGB / target warped by IR flow / IR-flow arrows',fill='white')
            panels.append(row)
summary={}
for gap in (2,8):
    selected=[r for r in records if r['gap']==gap]
    summary[gap]={}
    for method in ('zero','rgb_DIS','ir_DIS_calibrated'):
        summary[gap][method]={}
        for region in ('valid','dark','dark_edge'):
            rows=[r['photometric'][method][region] for r in selected]
            count=sum(r['count'] for r in rows)
            summary[gap][method][region]=sum(r['mae']*r['count'] for r in rows if r['count'])/count
result=dict(method='OpenCV DIS medium; IR CLAHE grayscale; RGB gamma .55 grayscale; fixed round-5 affine maps',
            source_indices=selection,allowed_indices=sorted(allowed),official_test_or_main_validation_used=False,
            limitation='RGB warp residual is a feasibility proxy, not ground-truth flow accuracy. The identical accepted IR support is used for all methods.',
            summary=summary,frames=records)
(OUT/'result.json').write_text(json.dumps(result,indent=2))
canvas=Image.new('RGB',(W*4,sum(p.height for p in panels)),'#171b23')
y=0
for panel in panels:
    canvas.paste(panel,(0,y));y+=panel.height
canvas.save(OUT/'contact_sheet.jpg',quality=94)
print(json.dumps(summary,indent=2))
