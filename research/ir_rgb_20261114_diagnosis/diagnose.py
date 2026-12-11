"""Exploratory CPU-only audit of already published test results.

Masks below are declared before computing results. They must not be used to
choose a favorable held-out test threshold or to claim confirmatory validation.
Thermal images are palette RGB, hence their luminance is NOT temperature.
"""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import sobel

ROOT = Path('E:/ThermalGS/FasterGS4D_DTG_Aligned')
OUT = Path(__file__).resolve().parent
MODELS = {
    'DTG': ROOT / 'output/dtg_reference',
    'RGB': ROOT / 'output/FasterGS4D/rgb_2026-11-13-01-02-20',
    'IR01': ROOT / 'output/FasterGS4D/ir_2026-11-13-01-10-08',
}

def read(path):
    return np.asarray(Image.open(path).convert('RGB'), dtype=np.float32) / 255.

def luma(im):
    return np.einsum('hwc,c->hw', im, np.array([.2126,.7152,.0722],np.float32))

def grad(l):
    gx = sobel(l, axis=1, mode='reflect')/8
    gy = sobel(l, axis=0, mode='reflect')/8
    return gx,gy,np.hypot(gx,gy)

def summary(a):
    a=np.asarray(a)
    return {'mean':float(np.nanmean(a)), 'median':float(np.nanmedian(a)),
            'q10':float(np.nanquantile(a,.1)), 'q90':float(np.nanquantile(a,.9))}

def main():
    native={k:json.loads((p/'per_view_rgb.json').read_text())['ours_30000'] for k,p in MODELS.items()}
    names=sorted(native['DTG']['PSNR'])
    result={'status':'exploratory_existing_test_diagnosis',
            'masks':'sRGB Rec.709 luma dark<0.15, bright>=0.5; Sobel/8 gradient magnitude>=0.10; thermal palette luma>=0.6 is hot-palette proxy only',
            'per_view_summary':{},'regions':{},'time_quarters':{}}
    for k,m in native.items():
        result['per_view_summary'][k]={metric:summary([vals[n] for n in names]) for metric,vals in m.items()}
        result['time_quarters'][k]=[{metric:float(np.mean([vals[n] for n in chunk])) for metric,vals in m.items()} for chunk in np.array_split(names,4)]
    for k in ['RGB','IR01']:
        result['per_view_summary'][k]['wins_vs_DTG']={metric:int(sum((native[k][metric][n] > native['DTG'][metric][n]) if metric in ['PSNR','SSIM'] else (native[k][metric][n] < native['DTG'][metric][n]) for n in names)) for metric in native[k]}
    rows=[]
    for i,n in enumerate(names):
        gt=read(MODELS['DTG']/'test/ours_30000/test_rgb/gt'/n)
        th=read(MODELS['DTG']/'test/ours_30000/test_thermal/gt'/n)
        y=luma(gt); ty=luma(th)
        gx,gy,gmag=grad(y); tx,tyg,tmag=grad(ty)
        masks={'all':np.ones(y.shape,bool),'dark':y<.15,'mid':(y>=.15)&(y<.5),'bright':y>=.5,
               'rgb_edges':gmag>=.1,'thermal_edges':tmag>=.1,
               'dark_thermal_edges':(y<.15)&(tmag>=.1),'hot_palette':ty>=.6}
        row={'index':i,'name':n,'masks':{key:int(mask.sum()) for key,mask in masks.items()},'models':{}}
        for k,p in MODELS.items():
            im=read(p/'test/ours_30000/test_rgb/renders'/n)
            mse=np.mean((im-gt)**2,axis=2); mae=np.mean(np.abs(im-gt),axis=2)
            ix,iy,ig=grad(luma(im)); ge=np.hypot(ix-gx,iy-gy)
            row['models'][k]={}
            for key,mask in masks.items():
                count=int(mask.sum())
                row['models'][k][key]={'mse':float(mse[mask].sum(dtype=np.float64)),
                                     'mae':float(mae[mask].sum(dtype=np.float64)),
                                     'gradient_error':float(ge[mask].sum(dtype=np.float64))}
        rows.append(row)
        if i%100==0: print(f'Processed {i}/{len(names)}',flush=True)
    for key in rows[0]['masks']:
        total=sum(r['masks'][key] for r in rows)
        result['regions'][key]={'pixels':total,'coverage':total/(736*320*240),'models':{}}
        for k in MODELS:
            totals={metric:sum(r['models'][k][key][metric] for r in rows)/total for metric in ['mse','mae','gradient_error']}
            totals['pooled_psnr']=-10*np.log10(totals['mse'])
            totals['mean_frame_psnr']=float(np.mean([-10*np.log10(max(r['models'][k][key]['mse']/r['masks'][key],1e-12)) for r in rows if r['masks'][key]]))
            result['regions'][key]['models'][k]=totals
    (OUT/'diagnosis.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (OUT/'regions_per_frame.json').write_text(json.dumps(rows,separators=(',',':')),encoding='utf-8')
    indices=[0,184,368,552,735]
    canvas=Image.new('RGB',(320*5,265*len(indices)),(20,20,20)); draw=ImageDraw.Draw(canvas)
    for row,i in enumerate(indices):
        n=names[i]
        for col,label in enumerate(['GT','Thermal','DTG','RGB','IR01']):
            if label=='GT': path=MODELS['DTG']/'test/ours_30000/test_rgb/gt'/n
            elif label=='Thermal':path=MODELS['DTG']/'test/ours_30000/test_thermal/gt'/n
            else:path=MODELS[label]/'test/ours_30000/test_rgb/renders'/n
            canvas.paste(Image.open(path).convert('RGB'),(320*col,265*row+25))
            draw.text((320*col+4,265*row+5),f'{i:03d} {label}',fill='white')
    canvas.save(OUT/'fixed_time_contact_sheet.jpg',quality=95)
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
