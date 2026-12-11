"""Canonical RGB/IR reconstruction diagnostics on the established research split."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw
from audit_canonical_units import load_trainer
from canonical_thermal_units import ROOT
import Framework
from Implementations import Datasets
from Methods.FasterGS4D.Thermal import load_targets
from Optim.Losses.DSSIM import fused_dssim


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--ir-metrics',action='store_true')
    args=p.parse_args();sys.argv=[sys.argv[0]]
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
    assert (args.run/'complete.json').exists()
    dataset=Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE,path=Framework.config.DATASET.PATH)
    views={v.frame_idx:v for v in dataset.data['train']}
    protocol=json.loads((args.run/'protocol.json').read_text())
    checkpoint=torch.load(args.run/'canonical.pt',weights_only=False)
    trainer=load_trainer(checkpoint)
    thermal=checkpoint['mode']!='rgb'
    targets=load_targets(dataset.dataset_path,'dataset/dtg/HairDryerDark/thermal')
    out=args.run/'diagnostics';out.mkdir(exist_ok=True)
    frames=[24,152,280,408,536,664,728]
    headers=['RGB reference, gamma .55','RGB render, gamma .55','IR reference']+(['IR render'] if thermal else [])
    canvas=Image.new('RGB',(296*len(headers),30+240*len(frames)),'#171b23')
    draw=ImageDraw.Draw(canvas)
    for column,header in enumerate(headers):
        draw.text((296*column+5,8),header,fill='white')
    with torch.no_grad():
        for row,index in enumerate(frames):
            view=views[index];view._rgb.prefetch(to_default_device=True)
            pred=trainer.renderer.render_image_inference(view,True)['rgb']
            images=[view.rgb,pred,targets[index].to(pred)/255]
            if thermal:
                images.append(trainer.renderer.render(view,thermal=True)[0].clamp(0,1))
            for col,tensor in enumerate(images):
                arr=tensor.clamp(0,1).permute(1,2,0).cpu().numpy()
                Image.fromarray(np.uint8(np.round(255*arr))).save(out/f'{index:04d}_{col}.png')
                shown=arr**.55 if col<2 else arr
                canvas.paste(Image.fromarray(np.uint8(np.round(255*shown))),(296*col,30+240*row))
            draw.text((5,250+240*row),f't={index}; held-out research validation',fill='white')
        canvas.save(out/'contact_sheet.jpg',quality=94)
        if args.ir_metrics and thermal:
            results={}
            for subset,key in [('optimization','training_indices'),('validation','validation_indices')]:
                rows=[]
                for index in protocol[key]:
                    pred=trainer.renderer.render(views[index],thermal=True)[0][:,40:-40,48:-48].clamp(0,1)
                    target=targets[index,:,40:-40,48:-48].to(pred)/255
                    error=pred-target
                    rows.append(dict(frame=index,psnr=float(-10*error.square().mean().clamp_min(1e-12).log10()),
                        mae=float(error.abs().mean()*255),ssim=float(1-fused_dssim(pred,target))))
                results[subset]={k:float(np.mean([r[k] for r in rows])) for k in ['psnr','mae','ssim']}
                results[subset]['frames']=rows
            record=dict(run=str(args.run),completed_steps=checkpoint['step'],official_test_used=False,
                crop_padding_xy=[48,40],subsets=results,note='Pseudocolor observation fit, not physical temperature.')
            (args.run/'observation_metrics.json').write_text(json.dumps(record,indent=2))
            print(json.dumps({s:{k:v for k,v in d.items() if k!='frames'} for s,d in results.items()}))
    print(out/'contact_sheet.jpg')
    Framework.teardown()


if __name__=='__main__':
    main()
