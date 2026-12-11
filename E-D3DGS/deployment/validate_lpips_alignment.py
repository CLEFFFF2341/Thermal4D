"""Compare the streaming metric's VGG LPIPS with the vendored upstream metric."""
from pathlib import Path
import shutil
import json
import torch
import lpips
from lpipsPyTorch.modules.lpips import LPIPS as UpstreamLPIPS

root=Path(__file__).resolve().parents[1]
source=root/'.runtime/sources/lpips/lpips/weights/v0.1/vgg.pth'
shutil.copy2(source,root/'.runtime/torch/hub/checkpoints/vgg.pth')
torch.set_num_threads(4)
first=lpips.LPIPS(net='vgg').cpu().eval()
second=UpstreamLPIPS('vgg').cpu().eval()
torch.manual_seed(0)
records=[]
with torch.no_grad():
    for i in range(3):
        a=torch.rand(1,3,96,96);b=(a+torch.randn_like(a)*.1).clamp(0,1)
        for mode in ['0_1','minus1_1']:
            x,y=(a,b) if mode=='0_1' else (a*2-1,b*2-1)
            p=float(first(x,y));q=float(second(x,y))
            records.append(dict(pair=i,mode=mode,streaming=p,upstream=q,absolute_difference=abs(p-q)))
maximum=max(r['absolute_difference'] for r in records)
result={'maximum_absolute_difference':maximum,'tolerance':1e-6,'passed':maximum<1e-6,'records':records}
(root/'deployment/lpips_alignment.json').write_text(json.dumps(result,indent=2))
assert result['passed'],result
print(json.dumps(result,indent=2))
