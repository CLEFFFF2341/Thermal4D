"""Real-CUDA analytic cases for the diagnostic depth-moment encoding."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import Framework
from Implementations import Datasets
from Methods.FasterGS4D.utils import rgb_to_sh0
from probe_temporal_coverage import render_constant


def main():
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
    dataset=Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE,path=Framework.config.DATASET.PATH)
    view=next(v for v in dataset.data['train'] if v.frame_idx==100)
    x,y=148,108;rows=[]
    for depths in [[.3],[.3,.6]]:
        z=torch.tensor(depths,device='cuda',dtype=torch.float32)
        N=len(z)
        camera=torch.stack([(x+.5-view.camera.center_x)/view.camera.focal_x*z,
                            (y+.5-view.camera.center_y)/view.camera.focal_y*z,z],1)
        world=camera@view.c2w[:3,:3].T+view.c2w[:3,3]
        q=z.new_zeros(N,4);q[:,0]=1
        gs=SimpleNamespace(spatial_means=world,temporal_means=z.new_full((N,1),view.timestamp),
            raw_spatial_scales=z.new_full((N,3),np.log(.01)),raw_temporal_scales=z.new_full((N,1),np.log(.1)),
            raw_left_isoclinic_rotations=q,raw_right_isoclinic_rotations=q,
            raw_opacities=z.new_zeros(N,1),sh_coefficients_rest=z.new_zeros(N,0,3))
        coefficients=rgb_to_sh0(torch.stack([z,z.square(),torch.ones_like(z)],1))[:,None].contiguous()
        image=render_constant(gs,view,coefficients,z.new_zeros(3))
        observed=image[:,y,x].cpu().numpy()
        weights=.5**np.arange(1,N+1)
        expected=np.array([np.dot(weights,depths),np.dot(weights,np.square(depths)),weights.sum()])
        error=float(np.abs(observed-expected).max())
        assert error<2e-5,(depths,observed,expected)
        mean=float(observed[0]/observed[2]);variance=float(observed[1]/observed[2]-mean**2)
        rows.append(dict(depths=depths,alpha_weights=weights.tolist(),expected_moments=expected.tolist(),
            observed_moments=observed.tolist(),max_absolute_error=error,expected_depth=mean,
            between_gaussian_depth_std=float(np.sqrt(max(variance,0))),relative_std=float(np.sqrt(max(variance,0))/mean)))
    result=dict(checks_passed=True,cases=rows,
        interpretation='The three SH0 channels correctly encode alpha-weighted z, z^2 and 1 in actual CUDA. Two distinct surfaces produce nonzero normalized depth variance even with exact image compositing; high color fit does not identify unique surface depth.',
        scope='This checks moment encoding/alpha compositing on analytic identity-rotation Gaussians; it is not a ground-truth audit of the learned 4D geometry.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (ROOT/'reports/thermal_v2/depth_moment_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2));Framework.teardown()


if __name__=='__main__':
    main()
