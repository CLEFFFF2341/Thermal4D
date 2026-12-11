"""Read native forward buffers to locate frozen-image nondeterminism, without rebuilding."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import Framework
from Implementations import Datasets
from Methods.FasterGS4D.Renderer import extract_settings
from FasterGS4DCudaBackend import _C


def array(blob,offset,count,dtype):
    offset=(offset+127)//128*128
    a=np.frombuffer(blob,dtype=dtype,count=count,offset=offset).copy()
    return a,offset+a.nbytes


def decode(output,n):
    image,p,_,instances,_,ni,_,selector=output
    p=p.cpu().numpy().tobytes();b=instances.cpu().numpy().tobytes()
    nv=int(np.frombuffer(p,dtype='<u4',count=1,offset=len(p)-132)[0])
    assert int(np.frombuffer(p,dtype='<u4',count=1,offset=len(p)-4)[0])==ni
    offset=0;parts={}
    for name,count,dtype in [('depth0',n,'<u4'),('depth1',n,'<u4'),('index0',n,'<u4'),('index1',n,'<u4'),
        ('tiles',n,'<u4'),('offset',n,'<u4'),('bounds',4*n,'<u2'),('cov3d',6*n,'<f4'),
        ('mean3d',3*n,'<f4'),('mean2d',2*n,'<f4'),('conic_opacity',4*n,'<f4'),('color',3*n,'<f4')]:
        parts[name],offset=array(p,offset,count,dtype)
    ids=parts['index0'][:nv];assert len(np.unique(ids))==nv and ids.max()<n
    depths=np.zeros(n,dtype=np.uint32);depths[ids]=parts['depth0'][:nv]
    assert np.array_equal(depths[parts['index1'][:nv]],parts['depth1'][:nv])
    assert np.all(np.isfinite(depths[ids].view(np.float32))) and np.all(depths[ids].view(np.float32)>0)
    offset=0;keys=[];indices=[]
    for _ in range(2):a,offset=array(b,offset,ni,'<u2');keys.append(a)
    for _ in range(2):a,offset=array(b,offset,ni,'<u4');indices.append(a)
    order=indices[selector];tiles=keys[selector]
    assert np.all(tiles[1:]>=tiles[:-1]) and np.all(np.isin(order,ids))
    dep=depths[order];same=tiles[1:]==tiles[:-1]
    assert np.all(dep[1:][same]>=dep[:-1][same])
    attributes={k:parts[k].reshape(n,c)[np.sort(ids)] for k,c in [('mean2d',2),('conic_opacity',4),('color',3)]}
    return dict(image=image.cpu().numpy().copy(),depths=depths,order=order,tiles=tiles,
        attributes=attributes,visible=nv,instances=ni,tie_adjacencies=int(np.sum(same&(dep[1:]==dep[:-1]))))


def main():
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
    torch.set_num_threads(2)
    dataset=Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE,path=Framework.config.DATASET.PATH)
    trainer=torch.load(ROOT/'reports/thermal_v2/round11_spatial_feature_smoke_s0/checkpoint.pt',weights_only=False)['trainer']
    view=dataset.data['train'][221];gs=trainer.model.gaussians
    tensors=[gs.spatial_means,gs.temporal_means,gs.raw_spatial_scales,gs.raw_temporal_scales,
        gs.raw_left_isoclinic_rotations,gs.raw_right_isoclinic_rotations,gs.raw_opacities,
        gs.sh_coefficients_0,gs.sh_coefficients_rest]
    rows=[];first=None;orders={};images={}
    with torch.no_grad():
        for repeat in range(80):
            raw=_C.forward(*tensors,*extract_settings(view,gs.active_sh_bases,view.camera.background_color).as_tuple())
            current=decode(raw,len(gs.spatial_means));del raw
            if first is None:first=current
            assert current['visible']==first['visible'] and current['instances']==first['instances']
            assert np.array_equal(current['depths'],first['depths']) and np.array_equal(current['tiles'],first['tiles'])
            assert all(np.array_equal(current['attributes'][k],first['attributes'][k]) for k in first['attributes'])
            changed=current['order']!=first['order']
            assert np.array_equal(current['depths'][current['order'][changed]],first['depths'][first['order'][changed]])
            ih=hashlib.sha256(current['image'].tobytes()).hexdigest()
            oh=hashlib.sha256(current['order'].tobytes()).hexdigest()
            if oh in orders:assert orders[oh]==ih
            orders[oh]=ih;images[ih]=True
            difference=np.abs(current['image']-first['image'])
            rows.append(dict(repeat=repeat,instance_order_sha256=oh,image_sha256=ih,
                changed_instance_positions=int(changed.sum()),all_changed_positions_have_identical_depth=True,
                max_image_difference=float(difference.max()),mean_image_difference=float(difference.mean()),
                changed_pixels=int(np.any(difference>0,axis=0).sum())))
    result=dict(checks_passed=True,official_test_used=False,optimizer_steps=0,frame=221,
        visible_primitives=first['visible'],instances=first['instances'],adjacent_equal_depth_pairs=first['tie_adjacencies'],
        unique_instance_orders=len(orders),unique_images=len(images),
        all_per_primitive_screen_attributes_bitwise_identical=True,all_order_changes_confined_to_exact_depth_ties=True,
        one_image_hash_per_instance_order=True,rows=rows,
        conclusion='Native atomic visible-primitive compaction leaves equal-depth primitive order dependent on CUDA scheduling; alpha blending depends on this order. Frozen checkpoint rendering can vary without a model/optimizer change.',
        scope='Observed on this fixed view and checkpoint. This does not measure whole-training variance; existing experiment sources and installed CUDA extension remain unchanged.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    assert len(orders)>1 and len(images)>1,'Did not reproduce the observed variation; retain result as inconclusive'
    (ROOT/'reports/thermal_v2/round11_rasterizer_depth_tie_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2));Framework.teardown()


if __name__=='__main__':main()
