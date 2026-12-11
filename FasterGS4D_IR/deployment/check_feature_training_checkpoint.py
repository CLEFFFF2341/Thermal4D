"""Read and inspect a full-capacity atomic training checkpoint on CPU."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import Framework


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--expect-step',type=int,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();sys.argv=[sys.argv[0]]
    assert not args.out.exists(),'Preserve an existing audit'
    torch.set_num_threads(2)
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
    path=args.run/'checkpoint.pt';before=path.stat()
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    after=path.stat()
    assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'Checkpoint was replaced during inspection'
    trainer=checkpoint['trainer'];gs=trainer.model.gaussians
    assert checkpoint['step']==args.expect_step==trainer.model.num_iterations_trained
    assert trainer.train_sampler.position==args.expect_step*4
    assert trainer.renderer.model is trainer.model
    assert trainer.shared_feature_start==500 and trainer.shared_feature_warmup_until==1000
    assert 1400000<len(gs.spatial_means)<=1500000
    assert gs.thermal_dc.shape==(len(gs.spatial_means),4,5)
    states={}
    for group in gs.optimizer.param_groups:
        assert len(group['params'])==1
        parameter=group['params'][0];state=gs.optimizer.state[parameter]
        assert parameter.device.type=='cpu' and torch.isfinite(parameter).all()
        assert all(state[k].shape==parameter.shape and torch.isfinite(state[k]).all() for k in ['exp_avg','exp_avg_sq'])
        if group['name']=='thermal_dc':assert parameter is gs.thermal_dc
        states['gaussians/'+group['name']]=float(state['step'])
    decoder=trainer.model.shared_spectral_decoder
    optimizer=trainer.shared_feature_optimizer
    assert set(decoder.parameters())=={v for group in optimizer.param_groups for v in group['params']}
    for name,parameter in decoder.named_parameters():
        state=optimizer.state.get(parameter)
        assert torch.isfinite(parameter).all()
        if state is None:
            assert not trainer.shared_feature_thermal and name.startswith('thermal.'),name
            states['decoder/'+name]=None
        else:
            assert all(state[k].shape==parameter.shape and torch.isfinite(state[k]).all() for k in ['exp_avg','exp_avg_sq'])
            states['decoder/'+name]=float(state['step'])
    result=dict(checks_passed=True,run=str(args.run),completed_steps=checkpoint['step'],
        checkpoint_bytes=before.st_size,gaussians=len(gs.spatial_means),feature_shape=list(gs.thermal_dc.shape),
        optimizer_steps=states,absolute_warmup_until=trainer.shared_feature_warmup_until,
        sampler_position=trainer.train_sampler.position,all_parameters_and_moments_finite=True,
        tensor_load_location='cpu',optimizer_parameter_bindings_valid=True,checkpoint_unchanged_during_read=True,
        training_parameters_modified=False,scope='Serialization integrity at full representation capacity. No optimization, image evaluation or claim of reconstruction benefit.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
    Framework.teardown()


if __name__=='__main__':
    main()
