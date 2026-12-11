"""Audit a real 1200->1250 shared-feature continuation, without official-test pixels."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import Framework


def snapshot(trainer):
    gs=trainer.model.gaussians
    named=dict(trainer.model.shared_spectral_decoder.named_parameters())
    result={}
    for group in gs.optimizer.param_groups:
        assert len(group['params'])==1
        param=group['params'][0]
        state=gs.optimizer.state[param]
        assert all(state[k].shape==param.shape and torch.isfinite(state[k]).all() for k in ['exp_avg','exp_avg_sq'])
        if group['name']=='thermal_dc':
            assert param is gs.thermal_dc and tuple(param.shape[1:])==(4,5)
        result['gaussians/'+group['name']]=float(state['step'])
    optim=trainer.shared_feature_optimizer
    assert set(named.values())=={p for g in optim.param_groups for p in g['params']}
    for name,param in named.items():
        state=optim.state[param]
        assert all(state[k].shape==param.shape and torch.isfinite(state[k]).all() for k in ['exp_avg','exp_avg_sq'])
        result['decoder/'+name]=float(state['step'])
    return result


def main():
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
    before=ROOT/'reports/thermal_v2/round10_feature_ir_verify1200_s0'
    after=ROOT/'reports/thermal_v2/round10_feature_ir_resume1250_s0'
    protocols=[json.loads((p/'protocol.json').read_text()) for p in [before,after]]
    assert protocols[0]['source_sha256']==protocols[1]['source_sha256']
    for path,expected in protocols[0]['source_sha256'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected,path
    previous=json.loads((before/'validation.jsonl').read_text().splitlines()[-1])
    resumed=json.loads((after/'initial.json').read_text())
    keys=['psnr','ssim','dark_mae','edge_mae','dark_edge_mae','dryer_roi_edge_mae']
    errors={k:abs(previous[k]-resumed[k]) for k in keys}
    assert max(errors.values())==0 and previous['frames']==resumed['frames']
    checkpoints=[torch.load(p/'checkpoint.pt',weights_only=False) for p in [before,after]]
    assert [c['step'] for c in checkpoints]==[1200,1250]
    states=[snapshot(c['trainer']) for c in checkpoints]
    assert states[0].keys()==states[1].keys()
    delta={k:states[1][k]-states[0][k] for k in states[0]}
    assert set(delta.values())=={50.},delta
    for c in checkpoints:
        trainer=c['trainer']
        assert trainer.model.num_iterations_trained==c['step']
        assert trainer.shared_feature_start==500 and trainer.shared_feature_warmup_until==1000
        assert trainer.shared_feature_thermal and trainer.renderer.model is trainer.model
        assert trainer.train_sampler.position==c['step']*4
        rng=c['rng']
        assert all(k in rng for k in ['python','numpy','cpu','cuda'])
    saved_rng=torch.load(after/'rng.pt',weights_only=False)
    assert torch.equal(saved_rng['cpu'],checkpoints[1]['rng']['cpu'])
    assert all(torch.equal(a,b) for a,b in zip(saved_rng['cuda'],checkpoints[1]['rng']['cuda']))
    audit=json.loads((after/'sampling_audit.json').read_text())
    indices=np.array(protocols[1]['training_indices'])
    draws=[]
    for position in range(4800,5000):
        epoch,offset=divmod(position,640)
        draws.append(int(indices[np.random.default_rng(np.random.SeedSequence([0,epoch])).permutation(640)[offset]]))
    expected=hashlib.sha256(np.asarray(draws,dtype='<i4').tobytes()).hexdigest()
    assert audit['trace_sha256']==expected and audit['draws']==200
    assert audit['start_position']==4800 and audit['end_position']==5000
    result=dict(checks_passed=True,steps=[1200,1250],initial_metric_errors=errors,
        all_initial_frame_rows_identical=True,optimizer_step_deltas=delta,
        gaussian_counts=[len(c['trainer'].model.gaussians.spatial_means) for c in checkpoints],
        optimizer_moment_shapes_and_finiteness_valid=True,feature_parameter_binding_valid=True,
        original_start=500,absolute_warmup_until=1000,replay_sampling=audit,
        atomic_rng_agrees_with_final_rng=True,official_test_used=False,
        inference_artifact='Use prefix.train or checkpoint.pt[trainer] with the research renderer. Generic FasterGS4DModel.load(final.pt) does not reconstruct this decoder architecture.',
        scope='Verifies actual continuation state, not bitwise equivalence to an uninterrupted CUDA trajectory.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (ROOT/'reports/thermal_v2/round10_resume_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    Framework.teardown()


if __name__=='__main__':
    main()
