"""Audit a real 1200->1250 continuation of the frozen spatial observation arm."""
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
    before=ROOT/'reports/thermal_v2/round11_spatial_feature_smoke_s0'
    after=ROOT/'reports/thermal_v2/round11_spatial_feature_resume1250_s0'
    protocols=[json.loads((p/'protocol.json').read_text()) for p in [before,after]]
    assert protocols[0]['source_sha256']==protocols[1]['source_sha256']
    for path,expected in protocols[0]['source_sha256'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected,path
    previous=json.loads((before/'validation.jsonl').read_text().splitlines()[-1])
    resumed=json.loads((after/'initial.json').read_text())
    keys=['psnr','ssim','dark_mae','edge_mae','dark_edge_mae','dryer_roi_edge_mae']
    errors={k:abs(previous[k]-resumed[k]) for k in keys}
    bitwise_identical=max(errors.values())==0 and previous['frames']==resumed['frames']
    diagnostic=ROOT/'reports/thermal_v2/round11_resume_rendering_diagnostic'
    frozen=json.loads((diagnostic/'result.json').read_text())
    ties=json.loads((ROOT/'reports/thermal_v2/round11_rasterizer_depth_tie_audit.json').read_text())
    assert frozen['checkpoint_and_prefix_all_state_tensors_identical']
    assert frozen['branch_reinstallation_all_state_tensors_identical'] and frozen['no_model_state_changes']
    assert ties['checks_passed'] and ties['all_order_changes_confined_to_exact_depth_ties']
    # A strict comparison already failed and is preserved. Use the independently
    # measured same-weight render envelope, not an arbitrary relaxed tolerance.
    observed=[json.loads((diagnostic/(name+'.json')).read_text()) for name in frozen['evaluations']]
    for key in keys:
        low=min(m[key] for m in observed);high=max(m[key] for m in observed)
        assert low-1e-10<=previous[key]<=high+1e-10,(key,'previous')
        assert low-1e-10<=resumed[key]<=high+1e-10,(key,'resumed')
    changed=[]
    for i,(a,b) in enumerate(zip(previous['frames'],resumed['frames'])):
        if a!=b:changed.append(a['frame'])
        for key in a:
            low=min(m['frames'][i][key] for m in observed)
            high=max(m['frames'][i][key] for m in observed)
            assert low-1e-10<=a[key]<=high+1e-10,(i,key,'previous')
            assert low-1e-10<=b[key]<=high+1e-10,(i,key,'resumed')
    assert set(changed)<=set(frozen['historical_resume_difference']['changed_frames'])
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
        assert trainer.model.spatial_observation_basis.dtype==torch.float64
        assert trainer.model.spatial_observation_sha256==json.loads((ROOT/'reports/thermal_v2/spatial_observation_v1/protocol.json').read_text())['artifact_sha256']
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
        all_initial_frame_rows_identical=bitwise_identical,changed_initial_frames=changed,
        initial_metrics_within_independent_frozen_render_envelope=True,
        discrepancy_explained_by_native_equal_depth_ordering=True,optimizer_step_deltas=delta,
        gaussian_counts=[len(c['trainer'].model.gaussians.spatial_means) for c in checkpoints],
        optimizer_moment_shapes_and_finiteness_valid=True,feature_parameter_binding_valid=True,
        original_start=500,absolute_warmup_until=1000,replay_sampling=audit,
        atomic_rng_agrees_with_final_rng=True,official_test_used=False,
        inference_artifact='Use prefix.train or checkpoint.pt[trainer] with the research renderer. Generic FasterGS4DModel.load(final.pt) does not reconstruct this decoder architecture.',
        spatial_observation_digest_preserved=True,spatial_coordinate_buffers_remain_float64=True,
        scope='Verifies actual continuation state. Strict initial image/metric identity failed at one view due to reproduced native equal-depth ordering. Does not assert bitwise equivalence to an uninterrupted CUDA trajectory.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (ROOT/'reports/thermal_v2/round11_resume_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    Framework.teardown()


if __name__=='__main__':
    main()
