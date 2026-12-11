"""Check import-order recovery without changing frozen training implementations."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/thermal_v2'


def read(path):
    return json.loads(path.read_text())


def main():
    prefix=OUT/'round9_unit_prefix500_s0';smoke=OUT/'round9_unit_preload_smoke510_s0'
    manifest=read(prefix/'protocol.json')
    assert read(smoke/'complete.json')['completed_steps']==510
    assert read(smoke/'protocol.json')['source_sha256']==manifest['source_sha256']
    for path,digest in manifest['source_sha256'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest,path
    initial=read(smoke/'initial.json');previous=json.loads((prefix/'validation.jsonl').read_text().splitlines()[-1])
    assert all(value==previous[key] for key,value in initial.items())
    indices=manifest['training_indices'];trace=[]
    for position in range(2000,2040):
        epoch,offset=divmod(position,len(indices))
        order=np.random.default_rng(np.random.SeedSequence([0,epoch])).permutation(len(indices))
        trace.append(indices[order[offset]])
    expected=hashlib.sha256(np.asarray(trace,dtype='<i4').tobytes()).hexdigest()
    sampling=read(smoke/'sampling_audit.json');assert sampling['trace_sha256']==expected
    assert sampling['first_16']==read(OUT/'round9_unit_private_smoke_s0/sampling_audit.json')['first_16']
    before=torch.load(prefix/'canonical.pt',map_location='cpu',weights_only=False)
    after=torch.load(smoke/'canonical.pt',map_location='cpu',weights_only=False)
    a=before['gaussians'][21]['state'];b=after['gaussians'][21]['state']
    for key,value in a.items():
        if 'step' in value:
            assert int(b[key]['step'])==int(value['step'])+10
    assert after['thermal_warmup_until']==1000
    assert after['gaussians'][2]['position_unit']==before['gaussians'][2]['position_unit']
    del before,after,a,b
    from audit_canonical_thermal import load_trainer
    import Framework
    from Implementations import Datasets
    from train_thermal_v2 import evaluate
    sys.argv=[sys.argv[0]]
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
    dataset=Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE,path=Framework.config.DATASET.PATH)
    run=OUT/'round8_canonical_shared_s0';protocol=read(run/'protocol.json')
    views=[dataset.data['train'][i] for i in protocol['validation_indices']]
    for v in views:
        v._rgb.prefetch(to_default_device=True)
    trainer=load_trainer(torch.load(run/'canonical.pt',weights_only=False))
    result=evaluate(trainer,views)
    original=json.loads((run/'validation.jsonl').read_text().splitlines()[-1])
    errors={k:abs(v-original[k]) for k,v in result.items() if k!='frames'}
    assert max(errors.values())<1e-5,errors
    record=dict(checks_passed=True,preloaded_prefix_initial_equals_saved_prefix=True,
        replay_draws=40,replay_trace_sha256=expected,existing_optimizer_steps_advanced_by=10,
        warmup_until_preserved=1000,unit_scale_preserved=True,frozen_training_sources_unchanged=True,
        shared_rgb_final_reload_metric_absolute_errors=errors,official_test_used=False,
        note='Import-order recovery verified against fixed checkpoint rendering and sampler/optimizer continuation. The underlying Windows/Python import fault is not proven resolved permanently.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'canonical_preload_verification.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2));Framework.teardown()


if __name__=='__main__':
    main()
