"""Measure optimization/validation RGB fit at completed fixed endpoints only."""
import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import Framework
from Implementations import Datasets
from train_thermal_field import evaluate


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--runs',type=Path,nargs='+',required=True)
    args=parser.parse_args();sys.argv=[sys.argv[0]]
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
    dataset=Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE,path=Framework.config.DATASET.PATH)
    views={v.frame_idx:v for v in dataset.data['train']}
    for view in views.values():
        view._rgb.prefetch(to_default_device=True)
    for run in args.runs:
        complete=json.loads((run/'complete.json').read_text())
        protocol=json.loads((run/'protocol.json').read_text())
        assert protocol['official_test_used'] is False
        training=protocol['training_indices'];validation=protocol['validation_indices']
        assert len(training)==640 and len(validation)==96 and set(training).isdisjoint(validation)
        assert all(not 24<=round(views[i].timestamp*735)%64<32 for i in training)
        assert all(24<=round(views[i].timestamp*735)%64<32 for i in validation)
        if (run/'canonical.pt').exists():
            state=torch.load(run/'canonical.pt',weights_only=False)
            if 'position_unit' in state['gaussians'][2]:
                from audit_canonical_units import load_trainer
            else:
                from audit_canonical_thermal import load_trainer
            trainer=load_trainer(state)
            assert state['step']==complete['completed_steps']
            del state
        else:
            trainer=torch.load(run/'prefix.train',weights_only=False)
        assert trainer.model.num_iterations_trained==complete['completed_steps']
        subsets={}
        for name,indices in [('optimization',training),('validation',validation)]:
            subsets[name]=evaluate(trainer,[views[i] for i in indices])
        saved=json.loads((run/'validation.jsonl').read_text().splitlines()[-1])
        assert saved['step']==complete['completed_steps']
        differences={k:abs(subsets['validation'][k]-saved[k]) for k in
            ['psnr','ssim','dark_mae','dark_edge_mae','dryer_roi_edge_mae']}
        assert max(differences.values())<1e-5,differences
        result=dict(run=str(run),completed_steps=complete['completed_steps'],official_test_used=False,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),subsets=subsets,
            validation_recheck_absolute_differences=differences,
            train_minus_validation_psnr=subsets['optimization']['psnr']-subsets['validation']['psnr'],
            note='Same 8-bit rounded RGB metrics and fixed 640/96 split as training. All optimization images are used; train/validation differ in scene-time composition, so the gap is a descriptive diagnostic, not a pure causal estimate of overfitting.')
        (run/'rgb_fit_metrics.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(dict(run=str(run),subsets={s:{k:v for k,v in d.items() if k!='frames'} for s,d in subsets.items()},
            train_minus_validation_psnr=result['train_minus_validation_psnr'],validation_recheck=differences)),flush=True)
        del trainer
        gc.collect();torch.cuda.empty_cache()
    Framework.teardown()


if __name__=='__main__':
    main()
