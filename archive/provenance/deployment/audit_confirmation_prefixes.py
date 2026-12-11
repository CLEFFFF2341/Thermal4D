"""Audit independent RGB prefixes without updating or rendering a model."""
import gc
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import Framework
from FasterGS4DCudaBackend import _C


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def tensor_hash(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def main():
    out = ROOT / 'reports/thermal_v2/confirmation_prefix_audit.json'
    assert not out.exists(), 'Preserve an existing audit'
    torch.set_num_threads(2)
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml', require_custom_config=True)
    names = ['round3_prefix500_s0', 'confirmation_prefix500_s1', 'confirmation_prefix500_s2']
    baseline_protocol = json.loads((ROOT / 'reports/thermal_v2' / names[0] / 'protocol.json').read_text())
    rows = []
    for seed, name in enumerate(names):
        run = ROOT / 'reports/thermal_v2' / name
        protocol = json.loads((run / 'protocol.json').read_text())
        assert protocol['arguments']['seed'] == seed and protocol['arguments']['mode'] == 'rgb'
        assert protocol['arguments']['resume'] is None and protocol['arguments']['end'] == 500
        assert protocol['arguments']['hard_budget'] and not protocol['official_test_used']
        assert protocol['training_indices'] == baseline_protocol['training_indices']
        assert protocol['validation_indices'] == baseline_protocol['validation_indices']
        assert len(protocol['training_indices']) == 640 and len(protocol['validation_indices']) == 96
        assert json.loads((run / 'complete.json').read_text())['completed_steps'] == 500
        trainer = torch.load(run / 'prefix.train', map_location='cpu', weights_only=False)
        rng = torch.load(run / 'rng.pt', map_location='cpu', weights_only=False)
        gs = trainer.model.gaussians
        assert trainer.model.num_iterations_trained == 500
        assert trainer.renderer.model is trainer.model and trainer.BATCH_SIZE == 4
        assert trainer.THERMAL_WEIGHT == 0 and gs.thermal_dc is None
        assert not hasattr(trainer.model, 'shared_spectral_decoder')
        assert trainer.DENSIFICATION_START_ITERATION == 600
        groups = {}
        for group in gs.optimizer.param_groups:
            assert len(group['params']) == 1
            parameter = group['params'][0]
            assert parameter is getattr(gs, '_' + group['name'])
            assert parameter.device.type == 'cpu' and torch.isfinite(parameter).all()
            state = gs.optimizer.state[parameter]
            assert float(state['step']) == 500
            assert all(state[k].shape == parameter.shape and torch.isfinite(state[k]).all() for k in ['exp_avg', 'exp_avg_sq'])
            groups[group['name']] = dict(shape=list(parameter.shape), optimizer_step=float(state['step']),
                parameter_sha256=tensor_hash(parameter), exp_avg_sha256=tensor_hash(state['exp_avg']),
                exp_avg_sq_sha256=tensor_hash(state['exp_avg_sq']))
        assert len(groups) == 9
        rng_hashes = dict(python=hashlib.sha256(repr(rng['python']).encode()).hexdigest(),
            numpy=hashlib.sha256(repr(rng['numpy']).encode()).hexdigest(), cpu=tensor_hash(rng['cpu']),
            cuda=[tensor_hash(v) for v in rng['cuda']])
        rows.append(dict(seed=seed, run=name, gaussians=len(gs.spatial_means),
            prefix_sha256=sha(run / 'prefix.train'), saved_rng_sha256=sha(run / 'rng.pt'),
            prefix_protocol_sha256=sha(run / 'protocol.json'), optimizer_groups=groups, rng_state_sha256=rng_hashes,
            validation_at_prefix=json.loads((run / 'validation.jsonl').read_text().splitlines()[-1])['psnr']))
        del trainer, gs, rng; gc.collect()
    assert len({r['prefix_sha256'] for r in rows}) == 3
    assert len({r['optimizer_groups']['temporal_means']['parameter_sha256'] for r in rows}) == 3
    assert len({r['rng_state_sha256']['cuda'][0] for r in rows}) == 3
    data_root = ROOT / 'dataset/dtg_prepared/HairDryerDark'
    metadata = json.loads((data_root / 'transforms_train.json').read_text())
    allowed = baseline_protocol['training_indices']
    image_hashes = {str(i): sha(data_root / (metadata['frames'][i]['file_path'] + '.png')) for i in allowed}
    result = dict(checks_passed=True, independent_seeds=[0, 1, 2], newly_prepared_seeds=[1, 2],
        all_prefixes_completed_steps=500, all_parameters_and_moments_finite=True,
        all_optimizer_parameter_bindings_valid=True, direct_thermal_supervision=False,
        all_prefixes_have_no_shared_features_or_decoder=True, common_split=True,
        distinct_trained_temporal_centers_and_cuda_rng=True, selected_candidate=None,
        optimizer_steps_in_audit=0, official_test_used=False, scope='Prefix serialization and distinct seeded initialization only. No candidate confirmation or reconstruction-benefit claim.',
        source_sha256=sha(Path(__file__)), native_binary_sha256=sha(Path(_C.__file__)),
        torch_version=torch.__version__, cuda_version=torch.version.cuda,
        training_metadata_sha256=sha(data_root / 'transforms_train.json'),
        initialization_point_cloud_sha256=sha(data_root / 'points3d.ply'),
        optimization_image_sha256=image_hashes, rows=rows)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ['optimization_image_sha256', 'rows']}, indent=2))
    print(json.dumps([dict(seed=r['seed'], gaussians=r['gaussians'], prefix_sha256=r['prefix_sha256'],
        prefix_psnr_for_initialization_record_only=r['validation_at_prefix']) for r in rows], indent=2))
    Framework.teardown()


if __name__ == '__main__':
    main()
