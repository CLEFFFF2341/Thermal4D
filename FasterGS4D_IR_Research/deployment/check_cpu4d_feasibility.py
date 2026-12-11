"""Reproduce the fixed 64-primitive CPU feasibility check; no rendering/training."""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[1]
RUN = 'val_ir_s0'
OUT = ROOT / 'reports/cpu4d_feasibility.json'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    dll = Path(sys.prefix) / 'Library/bin'
    dll_handle = os.add_dll_directory(str(dll)) if os.name == 'nt' else None
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_initialized()
    report = ROOT / 'reports' / RUN / 'run.json'
    info = json.loads(report.read_text())
    assert info['name'] == RUN and info['iterations'] == 30000
    assert info['parameters_finite'] and info['rendered_views'] == 92
    path = Path(info['checkpoint']['path'])
    checkpoint_hash = sha256(path)
    assert checkpoint_hash == info['checkpoint']['sha256']
    # Trusted completed local checkpoint: only state_dict and model metadata.
    bundle = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    state = bundle['model_state_dict']
    assert bundle['num_iterations_trained'] == 30000 and bundle['model_name'] == RUN
    assert all(value.device.type == 'cpu' for value in state.values()
               if isinstance(value, torch.Tensor))
    keys = ['gaussians.' + name for name in (
        '_spatial_means', '_temporal_means', '_spatial_scales', '_temporal_scales',
        '_left_isoclinic_rotations', '_right_isoclinic_rotations', '_opacities', 'thermal_dc')]

    # Execute exactly the three existing pure tensor definitions, not their module imports.
    source = ROOT / 'src/Methods/FasterGS4D/utils.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in ('quaternion_to_left_isoclinic',
                                   'quaternion_to_right_isoclinic', 'build_4d_rotation')]
    assert len(functions) == 3
    namespace = {'torch': torch}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), namespace)
    n = state[keys[0]].shape[0]
    indices = torch.linspace(0, n - 1, 64, dtype=torch.float64).round().long()

    def grab(name):
        return state['gaussians.' + name][indices].double()

    q_left, q_right = grab('_left_isoclinic_rotations'), grab('_right_isoclinic_rotations')
    assert (q_left.square().sum(1) >= 1e-8).all() and (q_right.square().sum(1) >= 1e-8).all()
    rotation = namespace['build_4d_rotation'](q_left, q_right)
    variance = (2 * torch.cat([grab('_spatial_scales'), grab('_temporal_scales')], 1)).exp()
    covariance = (rotation * variance[:, None, :]) @ rotation.transpose(1, 2)
    assert torch.isfinite(rotation).all() and torch.isfinite(covariance).all()
    cross, temporal = covariance[:, :3, 3], covariance[:, 3, 3]
    velocity = cross / temporal[:, None]
    conditional = covariance[:, :3, :3] - cross[:, :, None] * cross[:, None, :] / temporal[:, None, None]
    assert (temporal > 0).all() and torch.isfinite(velocity).all() and torch.isfinite(conditional).all()
    assert (torch.linalg.eigvalsh(conditional) > 0).all()
    assert not torch.cuda.is_initialized()
    assert 'Framework' not in sys.modules
    assert not any('FasterGS4DCudaBackend' in name for name in sys.modules)
    result = {
        'scope': 'Fixed64 CPU load/formula feasibility only; no motion graph, distribution, renderer or training',
        'run': RUN, 'checkpoint': str(path), 'checkpoint_sha256': checkpoint_hash,
        'completed_model': bundle['model_name'], 'iterations': bundle['num_iterations_trained'],
        'metadata_keys': list(bundle), 'tensor_shapes': {key: list(state[key].shape) for key in keys},
        'cpu_load_passed': True, 'cuda_initialized': False,
        'checkpoint_tensor_count': len(state),
        'parameters': sum(value.numel() for value in state.values() if isinstance(value, torch.Tensor)),
        'primitive_count': n, 'sample_size': 64, 'sample_indices': indices.tolist(),
        'sample_selection': 'torch.linspace(0,N-1,64,dtype=float64).round().long(); no residual selection',
        'sample_dtype': 'float64', 'rotation_and_covariance_finite': True,
        'conditional_covariance_positive_definite_on_sample': True,
        'sample_max_rotation_orthogonality_error': float(
            (rotation @ rotation.transpose(1, 2) - torch.eye(4)).abs().max()),
        'no_framework_import': True, 'no_cuda_backend_import': True,
        'cpu_threads': torch.get_num_threads(), 'cpu_interop_threads': torch.get_num_interop_threads(),
        'torch_version': torch.__version__, 'source_sha256': sha256(source),
        'helper_sha256': sha256(Path(__file__)), 'run_json_sha256': sha256(report),
    }
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
