"""CPU-only R9 private-opacity endpoint audit against its accepted 1200-step smoke."""
import argparse
import gc
import hashlib
import math
import random
from pathlib import Path

import numpy as np
import torch

from recover_round9_shared import read, sha, sources, check_tensors, expected_trace, write

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports/thermal_v2'
RUN = REPORTS / 'round9_unit_private_s0'
SMOKE = REPORTS / 'round9_unit_private_smoke_s0'
PREFLIGHT = REPORTS / 'round9_private_endpoint_preflight_20261106.json'
OUT = REPORTS / 'round9_private_endpoint_audit_20261106.json'
FULL_TRACE_SHA256 = 'baa2bbc09b64ec3814170821411f18020e4ea5e56f276fdabdd9284d09371387'


def signature(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ino


def tensor_sha(value):
    return hashlib.sha256(value.detach().contiguous().numpy().tobytes()).hexdigest()


def verify_protocols():
    current, smoke = read(RUN / 'protocol.json'), read(SMOKE / 'protocol.json')
    prefix = read(REPORTS / 'round9_unit_prefix500_s0/protocol.json')
    launch = read(REPORTS / 'round9_private_launch_audit_20261106.json')
    accepted = read(REPORTS / 'round9_smoke_summary.json')
    assert launch['checks_passed'] and accepted['checks_passed']
    for protocol in [current, smoke, prefix]:
        sources(protocol)
        assert protocol['source_sha256'] == current['source_sha256']
        assert protocol['training_indices'] == [i for i in range(736) if not 24 <= i % 64 < 32]
        assert protocol['validation_indices'] == [i for i in range(736) if 24 <= i % 64 < 32]
        assert protocol['hidden'] == current['hidden'] and protocol['optimization'] == current['optimization']
        assert protocol['reference_revision'] == '70768baf6e6a3d6e62c5e718f3ea876b5cdbf3ab'
        assert protocol['rasterizer_revision'] == '59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d'
    assert launch['source_manifest'] == current['source_sha256']
    for protocol, name, end in [(current, RUN.name, 30000), (smoke, SMOKE.name, 1200)]:
        arguments = protocol['arguments']
        for key, expected in dict(name=name, mode='private_opacity', seed=0, end=end,
                max_gaussians=200000, warmup=500, thermal_weight=.03, eval_every=1000).items():
            assert arguments[key] == expected, key
        assert Path(arguments['resume']) == Path('reports/thermal_v2/round9_unit_prefix500_s0')
    assert read(SMOKE / 'complete.json')['completed_steps'] == 1200
    assert accepted['runs'][SMOKE.name]['complete']['completed_steps'] == 1200
    assert sha(RUN / 'initial.json') == launch['initial_identity']['initial_sha256'][RUN.name]
    return current, smoke


def private_checkpoint(path, expected_step, protocol):
    """Inspect PRIVATE mode directly; never reinterpret a shared-mode audit."""
    before = signature(path)
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    digest = sha(path)
    assert signature(path) == before, 'Checkpoint replaced during read/hash'
    assert checkpoint['step'] == expected_step and checkpoint['mode'] == 'private_opacity'
    assert checkpoint['seed'] == 0 and checkpoint['thermal_warmup_until'] == 1000
    assert checkpoint['reference_revision'] == protocol['reference_revision']
    assert checkpoint['hidden'] == protocol['hidden'] and checkpoint['optim'] == protocol['optimization']
    tensor_count = check_tensors(checkpoint)
    rng = checkpoint['rng']
    assert set(rng) == {'python', 'numpy', 'cpu', 'cuda'}
    random.Random().setstate(rng['python'])
    np.random.RandomState().set_state(rng['numpy'])
    torch.Generator(device='cpu').set_state(rng['cpu'])
    assert len(rng['cuda']) == 1 and rng['cuda'][0].dtype == torch.uint8 and rng['cuda'][0].numel() > 0
    values = checkpoint['gaussians']
    assert len(values) == 23 and values[0] == min(3, expected_step // 1000)
    count = len(values[1])
    assert 0 < count <= 200000 and math.isfinite(checkpoint['extent']) and checkpoint['extent'] > 0
    for index in [1] + list(range(3, 21)):
        assert torch.is_tensor(values[index]) and len(values[index]) == count, index
    deformation = values[2]
    assert float(deformation['position_unit']) == checkpoint['extent']
    slots = {'xyz': 1, 'f_dc': 3, 'f_rest': 4, 'thermal_dc': 5, 'thermal_rest': 6,
             'scaling': 7, 'rotation': 8, 'opacity': 9, 'thermal_opacity': 10,
             'logit_modality': 11, 'embedding': 12, 'thermal_embedding': 13}
    deformation_params = [(key, value) for key, value in deformation.items() if key not in {'position_unit', 'offsets'}]
    optimizer = values[21]
    steps, shapes, mapping, observed_ids = {}, {}, [], set()
    for group in optimizer['param_groups']:
        name = group['name']
        params = deformation_params if name == 'deformation' else [('offsets', deformation['offsets'])] if name == 'offsets' else [(name, values[slots[name]])]
        assert len(group['params']) == len(params), name
        mapping.append(dict(group=name, parameter_ids=group['params'], parameter_names=[name + '/' + key for key, _ in params]))
        for identifier, (parameter_name, parameter) in zip(group['params'], params):
            assert identifier not in observed_ids
            observed_ids.add(identifier)
            key = name + '/' + parameter_name
            shapes[key] = list(parameter.shape)
            state = optimizer['state'].get(identifier)
            steps[key] = None
            if state is not None:
                assert all(state[k].shape == parameter.shape for k in ['exp_avg', 'exp_avg_sq']), key
                assert float(state['step']) in {expected_step, expected_step - 500}, (key, float(state['step']))
                steps[key] = float(state['step'])
    assert set(optimizer['state']).issubset(observed_ids)
    for name in ['xyz', 'f_dc', 'f_rest', 'opacity', 'scaling', 'rotation', 'embedding']:
        assert steps[name + '/' + name] == expected_step
    assert steps['thermal_dc/thermal_dc'] == expected_step - 500
    assert steps['thermal_opacity/thermal_opacity'] == expected_step - 500
    observation = checkpoint['observation']
    assert set(observation) == {'affines', 'rigs', 'palette'}
    assert observation['affines'].shape == (2, 736, 2, 3)
    assert observation['affines'].dtype == torch.float32
    palette = np.load(REPORTS / 'train_only_thermal_palette.npy', allow_pickle=False)
    assert tuple(observation['palette'].shape) == (256, 3)
    assert np.array_equal(observation['palette'].numpy(), palette)
    assert 0 <= float(observation['palette'].min()) <= float(observation['palette'].max()) <= 1
    metadata = read(ROOT / 'dataset/dtg_prepared/HairDryerDark/transforms_train.json')
    rigs = [int('_right_' in item['file_path']) for item in metadata['frames']]
    assert observation['rigs'] == rigs and len(rigs) == 736 and set(rigs) == {0, 1}
    observation_record = dict(affines_shape=list(observation['affines'].shape),
        affines_dtype=str(observation['affines'].dtype), affines_sha256=tensor_sha(observation['affines']),
        palette_shape=list(observation['palette'].shape), palette_dtype=str(observation['palette'].dtype),
        palette_tensor_sha256=tensor_sha(observation['palette']), palette_matches_frozen_file=True,
        rig_count=len(rigs), rigs_match_training_metadata=True,
        rigs_sha256=hashlib.sha256(np.asarray(rigs, dtype='<i4').tobytes()).hexdigest())
    assert signature(path) == before, 'Checkpoint changed during full inspection'
    record = dict(completed_steps=expected_step, mode='private_opacity', seed=0,
        checkpoint_path=str(path.relative_to(ROOT)), checkpoint_sha256=digest, checkpoint_bytes=before[0],
        checkpoint_unchanged_during_audit=True, gaussians=count, optimizer_steps=steps,
        parameter_shapes=shapes, serialized_optimizer_parameter_mapping=mapping,
        serialized_optimizer_parameter_mapping_valid=True, optimizer_moment_shapes_valid=True,
        all_checkpoint_tensors_finite=True, finite_cpu_tensor_count=tensor_count,
        extent=checkpoint['extent'], position_unit=float(deformation['position_unit']),
        absolute_warmup_until=1000, active_sh_degree=values[0], observation=observation_record,
        rng_keys=sorted(rng), python_numpy_cpu_rng_restore_valid=True,
        cuda_rng_buffer_count=1, cuda_rng_buffer_dtype='torch.uint8', cuda_rng_buffer_present=True,
        cuda_rng_restore_attempted=False, tensor_load_location='cpu')
    del checkpoint
    gc.collect()
    return record


def source_record():
    return {str(path.relative_to(ROOT)): sha(path) for path in [Path(__file__), ROOT / 'deployment/recover_round9_shared.py']}


def preflight():
    assert not PREFLIGHT.exists(), 'Preserve existing preflight'
    current, smoke_protocol = verify_protocols()
    smoke = private_checkpoint(SMOKE / 'canonical.pt', 1200, smoke_protocol)
    expected = expected_trace(current['training_indices'], 2000, 120000)
    assert len(expected) == 118000 and hashlib.sha256(expected.tobytes()).hexdigest() == FULL_TRACE_SHA256
    record = dict(checks_passed=True, phase='preflight', private_smoke=smoke,
        required_endpoint_step=30000, required_active_optimizer_delta=28800,
        required_private_thermal_opacity_step=29500, required_original_rgb_optimizer_step=30000,
        protocol_sha256=sha(RUN / 'protocol.json'), smoke_protocol_sha256=sha(SMOKE / 'protocol.json'),
        source_manifest_entries=11, source_manifest_unchanged=True, source_sha256=source_record(),
        frozen_state_reference='Accepted private-opacity 1200-step smoke; inactive parameters must remain without Adam state.',
        endpoint_checkpoint_loaded=False, cuda_initialized=False, training_parameters_modified=False)
    assert not torch.cuda.is_initialized()
    write(PREFLIGHT, record)
    print({'checks_passed': True, 'phase': 'preflight', 'output': str(PREFLIGHT),
           'active_optimizer_states': sum(v is not None for v in smoke['optimizer_steps'].values()),
           'private_opacity_smoke_step': smoke['optimizer_steps']['thermal_opacity/thermal_opacity']})


def endpoint():
    assert not OUT.exists(), 'Preserve an existing endpoint audit'
    pre = read(PREFLIGHT)
    assert pre['checks_passed'] and pre['source_sha256'] == source_record()
    complete_path = RUN / 'complete.json'
    complete_before = signature(complete_path)
    complete_hash = sha(complete_path)
    assert read(complete_path)['completed_steps'] == 30000, 'Wait for the completed endpoint'
    current, smoke_protocol = verify_protocols()
    assert sha(RUN / 'protocol.json') == pre['protocol_sha256']
    assert sha(SMOKE / 'protocol.json') == pre['smoke_protocol_sha256']
    smoke = private_checkpoint(SMOKE / 'canonical.pt', 1200, smoke_protocol)
    assert smoke == pre['private_smoke'], 'Accepted private smoke or its audit interpretation changed'
    final = private_checkpoint(RUN / 'canonical.pt', 30000, current)
    assert final['serialized_optimizer_parameter_mapping'] == smoke['serialized_optimizer_parameter_mapping']
    assert final['optimizer_steps'].keys() == smoke['optimizer_steps'].keys()
    assert final['observation'] == smoke['observation']
    assert final['extent'] == smoke['extent']
    deltas = {}
    for name, step in smoke['optimizer_steps'].items():
        before_shape, after_shape = smoke['parameter_shapes'][name], final['parameter_shapes'][name]
        if name.startswith('deformation/') or name.startswith('offsets/'):
            assert before_shape == after_shape, name
        else:
            assert before_shape[1:] == after_shape[1:] and after_shape[0] == final['gaussians'], name
        actual_step = final['optimizer_steps'][name]
        if step is None:
            assert actual_step is None, name
            deltas[name] = None
        else:
            assert actual_step is not None and actual_step - step == 28800, (name, step, actual_step)
            deltas[name] = actual_step - step
    sampling_path = RUN / 'sampling_audit.json'
    sampling = read(sampling_path)
    expected = expected_trace(current['training_indices'], 2000, 120000)
    assert sampling['start_position'] == 2000 and sampling['end_position'] == 120000 and sampling['draws'] == 118000
    assert sampling['trace_sha256'] == hashlib.sha256(expected.tobytes()).hexdigest() == FULL_TRACE_SHA256
    assert sampling['first_16'] == expected[:16].tolist() and sampling['last_16'] == expected[-16:].tolist()
    assert signature(complete_path) == complete_before and sha(complete_path) == complete_hash
    assert sha(RUN / 'canonical.pt') == final['checkpoint_sha256']
    assert not torch.cuda.is_initialized()
    record = dict(checks_passed=True, phase='endpoint', completed_steps=30000,
        checkpoint_audit=final, optimizer_step_deltas_from_private_smoke1200=deltas,
        accepted_smoke_checkpoint_sha256=smoke['checkpoint_sha256'], observation_buffers_exactly_match_smoke=True,
        sampling=sampling, expected_trace_sha256=FULL_TRACE_SHA256,
        reported_actual_sampling_digest_and_first_last_match_expected=True,
        canonical_checkpoint_contains_actual_sampler_trace=False,
        full_actual_trace_available=False, actual_trace_verified_elementwise=False,
        sampling_scope='The training driver reports the hash/length/first-last of its actual 118000 draws. These match deterministic replay. Neither canonical checkpoint nor sampling JSON stores the full observed sequence, so elementwise actual-sequence verification is not claimed.',
        complete_sha256=complete_hash, sampling_audit_sha256=sha(sampling_path),
        protocol_sha256=sha(RUN / 'protocol.json'), source_manifest_entries=11,
        source_manifest_unchanged=True, source_sha256=source_record(),
        cuda_initialized=False, training_parameters_modified=False, official_test_used=False,
        scope='CPU serialization, private-mode state continuity from accepted smoke, frozen observation buffers and reported sampling digest checks; no image rendering or quality conclusion.')
    write(OUT, record)
    print({'checks_passed': True, 'phase': 'endpoint', 'output': str(OUT), 'completed_steps': 30000,
           'gaussians': final['gaussians'], 'thermal_opacity_adam_step': final['optimizer_steps']['thermal_opacity/thermal_opacity']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['preflight', 'endpoint'])
    arguments = parser.parse_args()
    torch.set_num_threads(2)
    assert not torch.cuda.is_initialized()
    {'preflight': preflight, 'endpoint': endpoint}[arguments.action]()
