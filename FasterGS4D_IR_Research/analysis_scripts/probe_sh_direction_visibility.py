"""Bounded SH0 native visibility diagnostic: three fixtures, one captured scene.

No images are saved/evaluated, no backward/update is called, and the captured
partial batch is never restored as a trainer or resumable state.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT.parent / 'FasterGS4D_IR/.conda/nerficg/python.exe'
NATIVE = PYTHON.parent / 'Lib/site-packages/FasterGS4DCudaBackend/_C.cp311-win_amd64.pyd'
NATIVE_SHA = 'a6f3241896769cee804dcdcac7b87c08a7cd75f1e2410fd389e28ef8263ff042'
PLAN = ROOT / 'reports/SH_DIRECTION_VISIBILITY_PLAN.md'
CAPTURE_RESULT = ROOT / 'reports/sh_direction_failure_capture_attempt1/result.json'
CAPTURE = CAPTURE_RESULT.parent / 'failed_call.pt'
CAPTURE_SHA = '55deb862078d04e80082300f9838d5918caac4b216960d5aa7656253a4eb30b5'
FORMAL_NAME = 'val_sh_raw_bridge_rgb_s0'
PARAMETERS = ('spatial_means', 'temporal_means', 'spatial_scales', 'temporal_scales',
              'left', 'right', 'raw_opacities', 'sh0', 'shrest')
GROUPS = ('spatial_means', 'temporal_means', 'sh_coefficients_0', 'sh_coefficients_rest',
          'opacities', 'spatial_scales', 'temporal_scales', 'left_isoclinic_rotations',
          'right_isoclinic_rotations')


def require(value, message):
    if not bool(value):
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def utc():
    return datetime.now(timezone.utc).isoformat()


def layout(n):
    """Exact fixed prefix of PrimitiveBuffers::from_blob, aligned base required."""
    require(type(n) is int and n > 0, 'Positive integer primitive count required')
    fields = (('depth_keys_current', 4*n), ('depth_keys_alternate', 4*n),
              ('primitive_indices_current', 4*n), ('primitive_indices_alternate', 4*n),
              ('n_touched_tiles', 4*n), ('offset', 4*n), ('screen_bounds', 8*n),
              ('cov3d', 24*n), ('mean3d', 12*n))
    result, cursor = {}, 0
    for name, size in fields:
        cursor = (cursor + 127) & ~127
        result[name] = {'offset': cursor, 'bytes': size}
        cursor += size
    return result


def self_test():
    require('torch' not in sys.modules, 'Layout self-test must not import Torch')
    for n in (1, 2, 33, 54325):
        fields = layout(n)
        expected = 4 * ((4*n + 127) // 128 * 128)
        require(fields['n_touched_tiles']['offset'] == expected, 'Fifth uint array offset differs')
        blob = bytearray(fields['mean3d']['offset'] + fields['mean3d']['bytes'])
        offset = fields['n_touched_tiles']['offset']
        struct.pack_into('<I', blob, offset, 7)
        struct.pack_into('<I', blob, offset + 4*(n-1), 11)
        values = struct.unpack_from('<' + 'I'*n, blob, offset)
        require(values[-1] == 11 and (n == 1 or values[0] == 7), 'Uint indexing differs')
        require(all(item['offset'] % 128 == 0 for item in fields.values()), 'Unaligned field')
    return {'complete': True, 'counts': [1, 2, 33, 54325], 'torch_imported': False,
            'scope': 'CPU synthetic layout arithmetic only; not native GPU validation'}


def prepare(out, registration):
    require('torch' not in sys.modules, 'Preparation must not import Torch')
    capture_result = read(CAPTURE_RESULT)
    require(capture_result['status'] == 'captured_expected_failure'
            and capture_result['frozen_binding_unchanged'] is True, 'Captured failure provenance differs')
    require(sha(CAPTURE) == CAPTURE_SHA
            and capture_result['capture']['snapshot']['sha256'] == CAPTURE_SHA, 'Capture hash differs')
    require(sha(NATIVE) == NATIVE_SHA, 'Native binary differs')
    binding = registration.validate_launch(FORMAL_NAME)
    out.mkdir()
    metadata = {'schema': 'sh_direction_visibility.metadata.v1', 'created_utc': utc(),
                'worker_sha256': sha(__file__), 'plan_sha256': sha(PLAN), 'formal_binding': binding,
                'capture': str(CAPTURE), 'capture_sha256': CAPTURE_SHA,
                'capture_result': str(CAPTURE_RESULT), 'capture_result_sha256': sha(CAPTURE_RESULT),
                'native': str(NATIVE), 'native_sha256': NATIVE_SHA,
                'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                'fixture_calls': 3, 'real_calls': 1, 'maximum_forward_calls': 4,
                'layout_cpu_check': self_test(),
                'scope': 'SH0 preprocessing visibility only; no original SH4 image equivalence claim'}
    write(out / 'metadata.json', metadata)
    print(json.dumps({'metadata': str(out / 'metadata.json'), 'sha256': sha(out / 'metadata.json')}))


def tensor_hash(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def input_hashes(inputs):
    return {name: tensor_hash(value) for name, value in inputs.items()}


def read_tiles(torch, buffers, n):
    require(buffers.dtype == torch.uint8 and buffers.ndim == 1 and buffers.is_contiguous(), 'Unexpected native byte buffer')
    require(buffers.data_ptr() % 128 == 0, 'Primitive buffer base is not 128-byte aligned')
    fields = layout(n)
    require(buffers.numel() >= fields['mean3d']['offset'] + fields['mean3d']['bytes'], 'Primitive buffer too short')
    item = fields['n_touched_tiles']
    # Tile counts are uint32. Current image grids are far below INT32_MAX.
    tiles = buffers.narrow(0, item['offset'], item['bytes']).view(torch.int32).cpu().to(torch.int64)
    require((tiles >= 0).all(), 'Negative/signed-overflow tile count')
    return tiles, fields


def read_defined_mean(torch, buffers, fields, n, index, tiles):
    if int(tiles[index]) == 0:
        return {'read': False, 'reason': 'zero tiles does not certify pre-time/depth cache write; no cache value read'}
    item = fields['mean3d']
    view = buffers.narrow(0, item['offset'], item['bytes']).view(torch.float32)
    values = torch.stack((view[index], view[n+index], view[2*n+index])).cpu()
    require(torch.isfinite(values).all(), 'Defined native mean3d is nonfinite')
    return {'read': True, 'defined_by': 'n_touched_tiles > 0 implies preprocessing cache was written',
            'value': values.tolist()}


def forward_once(torch, native, inputs, settings, label, result):
    require(result['forward_calls_attempted'] < 4, 'Forward call bound exhausted')
    n = inputs['spatial_means'].shape[0]
    before = input_hashes(inputs)
    result['forward_calls_attempted'] += 1
    # Exactly one original backend call. Original full rest is retained, active SH is 1.
    returned = native.forward(*[inputs[key] for key in PARAMETERS], inputs['w2c'],
                              inputs['camera_position'], inputs['background'], 1,
                              *[settings[key] for key in ('width', 'height', 'focal_x', 'focal_y',
                                                          'center_x', 'center_y', 'near_plane', 'far_plane')],
                              settings['timestamp'])
    torch.cuda.synchronize()
    require(len(returned) == 8, 'Unexpected native forward ABI')
    _, buffers, _, _, _, instances, buckets, selector = returned
    tiles, fields = read_tiles(torch, buffers, n)
    maximum_tiles = ((settings['width'] + 15)//16) * ((settings['height'] + 15)//16)
    require((tiles <= maximum_tiles).all(), 'Tile count exceeds image grid')
    require(int(tiles.sum()) == int(instances), 'Sum tile counts differs from native n_instances')
    require(input_hashes(inputs) == before, 'Native forward modified input bytes')
    row = {'label': label, 'n': n, 'active_sh_bases': 1, 'full_rest_bases': inputs['shrest'].shape[1],
           'buffer_base_mod128': buffers.data_ptr() % 128, 'buffer_bytes': buffers.numel(),
           'fixed_prefix_layout': fields, 'n_instances': int(instances), 'n_buckets': int(buckets),
           'instance_selector': int(selector), 'sum_n_touched_tiles': int(tiles.sum()),
           'preprocess_active_count': int((tiles > 0).sum()), 'inputs_sha256': before,
           'inputs_unchanged': True}
    result['calls'].append(row)
    # Do not save, inspect or measure the image. The returned buffers are only used below.
    return tiles, buffers, fields, row, returned


def fixture(torch, kind):
    means = [[0., 0., 3.]] if kind == 'projectable' else [[0., 0., 3.], [0., 0., 3. if kind == 'opacity_culled' else .1]]
    n = len(means)
    make = lambda value: torch.tensor(value, dtype=torch.float32, device='cuda').contiguous()
    inputs = {'spatial_means': make(means), 'temporal_means': make([[0.]]*n),
              'spatial_scales': make([[math.log(.1)]*3]*n), 'temporal_scales': make([[0.]]*n),
              'left': make([[1., 0., 0., 0.]]*n), 'right': make([[1., 0., 0., 0.]]*n),
              'raw_opacities': make([[0.]] if n == 1 else [[0.], [-30. if kind == 'opacity_culled' else 0.]]),
              'sh0': make([[[0., 0., 0.]]]*n), 'shrest': torch.zeros((n, 15, 3), dtype=torch.float32, device='cuda'),
              'w2c': torch.eye(4, dtype=torch.float32, device='cuda'), 'camera_position': make([0., 0., 0.]),
              'background': make([0., 0., 0.])}
    settings = {'width': 64, 'height': 48, 'focal_x': 32., 'focal_y': 32.,
                'center_x': 32., 'center_y': 24., 'near_plane': .2, 'far_plane': 100., 'timestamp': 0.}
    return inputs, settings


def summary_tensor(torch, value, index, n):
    if value is None:
        return {'none': True}
    require(isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == n, 'Unexpected row state shape')
    row = value[index]
    return {'none': False, 'shape': list(row.shape), 'finite': bool(torch.isfinite(row).all()),
            'all_zero': bool((row == 0).all()), 'sha256': tensor_hash(row)}


def conditional_center64(torch, inputs, index, timestamp):
    # Independent CPU float64 arithmetic; not native/FMA culling or a geometry oracle.
    left, right = inputs['left'][index].double(), inputs['right'][index].double()
    left, right = left / torch.linalg.vector_norm(left), right / torch.linalg.vector_norm(right)
    a, b, c, d = left.unbind(); p, q, r, s = right.unbind()
    rotation = torch.stack((
        torch.stack((a*p-b*q-c*r-d*s, -a*q-b*p+c*s-d*r, -a*r-b*s-c*p+d*q, -a*s+b*r-c*q-d*p)),
        torch.stack((a*q+b*p+c*s-d*r, a*p-b*q+c*r+d*s, a*s-b*r-c*q-d*p, -a*r-b*s+c*p-d*q)),
        torch.stack((a*r-b*s+c*p+d*q, -a*s-b*r-c*q+d*p, a*p+b*q-c*r+d*s, a*q-b*p-c*s-d*r)),
        torch.stack((a*s+b*r-c*q+d*p, a*r-b*s-c*p-d*q, -a*q+b*p-c*s-d*r, a*p+b*q+c*r-d*s))))
    scales = torch.cat((inputs['spatial_scales'][index], inputs['temporal_scales'][index])).double()
    covariance = (rotation * torch.exp(2*scales)[None, :]) @ rotation.T
    center = inputs['spatial_means'][index].double() + covariance[:3, 3] / covariance[3, 3] * (timestamp-inputs['temporal_means'][index].double())
    finite = bool(torch.isfinite(center).all() and torch.isfinite(covariance).all())
    return {'finite': finite, 'center': center.tolist() if finite else None,
            'temporal_variance': float(covariance[3, 3]) if finite else None,
            'scope': 'CPU float64 auxiliary only; cannot decide native culling'}


def run(metadata_path, metadata_sha, out, registration):
    require(sha(metadata_path) == metadata_sha, 'Metadata digest differs')
    metadata = read(metadata_path)
    def verify():
        require(metadata['worker_sha256'] == sha(__file__) and metadata['plan_sha256'] == sha(PLAN), 'Diagnostic source changed')
        require(sha(CAPTURE) == CAPTURE_SHA == metadata['capture_sha256']
                and sha(CAPTURE_RESULT) == metadata['capture_result_sha256'], 'Captured inputs changed')
        require(sha(NATIVE) == NATIVE_SHA and registration.validate_launch(FORMAL_NAME) == metadata['formal_binding'], 'Frozen native/source binding changed')
    verify()
    out.mkdir()
    result = {'schema': 'sh_direction_visibility.result.v1', 'pid': os.getpid(), 'started_utc': utc(),
              'metadata': str(metadata_path), 'metadata_sha256': metadata_sha, 'complete': False,
              'forward_calls_attempted': 0, 'calls': [], 'quality_evaluated': False,
              'backward_calls': 0, 'optimizer_updates': 0, 'resumable_state': False,
              'original_sh4_image_equivalence_claimed': False}
    dll = os.add_dll_directory(str(PYTHON.parent / 'Library/bin')) if os.name == 'nt' else None
    try:
        import torch
        torch.set_num_threads(2)
        torch.set_num_interop_threads(2)
        from FasterGS4DCudaBackend import _C
        require(Path(_C.__file__).resolve() == NATIVE.resolve() and sha(_C.__file__) == NATIVE_SHA, 'Actually loaded backend differs')
        result['loaded_runtime'] = {'python': str(Path(sys.executable).resolve()), 'torch_version': torch.__version__,
                                    'torch_cuda_version': torch.version.cuda, 'native_path': str(Path(_C.__file__).resolve()), 'native_sha256': sha(_C.__file__)}
        snapshot = torch.load(CAPTURE, map_location='cpu', weights_only=False)
        require(snapshot['schema'] == 'sh_direction_failure.capture.v1' and snapshot['mode'] == 'raw'
                and snapshot['active_bases'] == 4 and snapshot['iteration'] == 1114 and snapshot['rgb_slot'] == 2
                and snapshot['frame_idx'] == 208, 'Captured call identity differs')
        cpu = snapshot['operator_tensors']
        n = cpu['spatial_means'].shape[0]
        require(n == 54325 and all(cpu[key].device.type == 'cpu' and cpu[key].dtype == torch.float32 for key in PARAMETERS), 'Captured parameter shape/dtype differs')
        bad = torch.nonzero(~torch.isfinite(cpu['norm'].reshape(-1)) | (cpu['norm'].reshape(-1) <= 0)).flatten().tolist()
        require(bad == [7383] and torch.equal(cpu['spatial_means'][7383], cpu['camera_position'])
                and bool((cpu['vector'][7383] == 0).all()), 'Captured exact-zero identity differs')
        require(set(snapshot['optimizer_states']) == set(GROUPS) and set(snapshot['partial_parameter_gradients']) == set(GROUPS), 'Captured optimizer groups differ')
        result['bad_rows'] = []
        for index in bad:
            groups = {}
            for name in GROUPS:
                state = snapshot['optimizer_states'][name]
                groups[name] = {'step': state.get('step'),
                                'partial_gradient': summary_tensor(torch, snapshot['partial_parameter_gradients'][name], index, n),
                                'm': summary_tensor(torch, state.get('exp_avg'), index, n),
                                'v': summary_tensor(torch, state.get('exp_avg_sq'), index, n)}
            result['bad_rows'].append({'index': index, 'parameters': {key: cpu[key][index].tolist() for key in PARAMETERS},
                                       'camera_position': cpu['camera_position'].tolist(), 'timestamp': snapshot['timestamp'],
                                       'cpu_float64_conditional': conditional_center64(torch, cpu, index, snapshot['timestamp']),
                                       'partial_optimizer_state': groups,
                                       'history_limit': 'zero current gradient/m/v does not prove no contribution over the training history'})
        torch.cuda.set_device(0)
        rng_cpu = torch.get_rng_state().clone()
        rng_cuda = torch.cuda.get_rng_state().clone()
        with torch.no_grad():
            for label in ('projectable', 'opacity_culled', 'behind_near_culled'):
                inputs, settings = fixture(torch, label)
                tiles, buffers, fields, row, returned = forward_once(torch, _C, inputs, settings, label, result)
                require(int(tiles[0]) > 0, 'Fixture positive anchor did not survive preprocessing')
                if label != 'projectable':
                    require(int(tiles[1]) == 0, 'Fixture target was not culled')
                row['all_n_touched_tiles'] = tiles.tolist()
                row['positive_anchor_mean3d'] = read_defined_mean(torch, buffers, fields, len(tiles), 0, tiles)
                require(row['positive_anchor_mean3d']['value'] == [0., 0., 3.], 'Defined native mean3d parser failed')
                row['fixture_passed'] = True
                del returned, buffers, inputs
            inputs = {key: cpu[key].detach().to(device='cuda', dtype=torch.float32).contiguous() for key in PARAMETERS}
            inputs.update({key: cpu[key].detach().to(device='cuda', dtype=torch.float32).contiguous()
                           for key in ('w2c', 'camera_position', 'background')})
            settings = dict(snapshot['camera'], timestamp=snapshot['timestamp'])
            tiles, buffers, fields, row, returned = forward_once(torch, _C, inputs, settings, 'captured_scene', result)
            for bad_row in result['bad_rows']:
                index = bad_row['index']
                bad_row['native_n_touched_tiles'] = int(tiles[index])
                bad_row['native_preprocess_active'] = bool(tiles[index] > 0)
                bad_row['native_mean3d_cache'] = read_defined_mean(torch, buffers, fields, n, index, tiles)
            artifact = out / 'native_preprocess_tiles.pt'
            with artifact.open('xb') as stream:
                torch.save({'schema': 'sh_direction_visibility.tiles.v1', 'capture_sha256': CAPTURE_SHA,
                            'row_order': 'original captured primitive indices', 'n_touched_tiles': tiles,
                            'preprocess_active_mask': tiles > 0, 'n_instances': row['n_instances']}, stream)
            result['tile_artifact'] = {'path': str(artifact), 'sha256': sha(artifact), 'bytes': artifact.stat().st_size}
            del returned, buffers, inputs
        require(torch.equal(rng_cpu, torch.get_rng_state()) and torch.equal(rng_cuda, torch.cuda.get_rng_state()), 'Diagnostic changed RNG state')
        require(result['forward_calls_attempted'] == 4 and len(result['calls']) == 4, 'Fixed call matrix incomplete')
        result.update(complete=True, rng_unchanged=True, status='completed_fixed_visibility_diagnostic')
    except BaseException as error:
        result.update(status='failed', error={'type': type(error).__name__, 'message': str(error)}, traceback=traceback.format_exc())
        raise
    finally:
        result['finished_utc'] = utc()
        try:
            verify()
            result['frozen_inputs_unchanged'] = True
        except BaseException:
            result['complete'] = False
            result['status'] = 'failed_input_verification'
            result['frozen_inputs_unchanged'] = False
            result['verification_error'] = traceback.format_exc()
            raise
        finally:
            write(out / 'result.json', result)
            if dll is not None:
                dll.close()
            print(json.dumps({'result': str(out / 'result.json'), 'complete': result['complete'], 'sha256': sha(out / 'result.json')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run', 'self-test'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--metadata', type=Path)
    parser.add_argument('--metadata-sha256')
    args = parser.parse_args()
    require(Path(sys.executable).resolve() == PYTHON.resolve(), 'Use registered Python')
    os.chdir(ROOT)
    if args.action == 'self-test':
        print(json.dumps(self_test()))
        return
    require(args.out is not None, 'Fresh reports output directory required')
    out = args.out.resolve()
    require(out.parent == ROOT / 'reports' and not out.exists(), 'Fresh direct reports directory required')
    sys.path[:0] = [str(ROOT / 'deployment'), str(ROOT)]
    import prepare_sh_training as registration
    if args.action == 'prepare':
        require(args.metadata is None and args.metadata_sha256 is None, 'Preparation takes no metadata')
        prepare(out, registration)
    else:
        require(args.metadata is not None and args.metadata_sha256 is not None, 'Bound metadata required')
        run(args.metadata.resolve(), args.metadata_sha256, out, registration)


if __name__ == '__main__':
    main()
