"""Read-only IR repeatability diagnosis after the preserved external-opacity gate failure."""
import argparse
import gc
import hashlib
import json
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import probe_shared_feature_private_opacity as probe
from probe_shared_feature_private_opacity import (
    ROOT, REPORTS, SOURCE, ExternalOpacity, complete_snapshot, original_capture,
    metric_row, metric_summary, sha, digest, read, write, image_record,
    rng_state, Datasets, Framework, load_targets, spectral,
)
from Methods.FasterGS4D.FasterGS4DCudaBackend import diff_rasterize as backend_native

SMOKE = REPORTS / 'ir_shared_feature_private_opacity_smoke_20261106'
OUT = REPORTS / 'ir_shared_opacity_ir_repeatability_20261106'
DRIVER_SHA = '3e4fde8585e701a757512d66798c9fbffc533c7f79ed1e592d62dae5285476a4'
REPEATS = 3


def rel(path):
    return str(path.relative_to(ROOT)).replace('\\', '/')


def verify_files(manifest):
    for path, expected in manifest.items():
        assert sha(ROOT / path) == expected, path


def prepare():
    assert not torch.cuda.is_initialized()
    assert not OUT.exists(), 'Preserve previous audit artifacts'
    protocol = read(SMOKE / 'protocol.json')
    failure = read(SMOKE / 'strict_equivalence_failure.json')
    equality = read(SMOKE / 'initial_equivalence.json')
    assert failure['optimizer_steps'] == 0 and not equality['strict_bitwise_equal']
    assert failure['checkpoint_source_data_native_files_unchanged']
    assert len(equality['changed_frames']) == 185 and equality['images'] == 640
    assert equality['changed_frames'] == failure['changed_frames']
    assert equality['native_calls_with_all_arguments_compared'] == 1280
    assert equality['native_arguments_bitwise_equal'] and equality['common_input_decoder_observation_bitwise_equal']
    assert not (SMOKE / 'complete.json').exists() and not (SMOKE / 'training.jsonl').exists()
    assert sha(ROOT / 'deployment/probe_shared_feature_private_opacity.py') == DRIVER_SHA
    assert sha(SOURCE / 'prefix.train') == protocol['checkpoint_sha256'] == probe.CHECKPOINT_SHA
    assert protocol['fit_indices'] + protocol['check_indices'] == [r['frame'] for r in equality['frame_rows']]
    sources = {rel(ROOT / name): value for name, value in protocol['source_sha256'].items()}
    sources[rel(Path(__file__))] = sha(Path(__file__))
    sources[rel(ROOT / 'src/Framework.py')] = sha(ROOT / 'src/Framework.py')
    sources[rel(ROOT / 'src/Methods/FasterGS4D/Trainer.py')] = sha(ROOT / 'src/Methods/FasterGS4D/Trainer.py')
    old_files = {rel(path): sha(path) for path in SMOKE.iterdir() if path.is_file()}
    input_files = {}
    for files in protocol['input_file_sha256'].values():
        input_files.update({rel(ROOT / name): value for name, value in files.items()})
    import FasterGS4DCudaBackend._C as native
    assert sha(Path(native.__file__)) == protocol['native_binary_sha256']
    inputs = dict(**input_files, **old_files)
    inputs[rel(SOURCE / 'prefix.train')] = protocol['checkpoint_sha256']
    inputs[rel(Path(native.__file__))] = protocol['native_binary_sha256']
    verify_files(sources); verify_files(inputs)
    assert not torch.cuda.is_initialized()
    OUT.mkdir()
    plan = dict(status='fixed_before_audit_execution', created_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256=sources, input_sha256=inputs,
        old_smoke_protocol_sha256=sha(SMOKE / 'protocol.json'),
        original_strict_failure_preserved=True, original_driver_sha256=DRIVER_SHA,
        original_checkpoint_sha256=protocol['checkpoint_sha256'], native_binary_sha256=protocol['native_binary_sha256'],
        fit_indices=protocol['fit_indices'], check_indices=protocol['check_indices'],
        frame_order=protocol['fit_indices'] + protocol['check_indices'],
        native_replay_frame_order=equality['changed_frames'],
        end_to_end_repeats_per_path=REPEATS, path_order=['original', 'external_delta0'],
        execution_order='Frame outer loop, then repeat 0/1/2, original then external each repeat.',
        original_native_arguments_compared_to_external=True,
        native_input_layout_fields=['shape', 'dtype', 'device', 'stride', 'storage_offset', 'requires_grad', 'is_contiguous'],
        pointer_difference_between_paths_is_not_a_failure=True,
        native_replay_additional_repeats=REPEATS,
        native_replay_rule='Capture the original two native keyword dictionaries once per old changed frame; retain all tensor objects and settings. Capture is reference 0, followed by three additional calls of each pass with the identical objects. GPU clones verify input values after every pass; object/storage/layout identities are also checked.',
        references='End-to-end: first original and first external image per frame; both path-own and common first-original differences. Fixed-native: original capture latent and its decoder output. Save references for the fixed 185 old changed frames only, NPZ local with hashes.',
        metrics='Continuous RGB PSNR/MAE/MSE/SSIM on the unchanged 200x136 IR crop; rounded uint8 hashes/differences are additional diagnostics.',
        no_acceptance_tolerance=True, no_optimizer_or_gradient_test=True, optimizer_steps=0,
        no_training_or_backend_change=True, official_test_used=False, main_validation_used=False,
        checkpoint_loads=1, minimum_free_vram_mib=6369,
        mechanism_scope='Repeated fixed-weight/input observations only. Do not infer depth ordering, atomic operations or accept the previous strict failure from a finite range.',
        runtime_expected=protocol['runtime'])
    write(OUT / 'protocol.json', plan)
    print(json.dumps(dict(prepared=True, protocol=str(OUT / 'protocol.json'),
        protocol_sha256=sha(OUT / 'protocol.json'), source_sha256=sha(Path(__file__)),
        end_to_end_frames=640, repeats=3, native_frames=185, cuda_initialized=False)))


def tensor_metadata(value, identity=False):
    result = dict(shape=list(value.shape), dtype=str(value.dtype), device=str(value.device),
        stride=list(value.stride()), storage_offset=value.storage_offset(),
        requires_grad=value.requires_grad, is_contiguous=value.is_contiguous())
    if identity:
        result.update(object_id=id(value), data_ptr=value.data_ptr())
    return result


def structure(value, identity=False):
    if torch.is_tensor(value):
        return tensor_metadata(value, identity)
    if isinstance(value, dict):
        result = {k: structure(v, identity) for k, v in value.items()}
        return dict(type='dict', values=result, object_id=id(value)) if identity else result
    if isinstance(value, (tuple, list)):
        result = dict(type=type(value).__module__ + '.' + type(value).__qualname__,
                      values=[structure(v, identity) for v in value])
        if identity:
            result['object_id'] = id(value)
        return result
    return dict(type=type(value).__name__, value=value)


def tensors_in(value, path='args'):
    if torch.is_tensor(value):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from tensors_in(item, path + '/' + str(key))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from tensors_in(item, path + '/' + str(index))


class FixedInputs:
    def __init__(self, arguments):
        self.arguments = arguments
        self.identity = structure(arguments, identity=True)
        self.entries = list(tensors_in(arguments))
        references = {}
        self.clones = []
        for path, value in self.entries:
            key = (value.data_ptr(), tuple(value.shape), tuple(value.stride()), value.storage_offset(), value.dtype)
            if key not in references:
                references[key] = value.detach().clone()
            self.clones.append((path, value, references[key], value._version))
        self.unique_reference_bytes = sum(t.numel()*t.element_size() for t in references.values())

    def check(self):
        assert structure(self.arguments, identity=True) == self.identity, 'Native input identity or layout changed'
        for path, value, reference, version in self.clones:
            assert value._version == version
            assert torch.equal(value.contiguous().view(torch.uint8), reference.contiguous().view(torch.uint8)), path


def array(value):
    return value.detach().cpu().contiguous().numpy().copy()


def float_record(value, reference):
    delta = np.abs(value-reference)
    return dict(float_sha256=hashlib.sha256(value.tobytes()).hexdigest(),
        reference_float_sha256=hashlib.sha256(reference.tobytes()).hexdigest(),
        strict_bitwise_equal=value.tobytes() == reference.tobytes(),
        changed_float_values=int(np.count_nonzero(value != reference)),
        maximum_float_difference=float(delta.max()), mean_float_difference=float(delta.mean()))


def picture_record(value, reference):
    record = image_record(value, reference)
    record['strict_bitwise_equal'] = value.tobytes() == reference.tobytes()
    return record


def runtime():
    return dict(torch=torch.__version__, cuda=torch.version.cuda, numpy=np.__version__, gpu=torch.cuda.get_device_name(),
        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        default_dtype=str(torch.get_default_dtype()), deterministic_algorithms=torch.are_deterministic_algorithms_enabled())


def guards(trainer, field, frozen, rng, delta_hash, native_fn):
    assert complete_snapshot(trainer) == frozen
    assert digest(rng_state()) == rng
    assert digest(field.delta) == delta_hash and torch.count_nonzero(field.delta) == 0 and field.delta.grad is None
    field.assert_decoder_frozen()
    assert probe.diff_rasterize is spectral.diff_rasterize is backend_native is native_fn


@torch.no_grad()
def execute():
    plan = read(OUT / 'protocol.json')
    plan_sha = sha(OUT / 'protocol.json')
    assert not (OUT / 'result.json').exists(), 'Preserve an existing execution'
    verify_files(plan['source_sha256']); verify_files(plan['input_sha256'])
    free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).splitlines()[0])
    assert free >= plan['minimum_free_vram_mib']
    sys.argv = [sys.argv[0]]
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml', require_custom_config=True)
    torch.set_num_threads(2)
    assert runtime() == plan['runtime_expected']
    dataset = Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE, path=Framework.config.DATASET.PATH)
    views = {v.frame_idx: v for v in dataset.data['train']}
    targets = load_targets(dataset.dataset_path, 'dataset/dtg/HairDryerDark/thermal')
    trainer = torch.load(SOURCE / 'prefix.train', weights_only=False)
    before = complete_snapshot(trainer)
    assert digest(before) == read(SMOKE / 'protocol.json')['frozen_state_initial_sha256']
    assert before == read(SMOKE / 'frozen_state_before.json') and before['gradients_all_none']
    random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    rng_before = digest(rng_state())
    field = ExternalOpacity(trainer)
    delta_hash = digest(field.delta)
    native_fn = backend_native
    guards(trainer, field, before, rng_before, delta_hash, native_fn)
    write(OUT / 'frozen_state_before.json', before)
    result = dict(status='running', protocol_sha256=plan_sha, launch_free_vram_mib=free,
        source_sha256=sha(Path(__file__)), original_strict_failure_preserved=True,
        accepted_strict_mismatch=False, optimizer_steps=0, gradient_tests=0,
        native_function=dict(module=native_fn.__module__, qualname=native_fn.__qualname__, process_object_id=id(native_fn)),
        same_native_function_for_both_paths=True, runtime=runtime(), stages={})
    write(OUT / 'result.json', result)
    old_changed = set(plan['native_replay_frame_order'])
    references, rows, pairs, layouts = {}, [], [], {}
    old_rows = {r['frame']: r for r in read(SMOKE / 'initial_equivalence.json')['frame_rows']}
    historical = []
    started = time.monotonic()
    for position, frame in enumerate(plan['frame_order']):
        view = views[frame]
        target = targets[frame, :, 40:-40, 48:-48].to(field.delta)/255
        own_reference = {}
        observed_hashes = {'original': set(), 'external_delta0': set()}
        for repeat in range(REPEATS):
            original, arguments, original_latent = original_capture(trainer, view)
            assert probe.diff_rasterize is spectral.diff_rasterize is native_fn
            external_arguments = []

            def external_capture(**kwargs):
                external_arguments.append(kwargs)
                return native_fn(**kwargs)

            with patch.object(probe, 'diff_rasterize', side_effect=external_capture):
                external, *_ = field.render(view, expected_arguments=arguments)
            assert probe.diff_rasterize is spectral.diff_rasterize is native_fn
            assert len(arguments) == len(external_arguments) == 2
            layout_hashes = []
            for original_args, external_args in zip(arguments, external_arguments):
                original_layout, external_layout = structure(original_args), structure(external_args)
                assert original_layout == external_layout, f'Hidden native input layout differs on frame {frame}'
                layout_hash = digest(original_layout)
                layouts.setdefault(layout_hash, original_layout)
                layout_hashes.append(layout_hash)
            common, _ = field.observe(original_latent, view)
            images = {'original': original, 'external_delta0': external}
            cpu_images = {name: array(value) for name, value in images.items()}
            for name, value in images.items():
                cpu = cpu_images[name]
                if repeat == 0:
                    own_reference[name] = cpu.copy()
                    if frame in old_changed:
                        references[f'{name}_{frame}'] = cpu.copy()
                record = dict(frame=frame, repeat=repeat, path=name, metrics=metric_row(value, target, frame),
                    relative_to_own_first=picture_record(cpu, own_reference[name]),
                    relative_to_first_original=picture_record(cpu, own_reference['original']))
                rows.append(record)
                observed_hashes[name].add(record['relative_to_own_first']['float_sha256'])
            pair = dict(frame=frame, repeat=repeat, original_external=picture_record(cpu_images['external_delta0'], cpu_images['original']),
                common_native_decoder_observation=picture_record(array(common), cpu_images['original']),
                native_arguments_equal=True, original_external_layout_hashes=layout_hashes)
            pairs.append(pair)
            with (OUT / 'end_to_end.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(dict(pair=pair, rows=rows[-2:]))+'\n')
            del original, external, common, original_latent, arguments, external_arguments, images, cpu_images
        old = old_rows[frame]
        historical.append(dict(frame=frame, original_smoke_hash_seen=old['reference_float_sha256'] in observed_hashes['original'],
            external_smoke_hash_seen=old['float_sha256'] in observed_hashes['external_delta0'],
            old_strict_mismatch=not old['strict_bitwise_equal']))
        if (position+1) % 80 == 0:
            print(json.dumps(dict(stage='end_to_end', processed=position+1, frames=640, repeats=3)), flush=True)
    guards(trainer, field, before, rng_before, delta_hash, native_fn)
    write(OUT / 'frozen_state_after_end_to_end.json', complete_snapshot(trainer))
    write(OUT / 'native_input_layouts.json', layouts)
    write(OUT / 'historical_hash_observation.json', historical)
    aggregates = {}
    for name in ['original', 'external_delta0']:
        aggregates[name] = {}
        for repeat in range(REPEATS):
            selected = [r['metrics'] for r in rows if r['path'] == name and r['repeat'] == repeat]
            aggregates[name][str(repeat)] = {}
            for subset, ids in [('fit', plan['fit_indices']), ('check', plan['check_indices']), ('all640', plan['frame_order'])]:
                ids = set(ids)
                aggregate = metric_summary([r for r in selected if r['frame'] in ids])
                aggregates[name][str(repeat)][subset] = {k: v for k, v in aggregate.items() if k != 'frame_rows'}
    summary = {}
    for name in ['original', 'external_delta0']:
        selected = [r for r in rows if r['path'] == name and r['repeat'] > 0]
        summary[name] = dict(frames_with_any_within_path_float_variation=len({r['frame'] for r in selected if not r['relative_to_own_first']['strict_bitwise_equal']}),
            frames_with_any_within_path_rounded_variation=len({r['frame'] for r in selected if r['relative_to_own_first']['max_rounded_difference'] > 0}),
            maximum_within_path_float_difference=max(r['relative_to_own_first']['max_float_difference'] for r in selected),
            maximum_within_path_rounded_difference=max(r['relative_to_own_first']['max_rounded_difference'] for r in selected))
    result['stages']['end_to_end'] = dict(completed=True, frames=640, repeats_per_path=3, native_input_comparisons=3840,
        input_values_and_layouts_equal=True, common_input_decoder_all_equal=all(r['common_native_decoder_observation']['strict_bitwise_equal'] for r in pairs),
        cross_path_changed_frame_count=len({r['frame'] for r in pairs if not r['original_external']['strict_bitwise_equal']}),
        maximum_cross_path_float_difference=max(r['original_external']['max_float_difference'] for r in pairs),
        maximum_cross_path_rounded_difference=max(r['original_external']['max_rounded_difference'] for r in pairs),
        within_path_summary=summary, aggregate_metrics=aggregates,
        old_original_hash_unseen_frames=sum(not r['original_smoke_hash_seen'] for r in historical),
        old_external_hash_unseen_frames=sum(not r['external_smoke_hash_seen'] for r in historical),
        frozen_state_and_rng_unchanged=True)
    write(OUT / 'result.json', result)
    native_records, native_references = [], {}
    for position, frame in enumerate(plan['native_replay_frame_order']):
        view = views[frame]
        target = targets[frame, :, 40:-40, 48:-48].to(field.delta)/255
        original, arguments, captured = original_capture(trainer, view)
        assert spectral.diff_rasterize is probe.diff_rasterize is native_fn
        fixed = FixedInputs(arguments)
        capture_array = array(captured)
        reference_image, _ = field.observe(captured, view)
        reference_array = array(reference_image)
        native_references[f'latent_{frame}'] = capture_array.copy()
        native_references[f'image_{frame}'] = reference_array.copy()
        frame_record = dict(frame=frame, input_object_binding=fixed.identity,
            input_unique_clone_bytes=fixed.unique_reference_bytes,
            captured_float_sha256=hashlib.sha256(capture_array.tobytes()).hexdigest(),
            captured_decoder_vs_original=picture_record(reference_array, array(original)), repeats=[])
        for repeat in range(REPEATS):
            outputs = []
            for kwargs in arguments:
                assert spectral.diff_rasterize is probe.diff_rasterize is native_fn
                outputs.append(native_fn(**kwargs))
                fixed.check()
            latent = torch.cat(outputs, dim=0)
            image, _ = field.observe(latent, view)
            cpu = array(latent)
            frame_record['repeats'].append(dict(repeat=repeat, fixed_input_values_identity_layout_unchanged=True,
                latent=float_record(cpu, capture_array),
                passes=[float_record(cpu[start:start+3], capture_array[start:start+3]) for start in [0, 3]],
                ir_image=picture_record(array(image), reference_array), metrics=metric_row(image, target, frame)))
            del outputs, latent, image, cpu
        fixed.check()
        native_records.append(frame_record)
        with (OUT / 'fixed_native.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(frame_record)+'\n')
        del original, arguments, captured, fixed, reference_image, capture_array, reference_array
        if (position+1) % 25 == 0 or position+1 == 185:
            print(json.dumps(dict(stage='fixed_native', processed=position+1, frames=185, additional_repeats=3)), flush=True)
    guards(trainer, field, before, rng_before, delta_hash, native_fn)
    native_flat = [row for frame in native_records for row in frame['repeats']]
    native_varied = [frame for frame in native_records if any(not r['latent']['strict_bitwise_equal'] for r in frame['repeats'])]
    result['stages']['fixed_native'] = dict(completed=True, frames=185, additional_repeats=3,
        captured_plus_replay_observations_per_frame=4, inputs_same_objects_strides_values=True,
        frames_with_native_output_variation=[r['frame'] for r in native_varied],
        frames_with_decoded_float_variation=[r['frame'] for r in native_records if any(not x['ir_image']['strict_bitwise_equal'] for x in r['repeats'])],
        frames_with_decoded_rounded_variation=[r['frame'] for r in native_records if any(x['ir_image']['max_rounded_difference'] > 0 for x in r['repeats'])],
        maximum_latent_float_difference=max(r['latent']['maximum_float_difference'] for r in native_flat),
        maximum_decoded_float_difference=max(r['ir_image']['max_float_difference'] for r in native_flat),
        maximum_decoded_rounded_difference=max(r['ir_image']['max_rounded_difference'] for r in native_flat),
        frozen_state_and_rng_unchanged=True)
    write(OUT / 'frozen_state_after.json', complete_snapshot(trainer))
    for filename, values in [('end_to_end_reference_arrays.npz', references), ('native_reference_arrays.npz', native_references)]:
        np.savez_compressed(OUT / filename, **values)
    verify_files(plan['source_sha256']); verify_files(plan['input_sha256'])
    assert sha(OUT / 'protocol.json') == plan_sha
    guards(trainer, field, before, rng_before, delta_hash, native_fn)
    output_files = {p.name: dict(sha256=sha(p), bytes=p.stat().st_size) for p in OUT.iterdir()
                    if p.is_file() and p.name != 'result.json'}
    result.update(status='complete', checks_passed=True, completed_utc=datetime.now(timezone.utc).isoformat(),
        checks_passed_scope='Integrity controls and prescribed repetitions completed; numerical equality observations are reported separately and may be false. This does not accept the preserved strict failure.',
        original_model_optimizer_flags_sampler_rng_unchanged=True, external_delta_still_zero=True,
        input_source_data_native_files_unchanged=True, output_files=output_files,
        peak_allocated_vram_mib=torch.cuda.max_memory_allocated()/2**20, elapsed_seconds=time.monotonic()-started,
        diagnosis_scope='Fixed-weight and identical-native-input repeatability observations. No numerical acceptance threshold, no training, no proof of a particular native mechanism, and no acceptance of the previous strict failure.')
    write(OUT / 'result.json', result)
    print(json.dumps(dict(status='complete', output=str(OUT / 'result.json'),
        within_path_summary=summary, fixed_native_varying_frames=len(native_varied),
        maximum_fixed_native_decoded_float_difference=result['stages']['fixed_native']['maximum_decoded_float_difference'],
        accepted_strict_mismatch=False, optimizer_steps=0)), flush=True)
    Framework.teardown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    arguments = parser.parse_args()
    prepare() if arguments.prepare else execute()
