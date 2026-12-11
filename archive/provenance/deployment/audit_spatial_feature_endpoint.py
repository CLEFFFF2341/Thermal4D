"""Read-only CPU state audit of the fixed R11 30k endpoint; no image loading."""
import argparse
import gc
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

for _name in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ.setdefault(_name, '2')

import numpy as np
import torch

from audit_pause_resume_checkpoints import expected_trace, sha, trace_sha
from audit_recovered_training import feature_snapshot, validate_rng, FULL_TRACE_SHA256
from audit_spatial_feature_capacity import PINNED, audit_buffers, expected_buffers, read_json, signature

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports/thermal_v2'
sys.path.insert(0, str(ROOT / 'src'))
RUN = REPORTS / 'round11_spatial_feature_ir_s0'
REFERENCE = REPORTS / 'round10_feature_rgb_s0'
PREVIOUS = REPORTS / 'round11_full_capacity_checkpoint_audit_5000.json'
OUT = REPORTS / 'round11_endpoint_audit_20261106.json'
CORRECTION = REPORTS / 'round11_endpoint_audit_density_state_correction_20261106.json'
PROTOCOL_SHA = 'afe975d0a28f2a7db31c09a0b0d7180efc52bc69837d8b493aae37dc72614991'


def normalized_manifest(values):
    return {str(Path(k)).replace('\\', '/'): v for k, v in values.items()}


def tensor_record(value):
    assert value.device.type == 'cpu'
    array = value.detach().contiguous().numpy()
    return dict(shape=list(array.shape), dtype=str(array.dtype),
                sha256=hashlib.sha256(array.tobytes()).hexdigest())


def nested(value):
    if torch.is_tensor(value):
        return tensor_record(value)
    if isinstance(value, np.ndarray):
        return dict(shape=list(value.shape), dtype=str(value.dtype),
                    sha256=hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest())
    if isinstance(value, dict):
        return {str(k): nested(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [nested(v) for v in value]
    assert value is None or isinstance(value, (bool, int, float, str)), type(value)
    return value


def digest(value):
    return hashlib.sha256(json.dumps(nested(value), sort_keys=True, allow_nan=False).encode()).hexdigest()


def sampler_record(sampler):
    assert sampler.seed == 0 and sampler.num_elements == 640
    assert sampler.start_position == 2000 and sampler.position == 120000 and len(sampler.trace) == 118000
    epoch = (sampler.position - 1) // sampler.num_elements
    assert sampler.epoch == epoch
    order = np.random.default_rng(np.random.SeedSequence([0, epoch])).permutation(640)
    assert np.array_equal(sampler.indices, order)
    return dict(seed=sampler.seed, num_elements=sampler.num_elements,
                start_position=sampler.start_position, position=sampler.position,
                epoch=sampler.epoch, indices=nested(sampler.indices),
                actual_trace_sha256=trace_sha(sampler.trace))


def semantic_state(trainer):
    gs = trainer.model.gaussians
    for name, value in trainer.model.state_dict().items():
        assert value.device.type == 'cpu' and torch.isfinite(value).all(), name
    # The fixed 14900 density callback clears this buffer and does not recreate it.
    # At the 30000 endpoint None is the required state, not a missing tensor to mask.
    assert trainer.DENSIFICATION_END_ITERATION == 14900
    assert trainer.model.num_iterations_trained == 30000
    assert gs._densification_info is None
    return dict(model=nested(trainer.model.state_dict()),
                gaussian_optimizer=nested(gs.optimizer.state_dict()),
                decoder_optimizer=nested(trainer.shared_feature_optimizer.state_dict()),
                density_statistics=None,
                active_sh_degree=gs.active_sh_degree, active_sh_bases=gs.active_sh_bases,
                iterations=trainer.model.num_iterations_trained, batch_size=trainer.BATCH_SIZE,
                feature_start=trainer.shared_feature_start, warmup_until=trainer.shared_feature_warmup_until,
                thermal_enabled=trainer.shared_feature_thermal,
                sampler=sampler_record(trainer.train_sampler),
                model_module_training={k: v.training for k, v in trainer.model.named_modules()},
                renderer_class=type(trainer.renderer).__module__ + '.' + type(trainer.renderer).__name__,
                renderer_options={k: getattr(trainer.renderer, k) for k in ['SCALE_MODIFIER', 'RENDER_DIFFUSE', 'RENDER_SPECULAR']})


def metadata_preflight():
    assert sha(RUN / 'protocol.json') == PROTOCOL_SHA
    protocol = read_json(RUN / 'protocol.json')
    sources = normalized_manifest(protocol['source_sha256'])
    assert len(sources) == 18
    for path, expected in PINNED.items():
        assert sources[path] == expected
    for path, expected in sources.items():
        assert sha(ROOT / path) == expected, path
    assert not protocol['official_test_used']
    # Frame IDs and split rule were fixed before any full experiments.
    assert protocol['training_indices'] == [i for i in range(736) if not 24 <= i % 64 < 32]
    assert protocol['validation_indices'] == [i for i in range(736) if 24 <= i % 64 < 32]
    arguments = protocol['arguments']
    for key, expected in dict(mode='feature_ir', end=30000, seed=0, thermal_weight=.03,
            warmup=500, max_gaussians=1500000, hard_budget=True, replay_sampling=True,
            eval_every=1000, ir_crop_x=48, ir_crop_y=40).items():
        assert arguments[key] == expected, key
    assert Path(arguments['resume']) == Path('reports/thermal_v2/round3_prefix500_s0')
    reference = read_json(REFERENCE / 'protocol.json')
    assert reference['arguments']['mode'] == 'feature_rgb'
    assert read_json(REFERENCE / 'complete.json')['completed_steps'] == 30000
    for key in ['training_indices', 'validation_indices', 'official_test_used']:
        assert protocol[key] == reference[key], key
    for key in ['resume', 'end', 'seed', 'thermal_weight', 'warmup', 'max_gaussians',
                'hard_budget', 'replay_sampling', 'eval_every', 'ir_crop_x', 'ir_crop_y']:
        assert arguments[key] == reference['arguments'][key], key
    for path, expected in normalized_manifest(reference['source_sha256']).items():
        assert sha(ROOT / path) == expected, path
    architecture = read_json(RUN / 'feature_architecture.json')
    for key, value in dict(feature_channels=5, temporal_coefficients=4, encoder_width=32,
            prior_width=16, decoder_parameters=3012, warmup_until=1000,
            decoder_learning_rate=.001, feature_learning_rate=.0025,
            observation_trainable_parameters=0, supervision_crop_unchanged=True,
            rgb_forward_and_optimizer_step_inherited=True,
            direct_ir_geometry_gradients=False, inference_requires_target_ir=False).items():
        assert architecture[key] == value, key
    artifact = ROOT / arguments['observation_directory'] / 'operator.npz'
    assert architecture['observation_artifact_sha256'] == sha(artifact)
    operator = read_json(artifact.with_name('protocol.json'))
    assert operator['artifact_sha256'] == sha(artifact)
    assert operator['format_version'] == 1 and operator['operator_valid_for_controlled_experiment']
    assert not operator['official_test_or_main_validation_images_used']
    assert operator['image_size_wh'] == [296, 216] and operator['crop_padding_xy'] == [48, 40]
    assert operator['spatial_basis_count'] == 6 and operator['temporal_basis_count'] == 48
    previous = read_json(PREVIOUS)
    assert previous['checks_passed'] and previous['completed_steps'] == 5000
    assert previous['source_manifest_sha256'] == PROTOCOL_SHA
    for path, expected in normalized_manifest(previous['audit_sources_sha256']).items():
        assert sha(ROOT / path) == expected, path
    assert all(v['out_of_bounds_points'] == 0 for v in previous['supervised_grid_range'].values())
    assert sum(v['total_points'] for v in previous['supervised_grid_range'].values()) == 40038400
    return protocol, architecture, artifact, previous


def grid_spot_check(renderer, arrays):
    # Crop corners and center, both rigs, boundary/interior timestamps fixed before endpoint.
    xy = [(48, 40), (247, 40), (48, 175), (247, 175), (148, 108)]
    ids = [y * 296 + x for x, y in xy]
    pixels, basis = arrays['spatial_observation_pixels'][ids], arrays['spatial_observation_basis'][ids]
    records = []
    for rig in [0, 1]:
        global_index = int(torch.nonzero(renderer.model.thermal_observation_rigs == rig)[0, 0])
        for frame in [0, 384, 735]:
            view = SimpleNamespace(timestamp=frame / 735, global_frame_idx=global_index)
            value = renderer.observation_grid(view, dtype=torch.float64)
            assert value.device.type == 'cpu' and value.shape == (1, 216, 296, 2)
            mapped = pixels @ arrays['spatial_observation_affines'][rig, frame].T
            mapped += basis @ arrays['spatial_observation_residuals'][rig, frame]
            expected = 2 * mapped / [296, 216] - 1
            actual = value[0].numpy().reshape(-1, 2)[ids]
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
            assert np.all(mapped >= [.5, .5]) and np.all(mapped <= [295.5, 215.5])
            records.append(dict(rig=rig, frame=frame, pixels_xy=xy,
                                maximum_absolute_error=float(np.abs(actual - expected).max())))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', action='store_true', help='Validate frozen metadata only; no checkpoint read or report.')
    args = parser.parse_args()
    sys.argv = [sys.argv[0]]
    torch.set_num_threads(2)
    assert not torch.cuda.is_initialized()
    protocol, architecture, artifact, previous = metadata_preflight()
    if args.preflight:
        print(json.dumps(dict(preflight_passed=True, checkpoint_loaded=False, cuda_initialized=False,
                              source_manifest_entries=18, full_audit_requires_completed_steps=30000)))
        return
    assert not OUT.exists(), 'Preserve the existing endpoint audit'
    assert read_json(RUN / 'complete.json')['completed_steps'] == 30000, 'Wait for the fixed complete endpoint'
    correction = read_json(CORRECTION)
    failure_log = ROOT / correction['preserved_failure_log']
    assert sha(failure_log) == correction['preserved_failure_log_sha256']
    for path, expected in correction['source_evidence_sha256'].items():
        assert sha(ROOT / path) == expected, path
    audit_sources = [Path(__file__), ROOT / 'deployment/audit_spatial_feature_capacity.py',
        ROOT / 'deployment/audit_recovered_training.py', ROOT / 'deployment/audit_pause_resume_checkpoints.py']
    inputs = [RUN / name for name in ['checkpoint.pt', 'prefix.train', 'rng.pt', 'complete.json',
              'sampling_audit.json', 'feature_architecture.json', 'protocol.json']]
    inputs += [REFERENCE / name for name in ['checkpoint.pt', 'sampling_audit.json', 'complete.json', 'protocol.json']]
    inputs += [PREVIOUS, artifact, artifact.with_name('protocol.json'), CORRECTION, failure_log]
    inputs += [ROOT / f'dataset/dtg_prepared/HairDryerDark/transforms_{split}.json' for split in ['train', 'test']]
    before = {str(path): signature(path) for path in inputs}
    file_hashes = {str(path.relative_to(ROOT)).replace('\\', '/'): sha(path) for path in inputs + audit_sources}
    import Framework
    # Loading configuration alone avoids Framework.setup_torch and any GPU initialization.
    Framework.load_config(ROOT / protocol['arguments']['config'], True, {})
    Framework.config.GLOBAL.DEFAULT_DEVICE = torch.device('cpu')
    Framework.config.GLOBAL.GPU_INDICES = None
    try:
        checkpoint = torch.load(RUN / 'checkpoint.pt', map_location='cpu', weights_only=False)
        assert checkpoint['step'] == 30000
        validate_rng(checkpoint['rng'])
        trainer = checkpoint['trainer']
        from Methods.FasterGS4D.SpatialFeatureObservation import SpatialFeatureRenderer
        from Methods.FasterGS4D.SharedSpectralFeatures import SharedSpectralDecoder
        from Methods.FasterGS4D.ResearchV6 import HermiteGaussians
        assert type(trainer.renderer) is SpatialFeatureRenderer and trainer.renderer.model is trainer.model
        assert type(trainer.model.shared_spectral_decoder) is SharedSpectralDecoder
        assert isinstance(trainer.model.gaussians, HermiteGaussians)
        state, trace = feature_snapshot(checkpoint, 2000)
        assert len(state['optimizer_steps']) == 22
        assert sum(v == 30000 for v in state['optimizer_steps'].values()) == 9
        assert sum(v == 29500 for v in state['optimizer_steps'].values()) == 13
        assert sum(p.numel() for p in trainer.model.shared_spectral_decoder.parameters()) == 3012
        assert trainer.BATCH_SIZE == 4 and trainer.NUM_ITERATIONS == 30000
        expected = expected_trace(protocol['training_indices'], 2000, 120000)
        assert trace == expected and trace_sha(trace) == FULL_TRACE_SHA256
        sampling = read_json(RUN / 'sampling_audit.json')
        assert sampling == read_json(REFERENCE / 'sampling_audit.json')
        assert sampling == dict(draws=118000, start_position=2000, end_position=120000,
                                trace_sha256=trace_sha(trace), first_16=trace[:16], last_16=trace[-16:])
        rng = torch.load(RUN / 'rng.pt', map_location='cpu', weights_only=False)
        validate_rng(rng)
        rng_hash = digest(rng)
        assert rng_hash == digest(checkpoint['rng'])
        assert trainer.model.spatial_observation_sha256 == sha(artifact)
        buffers, arrays = audit_buffers(trainer.model, expected_buffers(artifact))
        for name, value in buffers.items():
            assert value['tensor_sha256'] == previous['observation_buffers'][name]['tensor_sha256'], name
        grids = grid_spot_check(trainer.renderer, arrays)
        palette = np.load(REPORTS / 'train_only_thermal_palette.npy', allow_pickle=False)
        assert np.array_equal(trainer.model.thermal_palette.numpy(), palette)
        rigs = trainer.model.thermal_observation_rigs
        known = []
        for split in ['train', 'test']:
            metadata = read_json(ROOT / f'dataset/dtg_prepared/HairDryerDark/transforms_{split}.json')
            known.extend(int('_right_' in row['file_path']) for row in metadata['frames'])
        assert rigs.device.type == 'cpu' and rigs.dtype == torch.int64 and not rigs.requires_grad
        assert rigs.tolist() == known and len(known) == 1472
        semantic = semantic_state(trainer)
        semantic_hash = digest(semantic)
        del checkpoint, trainer, rng, arrays
        gc.collect()
        saved = torch.load(RUN / 'prefix.train', map_location='cpu', weights_only=False)
        saved_state, saved_trace = feature_snapshot(dict(trainer=saved, step=30000), 2000)
        assert saved_state == state and saved_trace == trace
        assert semantic_state(saved) == semantic, 'Final trainer differs from final atomic checkpoint'
        del saved
        gc.collect()
        # Verify the RGB control's actual serialized trajectory, not only its reported digest.
        reference = torch.load(REFERENCE / 'checkpoint.pt', map_location='cpu', weights_only=False)
        assert reference['step'] == reference['trainer'].model.num_iterations_trained == 30000
        assert not reference['trainer'].shared_feature_thermal
        assert sampler_record(reference['trainer'].train_sampler)['actual_trace_sha256'] == FULL_TRACE_SHA256
        assert list(reference['trainer'].train_sampler.trace) == trace
        del reference
        gc.collect()
        metadata_preflight()
        assert all(signature(path) == before[str(path)] for path in inputs), 'An audit input was replaced'
        for path in inputs + audit_sources:
            assert sha(path) == file_hashes[str(path.relative_to(ROOT)).replace('\\', '/')], str(path)
        assert not torch.cuda.is_initialized()
        result = dict(checks_passed=True, completed_steps=30000, tensor_load_location='cpu',
            run=str(RUN.relative_to(ROOT)), gaussians=state['gaussians'], feature_shape=state['feature_shape'],
            optimizer_steps=state['optimizer_steps'], optimizer_parameter_bindings_valid=True,
            all_model_parameters_buffers_and_optimizer_moments_finite=True,
            original_feature_start=500, absolute_warmup_until=1000, decoder_parameters=3012,
            sampling=dict(**sampling, actual_trace_verified=True, rgb_serialized_trace_identical=True),
            rng_keys=sorted(['python', 'numpy', 'cpu', 'cuda']), rng_sha256=rng_hash,
            final_rng_file_matches_checkpoint=True, final_checkpoint_prefix_train_semantic_state_equal=True,
            density_statistics=None, density_end_iteration=14900,
            semantic_state_sha256=semantic_hash,
            semantic_state_scope='Model parameters/buffers, both optimizer states, density statistics, active SH state, feature flags, sampler epoch/permutation/trace, module modes and renderer options.',
            observation_buffers=buffers, observation_buffers_equal_to_5k=True,
            independent_buffer_reconstruction_passed=True, fixed_grid_spot_checks=grids,
            prior_all_grid_audit=dict(path=str(PREVIOUS.relative_to(ROOT)), sha256=sha(PREVIOUS),
                points=40038400, out_of_bounds_points=0, repeated=False),
            camera_rig_metadata_count=1472, camera_rig_metadata_matches=True,
            thermal_palette_matches_frozen_artifact=True, source_manifest_entries=18,
            source_manifest_unchanged=True, protocol_sha256=PROTOCOL_SHA,
            audit_tool_correction=dict(record=str(CORRECTION.relative_to(ROOT)),
                record_sha256=sha(CORRECTION), original_source_sha256=correction['original_audit_source_sha256'],
                preserved_failure_log=correction['preserved_failure_log'],
                preserved_failure_log_sha256=correction['preserved_failure_log_sha256'],
                change='Require the source-defined None density statistic after the fixed density stage; no training source or threshold changes.'),
            inputs_and_audit_sources_sha256=file_hashes, inputs_unchanged_during_audit=True,
            cuda_initialized=False, optimizer_steps_performed=0, image_pixels_loaded=False,
            official_test_images_used=False, training_parameters_modified=False,
            strict_bitwise_cuda_training_reproducibility_claimed=False,
            scope='Serialized final state and replay consistency only. Test camera metadata is read, no test pixels, rendering, training or quality conclusion.')
        OUT.write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps(dict(checks_passed=True, output=str(OUT), completed_steps=30000,
                              gaussians=state['gaussians'], actual_rgb_sampling_identical=True,
                              checkpoint_prefix_state_equal=True, cuda_initialized=False)))
    finally:
        Framework.teardown()


if __name__ == '__main__':
    main()
