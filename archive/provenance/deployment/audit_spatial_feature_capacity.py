"""Read-only CPU audit of the first full-capacity R11 5k checkpoint."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from scipy.interpolate import BSpline

from audit_pause_resume_checkpoints import expected_trace, sha, trace_sha
from audit_recovered_training import feature_snapshot, validate_rng

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
PINNED = {
    'deployment/train_spatial_shared_features.py': 'ea5ce1151e7e857870f1070850076f825ba3482940dd6d198aaaf82a51ee1a56',
    'src/Methods/FasterGS4D/SpatialFeatureObservation.py': '23ab4a42682ebbb06666bed3713032825ea579a08ffa42ca116f01b1b5ac1e75',
    'reports/thermal_v2/spatial_observation_v1/operator.npz': 'c64830afc69e2c7650d2f9bea0cf51091b0660d274b063b6feab1fe30efef302',
    'reports/thermal_v2/spatial_observation_v1/protocol.json': '80aa0e413a83db25a0c933c566248f0db26a3f50fcd9330e666b555384b917ce',
}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def signature(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ino


def direct_basis(values, count):
    knots = np.r_[np.zeros(4), np.linspace(0, 1, count - 2)[1:-1], np.ones(4)]
    # Direct spline evaluation is independent of the training design-matrix call.
    return BSpline(knots, np.eye(count), 3)(values)


def expected_buffers(artifact):
    with np.load(artifact, allow_pickle=False) as data:
        yy, xx = np.mgrid[:216, :296]
        pixels = np.c_[xx.ravel() + .5, yy.ravel() + .5, np.ones(xx.size)]
        bx, by = direct_basis(pixels[:, 0] / 296, 6), direct_basis(pixels[:, 1] / 216, 6)
        basis = np.einsum('ni,nj->nij', by, bx).reshape(len(pixels), 36)
        temporal = direct_basis(np.arange(736) / 735, 48)
        scale = np.array([[148., 0, 148.], [0, 108., 108.], [0, 0, 1.]])
        affines, residuals = [], []
        for rig in [0, 1]:
            coefficients = data[f'rig{rig}_affine_coefficients_float64']
            residual = data[f'rig{rig}_residual_coefficients_float64']
            assert coefficients.dtype == residual.dtype == np.float64
            assert coefficients.shape == (48, 6) and residual.shape == (48, 6, 6, 2)
            assert np.isfinite(coefficients).all() and np.isfinite(residual).all()
            forward = (temporal @ coefficients + scale[:2].reshape(6)).reshape(736, 2, 3) @ np.linalg.inv(scale)
            affines.append(np.stack([cv2.invertAffineTransform(a) for a in forward]))
            residuals.append((temporal @ residual.reshape(48, -1)).reshape(736, 36, 2))
    return dict(spatial_observation_pixels=pixels, spatial_observation_basis=basis,
                spatial_observation_affines=np.stack(affines), spatial_observation_residuals=np.stack(residuals))


def audit_buffers(model, expected):
    named_buffers = dict(model.named_buffers())
    names = {name for name in named_buffers if name.startswith('spatial_observation_')}
    assert names == set(expected)
    assert not any(name.startswith('spatial_observation_') for name, _ in model.named_parameters())
    record, arrays = {}, {}
    for name, reference in expected.items():
        tensor = getattr(model, name)
        assert tensor is named_buffers[name]
        assert tensor.device.type == 'cpu' and tensor.dtype == torch.float64 and not tensor.requires_grad
        assert tuple(tensor.shape) == reference.shape and torch.isfinite(tensor).all()
        value = tensor.numpy()
        np.testing.assert_allclose(value, reference, rtol=1e-12, atol=1e-12, err_msg=name)
        arrays[name] = value
        record[name] = dict(shape=list(value.shape), dtype=str(tensor.dtype), finite=True,
            minimum=float(value.min()), maximum=float(value.max()), requires_grad=False,
            independent_reconstruction_max_abs_error=float(np.abs(value - reference).max()),
            tensor_bytes=tensor.numel() * tensor.element_size(),
            tensor_sha256=hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest())
    pixels = arrays['spatial_observation_pixels']
    assert np.array_equal(pixels, expected['spatial_observation_pixels'])
    assert np.array_equal(pixels.min(0), [.5, .5, 1]) and np.array_equal(pixels.max(0), [295.5, 215.5, 1])
    basis = arrays['spatial_observation_basis']
    assert basis.min() >= 0 and basis.max() <= 1
    np.testing.assert_allclose(basis.sum(1), 1, rtol=0, atol=1e-14)
    assert sum(v['tensor_bytes'] for v in record.values()) == 20866560
    return record, arrays


def audit_grid_range(renderer, arrays):
    crop_ids = np.arange(216 * 296).reshape(216, 296)[40:176, 48:248].ravel()
    pixels = arrays['spatial_observation_pixels'][crop_ids]
    basis = arrays['spatial_observation_basis'][crop_ids]
    affines, residuals = arrays['spatial_observation_affines'], arrays['spatial_observation_residuals']
    records = {}
    for rig in [0, 1]:
        minimum_margin, minimum_grid, maximum_grid, outside = float('inf'), float('inf'), -float('inf'), 0
        for start in range(0, 736, 16):
            sl = slice(start, start + 16)
            mapped = pixels @ affines[rig, sl].transpose(0, 2, 1) + basis @ residuals[rig, sl]
            assert np.isfinite(mapped).all()
            margin = np.minimum(mapped - [.5, .5], [295.5, 215.5] - mapped)
            minimum_margin = min(minimum_margin, float(margin.min()))
            outside += int(np.any(margin < 0, axis=-1).sum())
            grid = 2 * mapped / [296, 216] - 1
            minimum_grid, maximum_grid = min(minimum_grid, float(grid.min())), max(maximum_grid, float(grid.max()))
        assert outside == 0 and minimum_margin >= 0 and minimum_grid > -1 and maximum_grid < 1
        # Check the actual serialized renderer method on CPU at both boundaries and interior times.
        global_index = int(torch.nonzero(renderer.model.thermal_observation_rigs == rig, as_tuple=False)[0, 0])
        maximum_method_error = 0.
        for frame in [0, 64, 128, 256, 384, 512, 640, 735]:
            view = SimpleNamespace(timestamp=frame / 735, global_frame_idx=global_index)
            value = renderer.observation_grid(view, dtype=torch.float64)
            assert value.device.type == 'cpu' and value.dtype == torch.float64 and value.shape == (1, 216, 296, 2)
            expected = (2 * (pixels @ affines[rig, frame].T + basis @ residuals[rig, frame]) / [296, 216] - 1)
            actual = value[0, 40:176, 48:248].numpy().reshape(-1, 2)
            error = float(np.abs(actual - expected).max())
            maximum_method_error = max(maximum_method_error, error)
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        records[str(rig)] = dict(times=736, points_per_time=len(crop_ids),
            total_points=736 * len(crop_ids), out_of_bounds_points=outside,
            min_rgb_boundary_margin_px=minimum_margin, normalized_grid_minimum=minimum_grid,
            normalized_grid_maximum=maximum_grid, renderer_cpu_method_max_abs_error=maximum_method_error)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('reports/thermal_v2/round11_spatial_feature_ir_s0'))
    parser.add_argument('--out', type=Path, default=Path('reports/thermal_v2/round11_full_capacity_checkpoint_audit_5000.json'))
    args = parser.parse_args()
    sys.argv = [sys.argv[0]]
    run, out = ROOT / args.run, ROOT / args.out
    assert not out.exists(), 'Preserve an existing audit'
    protocol = read_json(run / 'protocol.json')
    sources = {str(Path(k)).replace('\\', '/'): v for k, v in protocol['source_sha256'].items()}
    assert all(sources[path] == digest for path, digest in PINNED.items())
    for path, digest in sources.items():
        assert sha(ROOT / path) == digest, path
    assert not protocol['official_test_used'] and len(protocol['training_indices']) == 640 and len(protocol['validation_indices']) == 96
    assert not set(protocol['training_indices']) & set(protocol['validation_indices'])
    arguments = protocol['arguments']
    for key, expected in dict(mode='feature_ir', seed=0, thermal_weight=.03, warmup=500,
            max_gaussians=1500000, hard_budget=True, replay_sampling=True, ir_crop_x=48, ir_crop_y=40).items():
        assert arguments[key] == expected, key
    operator_dir = ROOT / arguments['observation_directory']
    operator_protocol = read_json(operator_dir / 'protocol.json')
    artifact = operator_dir / 'operator.npz'
    artifact_sha = sha(artifact)
    assert artifact_sha == operator_protocol['artifact_sha256'] == PINNED['reports/thermal_v2/spatial_observation_v1/operator.npz']
    assert operator_protocol['format_version'] == 1 and operator_protocol['operator_valid_for_controlled_experiment']
    assert not operator_protocol['official_test_or_main_validation_images_used']
    assert operator_protocol['image_size_wh'] == [296, 216] and operator_protocol['crop_padding_xy'] == [48, 40]
    assert operator_protocol['spatial_basis_count'] == 6 and operator_protocol['temporal_basis_count'] == 48
    architecture = read_json(run / 'feature_architecture.json')
    assert architecture['observation_artifact_sha256'] == artifact_sha
    assert architecture['observation_trainable_parameters'] == 0 and architecture['decoder_parameters'] == 3012
    assert architecture['supervision_crop_unchanged'] and architecture['rgb_forward_and_optimizer_step_inherited']
    assert not architecture['direct_ir_geometry_gradients'] and not architecture['inference_requires_target_ir']
    import Framework
    Framework.setup(config_path=arguments['config'], require_custom_config=True)
    torch.set_num_threads(2)
    try:
        path = run / 'checkpoint.pt'
        before = signature(path)
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        checkpoint_sha = sha(path)
        assert signature(path) == before, 'Checkpoint replaced during load/hash; retry against a stable checkpoint'
        assert checkpoint['step'] == 5000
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
        assert sum(v == 5000 for v in state['optimizer_steps'].values()) == 9
        assert sum(v == 4500 for v in state['optimizer_steps'].values()) == 13
        assert sum(p.numel() for p in trainer.model.shared_spectral_decoder.parameters()) == 3012
        assert trainer.BATCH_SIZE == 4 and trainer.train_sampler.position == 20000 and len(trace) == 18000
        expected = expected_trace(protocol['training_indices'], 2000, 20000)
        assert trace == expected
        model = trainer.model
        assert model.spatial_observation_sha256 == artifact_sha
        buffers, arrays = audit_buffers(model, expected_buffers(artifact))
        palette = np.load(ROOT / 'reports/thermal_v2/train_only_thermal_palette.npy', allow_pickle=False)
        assert np.array_equal(model.thermal_palette.numpy(), palette)
        assert tuple(model.thermal_palette.shape) == (256, 3) and torch.isfinite(model.thermal_palette).all()
        assert float(model.thermal_palette.min()) >= 0 and float(model.thermal_palette.max()) <= 1
        rigs = model.thermal_observation_rigs
        assert rigs.device.type == 'cpu' and rigs.dtype == torch.int64 and not rigs.requires_grad
        known = []
        for split in ['train', 'test']:
            metadata = read_json(ROOT / f'dataset/dtg_prepared/HairDryerDark/transforms_{split}.json')
            known.extend(int('_right_' in f['file_path']) for f in metadata['frames'])
        assert rigs.tolist() == known and len(known) == 1472 and set(known) == {0, 1}
        grid = audit_grid_range(trainer.renderer, arrays)
        assert signature(path) == before, 'Checkpoint replaced during audit; no pass report written'
        result = dict(checks_passed=True, run=str(args.run), completed_steps=5000,
            checkpoint_sha256=checkpoint_sha, checkpoint_bytes=before[0], checkpoint_mtime_ns=before[1],
            checkpoint_unchanged_during_load_hash_and_audit=True, tensor_load_location='cpu',
            renderer_class=type(trainer.renderer).__module__ + '.' + type(trainer.renderer).__name__,
            gaussians=state['gaussians'], feature_shape=state['feature_shape'],
            optimizer_steps=state['optimizer_steps'], optimizer_parameter_bindings_valid=True,
            all_parameters_and_moments_finite=True, original_feature_start=500, absolute_warmup_until=1000,
            decoder_parameters=3012, sampling=dict(start_position=2000, end_position=20000, draws=18000,
                actual_trace_sha256=trace_sha(trace), expected_trace_sha256=trace_sha(expected), actual_trace_verified=True),
            observation_artifact_sha256=artifact_sha, observation_protocol_sha256=sha(operator_dir / 'protocol.json'),
            observation_trainable_parameters=0, observation_buffers=buffers, observation_buffer_bytes=20866560,
            supervised_grid_range=grid, thermal_palette_matches_frozen_artifact=True,
            camera_rig_metadata_count=len(known), camera_rig_metadata_matches=True,
            source_manifest_entries=len(sources), source_manifest_unchanged=True,
            source_manifest_sha256=sha(run / 'protocol.json'), training_entry_source_sha256=sources['deployment/train_spatial_shared_features.py'],
            rng_keys=sorted(checkpoint['rng']), training_parameters_modified=False, official_test_images_used=False,
            scope='CPU serialization, optimizer state, frozen observation map and replay sampling checks. Camera metadata only; no image evaluation, optimization or quality claim.',
            audit_sources_sha256={str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__), ROOT / 'deployment/audit_recovered_training.py', ROOT / 'deployment/audit_pause_resume_checkpoints.py']})
        out.write_text(json.dumps(result, indent=2))
        print(json.dumps(dict(checks_passed=True, output=str(out), completed_steps=5000,
            gaussians=state['gaussians'], optimizer_states=22, artifact_sha256=artifact_sha,
            checkpoint_sha256=checkpoint_sha, crop_grid_out_of_bounds_points=sum(v['out_of_bounds_points'] for v in grid.values()))))
    finally:
        Framework.teardown()


if __name__ == '__main__':
    main()
