"""CPU-only behavioral checks for RGB structure guidance and split integrity.

No framework/model/CUDA initialization, training, or test-image reading occurs.
Prints JSON evidence to stdout; temporary synthetic data are removed on exit.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
_DLL_HANDLES = []
if os.name == 'nt':
    dll = Path(sys.prefix) / 'Library/bin'
    _DLL_HANDLES.append(os.add_dll_directory(str(dll)))
    os.environ['PATH'] = str(dll) + os.pathsep + os.environ.get('PATH', '')

import numpy as np
from PIL import Image
import torch


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def main():
    torch.set_num_threads(2)
    guidance = module('_guidance_under_check', ROOT / 'src/Methods/FasterGS4D/StructureGuidance.py')
    evaluate = module('_evaluation_under_check', ROOT / 'deployment/evaluate.py')
    results = {}

    def check(name, function):
        try:
            evidence = function()
            results[name] = {'passed': True, 'evidence': evidence}
        except Exception as exc:
            results[name] = {'passed': False, 'error': repr(exc)}

    def support_boundary():
        mismatches = {}
        generator = torch.Generator().manual_seed(742)
        cases = {f'constant_{v}': torch.full((3, 9, 11), v, dtype=torch.float32)
                 for v in (0., 0.1, 0.2, 0.3, 0.5, 1.)}
        cases['random_uint8'] = torch.randint(0, 256, (3, 17, 19), generator=generator).float() / 255
        edge = torch.zeros(3, 15, 17)
        edge[:, :, 1] = 1
        cases['edge_at_border'] = edge
        for name, image in cases.items():
            got = guidance.support(image).squeeze(0).numpy().astype(bool)
            array = image.permute(1, 2, 0).numpy()
            expected = evaluate.region_masks(array, array)['thermal_structure']
            mismatch = int(np.count_nonzero(got != expected))
            if mismatch:
                mismatches[name] = {'mismatch_pixels': mismatch, 'torch_support': int(got.sum()),
                                    'scipy_support': int(expected.sum())}
            if name.startswith('constant') and got.any():
                mismatches.setdefault(name, {})['constant_support_must_be_empty'] = True
        assert not mismatches, mismatches
        return {'cases': list(cases), 'exact_mask_matches': len(cases)}

    check('support_and_reflect_border_match_evaluator', support_boundary)

    def real_training_frames():
        manifest = json.loads((ROOT / 'data/validation/alignment.json').read_text())
        errors = []
        sampled = np.linspace(0, len(manifest['train']) - 1, 8).astype(int).tolist()
        coverage = []
        for index in sampled:
            frame = manifest['train'][index]
            with Image.open(frame['thermal']) as image:
                thermal = np.asarray(image.convert('RGB'), dtype=np.float32) / 255
            with Image.open(frame['rgb']) as image:
                rgb = np.asarray(image.convert('RGB'), dtype=np.float32) / 255
            actual = guidance.support(torch.from_numpy(thermal.transpose(2, 0, 1).copy())).squeeze(0).numpy().astype(bool)
            expected = evaluate.region_masks(rgb, thermal)['thermal_structure']
            mismatch = int((actual != expected).sum())
            if mismatch:
                errors.append({'index': index, 'mismatched_pixels': mismatch})
            coverage.append(float(actual.mean()))
        assert not errors, errors
        return {'training_indices': sampled, 'support_coverage': coverage, 'test_pixels_read': 0}

    check('real_training_masks_match_evaluator', real_training_frames)

    def split_integrity():
        source = json.loads((ROOT.parent / 'FasterGS4D_DTG_Aligned/data/HairDryerDark/alignment.json').read_text())
        reduced = json.loads((ROOT / 'data/validation/alignment.json').read_text())
        names = {key: {Path(frame['rgb']).name for frame in reduced[key]} for key in ('train', 'test')}
        official_train = {frame['rgb'] for frame in source['train']}
        official_test = {frame['rgb'] for frame in source['test']}
        assert not names['train'] & names['test']
        assert names['train'] | names['test'] == official_train
        assert not (names['train'] | names['test']) & official_test
        assert len(names['train']) == 644 and len(names['test']) == 92
        for subset in ('train', 'test'):
            for frame in reduced[subset]:
                assert Path(frame['rgb']).name.replace('_rgb_', '_thermal_') == Path(frame['thermal']).name
        return {'optimization_views': 644, 'validation_views': 92, 'official_test_in_optimization_or_validation': 0}

    check('split_and_pairing_integrity', split_integrity)

    def loss_and_shuffle():
        generator = torch.Generator().manual_seed(1904)
        rgb = torch.rand(3, 16, 18, generator=generator) * 0.2
        targets = torch.randint(0, 256, (4, 3, 16, 18), generator=generator, dtype=torch.uint8)
        original = targets.clone()
        frame_ids = [101, 207, 311, 415]
        views = [SimpleNamespace(rgb=rgb.clone(), frame_idx=frame_id) for frame_id in frame_ids]
        modes = {}
        with tempfile.TemporaryDirectory(prefix='guidance_cpu_') as directory:
            directory = Path(directory)
            frames = [{'rgb': f'scene_{"left" if i % 2 == 0 else "right"}_rgb_{i:04d}.png'} for i in range(4)]
            # A test-access sentinel: no corresponding image exists or may be read.
            (directory / 'alignment.json').write_text(json.dumps({'train': frames, 'test': [{'rgb': 'DO_NOT_READ'}]}))

            class Dataset:
                dataset_path = directory

                def train(self):
                    return iter(views)

                def test(self):
                    raise AssertionError('Guidance accessed validation/test data')

            for mode in ('uniform', 'thermal', 'rgbguide', 'shuffle', 'dark'):
                trainer = SimpleNamespace(GUIDANCE_MODE=mode, GUIDANCE_STRENGTH=2.,
                    GUIDANCE_GRADIENT_WEIGHT=.1, GUIDANCE_WARMUP_START=500, GUIDANCE_WARMUP_END=2500,
                    thermal_targets=targets, output_directory=directory)
                instance = guidance.StructureGuidance(trainer, Dataset())
                assert torch.equal(targets, original), 'Guidance mutated thermal reconstruction targets'
                if mode == 'shuffle':
                    assert instance.assignment == {'101': 2, '207': 3, '311': 0, '415': 1}, instance.assignment
                elif mode != 'uniform':
                    assert instance.assignment == {str(frame_id): i for i, frame_id in enumerate(frame_ids)}
                prediction = (rgb + .03 * torch.randn(rgb.shape, generator=generator)).requires_grad_()
                original_target = rgb.clone()
                loss = .8 * (prediction - rgb).abs().mean() + instance.loss(prediction, rgb, 101, 3000, .8)
                loss.backward()
                assert torch.isfinite(loss) and torch.isfinite(prediction.grad).all()
                assert torch.equal(rgb, original_target), 'RGB target changed'
                identity = rgb.clone().requires_grad_()
                zero = instance.loss(identity, rgb, 101, 3000, .8)
                zero.backward()
                assert zero.item() == 0. and identity.grad.abs().max().item() == 0.
                assert instance.loss(prediction.detach(), rgb, 101, 499, .8).item() == 0.
                if mode == 'uniform':
                    weight = torch.ones_like(rgb[:1])
                else:
                    weight = 1 + 2 * instance.maps[101].to(rgb)
                    weight /= weight.mean()
                assert abs(weight.mean().item() - 1.) < 2e-7
                assert weight.min().item() > 0 and weight.max().item() <= 3.000001
                instance.gradient_weight = 0.
                p = prediction.detach().requires_grad_()
                corrected = .8 * (p - rgb).abs().mean() + instance.loss(p, rgb, 101, 3000, .8)
                expected = .8 * ((p - rgb).abs() * weight).mean()
                torch.testing.assert_close(corrected, expected, rtol=1e-6, atol=1e-8)
                grad, = torch.autograd.grad(corrected, p)
                expected_grad = .8 * (p - rgb).sign() * weight / p.numel()
                torch.testing.assert_close(grad, expected_grad, rtol=1e-6, atol=1e-9)
                instance.reweight_l1 = False
                preserved = .8 * (p - rgb).abs().mean() + instance.loss(p, rgb, 101, 3000, .8)
                torch.testing.assert_close(preserved, .8 * (p - rgb).abs().mean(), rtol=0, atol=0)
                preserved_grad, = torch.autograd.grad(preserved, p)
                torch.testing.assert_close(preserved_grad, .8 * (p - rgb).sign() / p.numel(), rtol=1e-6, atol=1e-9)
                modes[mode] = {'weight_mean': weight.mean().item(), 'weight_min': weight.min().item(),
                               'weight_max': weight.max().item(), 'loss': loss.item(),
                               'gradient_only_preserves_original_pixel_L1_and_gradient': True,
                               'thermal_reconstruction_targets_unchanged': True}
        return modes

    check('loss_normalization_target_fidelity_and_guidance_only_shuffle', loss_and_shuffle)

    def annealing_schedule():
        generator = torch.Generator().manual_seed(314)
        target = torch.rand(3, 16, 18, generator=generator) * .2
        prediction = torch.rand(3, 16, 18, generator=generator).requires_grad_()
        instance = guidance.StructureGuidance.__new__(guidance.StructureGuidance)
        instance.mode, instance.strength, instance.gradient_weight = 'thermal', 2., .1
        instance.reweight_l1 = True
        instance.start, instance.end = 500, 2500
        instance.maps = {0: torch.rand(1, 16, 18, generator=generator).half()}
        # Emulate a pre-schedule recovery object: new attributes are absent.
        legacy_loss = instance.loss(prediction, target, 0, 3000, .8)
        legacy_grad, = torch.autograd.grad(legacy_loss, prediction)
        instance.fade_start, instance.fade_end = None, None
        disabled_loss = instance.loss(prediction, target, 0, 3000, .8)
        disabled_grad, = torch.autograd.grad(disabled_loss, prediction)
        torch.testing.assert_close(legacy_loss, disabled_loss, rtol=0, atol=0)
        torch.testing.assert_close(legacy_grad, disabled_grad, rtol=0, atol=0)
        instance.fade_start, instance.fade_end = 14900, 20000
        expected = {0: 0., 500: 0., 1500: .5, 2500: 1., 14900: 1.,
                    17450: .5, 20000: 0., 29999: 0.}
        actual = {step: instance.activation(step) for step in expected}
        assert actual == expected, actual
        values = [instance.activation(step) for step in range(14900, 20001)]
        assert all(a >= b for a, b in zip(values, values[1:]))
        early_loss = instance.loss(prediction, target, 0, 3000, .8)
        early_grad, = torch.autograd.grad(early_loss, prediction)
        torch.testing.assert_close(legacy_loss, early_loss, rtol=0, atol=0)
        torch.testing.assert_close(legacy_grad, early_grad, rtol=0, atol=0)
        for step in (20000, 29999):
            extra = instance.loss(prediction, target, 0, step, .8)
            extra_grad, = torch.autograd.grad(extra, prediction)
            assert extra.item() == 0 and extra_grad.abs().max().item() == 0
            original = .8 * (prediction - target).abs().mean()
            total = original + instance.loss(prediction, target, 0, step, .8)
            original_grad, = torch.autograd.grad(original, prediction, retain_graph=True)
            total_grad, = torch.autograd.grad(total, prediction)
            torch.testing.assert_close(original, total, rtol=0, atol=0)
            torch.testing.assert_close(original_grad, total_grad, rtol=0, atol=0)
        return {'schedule_values': actual, 'fade_monotonic': True,
                'old_recovery_object_matches_disabled_schedule_exactly': True,
                'early_loss_and_gradient_match_legacy_exactly': True,
                'after_20000_extra_loss_and_gradient_are_zero': True,
                'late_original_pixel_loss_and_gradient_preserved_exactly': True}

    check('fixed_annealing_boundaries_and_loss_fidelity', annealing_schedule)

    def evaluation_mask_boundaries():
        gt = np.zeros((4, 5, 3), np.float32)
        pred = gt.copy()
        pred[1, 1] = 1
        mask = np.zeros((4, 5), bool)
        mask[1, 1] = True
        isolated = evaluate.gradient_error(pred, gt, mask)
        assert isolated['gradient_samples'] == 0 and isolated['gradient_MAE'] is None
        mask[1, 2] = True
        pair = evaluate.gradient_error(pred, gt, mask)
        assert pair['gradient_samples'] == 3 and pair['gradient_MAE'] == 1.
        empty = evaluate.region_error(pred, gt, np.zeros_like(mask))
        assert empty['pixels'] == 0 and empty['MAE'] is None and empty['PSNR'] is None
        return {'isolated_pixel_has_no_gradient_edges': True, 'two_pixels_have_one_valid_edge': True,
                'empty_mask_explicit': True}

    check('evaluation_region_gradient_boundaries', evaluation_mask_boundaries)
    results['cuda_not_initialized'] = {'passed': not torch.cuda.is_initialized()}
    report = {'passed': all(item['passed'] for item in results.values()), 'checks': results,
              'guidance_sha256': hashlib.sha256((ROOT / 'src/Methods/FasterGS4D/StructureGuidance.py').read_bytes()).hexdigest()}
    print(json.dumps(report, indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
