"""Read-only frozen-checkpoint rendering repeatability audit; no optimizer steps."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import Framework
from Implementations import Datasets
from Methods.FasterGS4D.SharedSpectralFeatures import SharedFeatureBranch
from train_shared_features import evaluate

METRICS = ['psnr', 'ssim', 'dark_mae', 'edge_mae', 'dark_edge_mae', 'dryer_roi_edge_mae']


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def file_digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def tensor_record(value):
    array = value.detach().cpu().contiguous().numpy()
    return dict(shape=list(array.shape), dtype=str(array.dtype), sha256=digest_bytes(array.tobytes()))


def nested_record(value):
    if torch.is_tensor(value):
        return tensor_record(value)
    if isinstance(value, dict):
        return {str(k): nested_record(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [nested_record(v) for v in value]
    if isinstance(value, np.ndarray):
        return dict(shape=list(value.shape), dtype=str(value.dtype), sha256=digest_bytes(value.tobytes()))
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def snapshot(trainer):
    gs = trainer.model.gaussians
    return dict(model=nested_record(trainer.model.state_dict()),
                gaussian_optimizer=nested_record(gs.optimizer.state_dict()),
                decoder_optimizer=nested_record(trainer.shared_feature_optimizer.state_dict()),
                densification_info=nested_record(gs._densification_info),
                model_iterations=trainer.model.num_iterations_trained,
                active_sh_degree=gs.active_sh_degree, active_sh_bases=gs.active_sh_bases,
                shared_feature_start=trainer.shared_feature_start,
                shared_feature_warmup_until=trainer.shared_feature_warmup_until,
                shared_feature_thermal=trainer.shared_feature_thermal,
                sampler_position=trainer.train_sampler.position,
                sampler_trace=nested_record(np.asarray(trainer.train_sampler.trace, dtype='<i4')))


def difference(first, other):
    a = {r['frame']: r for r in first['frames']}
    b = {r['frame']: r for r in other['frames']}
    assert a.keys() == b.keys()
    return dict(metrics={k: other[k] - first[k] for k in METRICS},
                changed_frames=[i for i in a if a[i] != b[i]],
                max_frame_psnr_difference=max(abs(a[i]['psnr'] - b[i]['psnr']) for i in a))


def image_record(array, reference):
    quantized = np.rint(array * 255).astype(np.uint8)
    ref8 = np.rint(reference * 255).astype(np.uint8)
    delta = np.abs(array - reference)
    delta8 = np.abs(quantized.astype(np.int16) - ref8.astype(np.int16))
    return dict(float_sha256=digest_bytes(array.tobytes()), rounded_sha256=digest_bytes(quantized.tobytes()),
                max_float_difference=float(delta.max()), mean_float_difference=float(delta.mean()),
                changed_float_channels=int(np.count_nonzero(delta)),
                max_rounded_difference=int(delta8.max()), changed_rounded_channels=int(np.count_nonzero(delta8)),
                changed_rounded_pixels=int(np.any(delta8 > 0, axis=0).sum()))


class CaptureRenderer:
    def __init__(self, original, frames, captures):
        self.original, self.frames, self.captures = original, frames, captures

    def render_image_inference(self, view, to_chw=False):
        result = self.original.render_image_inference(view, to_chw)
        if view.frame_idx in self.frames:
            assert to_chw
            self.captures[view.frame_idx] = result['rgb'].detach().cpu().numpy().copy()
        return result


def main():
    free_mib = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).splitlines()[0])
    assert free_mib >= 8192, f'Insufficient GPU headroom: {free_mib} MiB'
    sys.argv = [sys.argv[0]]
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml', require_custom_config=True)
    torch.set_num_threads(2)
    reports = ROOT / 'reports/thermal_v2'
    archive = reports / 'round10_feature_ir_s0/recovery_before_20261106'
    resumed_path = reports / 'round10_feature_ir_resume25000_s0/initial.json'
    out = reports / 'round10_resume_rendering_diagnostic_20261106'
    out.mkdir(exist_ok=False)
    checkpoint_path = archive / 'checkpoint.pt'
    checkpoint_hash = file_digest(checkpoint_path)
    protocol = read(archive / 'protocol.json')
    for source, expected in protocol['source_sha256'].items():
        assert file_digest(ROOT / source) == expected, source
    old = next(json.loads(line) for line in (archive / 'validation.jsonl').read_text().splitlines() if json.loads(line)['step'] == 25000)
    resumed = read(resumed_path)
    historical = difference(old, resumed)
    frames = historical['changed_frames']
    assert frames, 'This diagnostic is for a preserved strict mismatch'
    result = dict(status='running', official_test_used=False, optimizer_steps=0,
                  original_strict_check_passed=False, historical_resume_difference=historical,
                  checkpoint_sha256=checkpoint_hash, launch_free_vram_mib=free_mib,
                  source_sha256=file_digest(Path(__file__)), evaluations={}, fixed_frame_repeats={})
    write(out / 'result.json', result)
    dataset = Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE, path=Framework.config.DATASET.PATH)
    original = list(dataset.data['train'])
    validation = [v for v in original if v.frame_idx in protocol['validation_indices']]
    dataset.data['train'] = [v for v in original if v.frame_idx in protocol['training_indices']]
    dataset.data['test'] = validation
    assert [v.frame_idx for v in validation] == protocol['validation_indices']
    assert [v.frame_idx for v in dataset.data['train']] == protocol['training_indices']
    for view in dataset.data['train'] + validation:
        view._rgb.prefetch(to_default_device=True)
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    trainer = checkpoint['trainer']
    assert checkpoint['step'] == trainer.model.num_iterations_trained == 25000
    assert trainer.renderer.model is trainer.model
    initial_state = snapshot(trainer)
    write(out / 'state_before.json', initial_state)
    model_state_digest = digest_bytes(json.dumps(initial_state, sort_keys=True).encode())
    result['initial_full_state_sha256'] = model_state_digest
    all_metrics = []
    image_references = {}
    image_min = {}
    image_max = {}
    observations = {frame: [] for frame in frames}

    def capture_evaluate(label):
        captures = {}
        actual_renderer = trainer.renderer
        trainer.renderer = CaptureRenderer(actual_renderer, frames, captures)
        try:
            metrics = evaluate(trainer, validation)
        finally:
            trainer.renderer = actual_renderer
        assert set(captures) == set(frames)
        for frame, array in captures.items():
            if frame not in image_references:
                image_references[frame] = array.copy()
                image_min[frame] = array.copy()
                image_max[frame] = array.copy()
            np.minimum(image_min[frame], array, out=image_min[frame])
            np.maximum(image_max[frame], array, out=image_max[frame])
            observations[frame].append(dict(label=label, **image_record(array, image_references[frame])))
        write(out / f'{label}.json', metrics)
        result['evaluations'][label] = dict(vs_saved_25k=difference(old, metrics), vs_resume_initial=difference(resumed, metrics))
        all_metrics.append(metrics)
        write(out / 'result.json', result)
        print(json.dumps(dict(stage=label, **result['evaluations'][label])), flush=True)

    for repeat in range(3):
        capture_evaluate(f'loaded_{repeat}')
    assert snapshot(trainer) == initial_state, 'Evaluation mutated checkpoint state'
    reinstalled = out / 'branch_reinstallation'
    reinstalled.mkdir()
    trainer.output_directory = reinstalled
    args = argparse.Namespace(**protocol['arguments'])
    branch = SharedFeatureBranch(trainer, dataset, args, 25000)
    after_install = snapshot(trainer)
    write(out / 'state_after_reinstallation.json', after_install)
    assert after_install == initial_state, 'Branch installation changed model/optimizer/sampler state'
    result['branch_reinstallation_all_state_unchanged'] = True
    for repeat in range(3):
        capture_evaluate(f'reinstalled_{repeat}')
    trainer.model.eval()
    with torch.no_grad():
        for frame in frames:
            view = next(v for v in validation if v.frame_idx == frame)
            for repeat in range(20):
                array = trainer.renderer.render_image_inference(view, True)['rgb'].cpu().numpy().copy()
                np.minimum(image_min[frame], array, out=image_min[frame])
                np.maximum(image_max[frame], array, out=image_max[frame])
                observations[frame].append(dict(label=f'fixed_{repeat}', **image_record(array, image_references[frame])))
            row = observations[frame]
            difference8 = np.rint(image_max[frame] * 255).astype(np.int16) - np.rint(image_min[frame] * 255).astype(np.int16)
            result['fixed_frame_repeats'][str(frame)] = dict(
                observations=len(row), distinct_float_hashes=len({x['float_sha256'] for x in row}),
                distinct_rounded_hashes=len({x['rounded_sha256'] for x in row}),
                max_pairwise_float_difference=float((image_max[frame] - image_min[frame]).max()),
                max_pairwise_rounded_difference=int(difference8.max()),
                pixels_ever_changing_rounded=int(np.any(difference8 > 0, axis=0).sum()), rows=row)
            write(out / 'result.json', result)
            print(json.dumps(dict(stage='fixed_frame', frame=frame, **{k: v for k, v in result['fixed_frame_repeats'][str(frame)].items() if k != 'rows'})), flush=True)
    np.savez_compressed(out / 'frozen_image_ranges.npz', **{
        f'{kind}_{frame}': values[frame] for kind, values in [('reference', image_references), ('min', image_min), ('max', image_max)] for frame in frames})
    result['metric_repeat_envelope'] = {k: dict(min=min(r[k] for r in all_metrics), max=max(r[k] for r in all_metrics),
        saved_25k=old[k], resume_initial=resumed[k],
        saved_25k_within_observed_range=min(r[k] for r in all_metrics) <= old[k] <= max(r[k] for r in all_metrics),
        resume_initial_within_observed_range=min(r[k] for r in all_metrics) <= resumed[k] <= max(r[k] for r in all_metrics)) for k in METRICS}
    result['max_pairwise_evaluation_metric_difference'] = {k: max(r[k] for r in all_metrics) - min(r[k] for r in all_metrics) for k in METRICS}
    result['frame_psnr_envelopes'] = []
    for index, frame in enumerate(protocol['validation_indices']):
        values = [r['frames'][index]['psnr'] for r in all_metrics]
        a = old['frames'][index]['psnr']; b = resumed['frames'][index]['psnr']
        result['frame_psnr_envelopes'].append(dict(frame=frame, min=min(values), max=max(values),
            saved_25k=a, resume_initial=b, saved_25k_within_observed_range=min(values) <= a <= max(values),
            resume_initial_within_observed_range=min(values) <= b <= max(values)))
    final_state = snapshot(trainer)
    write(out / 'state_after_all_inference.json', final_state)
    assert final_state == initial_state, 'Frozen inference changed model/optimizer/sampler state'
    assert file_digest(checkpoint_path) == checkpoint_hash
    result.update(status='complete', all_model_optimizer_sampler_state_unchanged=True,
                  checkpoint_file_unchanged=True, strict_historical_failure_preserved=True,
                  peak_allocated_vram_mib=torch.cuda.max_memory_allocated() / 2**20,
                  root_cause='Not established by this diagnostic; repeated rendering variability is measured without attributing it to native sort ties or any other mechanism.',
                  scope='One frozen 25k checkpoint, six full validation evaluations and 26 observations per historically changed frame. No optimization, no official-test evaluation, and no claim of uninterrupted CUDA trajectory equivalence.')
    write(out / 'result.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in ['evaluations', 'fixed_frame_repeats', 'frame_psnr_envelopes']}, indent=2), flush=True)
    Framework.teardown()


if __name__ == '__main__':
    main()
