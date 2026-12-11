"""Compare real evaluation artifacts with paired contiguous-block uncertainty.

Example:
  python deployment/compare_results.py --runs val_ir_s0 val_thermal_s0 \
      --reference val_ir_s0 --block-size 4 --out reports/validation_comparison.json

Only Python's standard library is used. --self-test checks synthetic values in
memory and does not create result artifacts or invoke a GPU. Evaluation PNG names
must preserve acquisition order; adjacent frames are never resampled as IID data.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
REGION = 'dark_thermal_structure'
DEFAULT_SEED = 20261114
FULL_METRICS = ('PSNR', 'SSIM', 'LPIPS_VGG', 'LPIPS_ALEX', 'gradient_MAE')
REGION_METRICS = ('gradient_MAE', 'PSNR_pooled', 'MAE', 'coverage')


def number(value, label, *, optional=False, allow_infinite=False):
    if value is None and optional:
        return None
    if isinstance(value, bool):
        raise ValueError(f'{label}: expected a numeric metric, got boolean')
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{label}: invalid numeric metric {value!r}') from exc
    if math.isnan(result) or (not allow_infinite and not math.isfinite(result)):
        raise ValueError(f'{label}: invalid non-finite metric {value!r}')
    return result


def count(value, label):
    result = number(value, label)
    if result < 0 or not result.is_integer():
        raise ValueError(f'{label}: expected a non-negative integer')
    return int(result)


def assert_close(actual, expected, label):
    if actual is None and expected is None:
        return
    if actual is None or expected is None or not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f'{label}: summary/per-view mismatch: {actual!r} versus {expected!r}')


def frame_key(name):
    # Numeric PNG names are the ordinal names emitted by deployment/run.py.
    # Natural order also avoids 10.png preceding 2.png in externally evaluated runs.
    return tuple((0, int(piece)) if piece.isdigit() else (1, piece)
                 for piece in re.split(r'(\d+)', name))


def ordered_frames(per_view):
    if not isinstance(per_view, dict) or not per_view:
        raise ValueError('Expected a non-empty per-view dictionary')
    return sorted(per_view, key=frame_key)


def validate_run(name, summary, per_view):
    names = ordered_frames(per_view)
    if count(summary.get('frames'), f'{name}.frames') != len(names):
        raise ValueError(f'{name}: summary frame count does not match per-view data')
    for key in ('gt_sha256', 'thermal_sha256'):
        if not isinstance(summary.get(key), str) or not re.fullmatch(r'[0-9a-fA-F]{64}', summary[key]):
            raise ValueError(f'{name}: missing or malformed {key}')
    if not isinstance(summary.get('protocol'), dict):
        raise ValueError(f'{name}: missing metric protocol')
    for key in ('full', 'dark', 'thermal_structure', REGION, 'regions', 'gradient_MAE'):
        if not summary['protocol'].get(key):
            raise ValueError(f'{name}: missing protocol description {key}')
    total_samples = total_pixels = region_pixels = 0
    region_errors = []
    region_counts = []
    full_errors = []
    full_counts = []
    for frame in names:
        item = per_view[frame]
        shape = item.get('shape')
        if (not isinstance(shape, list) or len(shape) != 3 or shape[2] != 3
                or any(not isinstance(n, int) or isinstance(n, bool) or n <= 0 for n in shape)):
            raise ValueError(f'{name}/{frame}: expected positive H,W,3 shape')
        height, width, _ = shape
        expected_full_count = 3 * (height * (width - 1) + (height - 1) * width)
        total_pixels += height * width
        region = item['regions'][REGION]
        pixels = count(region['pixels'], f'{name}/{frame}.pixels')
        if pixels > height * width:
            raise ValueError(f'{name}/{frame}: region is larger than the image')
        region_pixels += pixels
        for label, record, errors, counts in (
                (REGION, region, region_errors, region_counts),
                ('full_gradient', item['full_gradient'], full_errors, full_counts)):
            n = count(record['gradient_samples'], f'{name}/{frame}/{label}.gradient_samples')
            error = number(record['gradient_abs_error_sum'], f'{name}/{frame}/{label}.gradient_abs_error_sum')
            if error < 0 or n % 3 or n > expected_full_count or (not n and error != 0):
                raise ValueError(f'{name}/{frame}/{label}: invalid gradient sufficient statistics')
            actual = number(record.get('gradient_MAE'), f'{name}/{frame}/{label}.gradient_MAE', optional=True)
            assert_close(actual, error / n if n else None, f'{name}/{frame}/{label}.gradient_MAE')
            errors.append(error)
            counts.append(n)
        if full_counts[-1] != expected_full_count:
            raise ValueError(f'{name}/{frame}: full gradient sample count disagrees with image shape')
        total_samples += expected_full_count
    region = summary['regions'][REGION]
    assert_close(number(summary['full'].get('gradient_MAE'), f'{name}.full.gradient_MAE', optional=True),
                 math.fsum(full_errors) / total_samples if total_samples else None,
                 f'{name}.full.gradient_MAE')
    samples = sum(region_counts)
    assert_close(number(region.get('gradient_MAE'), f'{name}.{REGION}.gradient_MAE', optional=True),
                 math.fsum(region_errors) / samples if samples else None, f'{name}.{REGION}.gradient_MAE')
    assert_close(number(region.get('coverage'), f'{name}.{REGION}.coverage'),
                 region_pixels / total_pixels, f'{name}.{REGION}.coverage')
    if count(region.get('gradient_samples'), f'{name}.{REGION}.gradient_samples') != samples:
        raise ValueError(f'{name}: region gradient sample count differs between summary and per-view records')
    if count(region.get('pixels'), f'{name}.{REGION}.pixels') != region_pixels:
        raise ValueError(f'{name}: region pixel count differs between summary and per-view records')
    # Missing LPIPS is explicit N/A, never silently replaced by zero.
    for key in FULL_METRICS:
        number(summary['full'].get(key), f'{name}.full.{key}',
               optional=key.startswith('LPIPS') or key == 'gradient_MAE', allow_infinite=key == 'PSNR')
    for key in REGION_METRICS:
        number(region.get(key), f'{name}.{REGION}.{key}', optional=key != 'coverage', allow_infinite=key == 'PSNR_pooled')
    return names, region_errors, region_counts


def validate_pair(reference_name, reference, candidate_name, candidate):
    ref_summary, ref_views = reference
    summary, views = candidate
    for key in ('gt_sha256', 'thermal_sha256'):
        if summary[key].lower() != ref_summary[key].lower():
            raise ValueError(f'{candidate_name} versus {reference_name}: {key} differs; inputs are not comparable')
    # A skipped LPIPS pass is allowed but displayed as missing, not comparable.
    for key in set(ref_summary['protocol']) | set(summary['protocol']):
        if key != 'lpips_skipped' and summary['protocol'].get(key) != ref_summary['protocol'].get(key):
            raise ValueError(f'{candidate_name} versus {reference_name}: metric protocol differs at {key}')
    if set(views) != set(ref_views):
        raise ValueError(f'{candidate_name} versus {reference_name}: per-view frame sets differ')
    for frame in ref_views:
        if views[frame]['shape'] != ref_views[frame]['shape']:
            raise ValueError(f'{candidate_name}/{frame}: image shape differs from reference')
        for key in ('pixels', 'gradient_samples'):
            if views[frame]['regions'][REGION][key] != ref_views[frame]['regions'][REGION][key]:
                raise ValueError(f'{candidate_name}/{frame}: region {key} differs from reference')


def percentile(values, probability):
    if not values:
        return None
    values = sorted(values)
    index = (len(values) - 1) * probability
    lo = math.floor(index)
    hi = math.ceil(index)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def interval(values):
    return [percentile(values, .025), percentile(values, .975)] if values else None


def paired_block_bootstrap(reference_errors, candidate_errors, samples, *, block_size=32,
                           repetitions=2000, seed=DEFAULT_SEED):
    """Resample paired non-overlapping contiguous blocks; pool sufficient stats.

    The final block can be shorter. Each replicate draws the original number of
    blocks with replacement; its frame count can therefore vary, and its true
    sampled scalar count is used as denominator. Zero-sample replicates are
    excluded explicitly. All runs use identical draws with the same seed.
    """
    n = len(samples)
    if n == 0 or len(reference_errors) != n or len(candidate_errors) != n:
        raise ValueError('Bootstrap inputs must have the same non-zero frame count')
    if block_size < 1 or repetitions < 1:
        raise ValueError('block_size and repetitions must be positive')
    blocks = [(math.fsum(reference_errors[start:start + block_size]),
               math.fsum(candidate_errors[start:start + block_size]),
               sum(samples[start:start + block_size])) for start in range(0, n, block_size)]
    total_count = sum(samples)
    ref_point = math.fsum(reference_errors) / total_count if total_count else None
    candidate_point = math.fsum(candidate_errors) / total_count if total_count else None
    point_improvement = 100 * (1 - candidate_point / ref_point) if ref_point else None
    rng = random.Random(seed)
    ref_values, candidate_values, differences, improvements = [], [], [], []
    invalid_zero_samples = 0
    invalid_zero_reference = 0
    for _ in range(repetitions):
        indices = [rng.randrange(len(blocks)) for _ in blocks]
        sample_count = sum(blocks[i][2] for i in indices)
        if not sample_count:
            invalid_zero_samples += 1
            continue
        ref = math.fsum(blocks[i][0] for i in indices) / sample_count
        candidate = math.fsum(blocks[i][1] for i in indices) / sample_count
        ref_values.append(ref)
        candidate_values.append(candidate)
        differences.append(candidate - ref)
        if ref > 0:
            improvements.append(100 * (1 - candidate / ref))
        else:
            invalid_zero_reference += 1
    return {
        'reference_gradient_MAE': ref_point,
        'gradient_MAE': candidate_point,
        'difference_run_minus_reference': candidate_point - ref_point if total_count else None,
        'improvement_percent': point_improvement,
        'ci95_reference_gradient_MAE': interval(ref_values),
        'ci95_gradient_MAE': interval(candidate_values),
        'ci95_difference_run_minus_reference': interval(differences),
        'ci95_improvement_percent': interval(improvements),
        'block_size_evaluated_frames': block_size,
        'blocks': len(blocks),
        'last_block_frames': n - (len(blocks) - 1) * block_size,
        'repetitions': repetitions,
        'seed': seed,
        'valid_repetitions': len(differences),
        'valid_relative_repetitions': len(improvements),
        'excluded_zero_sample_repetitions': invalid_zero_samples,
        'excluded_zero_reference_relative_repetitions': invalid_zero_reference,
        'warning': 'Fewer than two blocks: interval cannot measure between-block uncertainty.' if len(blocks) < 2 else None,
    }


def make_comparison(runs, reference, *, block_size=32, repetitions=2000, seed=DEFAULT_SEED):
    if reference not in runs:
        raise ValueError('The reference must be included in --runs')
    validated = {name: validate_run(name, *values) for name, values in runs.items()}
    ref_names, ref_errors, ref_counts = validated[reference]
    reference_summary = runs[reference][0]
    result = {
        'reference': reference,
        'primary_metric': f'{REGION}.gradient_MAE',
        'frames': len(ref_names),
        'frame_order': ref_names,
        'input_validation': {
            'passed': True,
            'gt_sha256': reference_summary['gt_sha256'],
            'thermal_sha256': reference_summary['thermal_sha256'],
            'checks': ['Same RGB and thermal input hashes', 'Same evaluation protocol',
                       'Same ordered frame set and image shapes',
                       'Same per-frame region pixel and gradient sample counts',
                       'Pooled gradient summaries match per-view sufficient statistics'],
        },
        'bootstrap_protocol': {
            'method': 'Paired non-overlapping contiguous-block percentile bootstrap',
            'block_size_evaluated_frames': block_size,
            'repetitions': repetitions,
            'seed': seed,
            'confidence': .95,
            'relative_formula': '100 * (reference_pooled_gradient_MAE - run_pooled_gradient_MAE) / reference_pooled_gradient_MAE',
            'positive_improvement_is_better': True,
            'resampling': 'Partition natural filename order into contiguous blocks; resample whole blocks in pairs with replacement; pool error sums and scalar sample counts in each draw.',
            'last_partial_block': 'Retained at actual length; bootstrap frame counts may vary.',
            'scope': 'Temporal block sampling uncertainty conditional on these trained models; does not estimate random-seed or cross-scene uncertainty.',
            'ordering_assumption': 'Evaluation filename order preserves time/acquisition order. Block size is in evaluated frames; set 4 for the 92-frame validation sequence if that represents about 32 original frames.',
        },
        'warnings': [],
        'runs': OrderedDict(),
    }
    for name, (summary, per_view) in runs.items():
        validate_pair(reference, runs[reference], name, (summary, per_view))
        names, errors, counts = validated[name]
        if names != ref_names or counts != ref_counts:
            raise ValueError(f'{name}: ordered paired data differ')
        primary = paired_block_bootstrap(ref_errors, errors, counts, block_size=block_size,
                                        repetitions=repetitions, seed=seed)
        result['runs'][name] = {
            'full': {key: number(summary['full'].get(key), f'{name}.full.{key}', optional=True,
                                  allow_infinite=key == 'PSNR') for key in FULL_METRICS},
            REGION: {key: number(summary['regions'][REGION].get(key), f'{name}.{REGION}.{key}', optional=True,
                                 allow_infinite=key == 'PSNR_pooled') for key in REGION_METRICS},
            'primary_comparison': primary,
        }
        missing = [key for key in ('LPIPS_VGG', 'LPIPS_ALEX') if summary['full'].get(key) is None]
        if missing:
            result['warnings'].append(f'{name}: missing {", ".join(missing)}; displayed as N/A.')
        if primary['warning']:
            result['warnings'].append(f'{name}: {primary["warning"]}')
        if primary['valid_repetitions'] != repetitions:
            result['warnings'].append(f'{name}: {repetitions - primary["valid_repetitions"]} bootstrap draws had no region gradient samples.')
    return result


def format_number(value, digits=6):
    if value is None:
        return 'N/A'
    if math.isinf(value):
        return '+inf' if value > 0 else '-inf'
    return f'{value:.{digits}f}'


def markdown(result):
    # Escape only table-active characters; labels are local run names.
    def label(value):
        return str(value).replace('|', '\\|').replace('\n', ' ')

    lines = [
        '# RGB reconstruction comparison', '',
        f'Reference: **{label(result["reference"])}**. Frames: **{result["frames"]}**. '
        'RGB/thermal hashes, metric protocol, frame pairing, image shapes and region counts passed equality checks.', '',
        'Gradient MAE and pixel MAE use RGB values in [0,1]. Full PSNR is the mean of frame PSNRs; regional PSNR pools pixel squared errors.', '',
        '| Run | Full PSNR ↑ | SSIM ↑ | LPIPS-VGG ↓ | LPIPS-Alex ↓ | Full gradient MAE ↓ | Dark thermal structure gradient MAE ↓ | Region pooled PSNR ↑ | Region MAE ↓ | Coverage |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for name, run in result['runs'].items():
        full, region = run['full'], run[REGION]
        cells = [label(name), *(format_number(full[key]) for key in FULL_METRICS),
                 *(format_number(region[key]) for key in REGION_METRICS[:-1]),
                 format_number(100 * region['coverage'], 3) + '%']
        lines.append('| ' + ' | '.join(cells) + ' |')
    protocol = result['bootstrap_protocol']
    lines.extend(['',
                  f'Primary metric: `{result["primary_metric"]}`. Positive reduction means improvement over the reference.', '',
                  '| Run | Reduction (%) ↑ | Paired block 95% CI (%) | Gradient MAE difference (run − reference) ↓ | Paired block 95% CI |',
                  '|---|---:|---:|---:|---:|'])
    for name, run in result['runs'].items():
        primary = run['primary_comparison']
        relative = primary['ci95_improvement_percent']
        absolute = primary['ci95_difference_run_minus_reference']
        cells = [label(name), format_number(primary['improvement_percent'], 3),
                 '[' + ', '.join(format_number(v, 3) for v in relative) + ']' if relative else 'N/A',
                 format_number(primary['difference_run_minus_reference']),
                 '[' + ', '.join(format_number(v) for v in absolute) + ']' if absolute else 'N/A']
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines.extend(['',
                  f'Bootstrap: {protocol["repetitions"]} paired resamples of contiguous, non-overlapping '
                  f'{protocol["block_size_evaluated_frames"]}-frame blocks; seed {protocol["seed"]}. '
                  'Each resample pools gradient error sums and valid scalar sample counts. '
                  'The last partial block retains its actual length. Video frames are not treated as IID observations.', '',
                  protocol['scope'], '', protocol['ordering_assumption'], '',
                  f'RGB GT SHA256: `{result["input_validation"]["gt_sha256"]}`  ',
                  f'Thermal GT SHA256: `{result["input_validation"]["thermal_sha256"]}`', ''])
    if result['warnings']:
        lines.extend(['Warnings:', '', *('- ' + warning for warning in result['warnings']), ''])
    return '\n'.join(lines)


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return 'Infinity' if value > 0 else '-Infinity' if value < 0 else None
    return value


def self_test():
    # All records below are synthetic and exist only in memory.
    counts = [3, 30, 6, 15, 9, 24, 12, 18]
    ref = [n * (i + 1) / 100 for i, n in enumerate(counts)]
    candidate = [value * .8 for value in ref]
    result = paired_block_bootstrap(ref, candidate, counts, block_size=2)
    assert math.isclose(result['improvement_percent'], 20., abs_tol=1e-10)
    assert all(math.isclose(value, 20., abs_tol=1e-10) for value in result['ci95_improvement_percent'])
    assert math.isclose(result['gradient_MAE'], math.fsum(candidate) / sum(counts), abs_tol=1e-15)
    assert not math.isclose(result['gradient_MAE'], math.fsum(e / n for e, n in zip(candidate, counts)) / len(counts))
    assert result == paired_block_bootstrap(ref, candidate, counts, block_size=2)
    identical = paired_block_bootstrap(ref, ref, counts, block_size=2)
    assert identical['ci95_improvement_percent'] == [0., 0.]
    assert identical['ci95_difference_run_minus_reference'] == [0., 0.]
    clusters = paired_block_bootstrap([2.] * 8, [1.] * 4 + [3.] * 4, [3] * 8, block_size=4)
    assert clusters['ci95_improvement_percent'] == [-50., 50.]
    assert clusters['blocks'] == 2
    assert paired_block_bootstrap(ref[:7], candidate[:7], counts[:7], block_size=3)['last_block_frames'] == 1
    empty = paired_block_bootstrap([0., 0.], [0., 0.], [0, 0], block_size=1)
    assert empty['gradient_MAE'] is None and empty['valid_repetitions'] == 0
    assert empty['ci95_improvement_percent'] is None
    zero_reference = paired_block_bootstrap([0., 0.], [1., 1.], [3, 3], block_size=1)
    assert zero_reference['improvement_percent'] is None and zero_reference['valid_relative_repetitions'] == 0

    protocol = {key: 'synthetic test protocol' for key in ('full', 'dark', 'thermal_structure', REGION, 'regions', 'gradient_MAE')}
    views = {'00000.png': {
        'shape': [2, 2, 3],
        'full_gradient': {'gradient_samples': 12, 'gradient_abs_error_sum': 1.2, 'gradient_MAE': .1},
        'regions': {REGION: {'pixels': 4, 'gradient_samples': 12, 'gradient_abs_error_sum': 1.2, 'gradient_MAE': .1}},
    }}
    summary = {'frames': 1, 'gt_sha256': 'a' * 64, 'thermal_sha256': 'b' * 64, 'protocol': protocol,
               'full': {'PSNR': 20., 'SSIM': .5, 'gradient_MAE': .1},
               'regions': {REGION: {'pixels': 4, 'gradient_samples': 12, 'gradient_MAE': .1, 'coverage': 1., 'MAE': .2, 'PSNR_pooled': 20.}}}
    comparison = make_comparison({'synthetic_reference': (summary, views),
                                  'synthetic_identical': (copy.deepcopy(summary), copy.deepcopy(views))},
                                 'synthetic_reference', block_size=1, repetitions=10)
    assert comparison['input_validation']['passed']
    assert 'N/A' in markdown(comparison)
    assert 'synthetic_identical' in markdown(comparison)
    json.dumps(json_safe(comparison), allow_nan=False)
    for mutation in ('hash', 'count', 'protocol', 'summary'):
        other_summary, other_views = copy.deepcopy(summary), copy.deepcopy(views)
        if mutation == 'hash':
            other_summary['thermal_sha256'] = 'c' * 64
        elif mutation == 'count':
            other_views['00000.png']['regions'][REGION]['pixels'] = 3
        elif mutation == 'protocol':
            other_summary['protocol']['gradient_MAE'] = 'different protocol'
        else:
            other_summary['regions'][REGION]['gradient_MAE'] = .2
        try:
            make_comparison({'reference': (summary, views), 'changed': (other_summary, other_views)},
                            'reference', repetitions=10)
        except ValueError:
            pass
        else:
            raise AssertionError(f'{mutation} mismatch was not rejected')
    print('Synthetic sanity checks passed: pooled weighting, paired blocks, determinism, zero/empty masks, missing LPIPS, and input/protocol mismatch rejection. No result files written.')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', nargs='+', help='Run names under reports/<name>.')
    parser.add_argument('--reference', help='Reference run, also included in --runs.')
    parser.add_argument('--out', type=Path, help='Output JSON path (a sibling Markdown table is written).')
    parser.add_argument('--reports-root', type=Path, default=ROOT / 'reports')
    parser.add_argument('--block-size', '--block', type=int, default=32, dest='block_size')
    parser.add_argument('--bootstrap', type=int, default=2000, help='Number of paired block resamples.')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.runs or not args.reference or args.out is None:
        parser.error('--runs, --reference and --out are required unless --self-test is used')
    if len(set(args.runs)) != len(args.runs):
        parser.error('--runs must not contain duplicates')
    if args.block_size < 1 or args.bootstrap < 1:
        parser.error('--block-size and --bootstrap must be positive')
    runs, provenance = OrderedDict(), {}
    for name in args.runs:
        if Path(name).name != name or name in ('.', '..') or '/' in name or '\\' in name:
            parser.error(f'Expected a run name, not a path: {name!r}')
        directory = args.reports_root / name
        metric_path, per_view_path = directory / 'metrics.json', directory / 'metrics_per_view.json'
        metrics_bytes, per_view_bytes = metric_path.read_bytes(), per_view_path.read_bytes()
        runs[name] = (json.loads(metrics_bytes), json.loads(per_view_bytes))
        provenance[name] = {
            'metrics_path': str(metric_path.resolve()),
            'metrics_sha256': hashlib.sha256(metrics_bytes).hexdigest(),
            'per_view_path': str(per_view_path.resolve()),
            'per_view_sha256': hashlib.sha256(per_view_bytes).hexdigest(),
        }
    result = make_comparison(runs, args.reference, block_size=args.block_size,
                             repetitions=args.bootstrap, seed=args.seed)
    result['artifacts'] = provenance
    out = args.out if args.out.suffix.lower() == '.json' else args.out.with_suffix('.json')
    md_path = out.with_suffix('.md')
    input_paths = {Path(info[key]).resolve() for info in provenance.values() for key in ('metrics_path', 'per_view_path')}
    if out.resolve() in input_paths or md_path.resolve() in input_paths:
        raise ValueError('Output must not overwrite an input metric artifact')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(json_safe(result), indent=2, allow_nan=False), encoding='utf-8')
    md_path.write_text(markdown(result), encoding='utf-8')
    print(f'Compared {len(runs)} runs on {result["frames"]} paired frames. Input validation passed.')
    print(f'JSON: {out.resolve()}')
    print(f'Markdown: {md_path.resolve()}')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(f'Comparison failed: {exc}', file=sys.stderr)
        raise SystemExit(1) from exc
