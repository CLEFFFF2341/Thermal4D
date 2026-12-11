"""Small CPU-only boundary/weight/aggregation checks for support statistics."""
import hashlib
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from ir_probe_support_stats import support_statistics, merge_support_statistics

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def statistics(alpha, xy, *, supplied=True):
    height, width = alpha.shape
    points = torch.tensor(xy, dtype=alpha.dtype, device='cpu')
    scale = torch.tensor([width, height], dtype=alpha.dtype, device='cpu')
    grid = (2 * (points + .5) / scale - 1).reshape(1, 1, len(xy), 2)
    prediction = torch.zeros((3, 1, len(xy)), dtype=alpha.dtype, device='cpu', requires_grad=True)
    target = torch.full_like(prediction, .25)
    warp = F.grid_sample(alpha[None, None], grid, align_corners=False)[0, 0]
    weights = F.grid_sample(torch.stack([(alpha == 0).to(alpha), (alpha > 0).to(alpha), torch.ones_like(alpha)])[None],
        grid, align_corners=False)[0]
    output = support_statistics(alpha, grid, prediction, target, crop_xy=(0, 0),
        warped_alpha=warp if supplied else None, source_support_weights=weights if supplied else None)
    assert alpha.grad is None and prediction.grad is None
    return output, warp, grid, prediction, target, weights


def main():
    out = ROOT / 'reports/thermal_v2/ir_probe_support_stats_cpu_checks_20261106.json'
    assert not out.exists(), 'Preserve an existing test report'
    torch.set_num_threads(2)
    assert not torch.cuda.is_initialized()
    cases = {}
    points = [(0, 0), (.5, 0), (1, 1), (.5, .5), (-.5, 0), (-2, 0), (-.5, 1), (1, 0)]
    for dtype in [torch.float32, torch.float64]:
        alpha = torch.tensor([[1., 0.], [0., 0.]], dtype=dtype, device='cpu', requires_grad=True)
        before = alpha.detach().clone()
        result, warp, grid, prediction, target, indicator_weights = statistics(alpha, points)
        assert torch.equal(alpha, before)
        assert torch.equal(warp, torch.tensor([[1., .5, 0., .25, .5, 0., 0., 0.]], dtype=dtype, device='cpu'))
        totals = result['totals']; groups = totals['pixel_groups']
        expected_counts = {'any_positive_weight_zero_source_neighbor': 5,
            'mixed_positive_weight_zero_and_nonzero_source_neighbors': 2,
            'all_positive_in_bounds_source_neighbors_zero': 3,
            'all_positive_neighbors_in_bounds_and_zero': 2,
            'all_positive_in_bounds_source_neighbors_zero_with_padding': 1,
            'any_positive_weight_oob_padding_neighbor': 3,
            'padding_only_no_positive_in_bounds_neighbor': 1,
            'zero_source_neighbors_only_at_zero_weight': 2}
        for name, expected in expected_counts.items():
            assert groups[name]['pixels'] == expected, (dtype, name, groups[name]['pixels'])
        assert totals['source']['exact_zero_pixels'] == 3 and totals['sensor']['exact_zero_pixels'] == 4
        assert totals['source_neighbor_bins']['exact_zero']['bilinear_weight_sum'] == 3.75
        assert totals['padding_neighbor_assignment']['bilinear_weight_sum'] == 2
        assert totals['neighbor_entry_counts']['positive_in_bounds_zero'] == 7
        assert totals['neighbor_entry_counts']['positive_in_bounds_nonzero'] == 4
        assert totals['neighbor_entry_counts']['positive_oob_padding'] == 3
        assert totals['sensor']['squared_error_sum'] == 8 * 63.75 ** 2
        assert totals['padding_neighbor_assignment']['weighted_squared_error_sum'] == 2 * 63.75 ** 2
        assert result['summary']['source_mean_alpha'] == .25 and result['summary']['sensor_mean_alpha'] == .28125
        assert all(value == 0 for value in result['checks'].values()), result['checks']
        for name in ['any_positive_weight_zero_source_neighbor', 'mixed_positive_weight_zero_and_nonzero_source_neighbors', 'all_positive_in_bounds_source_neighbors_zero']:
            assert totals['supplied_support_groups'][name]['pixels'] == expected_counts[name]
        assert totals['supplied_support_groups']['no_positive_in_bounds_source_weight']['pixels'] == 1
        # A supplied warp/reference is authoritative; expose disagreements instead
        # of replacing it or failing on a pretend CPU/GPU bitwise contract.
        changed = warp.clone(); changed[0, 2] = 1e-9
        discrepancy = support_statistics(alpha, grid, prediction, target, crop_xy=(0, 0),
            warped_alpha=changed, source_support_weights=indicator_weights)
        assert discrepancy['totals']['sensor']['exact_zero_pixels'] == 3
        assert discrepancy['checks']['cpu_manual_vs_used_warp_zero_disagreement_pixels'] == 1
        changed_weights = indicator_weights.clone(); changed_weights[0, 0, 0] = 1e-9
        reference_discrepancy = support_statistics(alpha, grid, prediction, target, crop_xy=(0, 0),
            warped_alpha=warp, source_support_weights=changed_weights)
        assert reference_discrepancy['totals']['supplied_support_groups']['any_positive_weight_zero_source_neighbor']['pixels'] == 6
        assert reference_discrepancy['checks']['zero_source_positive_weight_manual_vs_supplied_disagreement_pixels'] == 1
        result['caller_frame_annotation'] = 123
        merged = merge_support_statistics([result, result])
        assert 'caller_frame_annotation' not in merged
        assert merged['totals']['frames'] == 2 and merged['totals']['sensor']['pixels'] == 16
        assert merged['summary'] == result['summary']
        assert merged['totals']['source_neighbor_bins']['exact_zero']['bilinear_weight_sum'] == 7.5
        # A tiny positive alpha is not exact zero and must remain in the first bin.
        tiny, *_ = statistics(torch.full((2, 2), 1e-12, dtype=dtype, device='cpu'), [(0, 0)])
        assert tiny['totals']['sensor']['exact_zero_pixels'] == 0
        assert tiny['totals']['source_bins']['0_to_.01']['pixels'] == 4
        # All-zero valid neighbors exclude padding-only vacuous truth.
        all_zero, *_ = statistics(torch.zeros((2, 2), dtype=dtype, device='cpu'), [(.5, .5), (-2, 0)])
        assert all_zero['totals']['pixel_groups']['all_positive_in_bounds_source_neighbors_zero']['pixels'] == 1
        assert all_zero['totals']['pixel_groups']['padding_only_no_positive_in_bounds_neighbor']['pixels'] == 1
        exact_edge, *_ = statistics(alpha, [(1, 1)])
        assert exact_edge['totals']['pixel_groups']['any_positive_weight_oob_padding_neighbor']['pixels'] == 0
        assert exact_edge['totals']['neighbor_entry_counts']['zero_weight_oob_padding'] == 3
        no_supplied, *_ = statistics(alpha, points, supplied=False)
        assert no_supplied['metadata']['warped_alpha_origin'] == 'cpu_grid_sample'
        assert no_supplied['totals']['sensor'] == result['totals']['sensor']
        # Test stored-dtype near-integer coordinate behavior against grid_sample.
        center = torch.tensor(-.5, dtype=dtype, device='cpu')
        nearby = torch.stack([torch.nextafter(center, torch.tensor(-1., dtype=dtype)), center,
            torch.nextafter(center, torch.tensor(0., dtype=dtype))])
        near_grid = torch.stack([nearby, torch.full_like(nearby, -.5)], dim=-1).reshape(1, 1, 3, 2)
        near = support_statistics(alpha, near_grid, prediction[:, :, :3], target[:, :, :3], crop_xy=(0, 0))
        assert near['checks']['cpu_manual_vs_cpu_grid_sample_max_abs_error'] <= (1e-7 if dtype == torch.float32 else 1e-15)
        assert near['checks']['cpu_manual_vs_cpu_grid_sample_zero_disagreement_pixels'] == 0
        cases[str(dtype)] = dict(expected_warped_alpha=warp.tolist(), expected_pixel_group_counts=expected_counts,
            source_zero_weight_sum=3.75, padding_weight_sum=2., all_exact_case_checks_zero=True,
            tiny_positive_not_zero=True, exact_edge_zero_weight_padding_excluded=True,
            supplied_warp_and_indicator_discrepancies_preserved=True,
            near_integer_checks=near['checks'], aggregation_counts_sums_and_means_passed=True,
            caller_annotations_not_misrepresented_as_aggregate=True, inputs_and_gradients_unchanged=True)
    assert not torch.cuda.is_initialized()
    record = dict(checks_passed=True, cases=cases, cuda_initialized=False, cpu_threads=2,
        source_sha256={str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__), ROOT / 'deployment/ir_probe_support_stats.py']},
        scope='Synthetic CPU tests of exact positive weights, pixel-center/border coordinates, mixed/all-zero support, positive and zero-weight padding, supplied-reference disagreement reporting and aggregation. No claim of CUDA bitwise coordinate equivalence.')
    out.write_text(json.dumps(record, indent=2))
    print(json.dumps(dict(checks_passed=True, output=str(out), source_sha256=record['source_sha256'], cuda_initialized=False)))


if __name__ == '__main__':
    main()
