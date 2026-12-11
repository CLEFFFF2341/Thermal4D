"""Detached CPU support statistics for an IR observation crop.

No renderer, optimizer, model or GPU operation is invoked here. Tensor inputs are
detached and copied to CPU. Source histograms have no target-coordinate error.
Source-neighbor error totals distribute SENSOR error by positive bilinear weight;
they are accounting statistics, not ground-truth source-coordinate supervision.
"""
import copy
from typing import Iterable

import torch
import torch.nn.functional as F

ALPHA_BIN_EDGES = (0., .01, .05, .2, .5, .8, 1.00001)
ALPHA_BIN_NAMES = ('exact_zero', '0_to_.01', '.01_to_.05', '.05_to_.2',
                   '.2_to_.5', '.5_to_.8', '.8_to_1')


def _cpu(value, name):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f'{name} must be a torch.Tensor')
    value = value.detach().to(device='cpu').contiguous()
    if not torch.isfinite(value).all():
        raise ValueError(f'{name} contains nonfinite values')
    return value


def _alpha_range(alpha, name):
    if not ((alpha >= 0) & (alpha <= ALPHA_BIN_EDGES[-1])).all():
        raise ValueError(f'{name} lies outside the frozen support-bin range [0, 1.00001]')


def _bin_masks(alpha):
    yield ALPHA_BIN_NAMES[0], alpha == 0
    for name, lower, upper in zip(ALPHA_BIN_NAMES[1:], ALPHA_BIN_EDGES[:-1], ALPHA_BIN_EDGES[1:]):
        yield name, (alpha > lower) & (alpha <= upper)


def _source_stats(alpha, mask):
    return dict(pixels=int(mask.sum()), alpha_sum=float(alpha[mask].double().sum()))


def _sensor_stats(alpha, absolute_error, squared_error, mask):
    return dict(pixels=int(mask.sum()), alpha_sum=float(alpha[mask].double().sum()),
        absolute_error_sum=float(absolute_error[mask].sum()),
        squared_error_sum=float(squared_error[mask].sum()))


def _neighbor_assignment(mask, weights, sampled, absolute_error, squared_error):
    # mask selects strictly positive-weight neighbors; out-of-bounds entries are
    # handled in a separate padding assignment, never a source-alpha bin.
    selected_weights = torch.where(mask, weights, 0).double()
    weight_per_pixel = selected_weights.sum(0)
    return dict(target_pixels_touched=int(mask.any(0).sum()), neighbor_entries=int(mask.sum()),
        bilinear_weight_sum=float(weight_per_pixel.sum()),
        weighted_alpha_sum=float((selected_weights * sampled.double()).sum()),
        weighted_absolute_error_sum=float((weight_per_pixel * absolute_error).sum()),
        weighted_squared_error_sum=float((weight_per_pixel * squared_error).sum()))


def _divide(value, denominator):
    return value / denominator if denominator else None


def _summarize(record):
    totals = record['totals']
    source, sensor = totals['source'], totals['sensor']
    result = dict(source_mean_alpha=_divide(source['alpha_sum'], source['pixels']),
        source_exact_zero_fraction=_divide(source['exact_zero_pixels'], source['pixels']),
        sensor_mean_alpha=_divide(sensor['alpha_sum'], sensor['pixels']),
        sensor_exact_zero_fraction=_divide(sensor['exact_zero_pixels'], sensor['pixels']),
        sensor_mae=_divide(sensor['absolute_error_sum'], sensor['pixels']),
        sensor_mse=_divide(sensor['squared_error_sum'], sensor['pixels']),
        source_bins={}, warped_bins={}, source_neighbor_bins={}, pixel_groups={}, supplied_support_groups={})
    for name, values in totals['source_bins'].items():
        result['source_bins'][name] = dict(mean_alpha=_divide(values['alpha_sum'], values['pixels']),
            pixel_fraction=_divide(values['pixels'], source['pixels']))
    for family in ['warped_bins', 'pixel_groups', 'supplied_support_groups']:
        for name, values in totals[family].items():
            result[family][name] = dict(mean_alpha=_divide(values['alpha_sum'], values['pixels']),
                pixel_fraction=_divide(values['pixels'], sensor['pixels']),
                mae=_divide(values['absolute_error_sum'], values['pixels']),
                mse=_divide(values['squared_error_sum'], values['pixels']))
    for name, values in totals['source_neighbor_bins'].items():
        weight = values['bilinear_weight_sum']
        result['source_neighbor_bins'][name] = dict(
            weighted_mean_source_alpha=_divide(values['weighted_alpha_sum'], weight),
            sensor_pixel_fraction_touched=_divide(values['target_pixels_touched'], sensor['pixels']),
            weight_fraction_of_sensor_pixels=_divide(weight, sensor['pixels']),
            assigned_mae=_divide(values['weighted_absolute_error_sum'], weight),
            assigned_mse=_divide(values['weighted_squared_error_sum'], weight))
    padding = totals['padding_neighbor_assignment']
    result['padding_weight_fraction'] = _divide(padding['bilinear_weight_sum'], sensor['pixels'])
    return result


@torch.no_grad()
def support_statistics(source_alpha, grid, prediction_crop, target_crop, *,
                       crop_xy=(48, 40), value_scale=255.0, warped_alpha=None,
                       source_support_weights=None):
    """Return compact additive support statistics, with no masks in the result.

    source_alpha: Hs x Ws, float32/float64 and in [0,1.00001].
    grid: 1 x Ht x Wt x 2, same floating dtype; align_corners=False, zeros padding.
    prediction_crop/target_crop: 3 x (Ht-2*py) x (Wt-2*px), normalized RGB.
    warped_alpha: optional ACTUAL renderer grid_sample(A) crop. Its values control
      warped bins and exact-zero counts. If omitted, CPU grid_sample is used.
    source_support_weights: optional actual grid_sample of three source maps
      [(A==0), (A>0), ones], cropped to 3xHc xWc. This identifies actual
      zero/nonzero-source influence without inferring it from warped A.
      CPU neighbor groups and supplied-reference groups are separately labeled.

    Exact-positive neighbor tests use CPU unnormalization in the stored grid
    dtype, not a float64 reinterpretation or an epsilon. CPU/manual/actual-warp
    discrepancies are reported, including zero-classification discrepancies;
    supplied GPU results are never silently replaced by a CPU approximation.
    """
    alpha = _cpu(source_alpha, 'source_alpha')
    coordinates = _cpu(grid, 'grid')
    prediction = _cpu(prediction_crop, 'prediction_crop')
    target = _cpu(target_crop, 'target_crop')
    if alpha.ndim != 2 or alpha.dtype not in (torch.float32, torch.float64):
        raise ValueError('source_alpha must be HxW float32 or float64')
    if coordinates.ndim != 4 or coordinates.shape[0] != 1 or coordinates.shape[-1] != 2:
        raise ValueError('grid must have shape 1xHt xWt x2')
    if coordinates.dtype != alpha.dtype:
        raise ValueError('grid and source_alpha must have the same dtype as grid_sample')
    if len(crop_xy) != 2 or any(int(v) != v or v < 0 for v in crop_xy):
        raise ValueError('crop_xy must contain two nonnegative integers')
    px, py = map(int, crop_xy)
    ht, wt = coordinates.shape[1:3]
    if ht <= 2 * py or wt <= 2 * px:
        raise ValueError('crop must leave positive target dimensions')
    crop_grid = coordinates[0, py:ht-py, px:wt-px]
    shape = (3, ht - 2 * py, wt - 2 * px)
    if tuple(prediction.shape) != shape or tuple(target.shape) != shape:
        raise ValueError(f'prediction and target must have cropped shape {shape}')
    if not isinstance(value_scale, (int, float)) or not 0 < value_scale < float('inf'):
        raise ValueError('value_scale must be positive and finite')
    _alpha_range(alpha, 'source_alpha')
    error = (prediction.double() - target.double()) * value_scale
    absolute_error, squared_error = error.abs().mean(0), error.square().mean(0)
    cpu_warped = F.grid_sample(alpha[None, None], crop_grid[None],
        mode='bilinear', padding_mode='zeros', align_corners=False)[0, 0]
    if warped_alpha is None:
        used_alpha, origin = cpu_warped, 'cpu_grid_sample'
    else:
        used_alpha, origin = _cpu(warped_alpha, 'warped_alpha'), 'supplied_actual_warp'
        if tuple(used_alpha.shape) != tuple(crop_grid.shape[:2]):
            raise ValueError('warped_alpha must already be the target crop, Hc x Wc')
    _alpha_range(used_alpha, 'warped_alpha')
    height, width = alpha.shape
    # Same align_corners=False unnormalization order as grid_sample's kernel.
    x = ((crop_grid[..., 0] + 1) * width - 1) / 2
    y = ((crop_grid[..., 1] + 1) * height - 1) / 2
    if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
        raise ValueError('grid coordinates overflowed source pixel coordinates')
    floor_x, floor_y = x.floor(), y.floor()
    fx, fy = x - floor_x, y - floor_y
    weight_values = [(1-fx)*(1-fy), fx*(1-fy), (1-fx)*fy, fx*fy]
    sample_values, validity = [], []
    for dx, dy in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        nx, ny = floor_x + dx, floor_y + dy
        valid = (nx >= 0) & (nx < width) & (ny >= 0) & (ny < height)
        # Clamp only gather indices, not the validity/coordinate/weight rules.
        gathered = alpha[ny.clamp(0, height-1).long(), nx.clamp(0, width-1).long()]
        sample_values.append(torch.where(valid, gathered, 0))
        validity.append(valid)
    weights = torch.stack(weight_values)
    sampled, valid = torch.stack(sample_values), torch.stack(validity)
    if not ((weights >= 0) & (weights <= 1)).all():
        raise ValueError('invalid bilinear weights')
    positive, zero_weight = weights > 0, weights == 0
    source_zero = valid & (sampled == 0)
    source_nonzero = valid & (sampled > 0)
    positive_zero = positive & source_zero
    positive_nonzero = positive & source_nonzero
    positive_padding = positive & ~valid
    positive_valid = positive & valid
    any_zero, any_nonzero = positive_zero.any(0), positive_nonzero.any(0)
    any_padding, any_valid = positive_padding.any(0), positive_valid.any(0)
    all_valid_zero = any_valid & ~any_nonzero  # Exclude padding-only vacuous truth.
    zero_weight_source_zero = zero_weight & source_zero
    zero_weight_source_nonzero = zero_weight & source_nonzero
    zero_weight_padding = zero_weight & ~valid
    zero_weight_zero_any = zero_weight_source_zero.any(0)
    manual_warped = (weights * sampled).sum(0)
    zero_weight_sum = torch.where(positive_zero, weights, 0).double().sum(0)
    nonzero_weight_sum = torch.where(positive_nonzero, weights, 0).double().sum(0)
    padding_weight_sum = torch.where(positive_padding, weights, 0).double().sum(0)
    groups = {
        'any_positive_weight_zero_source_neighbor': any_zero,
        'mixed_positive_weight_zero_and_nonzero_source_neighbors': any_zero & any_nonzero,
        'all_positive_in_bounds_source_neighbors_zero': all_valid_zero,
        'all_positive_neighbors_in_bounds_and_zero': all_valid_zero & ~any_padding,
        'all_positive_in_bounds_source_neighbors_zero_with_padding': all_valid_zero & any_padding,
        'any_positive_weight_oob_padding_neighbor': any_padding,
        'padding_only_no_positive_in_bounds_neighbor': ~any_valid & any_padding,
        'has_zero_weight_in_bounds_zero_neighbor_not_an_influence_test': zero_weight_zero_any,
        'zero_source_neighbors_only_at_zero_weight': zero_weight_zero_any & ~any_zero,
        'has_zero_weight_in_bounds_nonzero_neighbor_not_an_influence_test': zero_weight_source_nonzero.any(0),
        'has_zero_weight_oob_neighbor_not_padding_influence': zero_weight_padding.any(0),
    }
    all_source = torch.ones_like(alpha, dtype=torch.bool)
    all_sensor = torch.ones_like(used_alpha, dtype=torch.bool)
    source_total = _source_stats(alpha, all_source)
    source_total['exact_zero_pixels'] = int((alpha == 0).sum())
    sensor_total = _sensor_stats(used_alpha, absolute_error, squared_error, all_sensor)
    sensor_total['exact_zero_pixels'] = int((used_alpha == 0).sum())
    source_bins = {name: _source_stats(alpha, mask) for name, mask in _bin_masks(alpha)}
    warped_bins = {name: _sensor_stats(used_alpha, absolute_error, squared_error, mask)
        for name, mask in _bin_masks(used_alpha)}
    source_neighbor_bins = {name: _neighbor_assignment(positive_valid & mask, weights,
        sampled, absolute_error, squared_error) for name, mask in _bin_masks(sampled)}
    padding = _neighbor_assignment(positive_padding, weights, sampled, absolute_error, squared_error)
    pixel_groups = {}
    for name, mask in groups.items():
        pixel_groups[name] = _sensor_stats(used_alpha, absolute_error, squared_error, mask)
        pixel_groups[name].update(positive_zero_source_weight_sum=float(zero_weight_sum[mask].sum()),
            positive_nonzero_source_weight_sum=float(nonzero_weight_sum[mask].sum()),
            positive_padding_weight_sum=float(padding_weight_sum[mask].sum()))
    entry_masks = dict(positive_in_bounds_zero=positive_zero, positive_in_bounds_nonzero=positive_nonzero,
        positive_oob_padding=positive_padding, zero_weight_in_bounds_zero=zero_weight_source_zero,
        zero_weight_in_bounds_nonzero=zero_weight_source_nonzero, zero_weight_oob_padding=zero_weight_padding)
    counts = {name: int(mask.sum()) for name, mask in entry_masks.items()}
    counts['all_four_candidate_entries'] = weights.numel()
    if sum(v for k, v in counts.items() if k != 'all_four_candidate_entries') != weights.numel():
        raise AssertionError('Neighbor entry partition failed')
    if sum(v['pixels'] for v in source_bins.values()) != source_total['pixels']:
        raise AssertionError('Source alpha bins do not partition pixels')
    if sum(v['pixels'] for v in warped_bins.values()) != sensor_total['pixels']:
        raise AssertionError('Warped alpha bins do not partition pixels')
    assignments = list(source_neighbor_bins.values()) + [padding]
    supplied_groups, supplied_sums, supplied_checks = {}, {}, {}
    if source_support_weights is not None:
        support = _cpu(source_support_weights, 'source_support_weights')
        if tuple(support.shape) != shape:
            raise ValueError('source_support_weights must be cropped 3xHc xWc: zero/nonzero/inbounds')
        _alpha_range(support, 'source_support_weights')
        zero_ref, nonzero_ref, inbounds_ref = support
        reference_masks = {
            'any_positive_weight_zero_source_neighbor': zero_ref > 0,
            'mixed_positive_weight_zero_and_nonzero_source_neighbors': (zero_ref > 0) & (nonzero_ref > 0),
            'all_positive_in_bounds_source_neighbors_zero': (zero_ref > 0) & (nonzero_ref == 0),
            'no_positive_in_bounds_source_weight': inbounds_ref == 0,
        }
        supplied_groups = {name: _sensor_stats(used_alpha, absolute_error, squared_error, mask)
            for name, mask in reference_masks.items()}
        supplied_sums = dict(zero_source_weight_sum=float(zero_ref.double().sum()),
            nonzero_source_weight_sum=float(nonzero_ref.double().sum()),
            inbounds_source_weight_sum=float(inbounds_ref.double().sum()))
        for name, manual, reference in [('zero_source', zero_weight_sum, zero_ref),
                ('nonzero_source', nonzero_weight_sum, nonzero_ref),
                ('inbounds_source', zero_weight_sum + nonzero_weight_sum, inbounds_ref)]:
            supplied_checks[name + '_weight_manual_vs_supplied_max_abs_error'] = float((manual-reference.double()).abs().max())
            supplied_checks[name + '_positive_weight_manual_vs_supplied_disagreement_pixels'] = int(((manual > 0) != (reference > 0)).sum())
        supplied_checks['all_inbounds_zero_manual_vs_supplied_disagreement_pixels'] = int((all_valid_zero != reference_masks['all_positive_in_bounds_source_neighbors_zero']).sum())
        supplied_checks['supplied_zero_plus_nonzero_vs_inbounds_max_abs_error'] = float((zero_ref.double()+nonzero_ref.double()-inbounds_ref.double()).abs().max())
    record = dict(schema_version=1, metadata=dict(alpha_bin_edges=list(ALPHA_BIN_EDGES),
        alpha_bin_names=list(ALPHA_BIN_NAMES), positive_bin_rule='lower < A <= upper; exact A=0 is separate',
        align_corners=False, padding_mode='zeros', interpolation='bilinear', crop_xy=[px, py],
        source_hw=[height, width], target_grid_hw=[ht, wt], target_crop_hw=list(crop_grid.shape[:2]),
        grid_dtype=str(coordinates.dtype), source_alpha_dtype=str(alpha.dtype), warped_alpha_origin=origin,
        supplied_support_weights_present=source_support_weights is not None,
        supplied_support_channel_order=['zero_source_weight', 'nonzero_source_weight', 'inbounds_weight'],
        arithmetic_device='cpu', gradients_detached=True, error_value_scale=float(value_scale),
        error_definition='Per-target-pixel mean across RGB channels; float64 reductions; no pixel is discarded.',
        source_histogram_error='No target-coordinate error/SSE is assigned to the source_full histogram.',
        source_neighbor_error='SENSOR SSE/absolute error distributed by positive in-bounds bilinear weights, not source-coordinate ground-truth error. target_pixels_touched can overlap between bins.',
        zero_neighbor_rule='Only exactly positive bilinear weights can influence a target. Zero-weight candidates are separately counted and excluded from influence.',
        all_zero_rule='all_positive_in_bounds_source_neighbors_zero requires at least one positive in-bounds neighbor; padding-only pixels are excluded and separately reported.',
        group_reference_rule='pixel_groups use CPU reference weights; supplied_support_groups use actual supplied grid_sample indicator maps when present. Zero-weight-neighbor groups never imply influence. Padding entry classification remains the CPU reference: rounded inbounds weight alone cannot prove a tiny positive padding weight.',
        coordinate_numerics='CPU ((grid+1)*size-1)/2 in stored dtype. When an actual warp is supplied, CPU/GPU coordinate and zero-classification discrepancies are diagnostics, not equality assumptions.'),
        totals=dict(frames=1, source=source_total, sensor=sensor_total, source_bins=source_bins,
            warped_bins=warped_bins, source_neighbor_bins=source_neighbor_bins,
            padding_neighbor_assignment=padding, neighbor_entry_counts=counts, pixel_groups=pixel_groups,
            supplied_support_groups=supplied_groups, supplied_support_weight_sums=supplied_sums),
        checks=dict(cpu_manual_vs_cpu_grid_sample_max_abs_error=float((manual_warped.double()-cpu_warped.double()).abs().max()),
            cpu_manual_vs_used_warp_max_abs_error=float((manual_warped.double()-used_alpha.double()).abs().max()),
            cpu_manual_vs_cpu_grid_sample_zero_disagreement_pixels=int(((manual_warped == 0) != (cpu_warped == 0)).sum()),
            cpu_manual_vs_used_warp_zero_disagreement_pixels=int(((manual_warped == 0) != (used_alpha == 0)).sum()),
            bilinear_weight_partition_max_abs_error=float((weights.double().sum(0)-1).abs().max()),
            assigned_weight_vs_sensor_count_max_abs_error=abs(sum(v['bilinear_weight_sum'] for v in assignments)-sensor_total['pixels']),
            assigned_sse_vs_sensor_sse_max_abs_error=abs(sum(v['weighted_squared_error_sum'] for v in assignments)-sensor_total['squared_error_sum']),
            assigned_absolute_error_vs_sensor_error_max_abs_error=abs(sum(v['weighted_absolute_error_sum'] for v in assignments)-sensor_total['absolute_error_sum'])))
    record['checks'].update(supplied_checks)
    record['summary'] = _summarize(record)
    return record


def _add_totals(target, incoming):
    if target.keys() != incoming.keys():
        raise ValueError('Incompatible support-statistics totals')
    for key, value in incoming.items():
        if isinstance(value, dict):
            _add_totals(target[key], value)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            target[key] += value
        else:
            raise TypeError(f'Nonadditive total at {key}')


def merge_support_statistics(records: Iterable[dict]):
    """Sum counts/weights/errors, take check maxima, and recompute all means.

    Pixel groups overlap intentionally. Never sum their pixel counts to obtain
    a denominator; totals.sensor.pixels is the denominator for target fractions.
    Metadata must agree (including whether the actual warp was supplied).
    """
    iterator = iter(records)
    try:
        first = next(iterator)
        # Caller annotations are frame-local, not silently inherited aggregates.
        merged = {key: copy.deepcopy(first[key]) for key in ['schema_version', 'metadata', 'totals', 'checks']}
    except StopIteration as exc:
        raise ValueError('Cannot merge an empty sequence') from exc
    if merged['schema_version'] != 1:
        raise ValueError('Unsupported support-statistics schema')
    for record in iterator:
        if record['schema_version'] != 1 or record['metadata'] != merged['metadata']:
            raise ValueError('Support-statistics metadata differ')
        _add_totals(merged['totals'], record['totals'])
        if record['checks'].keys() != merged['checks'].keys():
            raise ValueError('Support-statistics checks differ')
        for name, value in record['checks'].items():
            if name.endswith('_max_abs_error'):
                merged['checks'][name] = max(merged['checks'][name], value)
            elif name.endswith('_pixels'):
                merged['checks'][name] += value
            else:
                raise ValueError(f'Unknown check reduction: {name}')
    merged['summary'] = _summarize(merged)
    return merged
