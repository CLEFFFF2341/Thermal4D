"""Staged caller policy for exact-zero directions rejected by frozen SH code.

Default behavior is the original strict function. The opt-in policy may exclude
only exact-zero direction rows independently certified as culled by the same
full-scene native SH0 preprocess. No epsilon, native-SH fallback, row deletion,
or gradient masking after an invalid division is used.

This module and its two relative dependencies contain only Torch arithmetic;
Framework and the native extension are not imported here. CPU tests may load
them in an isolated package namespace to avoid FasterGS4D.__init__ side effects.
"""
from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
import sys

import torch
from torch import Tensor

from .ConditionalSH import _conditional_position
from .SHRendering import prepare_rgb_sh

POLICIES = ('strict', 'native_culled_exact_zero')
NORM_ERROR = 'SH direction has zero or nonfinite norm'
NATIVE_SHA256 = 'a6f3241896769cee804dcdcac7b87c08a7cd75f1e2410fd389e28ef8263ff042'


def validate_sh_direction_policy(policy: str) -> str:
    if policy not in POLICIES:
        raise ValueError(f'Unknown RGB_SH_DIRECTION_POLICY: {policy!r}; expected one of {POLICIES}')
    return policy


def new_guard_statistics() -> dict:
    # Plain Python data remains serializable with the host's complete recovery.
    return {'schema': 'sh_zero_direction_guard.statistics.v1',
            'norm_failures': 0, 'exact_zero_events': 0, 'rejected_nonzero_events': 0,
            'probe_requests': 0, 'native_forward_attempts': 0, 'native_forward_returns': 0,
            'native_probe_validations': 0, 'native_probe_gaussians': 0,
            'native_probe_instances': 0, 'active_zero_rejections': 0,
            'accepted_events': 0, 'excluded_row_events': 0, 'max_excluded_rows': 0}


def _require(value, message):
    if not bool(value):
        raise ValueError(message)


def _tile_layout(n: int) -> tuple[int, int]:
    # Prefix: depth keys current/alternate, primitive indices current/alternate,
    # n_touched_tiles. Every uint32[N] array starts at absolute 128-byte alignment.
    stride = ((4*n + 127) // 128) * 128
    return 4*stride, 4*n


def _native_probe(parameters: dict[str, Tensor], settings, bad_indices: Tensor, statistics: dict) -> dict:
    """One real extra native forward; no backward, image use, or density writes."""
    n = parameters['spatial_means'].shape[0]
    # If every direction is invalid, either a native-active row must be rejected
    # or the backend sees its unsupported all-empty case. Fail before that call.
    _require(bad_indices.numel() < n, 'All-invalid native scene is outside the zero-direction guard scope')
    for name, value in parameters.items():
        _require(value.is_cuda and value.dtype == torch.float32 and value.is_contiguous()
                 and value.device == parameters['spatial_means'].device,
                 'Native visibility probe needs contiguous CUDA float32 input: ' + name)
    _require(parameters['raw_opacities'].shape == (n, 1)
             and torch.isfinite(parameters['raw_opacities']).all(), 'Invalid probe opacities')
    for name in ('w2c', 'cam_position', 'bg_color'):
        value = getattr(settings, name)
        _require(isinstance(value, Tensor) and value.is_cuda and value.dtype == torch.float32
                 and value.device == parameters['spatial_means'].device and torch.isfinite(value).all(),
                 'Invalid native probe camera tensor: ' + name)
    native = importlib.import_module('FasterGS4DCudaBackend._C')
    expected = Path(sys.executable).resolve().parent / 'Lib/site-packages/FasterGS4DCudaBackend/_C.cp311-win_amd64.pyd'
    _require(Path(native.__file__).resolve() == expected.resolve(), 'Unexpected loaded native backend path')
    with Path(native.__file__).open('rb') as stream:
        _require(hashlib.file_digest(stream, 'sha256').hexdigest() == NATIVE_SHA256,
                 'Unexpected loaded native backend SHA256')
    ordered = ('spatial_means', 'temporal_means', 'spatial_scales', 'temporal_scales',
               'left', 'right', 'raw_opacities', 'sh0', 'shrest')
    with torch.no_grad():
        statistics['native_forward_attempts'] += 1
        statistics['native_probe_gaussians'] += n
        returned = native.forward(*[parameters[name] for name in ordered],
                                  settings.w2c, settings.cam_position, settings.bg_color, 1,
                                  settings.width, settings.height, settings.focal_x, settings.focal_y,
                                  settings.center_x, settings.center_y, settings.near_plane,
                                  settings.far_plane, settings.timestamp)
        statistics['native_forward_returns'] += 1
        _require(len(returned) == 8, 'Unexpected native visibility ABI')
        buffers, instances = returned[1], int(returned[5])
        _require(buffers.dtype == torch.uint8 and buffers.ndim == 1 and buffers.is_contiguous(),
                 'Unexpected primitive byte buffer')
        _require(buffers.data_ptr() % 128 == 0, 'Unaligned primitive buffer base')
        offset, size = _tile_layout(n)
        _require(offset % 128 == 0 and buffers.numel() >= offset + size, 'Primitive tile buffer bounds differ')
        tiles = buffers.narrow(0, offset, size).view(torch.int32).to(device='cpu', dtype=torch.int64)
        maximum = ((settings.width + 15)//16) * ((settings.height + 15)//16)
        _require((tiles >= 0).all() and (tiles <= maximum).all(), 'Native tile count outside image bounds')
        _require(int(tiles.sum()) == instances, 'Native tile sum differs from n_instances')
        statistics['native_probe_validations'] += 1
        statistics['native_probe_instances'] += instances
        # The forward allocates/blends an image, but it is not inspected or used.
        del returned, buffers
        return {'n_touched_tiles': tiles, 'n_instances': instances}


def prepare_rgb_sh_guarded(spatial_means: Tensor, temporal_means: Tensor,
                           spatial_scales: Tensor, temporal_scales: Tensor,
                           left: Tensor, right: Tensor, sh0: Tensor, shrest: Tensor,
                           camera_position: Tensor, timestamp: float | Tensor,
                           active_bases: int, mode: str, *, policy: str = 'strict',
                           opacities: Tensor | None = None, rasterizer_settings=None,
                           statistics: dict | None = None, _probe=None) -> tuple[Tensor, Tensor, int]:
    """Run frozen preparation first, with an explicitly enabled narrow exception.

    ``_probe`` exists only for CPU routing tests; Renderer never supplies it.
    A test substitute proves no actual native visibility or image equivalence.
    The production probe counts the complete additional native forward itself.
    """
    validate_sh_direction_policy(policy)
    args = (spatial_means, temporal_means, spatial_scales, temporal_scales,
            left, right, sh0, shrest, camera_position, timestamp, active_bases, mode)
    if policy == 'strict' or mode == 'native' or active_bases == 1:
        return prepare_rgb_sh(*args)
    try:
        return prepare_rgb_sh(*args)
    except ValueError as error:
        if str(error) != NORM_ERROR:
            raise
    # The failed call's traceback and unused autograd graph are no longer held.
    # No loss/backward existed for this render. Earlier slots in the host batch
    # keep their existing partial gradients; only this SH preparation is retried.
    if statistics is None:
        statistics = new_guard_statistics()
    _require(statistics.get('schema') == 'sh_zero_direction_guard.statistics.v1', 'Unknown guard statistics schema')
    statistics['norm_failures'] += 1
    with torch.no_grad():
        t = timestamp if isinstance(timestamp, Tensor) else spatial_means.new_tensor(timestamp)
        position = spatial_means if mode == 'raw_bridge' else _conditional_position(
            spatial_means, temporal_means, spatial_scales, temporal_scales, left, right, t)
        vector = position - camera_position
        norm = torch.linalg.vector_norm(vector, dim=-1)
        invalid = ~torch.isfinite(norm) | (norm <= 0)
        exact_zero = torch.isfinite(vector).all(dim=-1) & (vector == 0).all(dim=-1) & (norm == 0)
        if not bool(invalid.any()) or not torch.equal(invalid, exact_zero):
            statistics['rejected_nonzero_events'] += 1
            raise ValueError(NORM_ERROR)
        bad_indices = torch.nonzero(invalid, as_tuple=False).flatten()
        good_indices = torch.nonzero(~invalid, as_tuple=False).flatten()
    statistics['exact_zero_events'] += 1
    _require(isinstance(opacities, Tensor) and rasterizer_settings is not None,
             'Opt-in zero-direction policy needs unchanged opacity and rasterizer settings')
    _require(torch.equal(rasterizer_settings.cam_position, camera_position)
             and float(rasterizer_settings.timestamp) == float(timestamp)
             and rasterizer_settings.active_sh_bases == active_bases,
             'Native probe and SH preparation camera/time/degree differ')
    parameters = {'spatial_means': spatial_means, 'temporal_means': temporal_means,
                  'spatial_scales': spatial_scales, 'temporal_scales': temporal_scales,
                  'left': left, 'right': right, 'sh0': sh0, 'shrest': shrest, 'raw_opacities': opacities}
    statistics['probe_requests'] += 1
    probe = _native_probe if _probe is None else _probe
    with torch.no_grad():
        proof = probe(parameters, rasterizer_settings, bad_indices, statistics)
        tiles = proof['n_touched_tiles']
        _require(isinstance(tiles, Tensor) and tiles.ndim == 1 and tiles.shape[0] == spatial_means.shape[0]
                 and tiles.dtype in (torch.int32, torch.int64) and tiles.device.type == 'cpu',
                 'Invalid native tile proof shape/type/device')
        _require((tiles >= 0).all() and int(tiles.sum()) == proof['n_instances'], 'Invalid native tile proof sum')
        if bool((tiles[bad_indices.cpu()] != 0).any()):
            statistics['active_zero_rejections'] += 1
            raise ValueError('Exact-zero SH direction remains active in native preprocessing')
    if good_indices.numel():
        good_args = tuple(value.index_select(0, good_indices) for value in args[:8])
        good_dc, _, good_active = prepare_rgb_sh(*good_args, camera_position, timestamp, active_bases, mode)
        _require(good_active == 1, 'Unexpected original prepared SH degree')
        # index_copy overwrites good rows: sh0 is not counted twice in backward.
        dc = sh0.clone().index_copy(0, good_indices, good_dc)
    else:
        # CPU/mock routing only: the production native probe rejects all-invalid.
        # An empty sum is exactly zero without evaluating potentially huge SH
        # values, and returns a zero Tensor gradient for the complete rest group.
        dc = sh0 + shrest[:, :0, :].sum()
    statistics['accepted_events'] += 1
    statistics['excluded_row_events'] += bad_indices.numel()
    statistics['max_excluded_rows'] = max(statistics['max_excluded_rows'], bad_indices.numel())
    return dc.contiguous(), shrest.new_empty((shrest.shape[0], 0, 3)), 1
