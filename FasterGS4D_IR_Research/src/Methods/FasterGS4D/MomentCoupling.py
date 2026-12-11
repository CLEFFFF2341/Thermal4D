"""Isolated moment-coupling diagnostics. No Trainer/Model/native-backend patches.

Import and CPU hook use do not compile or initialize CUDA. Explicit step/load_backend
requires float32 CUDA tensors on the default stream and lazily builds a separately
named extension under this repository's .runtime directory. No persistent task state.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import sys

import torch

ROOT = Path(__file__).resolve().parents[3]
SOURCE_DIR = Path(__file__).with_name('MomentCouplingCuda')
SHARED_GROUPS = ('spatial_means', 'temporal_means', 'opacities', 'spatial_scales',
                 'temporal_scales', 'left_isoclinic_rotations', 'right_isoclinic_rotations')
MODES = {'joint_control': 0, 'sumsq': 1, 'noncancel': 2}
CUDA_FLAGS = ('-std=c++17', '-O3', '-use_fast_math', '-gencode=arch=compute_89,code=sm_89')
CXX_FLAGS = ('/std:c++17', '/O2') if os.name == 'nt' else ('-std=c++17', '-O3')
_BACKEND = None
_DLL_HANDLES = []


def require(value, message):
    if not value:
        raise ValueError(message)


def source_paths():
    return {'module': str(Path(__file__).resolve()), 'cpp': str(SOURCE_DIR / 'bindings.cpp'),
            'cuda': str(SOURCE_DIR / 'moment.cu')}


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def build_layout():
    """Current installed Conda libtorch layout, with no external header fallback."""
    prefix = Path(sys.prefix).resolve()
    include = prefix / 'Library/include'
    library = prefix / 'Library/lib'
    api_include = include / 'torch/csrc/api/include'
    required = [include / 'torch/extension.h', api_include / 'torch/all.h',
                include / 'ATen/ATen.h', include / 'c10/cuda/CUDAFunctions.h',
                include / 'c10/cuda/CUDAStream.h', include / 'c10/cuda/CUDAException.h',
                include / 'pybind11/pybind11.h',
                *(library / (name + '.lib') for name in ('c10', 'c10_cuda', 'torch', 'torch_cpu', 'torch_cuda')),
                Path(torch.__file__).resolve().parent / 'lib/torch_python.lib',
                prefix / 'libs' / f'python{sys.version_info.major}{sys.version_info.minor}.lib']
    for path in required:
        require(path.is_file(), f'Installed Conda build dependency is missing: {path}')
    return {'include_paths': [str(include), str(api_include)],
            'extra_ldflags': [f'/LIBPATH:{library}'],
            'required_files': [str(path) for path in required],
            'scope': 'Existing current-prefix split Conda libtorch headers/import libraries; no copies or external fallback'}


def backend_metadata():
    return {'source_sha256': {path: file_sha(path) for path in source_paths().values()},
            'cuda_flags': list(CUDA_FLAGS), 'cxx_flags': list(CXX_FLAGS), 'block_size': 256,
            'build_layout': build_layout(),
            'stream_policy': 'default stream only; native private-head kernel also uses legacy default stream',
            'torch_version': torch.__version__, 'torch_cuda_version': torch.version.cuda,
            'loaded_pyd': str(Path(_BACKEND.__file__).resolve()) if _BACKEND is not None else None,
            'loaded_pyd_sha256': file_sha(_BACKEND.__file__) if _BACKEND is not None else None}


def _default_stream(device):
    require(device.type == 'cuda', 'Moment step requires CUDA; CPU hooks and reference tests are separate')
    require(torch.cuda.current_device() == device.index, 'Current CUDA device must equal the optimizer device')
    require(torch.cuda.current_stream(device).cuda_stream == torch.cuda.default_stream(device).cuda_stream,
            'Non-default streams are unsupported by this diagnostic/native-head combination')


def load_backend():
    global _BACKEND
    require(torch.cuda.is_available(), 'CUDA required for explicit JIT load')
    device = torch.device('cuda', torch.cuda.current_device())
    _default_stream(device)
    if _BACKEND is not None:
        return _BACKEND
    require(torch.cuda.get_device_capability(device) == (8, 9), 'This isolated build matches the verified native SM89 build only')
    require(shutil.which('ninja') is not None, 'ninja is not on this process PATH; configure the local launch environment')
    require(os.name != 'nt' or shutil.which('cl') is not None, 'MSVC cl is not on this process PATH; configure the local launch environment')
    from torch.utils.cpp_extension import load
    metadata = backend_metadata()
    key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:16]
    name = f'moment_coupling_diagnostic_{key}'
    directory = ROOT / '.runtime/moment_coupling' / key
    directory.mkdir(parents=True, exist_ok=True)
    _BACKEND = load(name=name, sources=[source_paths()['cpp'], source_paths()['cuda']],
                    extra_cflags=list(CXX_FLAGS), extra_cuda_cflags=list(CUDA_FLAGS),
                    extra_include_paths=metadata['build_layout']['include_paths'],
                    extra_ldflags=metadata['build_layout']['extra_ldflags'],
                    build_directory=str(directory), with_cuda=True, verbose=True)
    require(Path(_BACKEND.__file__).resolve().is_relative_to(directory.resolve()), 'JIT escaped isolated build directory')
    return _BACKEND


def native_backend():
    if os.name == 'nt' and not _DLL_HANDLES:
        _DLL_HANDLES.append(os.add_dll_directory(str(Path(sys.prefix) / 'Library/bin')))
    return importlib.import_module('FasterGS4DCudaBackend._C')


def parameter_groups(optimizer):
    result = {}
    for group in optimizer.param_groups:
        name = group.get('name')
        require(isinstance(name, str) and name not in result and len(group['params']) == 1, 'Expected unique named single-tensor groups')
        result[name] = group
    require(set(SHARED_GROUPS).issubset(result), 'All seven shared groups are required')
    return result


@dataclass(frozen=True)
class TaskGradients:
    parameter: torch.Tensor
    rgb: torch.Tensor | None
    ir: torch.Tensor | None
    total: torch.Tensor | None
    rgb_calls: int
    ir_calls: int


class TaskGradientCache:
    """Temporary observational hooks; .grad accumulation is left entirely native."""
    def __init__(self, optimizer):
        groups = parameter_groups(optimizer)
        self.parameters = {name: groups[name]['params'][0] for name in SHARED_GROUPS}
        self.values = {name: {'rgb': None, 'ir': None} for name in SHARED_GROUPS}
        self.calls = {name: {'rgb': 0, 'ir': 0} for name in SHARED_GROUPS}
        self.phase_calls = {'rgb': 0, 'ir': 0}
        self._phase = None
        self._handles = []
        self._entered = False

    def __enter__(self):
        require(not self._entered, 'A cache can only be entered once')
        self._entered = True
        try:
            for name, parameter in self.parameters.items():
                require(parameter.dtype == torch.float32 and parameter.is_contiguous() and parameter.requires_grad, 'Shared parameters must be contiguous float32 with gradients enabled')
                require(parameter.grad is None, 'Task cache requires a fresh batch with shared .grad=None')
                if parameter.is_cuda:
                    _default_stream(parameter.device)
                def capture(gradient, name=name):
                    require(self._phase in ('rgb', 'ir'), 'Shared backward occurred outside an explicit task phase')
                    task = self._phase
                    with torch.no_grad():
                        if self.values[name][task] is None:
                            self.values[name][task] = gradient.detach().clone(memory_format=torch.contiguous_format)
                        else:
                            self.values[name][task].add_(gradient.detach())
                    self.calls[name][task] += 1
                    return None
                self._handles.append(parameter.register_hook(capture))
        except BaseException:
            self.close()
            raise
        return self

    @contextmanager
    def phase(self, task):
        require(self._handles and self._phase is None and task in ('rgb', 'ir'), 'Invalid/nested task phase')
        for parameter in self.parameters.values():
            if parameter.is_cuda:
                _default_stream(parameter.device)
        self._phase = task
        self.phase_calls[task] += 1
        try:
            yield
        finally:
            self._phase = None

    def snapshot(self):
        require(self._entered and self._phase is None, 'Snapshot only after completed backward calls')
        clone = lambda value: None if value is None else value.detach().clone(memory_format=torch.contiguous_format)
        return {name: TaskGradients(parameter, clone(self.values[name]['rgb']), clone(self.values[name]['ir']),
                    clone(parameter.grad), self.calls[name]['rgb'], self.calls[name]['ir'])
                for name, parameter in self.parameters.items()}

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._phase = None

    def __exit__(self, *_):
        self.close()


def _tensor(tensor, parameter, label):
    require(isinstance(tensor, torch.Tensor) and tensor.dtype == torch.float32 and tensor.device == parameter.device
            and tensor.shape == parameter.shape and tensor.is_contiguous() and tensor.layout == torch.strided,
            f'{label}: dtype/device/shape/layout/contiguity mismatch')
    require(bool(torch.isfinite(tensor).all().item()), f'{label}: nonfinite tensor')


def reject_aliases(named_tensors):
    """Contiguous byte ranges, including cross-group and offset-slice overlaps."""
    intervals = sorted((str(value.device), value.data_ptr(), value.data_ptr() + value.numel() * value.element_size(), name)
                       for name, value in named_tensors if value.numel())
    for left, right in zip(intervals, intervals[1:]):
        require(left[0] != right[0] or left[2] <= right[1], f'Tensor storage overlap: {left[3]} / {right[3]}')


@torch.no_grad()
def step(optimizer, bundle, mode='joint_control'):
    """One real Adam step. Probe must restore the same S before each alternative.

    private heads use the installed native kernel. No LR/dose matching is done here.
    Validation precedes any optimizer state initialization or parameter mutation.
    """
    require(mode in MODES and set(bundle) == set(SHARED_GROUPS), 'Invalid mode/shared cache keys')
    groups = parameter_groups(optimizer)
    active, skipped, aliases = [], [], []
    device = None
    for name, group in groups.items():
        parameter = group['params'][0]
        require(parameter.dtype == torch.float32 and parameter.is_contiguous(), f'{name}: float32 contiguous parameter required')
        aliases.append((name + '.parameter', parameter))
        if name in bundle:
            cached = bundle[name]
            require(cached.parameter is parameter, f'{name}: stale cache after topology/parameter replacement')
            require((parameter.grad is None) == (cached.total is None), f'{name}: grad=None changed since capture')
            for key in ('rgb', 'ir', 'total'):
                value = getattr(cached, key)
                if value is not None:
                    _tensor(value, parameter, name + '.cached_' + key)
                    aliases.append((name + '.cached_' + key, value))
            if parameter.grad is not None:
                _tensor(parameter.grad, parameter, name + '.total')
                require(torch.equal(parameter.grad.view(torch.int32), cached.total.view(torch.int32)),
                        f'{name}: current total gradient differs from capture')
        # Skipped groups must remain unchanged, so their state/cache storage also
        # participates in the global overlap check before any active update.
        state = optimizer.state.get(parameter, {})
        if state:
            require(set(state) == {'step', 'exp_avg', 'exp_avg_sq'} and type(state['step']) is int
                    and 0 <= state['step'] < 2147483647, 'Expected native integer-step m/v state; normalize restored step explicitly')
            for key in ('exp_avg', 'exp_avg_sq'):
                _tensor(state[key], parameter, name + '.' + key)
                aliases.append((name + '.' + key, state[key]))
            require(bool((state['exp_avg_sq'] >= 0).all().item()), 'Negative second moment')
        if parameter.grad is None or parameter.numel() == 0:
            skipped.append(name)
            continue
        device = parameter.device if device is None else device
        require(parameter.device == device, 'Mixed optimizer devices are unsupported')
        _default_stream(device)
        _tensor(parameter, parameter, name + '.parameter')
        _tensor(parameter.grad, parameter, name + '.total')
        aliases.append((name + '.total', parameter.grad))
        require(math.isfinite(group['lr']) and group['lr'] >= 0 and math.isfinite(group['eps']) and group['eps'] > 0,
                'Invalid learning rate/epsilon')
        require(all(math.isfinite(beta) and 0 <= beta < 1 for beta in group['betas']), 'Invalid betas')
        require(not group.get('amsgrad', False) and not group.get('maximize', False) and not group.get('weight_decay', 0), 'Unsupported Adam variant')
        if name in bundle:
            cached = bundle[name]
            require(cached.rgb is not None or cached.ir is not None, 'Active shared total has no task gradient')
            q = torch.zeros_like(parameter)
            for value in (cached.rgb, cached.ir):
                if value is not None:
                    q.add_(value.square())
            require(bool(torch.isfinite(q).all().item()) and bool(torch.isfinite(parameter.grad.square()).all().item()), 'Second-moment increment overflows float32')
        active.append((name, group, parameter))
    reject_aliases(aliases)
    backend = load_backend() if any(name in bundle for name, _, _ in active) else None
    native = native_backend() if any(name not in bundle for name, _, _ in active) else None
    for name, group, parameter in active:
        state = optimizer.state[parameter]
        if not state:
            state.update(step=0, exp_avg=torch.zeros_like(parameter), exp_avg_sq=torch.zeros_like(parameter))
        next_step = state['step'] + 1
        if name in bundle:
            cached = bundle[name]
            empty = parameter.new_empty(0)
            backend.moment_step(parameter.grad, cached.rgb if cached.rgb is not None else empty,
                                cached.ir if cached.ir is not None else empty, parameter,
                                state['exp_avg'], state['exp_avg_sq'], next_step,
                                group['lr'], *group['betas'], group['eps'], MODES[mode])
        else:
            native.adam_step(parameter.grad, parameter, state['exp_avg'], state['exp_avg_sq'], next_step,
                             group['lr'], *group['betas'], group['eps'])
        state['step'] = next_step
    return {'mode': mode, 'updated_groups': [name for name, _, _ in active], 'skipped_groups': skipped,
            'backend': backend_metadata() if backend is not None else None}
