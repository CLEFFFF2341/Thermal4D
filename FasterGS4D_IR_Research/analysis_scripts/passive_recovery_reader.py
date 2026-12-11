"""Restricted passive reader for trusted, protocol-2 FasterGS recovery archives.

No project class/module is imported or reconstructed. This is NOT a general
untrusted-pickle sandbox. Real tensor loading is a library API only; CLI offers
ZIP/pickle inspection and a small synthetic CPU test, never real recovery.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path, PureWindowsPath
import pickle
import pickletools
import sys
import types
import zipfile

PROJECT_CLASSES = (
    ('Framework', 'ConfigParameterList'), ('Framework', 'ConfigWrapper'),
    ('Methods.FasterGS4D.FasterGS4DCudaBackend.FasterGS4DCudaBackend.torch_bindings.adam', 'FusedAdam'),
    ('Methods.FasterGS4D.Loss', 'FasterGS4DLoss'),
    ('Methods.FasterGS4D.Model', 'FasterGS4DModel'), ('Methods.FasterGS4D.Model', 'Gaussians'),
    ('Methods.FasterGS4D.Renderer', 'FasterGS4DRenderer'), ('Methods.FasterGS4D.Trainer', 'FasterGS4DTrainer'),
    ('Optim.Losses.utils', 'LossMetricItem'), ('Optim.Losses.utils', 'QualityMetricItem'),
    ('Optim.Samplers.DatasetSamplers', 'DatasetSampler'), ('Optim.Samplers.utils', 'RandomSequentialSampler'),
    ('Optim.lr_utils', 'LRDecayPolicy'),
)
FUNCTION_MARKERS = (
    ('Optim.Losses.DSSIM', 'fused_dssim'), ('torch.nn.functional', 'l1_loss'),
    ('torchmetrics.functional.image.psnr', 'peak_signal_noise_ratio'),
)
NUMERIC_GLOBALS = (
    ('torch', 'ByteStorage'), ('torch', 'FloatStorage'), ('torch', 'LongStorage'),
    ('torch._utils', '_rebuild_parameter'), ('torch._utils', '_rebuild_tensor_v2'),
    ('numpy', 'dtype'), ('numpy', 'ndarray'), ('numpy._core.multiarray', '_reconstruct'),
)
SIMPLE_GLOBALS = (
    ('__builtin__', 'dict'), ('__builtin__', 'set'), ('_codecs', 'encode'),
    ('collections', 'OrderedDict'), ('collections', 'defaultdict'), ('pathlib', 'WindowsPath'),
)
ALLOWED = set(PROJECT_CLASSES + FUNCTION_MARKERS + NUMERIC_GLOBALS + SIMPLE_GLOBALS)
PARAMETERS = ('_spatial_means', '_temporal_means', '_sh_coefficients_0', '_sh_coefficients_rest',
              '_spatial_scales', '_temporal_scales', '_left_isoclinic_rotations',
              '_right_isoclinic_rotations', '_opacities', 'thermal_dc')
THRESHOLDS = ('DENSIFICATION_GRAD_THRESHOLD', 'MAX_GAUSSIANS', 'DENSIFICATION_PERCENT_DENSE',
              'OPACITY_RESET_INTERVAL', 'DENSIFICATION_START_ITERATION', 'DENSIFICATION_END_ITERATION',
              'DENSIFICATION_INTERVAL', 'MIN_OPACITY_AFTER_TRAINING')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def scan_zip(path):
    """Read central directory + <=16MiB data.pkl only, never tensor storage."""
    path = Path(path).resolve()
    before = path.stat()
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        candidates = [item for item in entries if item.filename.endswith('/data.pkl')]
        require(len(candidates) == 1, 'Expected one torch ZIP data.pkl')
        item = candidates[0]
        require(item.file_size <= 16 * 1024 * 1024, 'Unexpectedly large pickle metadata')
        raw = archive.read(item)
        operations = list(pickletools.genops(raw))
        require([arg for op, arg, _ in operations if op.name == 'PROTO'] == [2], 'Only observed pickle protocol2 is supported')
        require(not any(op.name in ('STACK_GLOBAL', 'EXT1', 'EXT2', 'EXT4', 'PERSID') for op, _, _ in operations),
                'Unsupported global/persistent opcode')
        globals_found = sorted({tuple(arg.split(' ', 1)) for op, arg, _ in operations if op.name == 'GLOBAL'})
        unknown = set(globals_found) - ALLOWED
        require(not unknown, 'Unregistered pickle globals: ' + repr(sorted(unknown)))
        storages = [entry for entry in entries if '/data/' in entry.filename]
        require(all(entry.compress_type == zipfile.ZIP_STORED for entry in storages), 'Compressed storage cannot use this mmap reader')
        strings = {arg for op, arg, _ in operations if op.name in ('BINUNICODE', 'SHORT_BINUNICODE', 'UNICODE')}
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), 'Archive changed while scanning')
    return {'path': str(path), 'bytes': before.st_size, 'mtime_ns': before.st_mtime_ns,
            'pickle_record': item.filename, 'pickle_bytes': len(raw), 'pickle_sha256': hashlib.sha256(raw).hexdigest(),
            'pickle_protocol': 2, 'zip_records': len(entries), 'storage_records': len(storages),
            'globals': [module + ' ' + name for module, name in globals_found],
            'field_names_present': sorted(set(THRESHOLDS + PARAMETERS + ('trainer', 'next_iteration',
                'config_sha256', 'manifest_sha256', '_parameters', '_densification_info', 'percent_dense',
                'training_cameras_extent', 'research_launch')) & strings),
            'storage_payload_read': False, 'full_snapshot_sha256_verified': False}


def _merge_state(value):
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, tuple) and len(value) == 2:
        result = {}
        for component in value:
            require(component is None or isinstance(component, dict), 'Unsupported passive slot state')
            if component:
                require(not set(result).intersection(component), 'Duplicate passive slot keys')
                result.update(component)
        return result
    raise ValueError('Project state is neither dict nor (dict, slotdict)')


class PassiveObject:
    """Carries only serialized state; never acts as a Trainer/Module/Optimizer."""
    pickle_global = None

    def __new__(cls, *args, **kwargs):
        instance = object.__new__(cls)
        instance.saved_state = {}
        instance.constructor_arguments = (args, kwargs)
        return instance

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, value):
        self.saved_state = _merge_state(value)


class PassiveMapping(dict):
    """Framework Munch subclasses require SETITEMS; no attribute behavior copied."""
    pickle_global = None

    def __new__(cls, *args, **kwargs):
        instance = dict.__new__(cls)
        instance.saved_state = {}
        return instance

    def __setstate__(self, value):
        self.saved_state = _merge_state(value)


class InertFunction:
    def __init__(self, identifier):
        self.identifier = identifier

    def __call__(self, *args, **kwargs):
        raise RuntimeError('Saved function is a non-executable marker: ' + self.identifier)


def _latin1_encode(value, encoding='utf-8', errors='strict'):
    require(isinstance(value, str) and encoding in ('latin1', 'latin-1') and errors == 'strict', 'Unexpected byte reconstruction')
    return value.encode('latin1')


def _pickle_module(torch, numpy, replaced):
    table = {('__builtin__', 'dict'): dict, ('__builtin__', 'set'): set,
             ('_codecs', 'encode'): _latin1_encode, ('collections', 'OrderedDict'): collections.OrderedDict,
             ('collections', 'defaultdict'): collections.defaultdict, ('pathlib', 'WindowsPath'): PureWindowsPath,
             ('numpy', 'dtype'): numpy.dtype, ('numpy', 'ndarray'): numpy.ndarray,
             ('numpy._core.multiarray', '_reconstruct'): numpy._core.multiarray._reconstruct,
             ('torch._utils', '_rebuild_parameter'): torch._utils._rebuild_parameter,
             ('torch._utils', '_rebuild_tensor_v2'): torch._utils._rebuild_tensor_v2,
             **{('torch', name): getattr(torch, name) for name in ('ByteStorage', 'FloatStorage', 'LongStorage')}}
    for key in PROJECT_CLASSES:
        base = PassiveMapping if key[0] == 'Framework' else PassiveObject
        table[key] = type('Passive_' + key[1], (base,), {'pickle_global': key})
    for key in FUNCTION_MARKERS:
        table[key] = InertFunction('.'.join(key))

    class RestrictedUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            key = (module, name)
            require(key in table, f'Unregistered GLOBAL {module}.{name}')
            if key in PROJECT_CLASSES or key in FUNCTION_MARKERS:
                replaced.add(module + ' ' + name)
            return table[key]

    module = types.ModuleType('_passive_recovery_pickle')
    module.Unpickler = RestrictedUnpickler
    return module


def _project_modules():
    return sorted(name for name in sys.modules if name == 'Framework' or name.split('.')[0] in
                  ('Methods', 'Optim', 'Datasets', 'Cameras', 'CudaUtils'))


def state(obj):
    """Plain dict view of saved state, without invoking saved class behavior."""
    if isinstance(obj, PassiveMapping):
        values = dict(obj)
        for key, value in obj.saved_state.items():
            if key not in values:
                values[key] = value
        return values
    if isinstance(obj, PassiveObject):
        return obj.saved_state
    require(isinstance(obj, dict), 'Expected inert saved object or mapping')
    return obj


def field(obj, name, default=None):
    values = state(obj)
    if name in values:
        return values[name]
    for key in ('_parameters', '_buffers', '_modules'):
        container = values.get(key)
        if isinstance(container, dict) and name in container:
            return container[name]
    return default


def extract_structure(bundle):
    """Return raw tensors/scalars only; no activation, aggregate or recovery call."""
    require(isinstance(bundle, dict) and bundle.get('version') == 1, 'Unknown recovery bundle version')
    trainer = bundle['trainer']
    model = field(trainer, 'model')
    gaussians = field(model, 'gaussians')
    optimizer = field(gaussians, 'optimizer')
    return {'trainer_state': state(trainer), 'model_state': state(model), 'gaussians_state': state(gaussians),
            'parameters': {name: field(gaussians, name) for name in PARAMETERS},
            'densification_info': field(gaussians, '_densification_info'),
            'percent_dense': field(gaussians, 'percent_dense'),
            'training_cameras_extent': field(gaussians, 'training_cameras_extent'),
            'thresholds': {name: field(trainer, name) for name in THRESHOLDS},
            'next_iteration': bundle['next_iteration'], 'config_sha256': bundle['config_sha256'],
            'manifest_sha256': bundle['manifest_sha256'], 'research_launch': field(trainer, 'research_launch'),
            'optimizer_state': state(optimizer) if optimizer is not None else None}


def load_passive(path):
    """Future registered CPU audit API. Do not call on live/unaudited snapshots.

    Caller must independently bind full file SHA. mmap maps all storage lazily;
    tensors are mutable private mappings, not read-only Python objects.
    """
    require(not _project_modules(), 'Use a fresh process without imported project modules')
    inspected = scan_zip(path)
    import torch
    import numpy
    require(not torch.cuda.is_initialized(), 'CPU reader requires an uninitialized CUDA context')
    replaced = set()
    module = _pickle_module(torch, numpy, replaced)
    bundle = torch.load(str(Path(path).resolve()), map_location='cpu', mmap=True,
                        weights_only=False, pickle_module=module)
    after = scan_zip(path)
    require(inspected == after, 'Archive metadata changed while loading')
    require(not _project_modules() and not torch.cuda.is_initialized(), 'Project import or CUDA initialization occurred')
    return bundle, {'schema': 'passive_recovery.load.v1', 'archive': inspected,
        'replaced_globals': sorted(replaced), 'map_location': 'cpu', 'mmap': True, 'weights_only': False,
        'original_project_setstate_executed': False, 'optimizer_step_converted': False,
        'restoration_or_rng_set_called': False, 'project_modules_imported': [], 'cuda_initialized': False,
        'parameter_values_examined_by_reader': False, 'torch_version': torch.__version__,
        'not_a_general_untrusted_pickle_sandbox': True,
        'reader_sha256': file_sha(__file__)}


def self_test():
    import random
    import tempfile
    import torch
    import numpy as np
    require(not _project_modules() and not torch.cuda.is_initialized(), 'Synthetic test requires clean CPU process')
    original_modules = dict(sys.modules)
    checks = []
    def forbid(*args, **kwargs):
        raise AssertionError('Original project class behavior executed')
    def fixture_class(module_name, name, mapping=False):
        pieces = module_name.split('.')
        for count in range(1, len(pieces) + 1):
            fullname = '.'.join(pieces[:count])
            if fullname not in sys.modules:
                created = types.ModuleType(fullname)
                sys.modules[fullname] = created
                if count > 1:
                    setattr(sys.modules['.'.join(pieces[:count - 1])], pieces[count - 1], created)
        cls = type(name, (dict if mapping else object,), {'__module__': module_name, '__setstate__': forbid})
        setattr(sys.modules[module_name], name, cls)
        return cls
    with tempfile.TemporaryDirectory(prefix='passive_recovery_synthetic_') as temporary:
        path = Path(temporary) / 'synthetic.resume'
        try:
            classes = {key: fixture_class(*key, mapping=key[0] == 'Framework') for key in PROJECT_CLASSES}
            parameter = torch.nn.Parameter(torch.arange(12, dtype=torch.float32)[3:9].reshape(2, 3))
            optimizer = classes[PROJECT_CLASSES[2]]()
            optimizer.state = {parameter: {'step': 5, 'exp_avg': torch.zeros_like(parameter), 'exp_avg_sq': torch.ones_like(parameter)}}
            optimizer.param_groups = [{'params': [parameter], 'name': 'spatial_means', 'lr': .001}]
            gaussians = classes[('Methods.FasterGS4D.Model', 'Gaussians')]()
            gaussians._parameters = collections.OrderedDict(_spatial_means=parameter)
            gaussians._parameters['_temporal_means'] = parameter[:, :1]
            gaussians._densification_info = torch.tensor([[1., 2.], [3., 4.]])
            gaussians.percent_dense = .01; gaussians.training_cameras_extent = 1.25; gaussians.optimizer = optimizer
            model = classes[('Methods.FasterGS4D.Model', 'FasterGS4DModel')]()
            model._modules = {'gaussians': gaussians}; model.num_iterations_trained = 5; model.model_name = 'SYNTHETIC'
            trainer = classes[('Methods.FasterGS4D.Trainer', 'FasterGS4DTrainer')]()
            trainer.model = model; trainer.DENSIFICATION_GRAD_THRESHOLD = .0002; trainer.MAX_GAUSSIANS = 99
            trainer.LOSS = classes[('Framework', 'ConfigParameterList')](LAMBDA_L1=.8)
            trainer.LOSS.state_note = 'SYNTHETIC dict-subclass state'
            trainer.loss_function = torch.nn.functional.l1_loss
            trainer.research_launch = {'fixture': True, 'config_path': PureWindowsPath('E:/synthetic.yaml')}
            # Real archive uses WindowsPath; keep the synthetic archive on its exact whitelist.
            trainer.research_launch['config_path'] = Path('E:/synthetic.yaml')
            bundle = {'version': 1, 'trainer': trainer, 'next_iteration': 5, 'config_sha256': 'a' * 64,
                      'manifest_sha256': 'b' * 64, 'rng_numpy': np.random.get_state(), 'rng_torch': torch.get_rng_state()}
            torch.save(bundle, path, pickle_protocol=2)
        finally:
            for name in list(sys.modules):
                if name not in original_modules and (name == 'Framework' or name.split('.')[0] in ('Methods', 'Optim')):
                    del sys.modules[name]
        before_sha = file_sha(path)
        python_rng, numpy_rng, torch_rng = random.getstate(), np.random.get_state(), torch.get_rng_state().clone()
        loaded, info = load_passive(path)
        structure = extract_structure(loaded)
        actual = structure['parameters']['_spatial_means']
        require(actual.device.type == 'cpu' and torch.equal(actual, parameter), 'Synthetic CPU tensor reconstruction failed')
        checks.append('small_cpu_tensor_exact_and_project_setstate_never_run')
        saved_optimizer = structure['optimizer_state']
        require(saved_optimizer['param_groups'][0]['params'][0] is actual and next(iter(saved_optimizer['state'])) is actual,
                'Parameter/optimizer aliases were lost')
        require(type(saved_optimizer['state'][actual]['step']) is int, 'Passive optimizer converted integer step')
        checks.append('optimizer_alias_and_integer_step_preserved')
        view = structure['parameters']['_temporal_means']
        require(actual.storage_offset() == 3 and actual.stride() == (3, 1) and view.storage_offset() == 3 and
                view.stride() == (3, 1) and view.untyped_storage().data_ptr() == actual.untyped_storage().data_ptr(),
                'Tensor storage view offset/stride/alias changed')
        checks.append('nonzero_tensor_storage_offset_stride_and_view_alias_preserved')
        require(structure['thresholds']['MAX_GAUSSIANS'] == 99 and structure['parameters']['thermal_dc'] is None and
                state(field(loaded['trainer'], 'LOSS'))['LAMBDA_L1'] == .8 and
                state(field(loaded['trainer'], 'LOSS'))['state_note'] == 'SYNTHETIC dict-subclass state',
                'Saved scalars/SETITEMS/state fields/missing field differ')
        checks.append('dict_subclass_setitems_state_merge_scalars_and_absent_parameters_preserved')
        require(random.getstate() == python_rng and np.array_equal(np.random.get_state()[1], numpy_rng[1]) and
                np.random.get_state()[0] == numpy_rng[0] and np.random.get_state()[2:] == numpy_rng[2:] and
                torch.equal(torch.get_rng_state(), torch_rng), 'Loading consumed RNG')
        checks.append('python_numpy_torch_rng_not_consumed_or_restored')
        with torch.no_grad():
            actual[0, 0] = -123
        require(file_sha(path) == before_sha, 'mmap tensor write changed source checkpoint')
        checks.append('private_mmap_write_does_not_change_source_file')
        marker = field(loaded['trainer'], 'loss_function')
        require(isinstance(marker, InertFunction), 'Stored loss function was not substituted')
        try:
            marker()
        except RuntimeError:
            checks.append('saved_callable_marker_cannot_execute')
        else:
            raise AssertionError('Callable marker executed')
        module = _pickle_module(torch, np, set())
        import io
        try:
            module.Unpickler(io.BytesIO(b'\x80\x02cos\nsystem\n.')).load()
        except ValueError:
            checks.append('unknown_global_rejected_without_execution')
        else:
            raise AssertionError('Unknown GLOBAL accepted')
        require(not _project_modules() and not torch.cuda.is_initialized(), 'Test imported project or initialized CUDA')
        checks.append('no_project_import_no_cuda_context')
        return {'schema': 'passive_recovery.cpu_checks.v1', 'all_passed': True, 'synthetic_only': True,
                'real_snapshot_tensors_loaded': False, 'checks': checks, 'reader_sha256': file_sha(__file__),
                'torch_version': torch.__version__, 'cuda_initialized': False, 'project_imports': [],
                'synthetic_load_info': info}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--scan', type=Path)
    mode.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    result = self_test() if args.self_test else scan_zip(args.scan)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
