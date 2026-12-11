"""Phase08 Trainer adapter around the frozen, strict phase07 Adam step.

Only enabled training imports this module. Persistent Trainer data is JSON-only;
task tensors/hooks are local to TrainingStep and never enter a checkpoint.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import weakref

from . import MomentCoupling as coupling

ROOT = Path(__file__).resolve().parents[3]
GATE = ROOT / 'reports/moment_coupling_numerical_checks.json'
PROTOCOL = ROOT / 'reports/PROTOCOL_08_MOMENT_TRAINING.md'
MANIFEST = ROOT / 'data/validation/alignment.json'
MODES = ('joint_control', 'sumsq', 'noncancel')
PRIVATE = ('sh_coefficients_0', 'sh_coefficients_rest', 'thermal_dc')
GROUPS = (*coupling.SHARED_GROUPS, *PRIVATE)
SCHEMA = 'moment_training.audit.v1'
_VERIFIED = weakref.WeakKeyDictionary()


def require(value, message):
    if not value:
        raise ValueError(message)


def validate_configuration(trainer, dataset=None):
    mode = getattr(trainer, 'MOMENT_MODE', 'native')
    require(mode == 'native' or mode in MODES, f'Unknown MOMENT_MODE: {mode}')
    if mode == 'native':
        return mode
    require(trainer.BATCH_SIZE == 4 and trainer.THERMAL_WEIGHT == .1,
            'Moment training requires batch4 and first IR weight .1')
    require(getattr(trainer, 'THERMAL_BATCH_MODE', 'first') == 'first'
            and not trainer.THERMAL_DYNAMIC and not trainer.THERMAL_PROJECT
            and trainer.GUIDANCE_MODE == 'none', 'Unsupported moment/thermal/guidance combination')
    require(trainer.LOSS.LAMBDA_L1 == .8 and trainer.LOSS.LAMBDA_DSSIM == .2,
            'Moment training requires the frozen native RGB loss')
    require(not trainer.RUN_VALIDATION and not trainer.WANDB.ACTIVATE and not trainer.GUI.ACTIVATE,
            'Moment training cannot enable validation/online display callbacks')
    if dataset is not None:
        require((Path(dataset.dataset_path) / 'alignment.json').resolve() == MANIFEST.resolve(),
                'Moment training requires the original validation manifest, not wrong-time data')
    return mode


def parameter_identity(trainer):
    """Identity plus storage, including opacity reset retaining Parameter id."""
    gaussians = trainer.model.gaussians
    groups = coupling.parameter_groups(gaussians.optimizer)
    require(set(groups) == set(GROUPS), 'Expected seven shared and three static private groups')
    result = {}
    for name, group in groups.items():
        parameter = group['params'][0]
        attribute = name if name == 'thermal_dc' else '_' + name
        require(parameter is getattr(gaussians, attribute), f'{name}: Model/optimizer Parameter differs')
        result[name] = (id(parameter), parameter.data_ptr(), parameter.untyped_storage()._cdata,
                        tuple(parameter.shape), tuple(parameter.stride()), parameter.storage_offset(),
                        str(parameter.device), str(parameter.dtype), parameter._version)
    return result


def runtime_identity():
    """Verify the already-passed numerical gate, then the actual loaded binaries."""
    import Framework
    gate = json.loads(GATE.read_text(encoding='utf-8'))
    require(all(gate.get(key) is True for key in ('all_passed', 'gpu_requested', 'cuda_initialized',
            'native_bitwise_joint_control', 'joint_control_native_bitwise', 'original_bound_files_unchanged')),
            'A complete passed GPU numerical gate is required')
    bindings = gate['bindings']
    require(isinstance(bindings, dict) and bool(bindings), 'Missing numerical gate bindings')
    require(all(str(Path(path).resolve()) in bindings for path in coupling.source_paths().values()),
            'Gate does not bind the moment implementation')
    for path, digest in bindings.items():
        require(coupling.file_sha(path) == digest, f'Numerical gate dependency changed: {path}')
    for module in (coupling.load_backend(), coupling.native_backend()):
        path = str(Path(module.__file__).resolve())
        require(path in bindings and coupling.file_sha(path) == bindings[path], 'Loaded backend differs from numerical gate')
    backend = coupling.backend_metadata()
    require(backend == gate['gpu']['backend'], 'Loaded backend/runtime metadata differs from numerical gate')
    config_path = Path(Framework.config.path).resolve()
    require((Path(Framework.config.DATASET.PATH) / 'alignment.json').resolve() == MANIFEST.resolve(),
            'Configured data must be the original validation manifest')
    sources = (Path(__file__).resolve(), Path(__file__).with_name('Trainer.py').resolve())
    return {'numerical_gate_path': str(GATE.resolve()), 'numerical_gate_sha256': coupling.file_sha(GATE),
            'bound_file_sha256': bindings, 'backend_metadata': backend,
            'implementation_sha256': {str(path): coupling.file_sha(path) for path in sources},
            'config_path': str(config_path), 'config_sha256': coupling.file_sha(config_path),
            'manifest_path': str(MANIFEST.resolve()), 'manifest_sha256': coupling.file_sha(MANIFEST),
            'protocol08_path': str(PROTOCOL.resolve()), 'protocol08_sha256': coupling.file_sha(PROTOCOL)}


def write_audit(trainer):
    path = Path(trainer.output_directory) / 'moment_training_audit.json'
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(trainer.moment_training_audit, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def initialize(trainer, dataset=None):
    """Called at setup and first enabled iteration after every process restore."""
    mode = validate_configuration(trainer, dataset)
    if mode == 'native':
        return None
    verified = _VERIFIED.get(trainer)
    if verified is not None:
        require(verified == mode, 'MOMENT_MODE changed within a running Trainer')
        require(trainer.moment_training_audit['mode'] == mode, 'Persistent audit mode changed')
        return trainer.moment_training_audit
    parameter_identity(trainer)
    # Strip library-specific scalar/string subclasses before trainer pickling.
    identity = json.loads(json.dumps(runtime_identity(), allow_nan=False))
    audit = getattr(trainer, 'moment_training_audit', None)
    if audit is None:
        require(trainer.model.num_iterations_trained == 0, 'Cannot resume enabled mode without its audit/history')
        audit = {'schema': SCHEMA, 'mode': mode, 'batch_size': 4, 'thermal_weight': .1,
                 'complete': False, 'completed_steps': 0, 'last_completed_iteration': None,
                 'phase_counts': {'rgb': 0, 'ir': 0}, 'rgb_view_observations': 0, 'ir_view_observations': 0,
                 'thermal_loss_coefficient_sum': 0., 'native_total_gradient_not_replaced': True,
                 'hooks_removed_after_every_step': True, 'updated_group_counts': dict.fromkeys(GROUPS, 0),
                 'skipped_group_counts': dict.fromkeys(GROUPS, 0),
                 'per_group_hook_calls': {name: {'rgb': 0, 'ir': 0} for name in coupling.SHARED_GROUPS},
                 'first_eight_steps': [], 'last_step': None, 'failures': [], 'identity': identity,
                 'runtime_verifications': []}
        trainer.moment_training_audit = audit
    else:
        require(audit['schema'] == SCHEMA and audit['mode'] == mode and audit['identity'] == identity,
                'Restored moment mode/source/config/manifest/gate identity differs')
        require(not audit['complete'] and not audit['failures'], 'Cannot resume completed/failed moment audit')
        require(audit['completed_steps'] == trainer.model.num_iterations_trained,
                'Restored moment audit and completed iteration differ')
    audit['runtime_verifications'].append({'pid': os.getpid(), 'completed_steps': audit['completed_steps']})
    _VERIFIED[trainer] = mode
    write_audit(trainer)
    return audit


class TrainingStep:
    def __init__(self, trainer, iteration):
        self.trainer, self.iteration = trainer, iteration
        self.cache = self.bundle = None
        self.phases = []
        self.updated = self.update_attempted = False
        self.hook_calls = None
        self.update_record = None

    def __enter__(self):
        self.audit = initialize(self.trainer)
        try:
            require(self.audit is not None, 'TrainingStep is only for enabled moment modes')
            require(not self.audit['complete'] and not self.audit['failures'], 'Moment audit is completed or failed')
            require(self.iteration == self.audit['completed_steps'] == self.trainer.model.num_iterations_trained,
                    'Moment iteration is not the next complete update')
            self.optimizer = self.trainer.model.gaussians.optimizer
            self.identity = parameter_identity(self.trainer)
            require(all(group['params'][0].grad is None for group in self.optimizer.param_groups),
                    'Moment capture requires grad=None, including private heads')
            self.cache = coupling.TaskGradientCache(self.optimizer)
            self.cache.__enter__()
        except BaseException as error:
            if self.cache is not None:
                self.cache.close()
            self._record_failure(error)
            self.cache = self.bundle = None
            raise
        return self

    def _record_failure(self, error):
        if self.audit is None:
            return
        self.audit['failures'].append({'iteration': self.iteration, 'type': type(error).__name__,
            'message': str(error)[:2000], 'update_attempted': self.update_attempted,
            'update_returned': self.updated,
            'completed_update_recorded': self.audit['completed_steps'] == self.iteration + 1,
            'hooks_removed': self.cache is None or not self.cache._handles})
        self.audit['complete'] = False
        write_audit(self.trainer)

    @contextmanager
    def phase(self, task, frame_index, coefficient):
        require(self.cache is not None and self.bundle is None, 'Capture already ended')
        expected = ('rgb', 'ir', 'rgb', 'rgb', 'rgb')
        require(len(self.phases) < len(expected) and task == expected[len(self.phases)], 'Native backward order changed')
        require(coefficient == (.25 if task == 'rgb' else .1), 'Loss coefficient differs from protocol')
        self.phases.append({'task': task, 'frame_index': int(frame_index), 'coefficient': coefficient})
        with self.cache.phase(task):
            yield

    def finish_capture(self):
        require(self.cache is not None and self.bundle is None and len(self.phases) == 5, 'Incomplete/repeated capture')
        require(self.phases[1]['frame_index'] == self.phases[0]['frame_index'], 'IR is not paired with first RGB view')
        require(parameter_identity(self.trainer) == self.identity, 'Parameter/storage changed during capture')
        self.bundle = self.cache.snapshot()
        self.hook_calls = {name: {'rgb': value.rgb_calls, 'ir': value.ir_calls} for name, value in self.bundle.items()}
        self.cache.close()
        require(not self.cache._handles, 'Moment hooks remained installed')
        self.cache = None  # release original task clones before strict step

    def update(self):
        require(self.cache is None and self.bundle is not None and not self.update_attempted, 'Update requires one completed capture')
        require(parameter_identity(self.trainer) == self.identity, 'Parameter/storage changed before update')
        self.update_attempted = True
        self.update_record = coupling.step(self.optimizer, self.bundle, self.audit['mode'])
        self.updated = True
        require(self.update_record['backend'] == self.audit['identity']['backend_metadata'], 'Backend identity changed during step')
        self.bundle = None

    def __exit__(self, error_type, error, _traceback):
        try:
            if self.cache is not None:
                self.cache.close()
                require(not self.cache._handles, 'Moment hooks remained after exception')
            if error is not None:
                self._record_failure(error)
                return False
            require(self.updated and self.cache is None, 'Moment context exited without completed update')
            require(all(group['params'][0].grad is None for group in self.optimizer.param_groups), 'Gradients not cleared to None')
            record = {'iteration': self.iteration, 'phase_order': [p['task'] for p in self.phases],
                      'rgb_frame_indices': [p['frame_index'] for p in self.phases if p['task'] == 'rgb'],
                      'thermal_frame_indices': [p['frame_index'] for p in self.phases if p['task'] == 'ir'],
                      'ir_loss_coefficients': [p['coefficient'] for p in self.phases if p['task'] == 'ir'],
                      'updated_groups': self.update_record['updated_groups'],
                      'skipped_groups': self.update_record['skipped_groups'], 'hooks_removed': True}
            require(set(record['updated_groups']).isdisjoint(record['skipped_groups'])
                    and sorted(record['updated_groups'] + record['skipped_groups']) == sorted(GROUPS),
                    'Strict step did not account for every optimizer group exactly once')
            self.audit['completed_steps'] += 1
            self.audit['last_completed_iteration'] = self.iteration
            self.audit['phase_counts']['rgb'] += 4
            self.audit['phase_counts']['ir'] += 1
            self.audit['rgb_view_observations'] += 4
            self.audit['ir_view_observations'] += 1
            self.audit['thermal_loss_coefficient_sum'] += .1
            for key, names in (('updated_group_counts', record['updated_groups']), ('skipped_group_counts', record['skipped_groups'])):
                for name in names:
                    self.audit[key][name] += 1
            for name, counts in self.hook_calls.items():
                for task, count in counts.items():
                    self.audit['per_group_hook_calls'][name][task] += count
            if len(self.audit['first_eight_steps']) < 8:
                self.audit['first_eight_steps'].append(record)
            self.audit['last_step'] = record
            interval = getattr(self.trainer, 'RECOVERY_INTERVAL', 5000)
            if self.audit['completed_steps'] in (1, self.trainer.NUM_ITERATIONS) or (interval > 0 and self.audit['completed_steps'] % interval == 0):
                write_audit(self.trainer)
        except BaseException as exit_error:
            if error is None:
                self._record_failure(exit_error)
            raise
        finally:
            self.cache = self.bundle = None
        return False


def training_step(trainer, iteration):
    return TrainingStep(trainer, iteration)


def finalize(trainer):
    audit = initialize(trainer)
    require(audit is not None and not audit['failures'], 'Incomplete/failed moment run')
    require(audit['completed_steps'] == trainer.model.num_iterations_trained == trainer.NUM_ITERATIONS,
            'Moment run did not complete its configured terminal iteration')
    require(audit['last_completed_iteration'] == audit['completed_steps'] - 1, 'Wrong terminal iteration')
    require(audit['phase_counts'] == {'rgb': 4 * audit['completed_steps'], 'ir': audit['completed_steps']}
            and audit['rgb_view_observations'] == 4 * audit['completed_steps']
            and audit['ir_view_observations'] == audit['completed_steps'], 'Moment phase/observation counts differ')
    require(all(audit['updated_group_counts'][name] + audit['skipped_group_counts'][name] == audit['completed_steps'] for name in GROUPS),
            'Moment optimizer group update counts differ')
    require(all(group['params'][0].grad is None for group in trainer.model.gaussians.optimizer.param_groups),
            'Final gradients are not None')
    audit['complete'] = True
    write_audit(trainer)
