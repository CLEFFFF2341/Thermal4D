"""Stage exact integration edits without touching the live Phase11 sources.

--apply is separately gated on completed Phase11 and the fixed synthetic GPU
adjoint check. Applying code does not activate long training: the registered
native lifecycle checks and full launch bindings remain required afterwards.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
METHOD = ROOT / 'src/Methods/FasterGS4D'
PROTOCOL = ROOT / 'reports/PROTOCOL_12_CAPACITY_TRAINING.md'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def replace_once(source, old, new):
    require(source.count(old) == 1, f'Expected one integration anchor: {old[:100]!r}')
    return source.replace(old, new)


def model_source(source):
    source = replace_once(source, '        self._densification_info = None\n        self.optimizer = None',
                          '        self._densification_info = None\n        self._capacity_scores = None\n        self.optimizer = None')
    source = replace_once(source,
        '            self._densification_info = self._densification_info[:, valid_mask].contiguous()\n',
        '            self._densification_info = self._densification_info[:, valid_mask].contiguous()\n'
        "        if getattr(self, '_capacity_scores', None) is not None:\n"
        "            if self._capacity_scores.shape[0] != prune_mask.numel():\n"
        "                raise ValueError('Capacity cache length differs before prune')\n"
        '            self._capacity_scores = self._capacity_scores[valid_mask].contiguous()\n')
    source = replace_once(source,
        '            self._densification_info = self._densification_info[:, ordering].contiguous()\n',
        '            self._densification_info = self._densification_info[:, ordering].contiguous()\n'
        "        if getattr(self, '_capacity_scores', None) is not None:\n"
        "            if self._capacity_scores.shape[0] != ordering.numel():\n"
        "                raise ValueError('Capacity cache length differs before sort')\n"
        '            self._capacity_scores = self._capacity_scores[ordering].contiguous()\n')
    source = replace_once(source,
        "                                 *, shape_mode: str = 'raw', audit_event: dict | None = None) -> None:\n",
        "                                 *, shape_mode: str = 'raw', audit_event: dict | None = None,\n"
        '                                 selection_mask: torch.Tensor | None = None,\n'
        '                                 additional_prune_mask: torch.Tensor | None = None) -> None:\n')
    source = replace_once(source,
        '        densification_mask = self.densification_info[1] >= grad_threshold * self.densification_info[0].clamp_min(1.0)\n',
        '        if selection_mask is None:\n'
        '            if additional_prune_mask is not None:\n'
        "                raise ValueError('Additional prune requires an explicit capacity selection')\n"
        '            densification_mask = self.densification_info[1] >= grad_threshold * self.densification_info[0].clamp_min(1.0)\n'
        '        else:\n'
        "            if shape_mode != 'raw' or additional_prune_mask is None:\n"
        "                raise ValueError('Capacity selection requires raw geometry and an explicit prune mask')\n"
        '            for mask in (selection_mask, additional_prune_mask):\n'
        '                if mask.shape != (len(self._spatial_means),) or mask.dtype != torch.bool or mask.device != self._spatial_means.device:\n'
        "                    raise ValueError('Invalid capacity selection/prune shape, dtype, or device')\n"
        '            if bool((selection_mask & additional_prune_mask).any()):\n'
        "                raise ValueError('Capacity selection and supplementary prune overlap')\n"
        '            densification_mask = selection_mask\n')
    source = replace_once(source,
        "        prune_mask = torch.cat([split_mask, torch.zeros(n_new_gaussians, dtype=torch.bool, device='cuda')])\n",
        "        prune_mask = torch.cat([split_mask, torch.zeros(n_new_gaussians, dtype=torch.bool, device='cuda')])\n"
        '        if additional_prune_mask is not None:\n'
        "            prune_mask |= torch.cat([additional_prune_mask, torch.zeros(n_new_gaussians, dtype=torch.bool, device='cuda')])\n")
    return source


def trainer_source(source):
    source = replace_once(source, "    THERMAL_WEIGHT=0.0,\n",
        "    CAPACITY_MODE='none',\n    CAPACITY_COUNT_PLAN=None,\n    CAPACITY_SEQUENCE=None,\n    THERMAL_WEIGHT=0.0,\n")
    source = replace_once(source, '    def save_recovery(self):\n',
        "    def save_recovery(self):\n        if getattr(self, 'CAPACITY_MODE', 'none') != 'none':\n"
        '            from Methods.FasterGS4D.CapacityTraining import before_recovery\n            before_recovery(self)\n')
    source = replace_once(source, "        dataset.train()\n        if (getattr(self, 'DENSIFICATION_SHAPE_MODE', 'raw') != 'raw'\n",
        "        dataset.train()\n        if getattr(self, 'CAPACITY_MODE', 'none') != 'none':\n"
        '            from Methods.FasterGS4D.CapacityTraining import validate_configuration\n            validate_configuration(self, dataset)\n'
        "        if (getattr(self, 'DENSIFICATION_SHAPE_MODE', 'raw') != 'raw'\n")
    source = replace_once(source, '            initialize(self, dataset)\n\n    @training_callback(priority=110,',
        "            initialize(self, dataset)\n        if getattr(self, 'CAPACITY_MODE', 'none') != 'none':\n"
        '            from Methods.FasterGS4D.CapacityTraining import initialize\n            initialize(self, dataset)\n'
        '\n    @training_callback(priority=110,')
    source = replace_once(source, '        """Apply densification."""\n        shape_context = nullcontext()\n',
        '        """Apply densification."""\n'
        "        if getattr(self, 'CAPACITY_MODE', 'none') != 'none':\n"
        '            from Methods.FasterGS4D.CapacityTraining import densify\n'
        '            densify(self, iteration)\n            return\n        shape_context = nullcontext()\n')
    source = replace_once(source, '        with moment_context as moment_step, shape_context as shape_step:\n',
        '        capacity_context = nullcontext()\n'
        "        if getattr(self, 'CAPACITY_MODE', 'none') != 'none':\n"
        '            from Methods.FasterGS4D.CapacityTraining import TrainingStep\n'
        '            capacity_context = TrainingStep(self, iteration)\n'
        '        with moment_context as moment_step, shape_context as shape_step, capacity_context as capacity_step:\n')
    source = replace_once(source,
        "                    shape_step.record('rgb', view.frame_idx, 1.0 / self.BATCH_SIZE)\n",
        "                    shape_step.record('rgb', view.frame_idx, 1.0 / self.BATCH_SIZE)\n"
        '                if capacity_step is not None:\n'
        "                    capacity_step.record('rgb', view.frame_idx, 1.0 / self.BATCH_SIZE)\n"
        '                    if rgb_slot == 0 and iteration < self.DENSIFICATION_END_ITERATION:\n'
        '                        capacity_step.observe(view, image, rgb_gt)\n')
    source = replace_once(source,
        "                        shape_step.record('ir', thermal_view.frame_idx, self.THERMAL_WEIGHT * fraction)\n",
        "                        shape_step.record('ir', thermal_view.frame_idx, self.THERMAL_WEIGHT * fraction)\n"
        '                    if capacity_step is not None:\n'
        "                        capacity_step.record('ir', thermal_view.frame_idx, self.THERMAL_WEIGHT * fraction)\n")
    source = replace_once(source, '        n_gaussians = self.model.gaussians.training_cleanup(min_opacity=self.MIN_OPACITY_AFTER_TRAINING)\n',
        '        capacity_count_before_cleanup = len(self.model.gaussians._spatial_means)\n'
        '        n_gaussians = self.model.gaussians.training_cleanup(min_opacity=self.MIN_OPACITY_AFTER_TRAINING)\n')
    source = replace_once(source, '            from Methods.FasterGS4D.ShapeTopology import finalize\n            finalize(self)\n',
        '            from Methods.FasterGS4D.ShapeTopology import finalize\n            finalize(self)\n'
        "        if getattr(self, 'CAPACITY_MODE', 'none') != 'none':\n"
        '            from Methods.FasterGS4D.CapacityTraining import finalize\n            finalize(self, capacity_count_before_cleanup)\n')
    return source


def prepare(out):
    require(not out.exists(), 'Refusing to overwrite a staged attempt')
    source_map = {'Model.py': METHOD / 'Model.py', 'Trainer.py': METHOD / 'Trainer.py',
                  'CapacityTraining.py': ROOT / 'prototypes/CapacityTraining.py',
                  'CapacityOps.py': ROOT / 'prototypes/capacity_native_ops.py',
                  'CapacitySampling.py': ROOT / 'prototypes/capacity_sampling.py'}
    sources = {name: path.read_text(encoding='utf-8') for name, path in source_map.items()}
    sources['Model.py'] = model_source(sources['Model.py'])
    sources['Trainer.py'] = trainer_source(sources['Trainer.py'])
    for name, content in sources.items():
        compile(ast.parse(content), str(METHOD / name), 'exec')
    bindings = {str(p): sha(p) for p in (*source_map.values(), Path(__file__), PROTOCOL)}
    out.mkdir(parents=True)
    targets = {}
    for name, content in sources.items():
        path = out / name
        with path.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(content)
        targets[str(METHOD / name)] = {'staged': str(path), 'sha256': sha(path), 'original_sha256': sha(METHOD / name) if (METHOD / name).exists() else None}
    require(bindings == {path: sha(path) for path in bindings}, 'Inputs changed during staging')
    result = {'schema': 'capacity.integration_draft.v1', 'syntax_passed': True, 'installed': False,
              'gpu_or_training_run': False, 'source_bindings': bindings, 'targets': targets,
              'remaining': ['complete Phase11', 'fixed synthetic GPU check', 'install and native lifecycle checks',
                            'launch/receipt integration', '12 configs and frozen quality checker', 'full source/input bindings']}
    with (out / 'manifest.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'syntax_passed': True, 'staged_files': len(targets), 'installed': False, 'out': str(out)}))


def apply(out):
    manifest = read(out / 'manifest.json')
    require(manifest['schema'] == 'capacity.integration_draft.v1' and manifest['syntax_passed'], 'Invalid staged source')
    completion = read(ROOT / 'reports/ir_target_response_completion.json')
    require(completion['all_states_complete'] is True and completion['actual_parent_exit_code'] == 0 and completion['session_id'] == 82181,
            'Actual complete Phase11 parent receipt required before changing sources')
    for state in ('C15', 'C30', 'W15', 'W30'):
        result = read(ROOT / 'reports' / f'ir_target_response_{state}_attempt1/result.json')
        process = read(ROOT / 'reports' / f'ir_target_response_{state}_attempt1_process.json')
        require(result['complete'] and result['final_checks'] == {'restored_exactly': True, 'inputs_unchanged': True, 'model_saved': False}
                and process['actual_exit_code'] == 0, 'A Phase11 response state is incomplete')
    visibility = read(ROOT / 'reports/visibility_attribution_gpu_attempt1/result.json')
    visibility_process = read(ROOT / 'reports/visibility_attribution_gpu_attempt1_process.json')
    require(visibility['all_passed'] and visibility['gpu_requested'] and visibility['bindings_unchanged'] and
            len(visibility['cases']) == 5 and visibility_process['actual_exit_code'] == 0,
            'Fixed synthetic adjoint GPU success with actual receipt required')
    require(all(sha(path) == digest for path, digest in manifest['source_bindings'].items()), 'Staged source/protocol changed')
    require(subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', 'src'], cwd=ROOT).returncode == 0,
            'Current src has uncommitted changes')
    for target, row in manifest['targets'].items():
        require(Path(target).parent == METHOD and sha(row['staged']) == row['sha256'], 'Invalid staged destination or bytes')
        require((sha(target) if Path(target).exists() else None) == row['original_sha256'], 'Original source changed')
    receipt = out / 'installation.json'
    require(not receipt.exists(), 'Installation receipt already exists')
    for target, row in manifest['targets'].items():
        Path(target).write_bytes(Path(row['staged']).read_bytes())
        require(sha(target) == row['sha256'], 'Installed bytes differ')
    with receipt.open('x', encoding='utf-8') as stream:
        json.dump({'installed': True, 'long_training_activated': False,
                   'targets': {target: row['sha256'] for target, row in manifest['targets'].items()}}, stream, indent=2)
    print('Installed staged sources; native lifecycle and launch preparation remain required.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    require(out.is_relative_to(ROOT / 'reports'), 'Staged files must remain in reports')
    apply(out) if args.apply else prepare(out)


if __name__ == '__main__':
    main()
