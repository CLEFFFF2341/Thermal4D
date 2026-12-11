"""Synthetic CPU completion/recovery rejection checks; no real model or image I/O."""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'deployment'))
import sh_entry_checks as checks
from run_sh import check_complete_recovery, check_resume_recovery


class Renderer:
    def _rgb_sh_mode(self):
        checks.require(self.RGB_SH_MODE in ('native', 'raw_bridge', 'conditional'), 'Bad synthetic mode')
        return self.RGB_SH_MODE


def fixture(torch, ir):
    binding = {'name': 'val_sh_conditional_' + ('ir' if ir else 'rgb') + '_s0',
               'mode': 'conditional', 'thermal_weight': .1 if ir else 0.,
               'source_hashes': {'source': 'frozen'}, 'config_sha256': 'cfg',
               'manifest_sha256': 'manifest', 'entrypoint_sha256': 'entry',
               'entry_sources': {'entry': 'sha'}}
    gaussians = NS(active_sh_degree=3, active_sh_bases=16)
    optimizer = NS(param_groups=[], state={})
    for name in checks.RGB_GROUPS + (('thermal_dc',) if ir else ()):
        parameter = torch.nn.Parameter(torch.ones(2, 3))
        setattr(gaussians, name if name == 'thermal_dc' else '_' + name, parameter)
        optimizer.param_groups.append({'name': name, 'params': [parameter]})
        optimizer.state[parameter] = {'step': 30000, 'exp_avg': torch.zeros_like(parameter),
                                      'exp_avg_sq': torch.ones_like(parameter)}
    gaussians.optimizer, gaussians.spatial_means = optimizer, gaussians._spatial_means
    output = ROOT / 'output' / 'cpu_synthetic_only_not_created'
    model = NS(model_name=binding['name'], SH_DEGREE=3, gaussians=gaussians,
               num_iterations_trained=30000, output_directory=output)
    renderer = Renderer()
    renderer.model, renderer.RGB_SH_MODE = model, 'conditional'
    renderer.SCALE_MODIFIER, renderer.RENDER_DIFFUSE, renderer.RENDER_SPECULAR = 1., True, True
    trainer = NS(**checks.NATIVE_OPTIONS, NUM_ITERATIONS=30000, BATCH_SIZE=4, MAX_GAUSSIANS=1500000,
                 THERMAL_WEIGHT=binding['thermal_weight'], RECOVERY_INTERVAL=5000,
                 model=model, renderer=renderer, output_directory=output,
                 checkpoint_directory=output / 'checkpoints')
    launch = {'sh_launch_binding': binding, 'sh_mode': 'conditional',
              'source_hashes': binding['source_hashes'], 'entrypoint_sha256': 'entry',
              'entry_sources': binding['entry_sources']}
    trainer.research_launch = launch
    bundle = {'version': 1, 'config_sha256': 'cfg', 'manifest_sha256': 'manifest',
              'next_iteration': 30000, 'trainer': trainer,
              'rng_python': None, 'rng_numpy': None, 'rng_torch': None, 'rng_cuda': None}
    return binding, launch, bundle


def state(bundle):
    optimizer = bundle['trainer'].model.gaussians.optimizer
    return optimizer.state[optimizer.param_groups[0]['params'][0]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    sources = {name: checks.sha(ROOT / name) for name in
               ('deployment/run_sh.py', 'deployment/sh_entry_checks.py', 'analysis_scripts/check_sh_entry.py')}
    dll_handle = None
    if os.name == 'nt':
        directory = Path(sys.prefix) / 'Library/bin'
        dll_handle = os.add_dll_directory(str(directory))
        os.environ['PATH'] = str(directory) + os.pathsep + os.environ.get('PATH', '')
    import torch
    checks.require(not torch.cuda.is_initialized(), 'Unexpected CUDA initialization')
    passed = []
    for ir in (False, True):
        binding, launch, bundle = fixture(torch, ir)
        result = check_complete_recovery(torch, bundle, binding, launch)
        checks.require(len(result['group_steps']) == (10 if ir else 9), 'Group count differs')
        passed.append('accept_30000_' + str(len(result['group_steps'])) + 'groups')

    def reject(name, mutation):
        binding, launch, bundle = fixture(torch, True)
        mutation(binding, launch, bundle)
        try:
            check_complete_recovery(torch, bundle, binding, launch)
        except (ValueError, AttributeError, KeyError):
            passed.append('reject_' + name)
        else:
            raise AssertionError(name + ' accepted')

    reject('29999', lambda b, l, s: s.update(next_iteration=29999))
    reject('model29999', lambda b, l, s: setattr(s['trainer'].model, 'num_iterations_trained', 29999))
    reject('missing_mode', lambda b, l, s: delattr(s['trainer'].renderer, 'RGB_SH_MODE'))
    reject('wrong_mode', lambda b, l, s: setattr(s['trainer'].renderer, 'RGB_SH_MODE', 'native'))
    reject('step29999', lambda b, l, s: state(s).update(step=29999))
    reject('float_step', lambda b, l, s: state(s).update(step=30000.))
    reject('tensor_fractional_step', lambda b, l, s: state(s).update(step=torch.tensor(30000.5)))
    reject('missing_group', lambda b, l, s: s['trainer'].model.gaussians.optimizer.param_groups.pop())
    reject('duplicate_group', lambda b, l, s: s['trainer'].model.gaussians.optimizer.param_groups[-1].update(name='spatial_means'))
    reject('source_mismatch', lambda b, l, s: l.update(source_hashes={'source': 'changed'}))
    reject('config_mismatch', lambda b, l, s: s.update(config_sha256='changed'))
    reject('missing_rng', lambda b, l, s: s.pop('rng_cuda'))
    reject('nonfinite_m', lambda b, l, s: state(s)['exp_avg'].fill_(float('nan')))
    reject('nonfinite_v', lambda b, l, s: state(s)['exp_avg_sq'].fill_(float('inf')))
    reject('wrong_alias', lambda b, l, s: setattr(s['trainer'].model.gaussians, '_spatial_means',
                                                torch.nn.Parameter(torch.ones(2, 3))))
    binding, launch, bundle = fixture(torch, True)
    state(bundle)['step'] = torch.tensor(30000.)
    check_complete_recovery(torch, bundle, binding, launch)
    passed.append('accept_native_Adam_unpickle_tensor_step')
    try:
        check_resume_recovery(torch, bundle, binding)
    except ValueError:
        passed.append('reject_new_resume_segment_from_terminal30000')
    else:
        raise AssertionError('Terminal recovery was accepted for a new training segment')
    bundle['next_iteration'] = bundle['trainer'].model.num_iterations_trained = 29999
    for item in bundle['trainer'].model.gaussians.optimizer.state.values():
        item['step'] = 29999
    check_resume_recovery(torch, bundle, binding)
    passed.append('accept_complete_state_resume29999')
    for name, expected in sources.items():
        ast.parse((ROOT / name).read_text(encoding='utf-8'))
        checks.require(checks.sha(ROOT / name) == expected, 'Source changed during CPU check')
    checks.require(not torch.cuda.is_initialized(), 'CPU check initialized CUDA')
    result = {'schema': 'sh_training.entry_cpu_check.v1', 'complete': True, 'cases': passed,
              'count': len(passed), 'source_sha256': sources, 'torch_imported': True,
              'torch_version': torch.__version__, 'cuda_initialized': False,
              'real_model_or_image_read': False, 'synthetic_cpu_tensors_only': True,
              'completed_utc': datetime.now(timezone.utc).isoformat()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    checks.write_json(args.out, result)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    if dll_handle is not None:
        dll_handle.close()


if __name__ == '__main__':
    main()
