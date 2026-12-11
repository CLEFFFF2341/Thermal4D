"""Stage protocol12's twelve configs outside the live config directory.

Configuration generation does not import Torch or launch training. The staged
configs will need installation and full launch bindings after native integration.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'deployment'))
import prepare_moment_training as common

ARMS = ('screen', 'error', 'dark', 'rgb', 'wrong', 'ir')
PROTOCOL = ROOT / 'reports/PROTOCOL_12_CAPACITY_TRAINING.md'


def config(seed, arm, base):
    common.validate_base(seed, base)
    common.require(arm in ARMS, 'Unregistered capacity arm')
    common.require(not any(key.startswith('CAPACITY_') for key in base['TRAINING']), 'Baseline already contains capacity settings')
    result = copy.deepcopy(base)
    result['TRAINING'].update(MODEL_NAME=f'val_capacity_{arm}_s{seed}', THERMAL_BATCH_MODE='first', CAPACITY_MODE=arm,
        CAPACITY_COUNT_PLAN=(ROOT / 'reports/capacity_budget_cpu_attempt1/schedule.json').as_posix(),
        CAPACITY_SEQUENCE=(ROOT / f'reports/capacity_sampling_cpu_attempt1/seed{seed}.json').as_posix())
    restored = copy.deepcopy(result)
    for key in ('CAPACITY_MODE', 'CAPACITY_COUNT_PLAN', 'CAPACITY_SEQUENCE', 'THERMAL_BATCH_MODE'):
        restored['TRAINING'].pop(key)
    restored['TRAINING']['MODEL_NAME'] = base['TRAINING']['MODEL_NAME']
    if 'THERMAL_BATCH_MODE' in base['TRAINING']:
        restored['TRAINING']['THERMAL_BATCH_MODE'] = base['TRAINING']['THERMAL_BATCH_MODE']
    common.require(restored == base, 'Changes exceed the registered mode/name/input-plan settings')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    common.require(out.is_relative_to(ROOT / 'reports') and not out.exists(), 'Refusing output/overwrite')
    import yaml
    plans, bindings = [], {str(PROTOCOL): common.sha(PROTOCOL), str(Path(__file__)): common.sha(__file__)}
    common.committed([PROTOCOL])
    for seed in (0, 1):
        template = ROOT / f'configs/val_ir_s{seed}.yaml'
        bindings[str(template)] = common.sha(template)
        base = yaml.safe_load(template.read_text(encoding='utf-8'))
        for arm in ARMS:
            result = config(seed, arm, base)
            raw = yaml.safe_dump(result, sort_keys=False).encode('utf-8')
            plans.append((result['TRAINING']['MODEL_NAME'], raw, seed, arm))
    for path in [ROOT / 'reports/capacity_budget_cpu_attempt1/schedule.json',
                 *(ROOT / f'reports/capacity_sampling_cpu_attempt1/seed{seed}.json' for seed in (0, 1)), Path(common.__file__)]:
        bindings[str(path)] = common.sha(path)
    common.require('torch' not in sys.modules, 'Config preparation imported training runtime')
    out.mkdir(parents=True)
    records = []
    for name, raw, seed, arm in plans:
        path = out / f'{name}.yaml'
        with path.open('xb') as stream:
            stream.write(raw)
        records.append({'name': name, 'seed': seed, 'arm': arm, 'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()})
    common.require(bindings == {path: common.sha(path) for path in bindings}, 'Preparation inputs changed')
    result = {'schema': 'capacity.config_drafts.v1', 'configs': records, 'bindings': bindings,
              'installed': False, 'training_eligible': False, 'actual_training_runs': 0,
              'scope': 'configuration bytes only; native implementation and lifecycle gate not complete'}
    with (out / 'manifest.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'configs': len(records), 'installed': False, 'training_eligible': False}))


if __name__ == '__main__':
    main()
