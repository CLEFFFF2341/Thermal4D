"""Activate the single preregistered annealing candidate only after R2 fails."""
import copy
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    decision = json.loads((ROOT / 'reports/round2_selection.json').read_text())
    expected = {'val_thermal_gradonly_s0', 'val_thermal_weak_s0'}
    if (set(decision['decisions']) != expected or decision['selected_for_ablation'] is not None
            or any(item['passed'] for item in decision['decisions'].values())):
        raise ValueError('This conditional experiment activates only after both fixed R2 candidates fail')
    cfg = copy.deepcopy(yaml.safe_load((ROOT / 'configs/val_thermal_s0.yaml').read_text()))
    name = 'val_thermal_anneal_s0'
    cfg['TRAINING'].update(MODEL_NAME=name, GUIDANCE_L1_REWEIGHT=True,
                           GUIDANCE_FADE_START=14900, GUIDANCE_FADE_END=20000)
    smoke = copy.deepcopy(cfg)
    smoke['TRAINING'].update(MODEL_NAME='smoke_anneal_s0', NUM_ITERATIONS=32,
                             RECOVERY_INTERVAL=0, GUIDANCE_WARMUP_START=0,
                             GUIDANCE_WARMUP_END=8, GUIDANCE_FADE_START=16,
                             GUIDANCE_FADE_END=24)
    for value in (cfg, smoke):
        path = ROOT / 'configs' / f'{value["TRAINING"]["MODEL_NAME"]}.yaml'
        content = yaml.safe_dump(value, sort_keys=False)
        if path.exists() and path.read_text() != content:
            raise FileExistsError(f'Refusing to overwrite a modified experiment config: {path}')
        path.write_text(content)


if __name__ == '__main__':
    main()
