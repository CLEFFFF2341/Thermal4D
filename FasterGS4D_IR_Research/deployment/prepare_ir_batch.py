"""Prepare fixed phase-05 configurations without overwriting existing changes."""
import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    configurations = []
    for seed in (0, 1):
        base = yaml.safe_load((ROOT / 'configs' / f'val_ir_s{seed}.yaml').read_text())
        for mode, label in (('paired', 'irbatch'), ('repeat_first', 'irrepeat')):
            config = copy.deepcopy(base)
            name = f'val_{label}_s{seed}'
            config['TRAINING'].update(MODEL_NAME=name, THERMAL_BATCH_MODE=mode)
            configurations.append(config)
            if seed == 0:
                smoke = copy.deepcopy(config)
                smoke['TRAINING'].update(MODEL_NAME=f'smoke_{label}_s0', NUM_ITERATIONS=32, RECOVERY_INTERVAL=0)
                configurations.append(smoke)
    uniform = yaml.safe_load((ROOT / 'configs/val_uniform_s0.yaml').read_text())
    uniform['GLOBAL']['RANDOM_SEED'] = 1
    uniform['TRAINING']['MODEL_NAME'] = 'val_uniform_s1'
    configurations.append(uniform)
    for config in configurations:
        path = ROOT / 'configs' / f'{config["TRAINING"]["MODEL_NAME"]}.yaml'
        content = yaml.safe_dump(config, sort_keys=False)
        if path.exists() and path.read_text() != content:
            raise FileExistsError(f'Refusing to overwrite changed config: {path}')
        path.write_text(content)


if __name__ == '__main__':
    main()
