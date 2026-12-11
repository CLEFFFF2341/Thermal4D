"""Create only the two preregistered validation candidates for round two."""
import copy
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    base = yaml.safe_load((ROOT / 'configs/val_thermal_s0.yaml').read_text())
    for label, strength, reweight in [('gradonly', 2.0, False), ('weak', 0.5, True)]:
        cfg = copy.deepcopy(base)
        name = f'val_thermal_{label}_s0'
        cfg['TRAINING'].update(MODEL_NAME=name, GUIDANCE_STRENGTH=strength,
                               GUIDANCE_L1_REWEIGHT=reweight)
        path = ROOT / 'configs' / f'{name}.yaml'
        content = yaml.safe_dump(cfg, sort_keys=False)
        if path.exists() and path.read_text() != content:
            raise FileExistsError(f'Refusing to overwrite a modified experiment config: {path}')
        path.write_text(content)


if __name__ == '__main__':
    main()
