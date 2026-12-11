"""Apply frozen validation gates, without looking at official test results."""
import argparse
import hashlib
import json
from pathlib import Path

from compare_results import make_comparison

ROOT = Path(__file__).resolve().parents[1]
REGION = 'dark_thermal_structure'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', nargs='+', required=True)
    parser.add_argument('--baseline', default='val_ir_s0')
    parser.add_argument('--uniform', default='val_uniform_s0')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    names = list(dict.fromkeys([args.baseline, args.uniform, *args.candidates]))
    runs, hashes = {}, {}
    for name in names:
        if Path(name).name != name or name in ('.', '..'):
            raise ValueError('Run names must not contain a path')
        report = ROOT / 'reports' / name
        path = report / 'metrics.json'
        raw = path.read_bytes()
        runs[name] = (json.loads(raw), json.loads((report / 'metrics_per_view.json').read_text()))
        hashes[name] = hashlib.sha256(raw).hexdigest()
    # This validates identical RGB/thermal targets, region counts and protocol.
    vs_ir = make_comparison(runs, args.baseline, block_size=4)
    vs_uniform = make_comparison(runs, args.uniform, block_size=4)
    baseline, uniform = runs[args.baseline][0], runs[args.uniform][0]
    decisions = {}
    for name in args.candidates:
        metric = runs[name][0]
        primary = metric['regions'][REGION]['gradient_MAE']
        psnr_delta = metric['full']['PSNR'] - baseline['full']['PSNR']
        vgg_delta = metric['full']['LPIPS_VGG'] - baseline['full']['LPIPS_VGG']
        gates = {
            'primary_better_than_ir': primary < baseline['regions'][REGION]['gradient_MAE'],
            'primary_better_than_uniform': primary < uniform['regions'][REGION]['gradient_MAE'],
            'full_psnr_drop_no_more_than_0_1_db': psnr_delta >= -0.1,
            'full_vgg_not_worse_than_ir': vgg_delta <= 0,
        }
        decisions[name] = {'passed': all(gates.values()), 'gates': gates,
                           'primary': primary, 'full_psnr_delta_vs_ir': psnr_delta,
                           'full_vgg_delta_vs_ir': vgg_delta,
                           'full': metric['full'], 'region': metric['regions'][REGION]}
    passing = [name for name in args.candidates if decisions[name]['passed']]
    selected = min(passing, key=lambda name: decisions[name]['primary']) if passing else None
    result = {'selection_split': '92 held-out official-training frames',
              'official_test_used': False, 'baseline': args.baseline, 'uniform': args.uniform,
              'decisions': decisions, 'selected_for_ablation': selected,
              'selection_rule': 'Lowest preregistered primary among candidates passing every gate; not a claim of test success',
              'metric_sha256': hashes, 'comparisons_vs_ir': vs_ir,
              'comparisons_vs_uniform': vs_uniform}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({'selected_for_ablation': selected, 'decisions': decisions}, indent=2))


if __name__ == '__main__':
    main()
