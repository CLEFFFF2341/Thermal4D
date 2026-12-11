"""Reproduce the descriptive figure from a completed frozen report only."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--report', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
data = json.loads(args.report.read_text(encoding='utf-8'))
if not data['complete'] or not data['all_inputs_unchanged']:
    raise ValueError('Only completed reports may be presented')
args.out.mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout='constrained')
for j, (key, scale) in enumerate([('MAE', 1e5), ('ROI_gradient_MAE', 1e6)]):
    ax = axes[j]
    for idx, model in enumerate(data['models']):
        for i, frame in enumerate(model['frames']):
            row = frame['metrics'][key]
            lo, hi = row['observed_difference_range']
            y = i + (-.12 if idx == 0 else .12)
            color = ['#336699', '#b04a51'][idx]
            ax.plot([lo*scale, hi*scale], [y, y], color=color, lw=2)
            ax.scatter(row['C_minus_B']*scale, y, color=color, s=26,
                label=['RGB history', 'IR history'][idx] if i == 0 else None)
    ax.axvline(0, color='black', lw=.8)
    ax.set(yticks=range(8), yticklabels=[str(f['train_row']) for f in data['models'][0]['frames']],
        xlabel=f'C - B {key} x {int(scale):,} (positive = higher error)', ylabel='Fixed training row')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=.2)
axes[0].legend(loc='lower right')
fig.suptitle('Conditional vs raw direction: fixed old weights, no optimization\n'
             'Complete observed ranges shown; they are not confidence intervals', fontsize=12)
fig.savefig(args.out/'comparison.png', dpi=170)
fig.savefig(args.out/'comparison.svg')
plt.close(fig)
svg = args.out/'comparison.svg'
svg.write_text('\n'.join(x.rstrip() for x in svg.read_text(encoding='utf-8').splitlines())+'\n', encoding='utf-8')
