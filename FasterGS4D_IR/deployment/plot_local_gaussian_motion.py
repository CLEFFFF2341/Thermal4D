"""Plot saved teacher-motion diagnostics, without loading image targets or models."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/thermal_v2/local_motion_teacher_v1'


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text())
    assert protocol['status'] == 'complete'
    archive = OUT / 'patches.npz'
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == protocol['archive_sha256']
    data = np.load(archive)
    records, errors = data['records'], data['held_errors_px']
    models = data['models'].tolist()
    results = json.loads((OUT / 'results.json').read_text())
    colors = ['#818b9c', '#007b83', '#d57725', '#8b5bb0']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.hashsalt': 'local-motion-teacher-v1'})
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2))
    for ax, gap in zip(axes.flat[:3], [2, 8, 16]):
        keep = (records[:, 2] == gap) & (records[:, 4] == 3)
        for k, name in enumerate(models):
            values = errors[keep, k].reshape(-1)
            values = np.sort(values[np.isfinite(values)])
            ax.plot(values, np.arange(1, len(values)+1) / len(values), lw=2,
                color=colors[k], label=f'{name.capitalize()} ({np.median(values):.2f} px)')
        ax.set(xlim=(0, 20), ylim=(0, 1.01), xlabel='Held-neighbor error in fixed source camera (px)',
               ylabel='Fraction of held neighbors', title=f'Gap {gap} frames | moving dark centers | {keep.sum()} patches')
        ax.grid(alpha=.18)
        ax.legend(loc='lower right', frameon=False, fontsize=9)
    ax = axes.flat[3]
    pairs = results['pairs']
    gaps = np.array([2, 8, 16])
    coactive, frustum = [], []
    for gap in gaps:
        rows = [p for p in pairs if p['gap'] == gap]
        coactive.append(np.mean([p['coactive_before_frustum']/p['active_at_source'] for p in rows]))
        frustum.append(np.mean([p['coactive_in_source_frustum']/p['active_at_source'] for p in rows]))
    xx = np.arange(3)
    ax.bar(xx-.17, coactive, width=.34, color='#50769a', label='Active at both endpoints')
    ax.bar(xx+.17, frustum, width=.34, color='#a5bbcb', label='Also in source-camera frustum')
    for x, a, b in zip(xx, coactive, frustum):
        ax.text(x-.17, a+.02, f'{a:.1%}', ha='center', fontsize=9)
        ax.text(x+.17, b+.02, f'{b:.1%}', ha='center', fontsize=9)
    ax.set(xticks=xx, xticklabels=gaps, ylim=(0, 1.1), xlabel='Frame gap',
           ylabel='Fraction of source-active Gaussians', title='Selection favors longer-lived primitives')
    ax.legend(loc='upper right', frameon=False, fontsize=9)
    fig.suptitle('Frozen RGB model: local motion compressibility, not reconstruction gain', fontsize=15, y=.98)
    fig.text(.5, .025, '24 optimization anchors; 24 fitted + 8 held neighbors per patch. Motion >1 px / source-center luminance <=16/255.\n'
        'No visibility or scene-flow truth; overlapping samples. Error axes show 0-20 px; all tails retained in raw data.',
        ha='center', va='center', fontsize=9, color='#414a56')
    fig.tight_layout(rect=(0, .07, 1, .95))
    fig.savefig(OUT / 'curves.png', dpi=160)
    fig.savefig(OUT / 'curves.svg', metadata={'Date': None})
    plt.close(fig)
    (OUT / 'plot_manifest.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_archive_sha256=protocol['archive_sha256'], coactive_fraction_by_gap=coactive,
        coactive_in_frustum_fraction_by_gap=frustum), indent=2))
    print(json.dumps(dict(output=str(OUT / 'curves.png'), coactive_fraction_by_gap=coactive,
        coactive_in_frustum_fraction_by_gap=frustum)))


if __name__ == '__main__':
    main()
