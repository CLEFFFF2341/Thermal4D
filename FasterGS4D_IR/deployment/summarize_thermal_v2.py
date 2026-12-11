"""Summarize completed runs without reading official test images."""
import argparse
import json
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--baseline', required=True)
p.add_argument('--runs', nargs='+', required=True)
p.add_argument('--out', required=True)
args = p.parse_args()
root = Path(__file__).resolve().parents[1]/'reports/thermal_v2'
def last(name):
    if not (root/name/'complete.json').exists():
        raise RuntimeError(f'Run is not complete: {name}')
    return json.loads((root/name/'validation.jsonl').read_text().splitlines()[-1])
baseline = last(args.baseline)
rows = []
for name in args.runs:
    final = last(name)
    row = {k:v for k,v in final.items() if k not in ('frames','elapsed')}
    row.update(name=name, baseline=args.baseline,
               psnr_delta=final['psnr']-baseline['psnr'],
               ssim_delta=final['ssim']-baseline['ssim'],
               dark_mae_reduction_percent=100*(1-final['dark_mae']/baseline['dark_mae']))
    for metric in ['edge_mae','dark_edge_mae','dryer_roi_edge_mae']:
        if final.get(metric) is not None and baseline.get(metric) is not None:
            row[metric+'_reduction_percent'] = 100*(1-final[metric]/baseline[metric])
    a = {r['frame']:r for r in final['frames']}
    b = {r['frame']:r for r in baseline['frames']}
    assert a.keys()==b.keys()
    # Blocks, rather than adjacent individual frames, are resampled together.
    blocks = {}
    for i in a:
        blocks.setdefault(i//64, []).append(a[i]['psnr']-b[i]['psnr'])
    values = np.array([np.mean(v) for v in blocks.values()])
    rng = np.random.default_rng(917)
    boot = rng.choice(values,size=(10000,len(values)),replace=True).mean(1)
    row['paired_temporal_block_bootstrap_psnr_95ci'] = np.quantile(boot,[.025,.975]).tolist()
    row['ci_scope'] = '12 validation time blocks, single scene and seed; not multi-seed confidence'
    rows.append(row)
(root/(args.out+'.json')).write_text(json.dumps(rows,indent=2))
lines = ['| Run | PSNR | Delta dB | SSIM | Dark MAE | Dark reduction |', '|---|---:|---:|---:|---:|---:|']
has_regions = all('dryer_roi_edge_mae_reduction_percent' in r for r in rows)
if has_regions:
    lines[0] += ' Dark edge reduction | Dryer ROI edge reduction |'
    lines[1] += '---:|---:|'
for r in rows:
    line = f"| {r['name']} | {r['psnr']:.4f} | {r['psnr_delta']:+.4f} | {r['ssim']:.5f} | {r['dark_mae']:.4f} | {r['dark_mae_reduction_percent']:+.2f}% |"
    if has_regions:
        line += f" {r['dark_edge_mae_reduction_percent']:+.2f}% | {r['dryer_roi_edge_mae_reduction_percent']:+.2f}% |"
    lines.append(line)
(root/(args.out+'.md')).write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
