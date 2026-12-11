import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
OUT = ROOT / 'reports/hairdryer_fusion_v1'
OUT.mkdir(parents=True, exist_ok=True)
status = {'started': datetime.datetime.now().astimezone().isoformat(), 'experiments': []}

def save():
    temporary = OUT / 'status.tmp'
    temporary.write_text(json.dumps(status, indent=2), encoding='utf-8')
    temporary.replace(OUT / 'status.json')

def command(args, log):
    with log.open('w', encoding='utf-8') as stream:
        subprocess.run([sys.executable, '-u', *args], stdout=stream, stderr=subprocess.STDOUT, check=True)

try:
    for name in ['dynamic', 'joint', 'projected']:
        entry = {'name': name, 'state': 'training', 'config': f'configs/hairdryer_{name}.yaml'}
        status['experiments'].append(entry)
        save()
        existing = set((ROOT / 'output/FasterGS4D').glob(f'hairdryer_{name}_s0_*'))
        command(['scripts/train.py', '-c', entry['config']], OUT / f'{name}.log')
        created = set((ROOT / 'output/FasterGS4D').glob(f'hairdryer_{name}_s0_*')) - existing
        if len(created) != 1:
            raise RuntimeError(f'Expected exactly one new run: {created}')
        run = created.pop()
        entry.update(state='evaluating', run=str(run))
        save()
        command(['deployment/evaluate_hairdryer.py', str(run)], OUT / f'{name}_regions.log')
        entry['metrics'] = (run / 'test_30000/metrics_8bit.txt').read_text().split(chr(10)+chr(10))[0]
        entry['regions'] = json.loads((run / 'test_30000/regions.json').read_text())
        fusion_log = run / 'fusion.jsonl'
        if fusion_log.exists():
            records = [json.loads(line) for line in fusion_log.read_text().splitlines()]
            entry['fusion_steps'] = len(records)
            entry['accepted_steps'] = sum(record['accepted'] for record in records)
        entry['state'] = 'complete'
        save()
    status['state'] = 'complete'
except Exception as exc:
    status['state'] = 'failed'
    status['error'] = repr(exc)
    if status['experiments']:
        status['experiments'][-1]['state'] = 'failed'
    raise
finally:
    save()
