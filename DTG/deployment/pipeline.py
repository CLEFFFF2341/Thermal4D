"""Train 30k from scratch, render both modalities, evaluate, and audit artifacts."""
import datetime
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'output/hairdryer_dark_30k_s0'
CONFIG = 'arguments/MeetingRoom/HairDryerDark.py'
status_path = ROOT / 'deployment/pipeline_status.json'
status = {'started': datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'pid': os.getpid(), 'model': MODEL, 'stages': []}
parser = argparse.ArgumentParser()
parser.add_argument('--resume-validation', action='store_true')
options = parser.parse_args()

def save():
    temp = status_path.with_suffix('.tmp')
    temp.write_text(json.dumps(status, indent=2))
    temp.replace(status_path)

commands = [
    ('train', ['train.py', '-s', 'data/HairDryerDark', '--configs', CONFIG,
               '--model_path', MODEL, '--expname', 'hairdryer_dark_30k_s0', '-r', '2',
               '--save_iterations', '7000', '15000', '20000', '25000', '30000',
               '--checkpoint_iterations', '15000', '25000', '30000']),
    ('render', ['render.py', '--model_path', MODEL, '--configs', CONFIG,
                '--iteration', '30000', '--skip_train', '--skip_video']),
    ('metrics', ['metrics.py', '--model_paths', MODEL]),
    ('audit', ['deployment/audit_result.py', '--model', MODEL]),
]
try:
    if options.resume_validation:
        status = json.loads(status_path.read_text())
        assert all(any(s['name'] == name and s.get('returncode') == 0 for s in status['stages'])
                   for name in ['train', 'render', 'metrics'])
        assert status['state'] == 'failed' and status['stages'][-1]['name'] == 'audit'
        import shutil
        attempt = len([s for s in status['stages'] if s['name'] == 'audit'])
        shutil.copy2(ROOT / 'deployment/audit.log', ROOT / f'deployment/audit-attempt{attempt}.log')
        status['pid'] = os.getpid()
        commands = commands[-1:]
    elif (ROOT / MODEL).exists():
        raise RuntimeError(f'Refusing to overwrite existing run: {MODEL}')
    for name, arguments in commands:
        status['state'] = name
        command = [sys.executable, '-u', 'deployment/run.py', *arguments]
        stage = {'name': name, 'command': command, 'started': time.time()}
        status['stages'].append(stage)
        save()
        with (ROOT / f'deployment/{name}.log').open('w', encoding='utf-8') as log:
            child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            status['child_pid'] = child.pid
            save()
            code = child.wait()
        stage.update(returncode=code, seconds=time.time()-stage['started'])
        if code:
            raise RuntimeError(f'{name} exited with {code}; see deployment/{name}.log')
        save()
    status['state'] = 'complete'
    status.pop('error', None)
except Exception as exc:
    status.update(state='failed', error=str(exc))
    raise
finally:
    status['updated'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    save()
