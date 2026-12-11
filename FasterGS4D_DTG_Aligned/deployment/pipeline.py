"""Run the comparison stages sequentially on the single local GPU."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--start', default='train_rgb')
    args = parser.parse_args()
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='8', MKL_NUM_THREADS='8')
    names = ['smoke_ir'] if args.smoke else ['rgb', 'ir']
    stages = [(f'{action}_{arm}', ['deployment/run_fastergs.py', action, arm])
              for arm in names for action in ('train', 'render')]
    if not args.smoke:
        stages.append(('compare', [str(ROOT.parent / 'DTG/deployment/run.py'),
                                   str(ROOT / 'deployment/compare.py')]))
        stages = stages[[name for name, _ in stages].index(args.start):]
    status_path = ROOT / 'deployment' / ('smoke_status.json' if args.smoke else 'pipeline_status.json')
    status = {'pid': os.getpid(), 'state': 'starting', 'stages': []}

    def save():
        status_path.write_text(json.dumps(status, indent=2))

    try:
        for name, command in stages:
            start = time.monotonic()
            with (ROOT / 'deployment' / f'{name}.log').open('w', encoding='utf-8') as log:
                child = subprocess.Popen([sys.executable, '-B', '-u', *command], cwd=ROOT,
                                         env=env, stdout=log, stderr=subprocess.STDOUT)
                status.update(state=name, child_pid=child.pid)
                save()
                code = child.wait()
            status['stages'].append({'stage': name, 'exit_code': code, 'seconds': time.monotonic() - start})
            if code:
                raise RuntimeError(f'{name} failed with {code}')
        status.update(state='complete', child_pid=None)
    except Exception as exc:
        status.update(state='failed', error=str(exc), child_pid=None)
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
