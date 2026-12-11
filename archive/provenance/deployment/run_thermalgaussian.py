"""Sequential single-GPU queue for all 14 registered RGBT-Scenes releases."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf8')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=ROOT/'reports/thermalgaussian/independent_s0_20261110')
    parser.add_argument('--steps', type=int, default=30000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-gaussians', type=int, default=1500000)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    audit = json.loads((ROOT/'reports/thermalgaussian/dataset_audit.json').read_text(encoding='utf8'))
    assert audit['checks_passed'] and audit['scene_count'] == 14 and audit['all_three_archives_crc_verified']
    verification = ROOT/'reports/thermalgaussian/smoke_truck_s0_v4'
    for name in ['gradient_audit.json', 'topology_audit.json']:
        assert json.loads((verification/name).read_text())['checks_passed']
    smoke_sources = json.loads((verification/'protocol.json').read_text())['source_sha256']
    for relative, expected in smoke_sources.items():
        assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest() == expected, f'Source changed after verification: {relative}'
    scenes = sorted(audit['scenes'], key=lambda s: (s['scene'] != 'Truck', s['kind'] != 'main', s['scene']))
    path = out/'queue.json'
    if path.exists():
        state = json.loads(path.read_text(encoding='utf8'))
        assert state['planned_steps_per_scene'] == args.steps and state['seed'] == args.seed
        assert state['source_sha256'] == smoke_sources
    else:
        state = dict(status='running', created_utc=datetime.now(timezone.utc).isoformat(),
            planned_steps_per_scene=args.steps, seed=args.seed, source_sha256=smoke_sources,
            runs=[dict(scene=s['scene'], kind=s['kind'], data_path=s['path'],
                directory=str(out/(s['kind']+'_'+s['scene'].replace(' ', '_'))), status='queued') for s in scenes])
    state['pid'] = os.getpid()
    write_json(path, state)
    env = os.environ.copy()
    env['PATH'] = str(ROOT/'.conda/nerficg/Library/bin')+os.pathsep+str(ROOT/'.conda/nerficg')+os.pathsep+env['PATH']
    env['PYTHONIOENCODING'] = 'utf-8'
    env['TORCH_HOME'] = str(ROOT/'.cache/torch')
    results = []
    try:
        for run in state['runs']:
            directory = Path(run['directory'])
            directory.mkdir(exist_ok=True)
            complete_path = directory/'complete.json'
            if complete_path.exists() and json.loads(complete_path.read_text())['steps'] == args.steps:
                run['status'] = 'complete'
            else:
                for relative, expected in smoke_sources.items():
                    assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest() == expected, f'Queue source drift: {relative}'
                command = [sys.executable, '-u', '-X', 'faulthandler', 'deployment/train_thermalgaussian.py',
                    '--scene', run['data_path'], '--out', str(directory), '--steps', str(args.steps),
                    '--seed', str(args.seed), '--max-gaussians', str(args.max_gaussians)]
                if (directory/'checkpoint.pt').exists():
                    command.append('--resume')
                run.update(status='running', command=command, started_utc=datetime.now(timezone.utc).isoformat())
                state['active_scene'] = run['scene']
                write_json(path, state)
                print(json.dumps(dict(starting=run['scene'], output=str(directory))), flush=True)
                with (directory/'train.log').open('ab') as stream:
                    child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
                    run['pid'] = child.pid
                    write_json(path, state)
                    code = child.wait()
                if code:
                    run.update(status='failed', exit_code=code)
                    raise RuntimeError(f'{run["scene"]} failed with exit code {code}; inspect {directory}/train.log')
                assert complete_path.exists(), 'Training returned without completion artifacts'
                run['status'] = 'complete'
            complete = json.loads(complete_path.read_text())
            assert complete['steps'] == args.steps
            run['finished_utc'] = complete['finished_utc']
            results.append(dict(scene=run['scene'], kind=run['kind'], **complete['test_metrics'],
                gaussians=complete['gaussians'], seconds=complete['elapsed_seconds']))
            write_json(out/'results.json', dict(completed_scenes=len(results), scenes=results,
                equal_scene_mean={k: sum(r[k] for r in results)/len(results) for k in complete['test_metrics']}))
            with (out/'results.csv').open('w', newline='', encoding='utf8') as stream:
                writer = csv.DictWriter(stream, fieldnames=results[0].keys())
                writer.writeheader()
                writer.writerows(results)
            write_json(path, state)
            print(json.dumps(dict(completed=run['scene'], **complete['test_metrics'])), flush=True)
        state.update(status='complete', active_scene=None, finished_utc=datetime.now(timezone.utc).isoformat())
        write_json(path, state)
    except Exception as error:
        state.update(status='failed', error=str(error))
        write_json(path, state)
        raise


if __name__ == '__main__':
    main()
