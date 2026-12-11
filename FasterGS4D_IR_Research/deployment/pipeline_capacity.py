"""Run the six frozen capacity arms serially, preserving actual exits and weights.

This supervisor never selects a candidate or reads quality values. Existing
failed logs/partial renders need explicit preservation before a new attempt.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', required=True, type=int, choices=(0, 1))
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    os.chdir(ROOT)
    from prepare_capacity_training import ARMS, validate_launch, sha, read_json, require
    from capacity_run_receipts import record_success, verify_success
    out = args.out.resolve()
    require(out.parent == ROOT / 'reports' and not out.exists(), 'Refusing supervisor output/overwrite')
    names = [f'val_capacity_{arm}_s{args.seed}' for arm in ARMS]
    bindings = {name: validate_launch(name) for name in names}
    require(not subprocess.check_output(['git', 'diff', '--cached', '--name-only'], text=True).strip(),
            'Commit staged work before the serial supervisor starts')
    out.mkdir()
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='8', MKL_NUM_THREADS='8')
    state = {'schema': 'capacity_training.pipeline.v1', 'pid': os.getpid(), 'seed': args.seed,
        'names': names, 'bindings': bindings, 'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'stages': [], 'quality_values_read': False, 'state': 'starting', 'child_pid': None}

    def save():
        (out / 'status.json').write_text(json.dumps(state, indent=2, allow_nan=False), encoding='utf-8')

    def commit(name, message):
        paths = [str(out.relative_to(ROOT)), f'reports/{name}']
        if (ROOT / 'artifacts' / name).exists():
            paths.append(f'artifacts/{name}')
        # The checkpoint archiver has already staged its ignored LFS object.
        staged = subprocess.check_output(['git', 'diff', '--cached', '--name-only'], text=True).splitlines()
        require(all(any(path == prefix or path.startswith(prefix + '/') for prefix in paths) for path in staged),
                'Unrelated staged work cannot enter an experiment commit')
        subprocess.run(['git', 'add', str(out.relative_to(ROOT)), f'reports/{name}'], check=True)
        subprocess.run(['git', '-c', 'core.whitespace=cr-at-eol', 'diff', '--cached', '--check'], check=True)
        pending = subprocess.run(['git', 'diff', '--cached', '--quiet']).returncode
        require(pending in (0, 1), 'Could not inspect staged result')
        if pending:
            subprocess.run(['git', 'commit', '-m', message], check=True)

    def run(name, stage, tail):
        report = ROOT / 'reports' / name
        report.mkdir(exist_ok=True)
        log, compressed = out / f'{name}_{stage}.log', report / f'{stage}.log.gz'
        require(not log.exists() and not compressed.exists(), 'Preserve previous stage evidence before retry')
        command = [sys.executable, '-B', '-u', *tail]
        start = time.monotonic()
        with log.open('x', encoding='utf-8') as stream:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
            state.update(state='running', experiment=name, stage=stage, child_pid=process.pid)
            save()
            print(f'{name} {stage} pid {process.pid}', flush=True)
            try:
                code = process.wait()
            except BaseException:
                state.update(state='supervisor_interrupted', child_exit_code_if_known=process.poll())
                save()
                raise
        with gzip.open(compressed, 'xb') as stream:
            stream.write(log.read_bytes())
        state['stages'].append({'name': name, 'stage': stage, 'command': command, 'actual_exit_code': code,
            'seconds': time.monotonic() - start, 'log_gzip_path': str(compressed), 'log_gzip_sha256': sha(compressed)})
        state['child_pid'] = None
        save()
        print(f'{name} {stage} exit {code}', flush=True)
        require(code == 0, f'{name}/{stage} actual failure: {code}')
        if stage in ('train', 'render'):
            record_success(report, name, stage, command, code)
        return command, code

    try:
        for name in names:
            state['experiment'] = name
            require(validate_launch(name) == bindings[name], 'Launch binding changed between arms')
            report, info_path = ROOT / 'reports' / name, ROOT / 'reports' / name / 'run.json'
            if not info_path.exists():
                snapshots = sorted((ROOT / 'output/FasterGS4D').glob(f'{name}_*/checkpoints/*.resume'),
                                   key=lambda p: p.stat().st_mtime)
                command = ['deployment/run_capacity.py', 'train', name]
                if snapshots:
                    # The entry verifies actual bytes, immutable dataset-root
                    # lineage, config, source, mode, sampler and population audit.
                    command += ['--resume', str(snapshots[-1])]
                run(name, 'train', command)
                subprocess.run([sys.executable, '-B', 'deployment/archive_checkpoint.py', name], check=True)
                commit(name, f'experiment: preserve {name} completed capacity training')
            verify_success(report, name, 'train')
            info = read_json(info_path)
            if info.get('rendered_views') != 92:
                run(name, 'render', ['deployment/run_capacity.py', 'render', name])
            verify_success(report, name, 'render')
            info = read_json(info_path)
            receipt = report / 'evaluation_receipt.json'
            if not (report / 'metrics.json').exists():
                require(not receipt.exists(), 'Previous evaluation receipt requires inspection')
                render = report / 'render_receipt.json'
                render_sha, evaluator_sha = sha(render), sha(ROOT / 'deployment/evaluate.py')
                require(read_json(render)['evaluator_sha256'] == evaluator_sha, 'Evaluator changed after rendering')
                evaluation = Path(info['evaluation_path'])
                command, code = run(name, 'evaluate', ['deployment/evaluate.py', '--renders', str(evaluation / 'renders'),
                    '--gt', str(evaluation / 'gt'), '--thermal', str(evaluation / 'thermal'),
                    '--out', str(report / 'metrics.json'), '--device', 'cuda'])
                require(sha(render) == render_sha and sha(ROOT / 'deployment/evaluate.py') == evaluator_sha and
                        validate_launch(name) == bindings[name], 'Evaluation source/input changed')
                with receipt.open('x', encoding='utf-8') as stream:
                    json.dump({'schema': 'capacity_training.evaluation.v1', 'name': name, 'mode': info['capacity_mode'],
                        'exit_code': code, 'command': command, 'evaluator_sha256': evaluator_sha,
                        'render_receipt_sha256': render_sha, 'metrics_sha256': sha(report / 'metrics.json'),
                        'per_view_sha256': sha(report / 'metrics_per_view.json'),
                        'evaluate_log_sha256': sha(report / 'evaluate.log.gz'),
                        'capacity_launch_binding': bindings[name]}, stream, indent=2, allow_nan=False)
            require(receipt.exists(), 'Metrics lack an actual evaluation success receipt')
            subprocess.run([sys.executable, '-B', 'deployment/archive_checkpoint.py', name], check=True)
            commit(name, f'experiment: preserve {name} capacity rendering and evaluation')
        state.update(state='complete', child_pid=None, all_six_process_sequences_complete=True)
        save()
        commit(names[-1], f'experiment: complete capacity seed{args.seed} six-arm process queue')
    except BaseException as error:
        state.update(state='supervisor_interrupted' if state.get('child_pid') else 'failed',
                     error={'type': type(error).__name__, 'message': str(error), 'traceback': traceback.format_exc()})
        save()
        name = state.get('experiment', names[0])
        (ROOT / 'reports' / name).mkdir(exist_ok=True)
        commit(name, f'experiment: preserve capacity seed{args.seed} interrupted or failed process evidence')
        raise


if __name__ == '__main__':
    main()
