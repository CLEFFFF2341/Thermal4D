"""Serial GPU experiments; commit each completed result and every failure."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('names', nargs='+')
    args = parser.parse_args()
    os.chdir(ROOT)
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='8', MKL_NUM_THREADS='8')
    (ROOT / 'logs').mkdir(exist_ok=True)
    state = {'pid': os.getpid(), 'experiments': args.names, 'stages': []}
    status = ROOT / 'reports/pipeline_status.json'
    if status.exists():
        history = ROOT / 'reports/pipeline_history'
        history.mkdir(exist_ok=True)
        (history / f'{time.time_ns()}.json').write_bytes(status.read_bytes())

    def save():
        status.write_text(json.dumps(state, indent=2))

    def run(name, stage, command):
        log = ROOT / 'logs' / f'{name}_{stage}.log'
        start = time.monotonic()
        with log.open('w', encoding='utf-8') as stream:
            process = subprocess.Popen([sys.executable, '-B', '-u', *command], cwd=ROOT,
                                       env=env, stdout=stream, stderr=subprocess.STDOUT)
            state.update(state='running', experiment=name, stage=stage, child_pid=process.pid)
            save()
            try:
                code = process.wait()
            except BaseException:
                # An interrupted supervisor is not evidence the child terminated.
                state.update(state='supervisor_interrupted', child_pid=process.pid,
                             child_exit_code_if_known=process.poll())
                save()
                raise
        state['child_pid'] = None
        state['stages'].append({'experiment': name, 'stage': stage, 'exit_code': code,
                                'seconds': time.monotonic() - start})
        report_dir = ROOT / 'reports' / name
        report_dir.mkdir(exist_ok=True)
        # Preserve complete logs, including progress and any failures, in Git.
        with gzip.open(report_dir / f'{stage}.log.gz', 'wb') as stream:
            stream.write(log.read_bytes())
        save()
        if code:
            raise RuntimeError(f'{name}/{stage} failed: {code}')
        if name.startswith('val_shape_') and stage in ('train', 'render'):
            from shape_run_receipts import record_success
            record_success(report_dir, name, stage, [sys.executable, '-B', '-u', *command], code)

    try:
        for name in args.names:
            report_dir = ROOT / 'reports' / name
            info_path = report_dir / 'run.json'
            shape_trial = name.startswith('val_shape_')
            if shape_trial:
                from prepare_shape_training import validate_launch
                from shape_run_receipts import verify_success
                validate_launch(name)
            if not info_path.exists():
                snapshots = list((ROOT / 'output/FasterGS4D').glob(f'{name}_*/checkpoints/*.resume'))
                snapshots = sorted((p for p in snapshots if p.stat().st_size > 1024), key=lambda p: p.stat().st_mtime)
                command = ['deployment/run.py', 'train', name]
                if snapshots:
                    command += ['--resume', str(snapshots[-1])]
                run(name, 'train', command)
                if shape_trial:
                    # Preserve the completed final weight before rendering starts.
                    subprocess.run([sys.executable, '-B', 'deployment/archive_checkpoint.py', name], check=True)
                    subprocess.run(['git', 'add', str(report_dir.relative_to(ROOT))], check=True)
                    subprocess.run(['git', 'commit', '-m', f'experiment: preserve {name} completed training'], check=True)
            if shape_trial:
                verify_success(report_dir, name, 'train')
            info = json.loads(info_path.read_text())
            if info.get('rendered_views') != info['eval_views']:
                run(name, 'render', ['deployment/run.py', 'render', name])
            info = json.loads(info_path.read_text())
            if shape_trial:
                verify_success(report_dir, name, 'render')
            evaluation = Path(info['evaluation_path'])
            moment_mode = info.get('moment_mode', 'native')
            strict_trial = moment_mode != 'native' or shape_trial
            evaluation_receipt = report_dir / 'evaluation_receipt.json'
            if not (report_dir / 'metrics.json').exists():
                command = ['deployment/evaluate.py', '--renders', str(evaluation / 'renders'),
                    '--gt', str(evaluation / 'gt'), '--thermal', str(evaluation / 'thermal'),
                    '--out', str(report_dir / 'metrics.json'), '--device', 'cuda']
                if strict_trial:
                    if evaluation_receipt.exists():
                        raise FileExistsError('Existing evaluation receipt without metrics must be audited first')
                    render_receipt = report_dir / 'render_receipt.json'
                    before_render = sha256(render_receipt)
                    before_evaluator = sha256(ROOT / 'deployment/evaluate.py')
                    render_binding = json.loads(render_receipt.read_text(encoding='utf-8'))
                    if render_binding['evaluator_sha256'] != before_evaluator:
                        raise ValueError('Moment evaluator changed after rendering')
                run(name, 'evaluate', command)
                if strict_trial:
                    if sha256(render_receipt) != before_render or sha256(ROOT / 'deployment/evaluate.py') != before_evaluator:
                        raise ValueError('Moment evaluation input binding or evaluator changed during execution')
                    receipt = {'schema': 'shape_training.evaluation.v1' if shape_trial else 'moment_training.evaluation.v1',
                               'name': name, 'mode': info['shape_mode'] if shape_trial else moment_mode,
                               'exit_code': 0, 'command': [sys.executable, '-B', '-u', *command],
                               'evaluator_sha256': before_evaluator, 'render_receipt_sha256': before_render,
                               'metrics_sha256': sha256(report_dir / 'metrics.json'),
                               'per_view_sha256': sha256(report_dir / 'metrics_per_view.json'),
                               'evaluate_log_sha256': sha256(report_dir / 'evaluate.log.gz'),
                               **({'shape_launch_binding': info['shape_launch_binding']} if shape_trial else {})}
                    with evaluation_receipt.open('x', encoding='utf-8') as stream:
                        json.dump(receipt, stream, indent=2, allow_nan=False)
            if strict_trial and not evaluation_receipt.exists():
                raise ValueError('Existing registered metrics lack a successful evaluation receipt; preserve and re-evaluate explicitly')
            subprocess.run([sys.executable, '-B', 'deployment/archive_checkpoint.py', name], check=True)
            subprocess.run(['git', 'add', str(report_dir.relative_to(ROOT))], check=True)
            staged = subprocess.run(['git', 'diff', '--cached', '--quiet', '--', str(report_dir.relative_to(ROOT))])
            if staged.returncode == 1:
                subprocess.run(['git', 'commit', '-m', f'experiment: record {name} training and evaluation'], check=True)
            elif staged.returncode:
                raise RuntimeError('Could not inspect staged experiment results')
        state.update(state='complete', child_pid=None)
    except BaseException as error:
        state.update(state='supervisor_interrupted' if state.get('child_pid') else 'failed',
                     error=f'{type(error).__name__}: {error}')
        subprocess.run(['git', 'add', 'reports'], check=True)
        subprocess.run(['git', 'commit', '-m', 'experiment: preserve interrupted or failed run evidence'])
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
