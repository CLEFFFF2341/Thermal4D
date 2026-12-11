"""Process-success evidence for registered capacity trials; no model/GPU imports."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def record_success(report_dir, name, stage, command, exit_code):
    """Caller supplies the observed subprocess returncode, only after wait()."""
    if type(exit_code) is not int or exit_code != 0:
        raise ValueError('A failed process cannot receive a success receipt')
    report_dir = Path(report_dir)
    if not name.startswith('val_capacity_') or stage not in ('train', 'render'):
        raise ValueError('Unsupported capacity process receipt')
    run_path = report_dir / 'run.json'
    info = json.loads(run_path.read_text(encoding='utf-8'))
    if info['name'] != name or info.get('capacity_launch_binding') is None:
        raise ValueError('Missing registered capacity training identity')
    common = {'name': name, 'mode': info['capacity_mode'], 'exit_code': exit_code,
              'command': command, 'capacity_launch_binding': info['capacity_launch_binding']}
    if stage == 'train':
        snapshot = report_dir / 'training_run.json'
        receipt = report_dir / 'train_receipt.json'
        if snapshot.exists() or receipt.exists():
            raise FileExistsError('Existing train evidence must be archived before a new attempt')
        checkpoint = Path(info['checkpoint']['path'])
        if (checkpoint.stat().st_size != info['checkpoint']['bytes']
                or sha256(checkpoint) != info['checkpoint']['sha256']):
            raise ValueError('Completed training checkpoint changed')
        raw = run_path.read_bytes()
        with snapshot.open('xb') as stream:
            stream.write(raw)
        write_json(receipt, {**common, 'schema': 'capacity_training.train.v1',
            'training_report_path': str(snapshot.resolve()),
            'training_report_sha256': sha256(snapshot), 'checkpoint': info['checkpoint'],
            'train_log_sha256': sha256(report_dir / 'train.log.gz')})
    else:
        render = report_dir / 'render_receipt.json'
        readout = json.loads(render.read_text(encoding='utf-8'))
        if (readout['schema'] != 'capacity_training.render.v1' or readout['complete'] is not True
                or readout['name'] != name or readout['mode'] != info['capacity_mode']
                or readout['capacity_launch_binding'] != info['capacity_launch_binding']):
            raise ValueError('Capacity render receipt identity differs')
        write_json(report_dir / 'render_process_receipt.json', {**common,
            'schema': 'capacity_training.render_process.v1',
            'render_log_sha256': sha256(report_dir / 'render.log.gz'),
            'render_receipt_sha256': sha256(render)})


def verify_success(report_dir, name, stage):
    """Validate existing process evidence; never infer a success from PNGs."""
    report_dir = Path(report_dir)
    info = json.loads((report_dir / 'run.json').read_text(encoding='utf-8'))
    if stage == 'train':
        receipt = json.loads((report_dir / 'train_receipt.json').read_text(encoding='utf-8'))
        snapshot = report_dir / 'training_run.json'
        if (Path(receipt['training_report_path']).resolve() != snapshot.resolve()
                or receipt['training_report_sha256'] != sha256(snapshot)
                or receipt['train_log_sha256'] != sha256(report_dir / 'train.log.gz')):
            raise ValueError('Capacity training completion evidence changed')
        initial = json.loads(snapshot.read_text(encoding='utf-8'))
        # Rendering adds fields, but may not rewrite any completed training field.
        if any(info.get(key) != value for key, value in initial.items()):
            raise ValueError('Rendering changed a completed training field')
        if receipt['checkpoint'] != info['checkpoint']:
            raise ValueError('Capacity training checkpoint identity differs')
        schema = 'capacity_training.train.v1'
    elif stage == 'render':
        receipt = json.loads((report_dir / 'render_process_receipt.json').read_text(encoding='utf-8'))
        if (receipt['render_log_sha256'] != sha256(report_dir / 'render.log.gz')
                or receipt['render_receipt_sha256'] != sha256(report_dir / 'render_receipt.json')):
            raise ValueError('Capacity render process evidence changed')
        schema = 'capacity_training.render_process.v1'
    else:
        raise ValueError('Unsupported capacity process receipt')
    if (receipt['schema'] != schema or type(receipt['exit_code']) is not int or receipt['exit_code'] != 0
            or receipt['name'] != name or receipt['mode'] != info['capacity_mode']
            or receipt['capacity_launch_binding'] != info['capacity_launch_binding']):
        raise ValueError('Capacity process success identity differs')
    return receipt
