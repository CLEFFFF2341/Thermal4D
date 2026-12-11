"""Preserve the four successful short engineering states in local Git LFS.

No Torch/model loading; these files cannot initialize a registered quality arm.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    out = ROOT / 'reports/sh_training_lifecycle_checkpoint_archive.json'
    if out.exists():
        raise ValueError('Archive evidence already exists')
    records = []
    for mode in ('raw_bridge', 'conditional'):
        report = ROOT / f'reports/sh_training_lifecycle_{mode}_attempt1'
        result = json.loads((report / 'result.json').read_text(encoding='utf-8'))
        process = json.loads((report / 'process.json').read_text(encoding='utf-8-sig'))
        assert result['all_passed'] and result['complete'] and process['actual_exit_code'] == 0
        for key, filename in (('recovery', 'recovery_00001000.resume'),
                              ('terminal_recovery', 'recovery_00001002.resume')):
            record = result[key]
            source = Path(record['path'])
            assert source.is_relative_to(ROOT / '.runtime/sh_training_lifecycle')
            assert source.stat().st_size == record['bytes'] and sha(source) == record['sha256']
            destination = ROOT / 'artifacts/sh_training_lifecycle' / mode / filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.link(source, destination)  # Refuses overwrite; no model bytes are changed.
            assert sha(destination) == record['sha256']
            relative = destination.relative_to(ROOT).as_posix()
            subprocess.run(['git', 'add', '-f', relative], cwd=ROOT, check=True)
            pointer = subprocess.check_output(['git', 'show', ':' + relative], cwd=ROOT, text=True)
            expected = f'version https://git-lfs.github.com/spec/v1\noid sha256:{record["sha256"]}\nsize {record["bytes"]}\n'
            assert pointer == expected
            records.append({'mode': mode, 'stage': key, 'path': relative, 'source': str(source),
                            'bytes': record['bytes'], 'sha256': record['sha256'],
                            'result_sha256': sha(report / 'result.json')})
    with out.open('x', encoding='utf-8') as stream:
        json.dump({'schema': 'sh_lifecycle.checkpoint_archive.v1', 'files': records,
                   'storage': 'local Git LFS', 'pushed': False, 'quality_initialization_allowed': False},
                  stream, indent=2)
    print(json.dumps({'archived': len(records), 'total_bytes': sum(row['bytes'] for row in records)}))


if __name__ == '__main__':
    main()
