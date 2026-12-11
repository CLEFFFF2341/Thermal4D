"""Put a verified final model under local Git LFS; no network push is made."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def archive(name):
    if Path(name).name != name or name in ('.', '..'):
        raise ValueError('Expected an experiment name')
    report = ROOT / 'reports' / name
    info = json.loads((report / 'run.json').read_text())
    source = Path(info['checkpoint']['path']).resolve()
    if not source.is_relative_to(ROOT / 'output'):
        raise ValueError('Only this repository\'s experiment models can be archived')
    if source.stat().st_size != info['checkpoint']['bytes'] or digest(source) != info['checkpoint']['sha256']:
        raise ValueError('Checkpoint checksum or size changed')
    destination = ROOT / 'artifacts' / name / 'final.pt'
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        try:
            os.link(source, destination)
        except OSError:
            shutil.copyfile(source, destination)
    if digest(destination) != info['checkpoint']['sha256']:
        raise ValueError('Archived file differs from the registered checkpoint')
    subprocess.run(['git', 'add', '-f', str(destination.relative_to(ROOT))], cwd=ROOT, check=True)
    archive_info = {'path': str(destination.relative_to(ROOT)), 'sha256': info['checkpoint']['sha256'],
                    'bytes': info['checkpoint']['bytes'], 'storage': 'local Git LFS', 'pushed': False}
    (report / 'git_lfs_checkpoint.json').write_text(json.dumps(archive_info, indent=2))
    print(json.dumps(archive_info))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    archive(parser.parse_args().name)
