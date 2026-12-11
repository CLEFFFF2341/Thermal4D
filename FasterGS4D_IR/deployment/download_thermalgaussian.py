"""Download and CRC-verify the public archives linked by ThermalGaussian.

Ranges are independently checked and retained, so interrupted downloads resume.
No authentication, credentials, or third-party dataset mirrors are used.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import time
import zipfile

import requests

ROOT = Path(__file__).resolve().parents[1]
FOLDER = 'https://drive.google.com/drive/folders/1A6kdIjDe7kw-iKQkzjHNw0wgk_3V7hcp'
ARCHIVES = {
    'main': ('18ptMchE6irfzFm7r8GGVqJGlTRm7XsaZ', 'RGBT-Scenes.zip', 1032756930),
    'extend': ('1ba8OKyeTX7IMiaER7dSQlm3EQ6rYLGAT', 'RGBT-Scenes-extend.zip', 622667939),
    'unaligned': ('1_HDiXdEP6XrHtOxGD2Tf1eGI4WJpFBAe', 'RGBT_Scenes-unaligned.zip', 769908304),
}


def download(kind, workers):
    file_id, name, size = ARCHIVES[kind]
    folder = ROOT / 'downloads/thermalgaussian'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / name
    if not target.exists() or target.stat().st_size != size:
        session = requests.Session()
        warning = session.get('https://drive.google.com/uc', params={'export': 'download', 'id': file_id}, timeout=30)
        warning.raise_for_status()
        uuid = re.search(r'name="uuid" value="([^"]+)', warning.text)
        url = f'https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t'
        if uuid:
            url += f'&uuid={uuid.group(1)}'
        parts = folder / (name + '.parts')
        parts.mkdir(exist_ok=True)
        chunk_size = 8 * 1024**2
        ranges = [(i, start, min(start + chunk_size, size) - 1) for i, start in enumerate(range(0, size, chunk_size))]

        def fetch(item):
            i, start, end = item
            part = parts / f'{i:05d}'
            if part.exists() and part.stat().st_size == end - start + 1:
                return part.stat().st_size
            for attempt in range(6):
                try:
                    response = requests.get(url, headers={'Range': f'bytes={start}-{end}'}, timeout=(30, 90))
                    response.raise_for_status()
                    if response.status_code != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{size}':
                        raise RuntimeError(f'Unexpected download response: {response.status_code}, {response.headers.get("Content-Range")}, {response.text[:80] if "text" in response.headers.get("Content-Type", "") else "binary"}')
                    if len(response.content) != end - start + 1:
                        raise RuntimeError('Truncated range')
                    temporary = part.with_suffix('.tmp')
                    temporary.write_bytes(response.content)
                    temporary.replace(part)
                    return part.stat().st_size
                except (requests.RequestException, RuntimeError):
                    if attempt == 5:
                        raise
                    time.sleep(min(2**attempt, 15))

        completed = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for job in as_completed([pool.submit(fetch, item) for item in ranges]):
                completed += job.result()
                print(json.dumps(dict(archive=name, downloaded=completed, total=size)), flush=True)
        temporary = target.with_suffix('.zip.tmp')
        with temporary.open('wb') as output:
            for i, _, _ in ranges:
                with (parts / f'{i:05d}').open('rb') as source:
                    while chunk := source.read(1024**2):
                        output.write(chunk)
        assert temporary.stat().st_size == size
        temporary.replace(target)
    digest = hashlib.file_digest(target.open('rb'), 'sha256').hexdigest()
    destination = ROOT / 'dataset/thermalgaussian' / kind
    destination.mkdir(parents=True, exist_ok=True)
    manifest = []
    with zipfile.ZipFile(target) as archive:
        for entry in archive.infolist():
            relative = Path(entry.filename.replace('\\', '/'))
            if relative.is_absolute() or '..' in relative.parts or ':' in str(relative):
                raise RuntimeError(f'Unsafe archive path: {entry.filename}')
            if entry.is_dir():
                continue
            output = destination / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            if output.exists() and output.stat().st_size == entry.file_size:
                with output.open('rb') as existing:
                    valid = zipfile.crc32(existing.read()) == entry.CRC
            else:
                valid = False
            if not valid:
                temporary = output.with_name(output.name + '.part')
                with archive.open(entry) as source, temporary.open('wb') as sink:
                    while chunk := source.read(1024**2):
                        sink.write(chunk)  # ZipFile verifies the CRC when EOF is read.
                temporary.replace(output)
            manifest.append(dict(file=relative.as_posix(), bytes=entry.file_size, crc32=entry.CRC))
    result = dict(source_repository='https://github.com/chen-hangyu/Thermal-Gaussian-main',
                  source_folder=FOLDER, file_id=file_id, archive=name, archive_bytes=size,
                  archive_sha256=digest, files=manifest, file_count=len(manifest), crc_verified=True)
    (destination / 'download_manifest.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps(dict(complete=kind, files=len(manifest), destination=str(destination))), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archives', nargs='+', choices=ARCHIVES, default=list(ARCHIVES))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    for kind in args.archives:
        download(kind, args.workers)


if __name__ == '__main__':
    main()
