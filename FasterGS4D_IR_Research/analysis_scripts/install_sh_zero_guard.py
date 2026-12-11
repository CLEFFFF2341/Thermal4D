"""Install exactly two frozen Guard files after native-precision engineering E.

No Torch/native import, training, metadata rewrite, or fallback. All preconditions
are checked before copying. A failed/partial installation is retained for explicit
inspection; an existing Guard target or receipt rejects a subsequent invocation.
The successful receipt records this process, not an invented parent exit status.
Historical engineering D remains failed; only the new precision result can pass.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
STAGING = ROOT / 'prototypes/sh_zero_direction_guard'
MANIFEST = STAGING / 'manifest.json'
MANIFEST_SHA = '96c211be5d65c84a63d7b056f79422a97d62474b73fd86599bd8c785ecd0eaaf'
PLAN = ROOT / 'reports/SH_GUARD_NATIVE_PRECISION_ENGINEERING_PLAN.md'
PLAN_SHA = '87b06b5ee4e675d9a98d973bd27cd16a8a231df3d4c09898b9dc780f50125e9c'
WORKER = ROOT / 'analysis_scripts/check_sh_guard_native_precision.py'
DECODER_CPU = ROOT / 'reports/sh_float32_decode_cpu_attempt1/result.json'
DECODER_PROCESS = ROOT / 'reports/sh_float32_decode_cpu_attempt1_process.json'
FAILED_D = ROOT / 'reports/sh_guard_preprocess_attempt1/result.json'
FAILED_D_PROCESS = ROOT / 'reports/sh_guard_preprocess_attempt1_process.json'
PREREQUISITE_SHA = {
    ROOT / 'prototypes/sh_float32_decode_reference.py': '5335fdca7c8d9b86a2981d25875aa668a726eed93fd2dcad6ed741744fef19ce',
    ROOT / 'analysis_scripts/check_sh_float32_decode_reference.py': 'e56296d7b3e6142bdc0fb5dca64dde75e20b7f6b39f6d2064c29d94f7fa555cc',
    DECODER_CPU: 'cfda51fd15eeb561c2a779308be8afad5bc4ac982500aa5c2ebe6ff38d8ca4bc',
    DECODER_PROCESS: '95038e33440f60306f0b95036f702093e6adfebe4ed7774f1adf04255df14819',
    ROOT / 'reports/SH_ZERO_GUARD_PREPROCESS_ENGINEERING_PLAN.md': '9a207fceb8273b8d9a6c9412b9d4709d89b604dcdb5ad4e9850f84a86cbb08bd',
    ROOT / 'analysis_scripts/check_sh_guard_preprocess.py': '3e414e965e633d097ceac778bbb1f3534913a37b1afb1a8202d46155c824d3d9',
    FAILED_D: '17f5340b91d4625816e1ed1cd3488c5317d6d1b42f4bf4c1ab5581f79b6d963e',
    FAILED_D_PROCESS: 'cc0d142dbfaab0617efc3b3f538943835e74bf1b34a1b8ddd7dc9d301c898d1c',
    ROOT / 'reports/sh_guard_preprocess_clamp_diagnosis_attempt1/result.json': '5538bc9eddbcd8a5a25e34456cdb6e84d095b22bfec4c5b0892707e7d15f2773',
    ROOT / 'reports/sh_guard_preprocess_clamp_diagnosis_attempt1/process.json': 'a520d86b82c4b03de209711e11fd6832f2275456482e3fd6f2040c796d958528',
}
RECEIPT = ROOT / 'reports/sh_zero_guard_install.json'
PYTHON = ROOT.parent / 'FasterGS4D_IR/.conda/nerficg/python.exe'
NATIVE = PYTHON.parent / 'Lib/site-packages/FasterGS4DCudaBackend/_C.cp311-win_amd64.pyd'
NATIVE_SHA = 'a6f3241896769cee804dcdcac7b87c08a7cd75f1e2410fd389e28ef8263ff042'
METHOD = SRC / 'Methods/FasterGS4D'
TARGETS = (METHOD / 'SHVisibilityGuard.py', METHOD / 'Renderer.py')
STRICT = {
    str(METHOD / 'ConditionalSH.py'): 'a25390f4a9dd97dfb42f3026fd127d5b9555afb3df949e261c1842ef136da0da',
    str(METHOD / 'SHRendering.py'): '81d273ceb1de652ae91e773d10d3c7274b88bb495f6c3b5936bb168292fbf0d8',
}
COUNTS = {stem + '_' + suffix: count for stem, count in (
    ('main_forward', 9), ('guard_forward', 7), ('total_forward', 16),
    ('backward', 9), ('adam_step', 3), ('gpu_color_vjp', 4), ('cpu_reference_vjp', 4),
    ('gpu_unclamped_color_vjp', 2), ('cpu_unclamped_reference_vjp', 2),
    ('gpu_branch_conditioned_color_vjp', 2), ('cpu_branch_conditioned_reference_vjp', 2),
) for suffix in ('attempts', 'returns')}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def absolute(value):
    path = Path(value)
    require(path.is_absolute(), 'Expected absolute path: ' + str(value))
    return path.resolve()


def record(path):
    path = Path(path).resolve()
    require(path.is_file() and not path.is_symlink(), 'Missing/nonregular artifact: ' + str(path))
    return {'path': str(path), 'sha256': sha(path), 'bytes': path.stat().st_size}


def check_record(value):
    actual = record(absolute(value['path']))
    require(actual['sha256'] == value['sha256'], 'Artifact digest differs: ' + actual['path'])
    if 'bytes' in value:
        require(type(value['bytes']) is int and actual['bytes'] == value['bytes'], 'Artifact size differs')
    return actual


def normalized_hashes(value):
    require(isinstance(value, dict) and value, 'Missing source hash map')
    normalized = {str(absolute(path)): digest for path, digest in value.items()}
    require(len(normalized) == len(value), 'Aliased/duplicate source paths')
    require(all(isinstance(digest, str) and len(digest) == 64 and
                all(c in '0123456789abcdef' for c in digest) for digest in normalized.values()),
            'Invalid SHA256 source value')
    return normalized


def verify_hashes(value):
    for path, digest in value.items():
        require(Path(path).is_file() and sha(path) == digest, 'Bound source/input changed: ' + path)


def source_hashes():
    """All regular src files, not just tracked ones; no bytecode/cache files."""
    result = {}
    for folder, directories, files in os.walk(SRC, followlinks=False):
        directories[:] = sorted(name for name in directories if name != '__pycache__')
        require(all(not (Path(folder) / name).is_symlink() for name in directories), 'Symlink directory in src')
        for name in sorted(files):
            path = Path(folder) / name
            if path.suffix.lower() in ('.pyc', '.pyo'):
                continue
            require(not path.is_symlink() and stat.S_ISREG(path.lstat().st_mode), 'Nonregular file in src: ' + str(path))
            resolved = path.resolve()
            require(resolved.is_relative_to(SRC.resolve()), 'Source escaped src')
            result[str(resolved)] = sha(resolved)
    require(result, 'Empty src inventory')
    return dict(sorted(result.items()))


def committed(path):
    relative = Path(path).resolve().relative_to(ROOT).as_posix()
    subprocess.run(['git', 'ls-files', '--error-unmatch', relative], cwd=ROOT,
                   check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', relative], cwd=ROOT, check=True)


def verify_engineering(args):
    result_path, process_path = absolute(args.result), absolute(args.process)
    require(result_path.name == 'result.json' and result_path.is_relative_to(ROOT / 'reports')
            and process_path.is_relative_to(ROOT / 'reports'), 'Engineering receipt outside reports')
    require(sha(result_path) == args.result_sha256 and sha(process_path) == args.process_sha256,
            'Explicit engineering result/process SHA differs')
    result, process = read(result_path), read(process_path)
    require(result['schema'] == 'sh_guard_native_precision.result.v1' and
            result['complete'] is True and result['all_passed'] is True and
            result['inputs_unchanged'] is True and result['rng_unchanged'] is True and
            result['original_D_remains_failed'] is True,
            'Native-precision engineering E did not completely pass')
    require(absolute(result['python']) == PYTHON.resolve() and absolute(result['cwd']) == ROOT and
            check_record(result['runtime']['native']) == record(NATIVE) and
            result['runtime']['native']['sha256'] == NATIVE_SHA,
            'Engineering E actually loaded a different Python/native runtime')
    require(isinstance(result['checks'], list) and result['checks'] and
            all(row['passed'] is True for row in result['checks']), 'Engineering E gate failed/missing')
    require(result['actual_counts'] == COUNTS and
            all(type(value) is int for value in result['actual_counts'].values()), 'Engineering E call budget differs')
    before = normalized_hashes(result['source_sha256_before'])
    require(before == normalized_hashes(result['source_sha256_after']), 'Engineering E sources changed')
    metadata_path = absolute(result['metadata_path'])
    require(metadata_path.is_relative_to(ROOT / 'reports') and sha(metadata_path) == result['metadata_sha256'],
            'Engineering E metadata changed')
    metadata = read(metadata_path)
    require(metadata['schema'] == 'sh_guard_native_precision.metadata.v1' and
            metadata['original_D_remains_failed'] is True and
            normalized_hashes(metadata['source_sha256']) == before and
            absolute(metadata['output_directory']) == result_path.parent and
            absolute(metadata['cwd']) == ROOT and absolute(metadata['python']) == PYTHON.resolve(),
            'Engineering E metadata identity/source differs')
    require(process['schema'] == 'actual_process.v1' and type(process['actual_exit_code']) is int and
            process['actual_exit_code'] == 0 and absolute(process['cwd']) == ROOT and
            type(process['pid']) is int and process['pid'] > 0 and process['pid'] == result['pid'] and
            bool(process['started_utc']) and bool(process['finished_utc']), 'No successful actual E process')
    expected = [str(PYTHON.resolve()), '-B', '-u', str(WORKER.resolve()), 'run', '--metadata',
                str(metadata_path), '--metadata-sha256', result['metadata_sha256'],
                '--out', str(result_path.parent), '--gpu', '0']
    command = process['command']
    require(isinstance(command, list) and len(command) == len(expected), 'Actual E command length differs')
    for index, (actual, wanted) in enumerate(zip(command, expected)):
        require(str(absolute(actual)) == wanted if index in (0, 3, 6, 10) else actual == wanted,
                'Actual E command differs at argument ' + str(index))
    require(absolute(process['result_path']) == result_path and process['result_sha256'] == args.result_sha256,
            'Actual E process bound a different result')
    logs = {}
    for stream in ('stdout', 'stderr'):
        logs[stream] = record(absolute(process[stream + '_path']))
        require(logs[stream]['sha256'] == process[stream + '_sha256'], 'E process log changed')
    require(not process.get('child_still_running', False) and not process.get('supervisor_error') and
            not process.get('postprocess_error'), 'E parent process did not finish cleanly')
    required = {str(MANIFEST): MANIFEST_SHA, str(PLAN): PLAN_SHA, str(NATIVE.resolve()): NATIVE_SHA,
                str(WORKER): sha(WORKER), **STRICT,
                str(TARGETS[1]): '3453a5b7d0008eeaa14be2b7db5f34f576994120542439176653ba08e5d0ab1c'}
    required.update({str(STAGING / name): sha(STAGING / name) for name in ('Renderer.py', 'SHVisibilityGuard.py')})
    required.update({str(path): digest for path, digest in PREREQUISITE_SHA.items()})
    require(all(before.get(path) == digest for path, digest in required.items()), 'E omitted required frozen installation sources/history')
    verify_hashes(before)  # This is strictly before installation, never applied to post-install targets.
    cpu, cpu_process = read(DECODER_CPU), read(DECODER_PROCESS)
    require(cpu['schema'] == 'sh_float32_decode_reference.cpu_result.v1' and
            cpu['complete'] is True and cpu['all_passed'] is True and cpu['sources_unchanged'] is True and
            all(row['passed'] is True for row in cpu['checks']) and
            cpu['source_sha256_before'] == cpu['source_sha256_after'] and
            cpu_process['actual_exit_code'] == 0 and cpu_process['pid'] == cpu['pid'] and
            absolute(cpu_process['result_path']) == DECODER_CPU and
            cpu_process['result_sha256'] == PREREQUISITE_SHA[DECODER_CPU], 'Exact decoder CPU prerequisite did not pass')
    failed, failed_process = read(FAILED_D), read(FAILED_D_PROCESS)
    require(failed['complete'] is False and failed['all_passed'] is False and
            failed_process['actual_exit_code'] == 1 and failed_process['pid'] == failed['pid'],
            'Historical D failure must remain failed')
    require(before.get(str(absolute(failed['metadata_path']))) == failed['metadata_sha256'],
            'E omitted failed D metadata lineage')
    artifacts = result['artifacts']
    require(isinstance(artifacts, list) and artifacts, 'Missing raw E artifacts')
    checked_artifacts = [check_record(item) for item in artifacts]
    return {'engineering_identity': 'sh_guard_native_precision', 'original_D_remains_failed': True,
            'engineering_E_result': record(result_path), 'engineering_E_process': record(process_path),
            'engineering_E_metadata': record(metadata_path), 'engineering_E_worker': record(WORKER),
            'engineering_E_logs': logs, 'engineering_E_artifacts': checked_artifacts,
            'engineering_E_source_sha256': before, 'engineering_E_actual_counts': result['actual_counts'],
            'decoder_CPU_result': record(DECODER_CPU), 'decoder_CPU_process': record(DECODER_PROCESS),
            'historical_failed_D_result': record(FAILED_D), 'historical_failed_D_process': record(FAILED_D_PROCESS)}


def install(args):
    started = utc()
    require(Path.cwd().resolve() == ROOT and Path(sys.executable).resolve() == PYTHON.resolve(),
            'Use the fixed Python interpreter from repository ROOT')
    require(not RECEIPT.exists(), 'Installation receipt already exists; never overwrite')
    committed(__file__)  # The installation tool itself must be reviewed and committed first.
    git_before = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    require(sha(MANIFEST) == MANIFEST_SHA and sha(PLAN) == PLAN_SHA, 'Staging manifest/engineering plan changed')
    manifest = read(MANIFEST)
    require(manifest['schema'] == 'sh_zero_direction_guard.staged_draft.v1' and manifest['installed'] is False,
            'Unexpected staging manifest')
    require(len(manifest['files']) == 2 and
            {absolute(row['target']) for row in manifest['files']} == set(TARGETS), 'Manifest target set differs')
    require(normalized_hashes(manifest['preserved_strict_functions']) == STRICT and
            manifest['native_sha256'] == NATIVE_SHA, 'Strict/native preservation contract differs')
    files, payloads = [], {}
    for target in TARGETS:
        row = next(row for row in manifest['files'] if absolute(row['target']) == target)
        source = absolute(row['source'])
        require(source == STAGING / target.name and source.is_file() and not source.is_symlink()
                and not target.is_symlink(), 'Unexpected staging source/target')
        raw = source.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == row['sha256'], 'Staging file SHA differs')
        if target == TARGETS[0]:
            require(row['target_exists'] is False and row['target_before_sha256'] is None and not target.exists(),
                    'Guard already exists; partial/already installed state is rejected')
        else:
            require(row['target_exists'] is True and target.is_file() and sha(target) == row['target_before_sha256']
                    == '3453a5b7d0008eeaa14be2b7db5f34f576994120542439176653ba08e5d0ab1c', 'Renderer before-image differs')
        files.append({**row, 'source': str(source), 'target': str(target), 'bytes': len(raw)})
        payloads[target] = raw
    verify_hashes(STRICT)
    native_before = record(NATIVE)
    require(native_before['sha256'] == NATIVE_SHA, 'Frozen native binary changed')
    engineering = verify_engineering(args)
    before = source_hashes()
    expected_after = dict(before)
    expected_after.update({row['target']: row['sha256'] for row in files})
    receipt = {'schema': 'sh_zero_guard.install.v1', 'installed': True, 'complete': True,
               'started_utc': started, 'git_before': git_before, 'pid': os.getpid(),
               'command': [str(Path(sys.executable).resolve()), *sys.argv], 'cwd': str(ROOT),
               'installer': record(__file__), 'staging_manifest': record(MANIFEST),
               'engineering_plan': record(PLAN), **engineering, 'files': files,
               'source_inventory_scope': 'All regular files under src; exclude __pycache__ directories and .pyc/.pyo only',
               'source_sha256_before': before, 'native_before': native_before,
               'preserved_strict': dict(STRICT), 'parent_exit_observed': False,
               'training_executed': False, 'gpu_executed': False}
    # All validation above is read-only. Stage Renderer bytes for one atomic replacement.
    require(source_hashes() == before and not RECEIPT.exists(), 'Source/receipt changed during preflight')
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=TARGETS[1].parent, prefix='.guard-install-', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payloads[TARGETS[1]])
            stream.flush()
            os.fsync(stream.fileno())
        with TARGETS[0].open('xb') as stream:
            stream.write(payloads[TARGETS[0]])
            stream.flush()
            os.fsync(stream.fileno())
        require(sha(TARGETS[1]) == before[str(TARGETS[1])], 'Renderer changed during installation')
        os.replace(temporary, TARGETS[1])
        temporary = None
        after = source_hashes()
        changed = sorted(path for path in set(before) | set(after) if before.get(path) != after.get(path))
        require(after == expected_after and changed == sorted(map(str, TARGETS)), 'Unexpected installed source delta')
        verify_hashes(STRICT)
        native_after = record(NATIVE)
        require(native_after == native_before, 'Installation changed native binary')
        # Only the manifest targets may differ from E's pre-install source map.
        verify_hashes({path: digest for path, digest in engineering['engineering_E_source_sha256'].items()
                       if path not in set(map(str, TARGETS))})
        for key in ('engineering_E_result', 'engineering_E_process', 'engineering_E_metadata',
                    'engineering_E_worker', 'engineering_plan'):
            check_record(receipt[key])
        require(record(MANIFEST) == receipt['staging_manifest'] and record(__file__) == receipt['installer'],
                'Installer/staging identity changed')
        receipt.update(source_sha256_after=after, changed_paths=changed, native_after=native_after,
                       finished_utc=utc())
        with RECEIPT.open('x', encoding='utf-8') as stream:
            json.dump(receipt, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
        print(json.dumps({'installed': True, 'receipt': record(RECEIPT)}, ensure_ascii=False))
    finally:
        if temporary is not None and temporary.is_file():
            temporary.unlink()  # Only this invocation's uninstalled temporary file.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result', required=True)
    parser.add_argument('--result-sha256', required=True)
    parser.add_argument('--process', required=True)
    parser.add_argument('--process-sha256', required=True)
    install(parser.parse_args())


if __name__ == '__main__':
    main()
