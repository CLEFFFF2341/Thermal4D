"""Bounded stdlib metadata capture; no Torch import/DLL loading/stress test."""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.metadata
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
PREFIX = Path('E:/ThermalGS/FasterGS4D_IR/.conda/nerficg')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'reports/runtime_fault_environment.json')
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = {'collected_at': datetime.datetime.now().astimezone().isoformat(),
              'python_version': sys.version, 'executable': sys.executable,
              'prefix': sys.prefix, 'gpu_used': False, 'torch_imported': False,
              'metadata_only_no_package_execution': True, 'files': {}}
    result['package_metadata'] = {}
    for name in ('torch', 'torchvision', 'numpy', 'sympy'):
        try:
            package = importlib.metadata.distribution(name)
            result['package_metadata'][name] = {'version': package.version,
                                               'requires_python': package.metadata.get('Requires-Python')}
        except importlib.metadata.PackageNotFoundError:
            result['package_metadata'][name] = {'not_found': True}
    # Filenames only. Do not parse large conda paths_data arrays.
    result['conda_package_records'] = [p.name for p in (PREFIX / 'conda-meta').glob('*.json')
                                      if p.name.startswith(('python-3.', 'pytorch-', 'libtorch-', 'mkl-', 'vc14_runtime-', 'vs2015_runtime-'))]
    result['torch_version_source'] = (PREFIX / 'Lib/site-packages/torch/version.py').read_text()
    for relative in ('python.exe', 'python311.dll', 'Lib/logging/__init__.py',
                     'Lib/site-packages/torch/_ops.py', 'Library/bin/torch_cpu.dll', 'Library/bin/torch_python.dll'):
        path = PREFIX / relative
        result['files'][relative] = ({'bytes': path.stat().st_size, 'sha256': sha(path)}
                                    if path.is_file() else {'missing': True})
    # Preserve all collected event values while removing PowerShell pretty-print padding.
    event_path = ROOT / 'reports/runtime_fault_system_events.json'
    raw = event_path.read_bytes()
    data = json.loads(raw.decode('utf-8-sig'))
    compact = (json.dumps(data, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')
    assert json.loads(compact) == data
    event_path.write_bytes(compact)
    result['system_evidence_whitespace_repack'] = {
        'path': str(event_path), 'original_bytes': len(raw), 'original_sha256': hashlib.sha256(raw).hexdigest(),
        'compact_bytes': len(compact), 'compact_sha256': hashlib.sha256(compact).hexdigest(),
        'all_parsed_values_unchanged': True}
    result['collector_issues_not_hardware_evidence'] = [
        {'attempt': 'First broad Get-ItemProperty CPU key query',
         'error': "Unable to cast object of type 'System.Byte[]' to type 'System.Int32'.",
         'interpretation': 'Registry provider/collector conversion issue; no explicit int cast in command; later selected string-property read succeeded. Not hardware-failure evidence.'},
        {'attempt': 'inspect_runtime_environment_attempt1.ps1', 'pid': 6268,
         'start_local': '2026-11-14 22:04:54 +08:00', 'observed_cpu_seconds': 78.59375,
         'observed_working_set_bytes': 3162816512, 'terminated_by_investigator': True,
         'reason': 'Bound resource use; package metadata parser did not complete. Exact expensive statement not traced. Not spontaneous process-fault evidence.'}]
    result['independent_initial_shell_fault'] = {
        'tool_chunk_id': 'df6171', 'exit_code': -1073741819, 'stdout': '', 'elapsed_seconds': 3.2537842,
        'command_scope': 'Get-CimInstance Win32_Processor/BaseBoard/BIOS/PhysicalMemory/OperatingSystem; select metadata; ConvertTo-Json',
        'event_correlation': '22:00:12 Application Error 1000 pwsh.exe/clrjit.dll is consistent in time/path; tool return did not expose a PID.'}
    result['scope'] = 'Current files/metadata only. Hashes lack a trusted upstream byte comparison and do not reconstruct failure-time process memory.'
    result['collector_sha256'] = sha(Path(__file__))
    assert 'torch' not in sys.modules
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'out': str(args.out), 'torch_imported': False,
                      'event_evidence_bytes': len(compact), 'files_hashed': len(result['files'])}))


if __name__ == '__main__':
    main()
