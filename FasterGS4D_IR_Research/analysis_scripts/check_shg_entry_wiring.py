"""Minimal read-only CPU wiring smoke; not a new formal admission requirement.

Imports the six SHG entry modules, checks their existing identity/config/evidence
APIs, and passes an already completed C branch's Guard dictionaries between the
entry and receipt APIs. No engineering_inputs, prepare, verify_metadata,
check_stage, training, model/image loading, real quality, or bootstrap is called.
This smoke does not prove full training correctness or reconstruction quality.
Run once only after root reviews and commits this source; the real parent
records process exit/stdout/stderr separately. This script never fabricates it.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
SELF = Path(__file__).resolve()
MODULES = ('prepare_shg_training', 'shg_entry_checks', 'run_shg',
           'shg_run_receipts', 'pipeline_shg', 'check_shg_training_results')
ARMS = ('native_ir', 'raw_bridge_rgb', 'raw_bridge_ir', 'raw_bridge_wrongtime',
        'conditional_rgb', 'conditional_ir', 'conditional_wrongtime')
C_RESULT = ROOT / 'reports/sh_guard_trainer_c_attempt1/runs/raw_bridge_rgb/fresh/result.json'
C_PROCESS = C_RESULT.parent / 'process.json'
PINS = {C_RESULT: '760c6ceb50d9d6450028a23eedae1e2cd33da5f9781eb38642aa1ea91b29f11b',
        C_PROCESS: '69c29df37c96e3e3f8e34ff484f04be396f9759ae2a158bcfdcce00cef50a38a'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def check(result, name, condition):
    result['checks'].append({'name': name, 'passed': bool(condition)})
    require(condition, name)


def rejects(result, name, function):
    try:
        function()
    except ValueError:
        check(result, name, True)
    else:
        check(result, name, False)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def committed(path):
    relative = Path(path).relative_to(ROOT).as_posix()
    actual = subprocess.check_output(['git', 'hash-object', '--path='+relative, str(path)], cwd=ROOT, text=True).strip()
    expected = subprocess.check_output(['git', 'rev-parse', 'HEAD:'+relative], cwd=ROOT, text=True).strip()
    require(actual == expected, 'Source must be committed before smoke: '+relative)


def unchanged(path):
    return {'exists': path.exists(), 'sha256': sha(path) if path.is_file() else None}


def smoke(result):
    entries = [ROOT / 'deployment' / (name+'.py') for name in MODULES]
    result['source_sha256_before'] = {str(path): sha(path) for path in [SELF, *entries]}
    for path in [SELF, *entries]:
        committed(path)
    sys.path[:0] = [str(ROOT / 'deployment'), str(ROOT)]
    modules = {name: importlib.import_module(name) for name in MODULES}
    check(result, 'six_modules_import_without_Torch_or_native',
          'torch' not in sys.modules and not any(k.startswith('FasterGS4DCudaBackend') for k in sys.modules))
    prepare, entry, receipts = (modules[name] for name in
                               ('prepare_shg_training', 'shg_entry_checks', 'shg_run_receipts'))
    # Bind existing explicit dependencies, without creating a recursive source gate.
    for relative in prepare.TOOLS:
        path = ROOT / relative
        result['source_sha256_before'].setdefault(str(path), sha(path))
    check(result, 'imported_files_are_registered_entries', all(
        Path(modules[name].__file__).resolve() == ROOT / 'deployment' / (name+'.py') for name in MODULES))
    names = tuple(f'val_shg_{arm}_s{seed}' for seed in (0, 1) for arm in ARMS)
    check(result, 'registered_fourteen_names', prepare.NAMES == names)
    for seed in (0, 1):
        for arm in ARMS:
            name = f'val_shg_{arm}_s{seed}'
            check(result, 'identity/'+name, prepare.identity(name) == (arm, seed))
    for name in ('val_sh_native_ir_s0', 'eng_sh_guard_c_raw_bridge_rgb_s0',
                 'val_shg_conditional_ir_s2', 'val_shg_conditional_ir_s-1',
                 'val_shg_conditional_ir_s00', 'val_shg_native_rgb_s0'):
        rejects(result, 'reject_identity/'+name, lambda name=name: prepare.identity(name))

    formal_paths = [prepare.METADATA, *(ROOT / 'configs' / (name+'.yaml') for name in names)]
    files_before = {str(path): unchanged(path) for path in formal_paths}
    evidence = prepare.cpu_inputs()  # Reads the existing actual 193-check receipt; does not rerun it.
    result['evidence_sha256_before'] = dict(evidence)
    check(result, 'existing_adapter_evidence_bound',
          str(prepare.DRAFT_CPU) in evidence and str(prepare.DRAFT_CPU.parent/'process.json') in evidence)
    rows, payloads = prepare.planned_configs()  # Performs its own byte comparison with the tested drafts.
    check(result, 'planned_config_matrix', set(rows) == set(names) and len(payloads) == 14)
    drafts = {row['name']: row for row in read(prepare.DRAFT_MANIFEST)['configs']}
    result['planned_payload_sha256'] = {}
    for name in names:
        path = ROOT / 'configs' / (name+'.yaml')
        raw = payloads[path]
        check(result, 'draft_bytes/'+name, type(raw) is bytes and raw == Path(drafts[name]['path']).read_bytes()
              and hashlib.sha256(raw).hexdigest() == drafts[name]['sha256'])
        result['planned_payload_sha256'][name] = hashlib.sha256(raw).hexdigest()
    check(result, 'planning_created_or_changed_no_formal_files',
          files_before == {str(path): unchanged(path) for path in formal_paths})

    expected_entries = {path: sha(ROOT/path) for path in
                        ('deployment/run_shg.py', 'deployment/shg_entry_checks.py', 'deployment/sh_entry_checks.py')}
    check(result, 'entry_source_paths_and_sha', entry.entry_sources() == expected_entries)
    result['entry_sources'] = expected_entries
    for path, digest in PINS.items():
        require(sha(path) == digest, 'Fixed completed C Guard input changed: '+str(path))
        result['evidence_sha256_before'][str(path)] = digest
    c, process = read(C_RESULT), read(C_PROCESS)
    check(result, 'completed_C_guard_input_identity',
          c['schema'] == 'sh_guard_trainer.result.v1' and c['arm'] == 'raw_bridge_rgb' and c['branch'] == 'fresh'
          and c['complete'] is True and c['all_passed'] is True and 'error' not in c and 'postflight_error' not in c
          and type(process['actual_exit_code']) is int and process['actual_exit_code'] == 0
          and process['pid'] == c['pid'] and process['result_sha256'] == PINS[C_RESULT]
          and Path(process['result_path']).resolve() == C_RESULT)
    before, after = copy.deepcopy(c['guard_at_start']), copy.deepcopy(c['guard_at_end'])
    guard_input_copy = copy.deepcopy((before, after))
    progress = entry.guard_progress(before, after)
    result['guard_progress'] = progress
    check(result, 'actual_C_guard_progress_connects_to_receipts',
          receipts.validate_guard_progress(progress, {'mode': 'raw_bridge'}, zero_start=True) == progress)
    check(result, 'actual_C_guard_progress_matches_saved_delta',
          progress['additive_delta'] == c['guard_additive_delta']
          and progress['max_excluded_rows_at_end'] == c['guard_max_excluded_rows'])
    check(result, 'fixed_completed_C_nonzero_input', after['accepted_events'] == 3)
    rejects(result, 'native_rejects_actual_nonzero_guard',
            lambda: receipts.validate_guard_progress(progress, {'mode': 'native'}))
    rejects(result, 'entry_rejects_backwards_counter', lambda: entry.guard_progress(after, before))
    reverse = copy.deepcopy(progress)
    reverse['before'], reverse['after'] = copy.deepcopy(after), copy.deepcopy(before)
    rejects(result, 'receipts_reject_backwards_counter',
            lambda: receipts.validate_guard_progress(reverse, {'mode': 'raw_bridge'}))
    check(result, 'Guard_input_dictionaries_unchanged', (before, after) == guard_input_copy)
    result['scope'] = ('API smoke using one completed C Guard dictionary; no full C admission, '
                       'formal preparation, 193-case rerun, quality/bootstrap, training, models or images')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    require(out.parent == ROOT/'reports' and not out.exists(), 'Fresh direct reports output directory required')
    require(Path.cwd().resolve() == ROOT, 'Repository cwd required')
    out.mkdir()
    result = {'schema': 'shg_entry_wiring.cpu_smoke.v1', 'pid': os.getpid(), 'argv': sys.argv,
              'python': sys.executable, 'cwd': str(ROOT), 'started_utc': datetime.now(timezone.utc).isoformat(),
              'complete': False, 'all_passed': False, 'checks': [], 'formal_training_eligible': False,
              'new_admission_requirement': False, 'quality_read': False, 'training_executed': False}
    exit_code = 1
    try:
        smoke(result)
        result['complete'] = result['all_passed'] = True
        exit_code = 0
    except Exception:
        result['error'] = traceback.format_exc()
    finally:
        for stem in ('source', 'evidence'):
            before = result.get(stem+'_sha256_before', {})
            after = {path: sha(path) if Path(path).is_file() else None for path in before}
            result[stem+'_sha256_after'] = after
            result[stem+'_unchanged'] = bool(before) and before == after
        result['torch_imported'] = 'torch' in sys.modules
        result['native_imported'] = any(name.startswith('FasterGS4DCudaBackend') for name in sys.modules)
        if not result['source_unchanged'] or not result['evidence_unchanged'] or result['torch_imported'] or result['native_imported']:
            result['complete'] = result['all_passed'] = False
            exit_code = 1
        result['finished_utc'] = datetime.now(timezone.utc).isoformat()
        result['intended_exit_code'] = exit_code
        path = out/'result.json'
        with path.open('x', encoding='utf-8', newline='\n') as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
        print(json.dumps({'result_path': str(path), 'result_sha256': sha(path),
                          'all_passed': result['all_passed'], 'checks': len(result['checks'])}))
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
