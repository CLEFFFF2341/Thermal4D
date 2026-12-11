"""Run one old-config repeat, yielding the existing Windows GPU pipeline safely.

The original processes remain intact and are resumed in finally. This script
does not publish results or change the training algorithm.
"""
import argparse
import ast
import ctypes
from ctypes import wintypes
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--yield-pids', type=int, nargs='+', required=True)
parser.add_argument('--run-name', default='hairdryer_oldconfig_repeat30k_s0_20261111')
parser.add_argument('--affinity-mask', type=lambda value: int(value, 0))
args = parser.parse_args()
os.chdir(ROOT)
if Path(args.run_name).name != args.run_name:
    raise ValueError('run-name must be a directory name')
MODEL = ROOT / 'output' / args.run_name
STATUS = ROOT / '.runtime/oldconfig_repeat_status.json'
RESULT = ROOT / 'deployment/oldconfig_repeat_comparison.json'
CONFIG = 'arguments/hypernerf/hairdryer_dark.py'
paused = []
handles = []

kernel = ctypes.WinDLL('kernel32', use_last_error=True)
ntdll = ctypes.WinDLL('ntdll')
kernel.GetCurrentProcess.restype = wintypes.HANDLE
kernel.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
if args.affinity_mask is not None:
    if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), args.affinity_mask):
        raise ctypes.WinError(ctypes.get_last_error())
kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel.OpenProcess.restype = wintypes.HANDLE
kernel.CloseHandle.argtypes = [wintypes.HANDLE]
kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
kernel.WaitForSingleObject.restype = wintypes.DWORD
kernel.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
for name in ['NtSuspendProcess', 'NtResumeProcess']:
    fn = getattr(ntdll, name)
    fn.argtypes = [wintypes.HANDLE]
    fn.restype = wintypes.LONG

def status(stage, **extra):
    data = dict(stage=stage, updated=datetime.now().astimezone().isoformat(),
                coordinator_pid=os.getpid(), model=str(MODEL), paused_pids=[p for p, _ in paused], **extra)
    temporary = STATUS.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2), encoding='utf-8')
    temporary.replace(STATUS)
    print(json.dumps(data), flush=True)

def run(stage, command):
    log = ROOT / 'deployment' / f'{MODEL.name}-{stage}.log'
    status(stage, command=command, log=str(log))
    with log.open('w', encoding='utf-8') as stream:
        child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT)
        status(stage, child_pid=child.pid, command=command, log=str(log))
        code = child.wait()
    if code:
        raise RuntimeError(f'{stage} exited {code}; inspect {log}')

def cfg(path):
    node = ast.parse(path.read_text(), mode='eval').body
    return {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}

try:
    if MODEL.exists():
        raise FileExistsError(f'Refusing to overwrite {MODEL}')
    # Open all handles before suspending any process. Kept handles prevent PID
    # reuse from targeting a different process when resuming.
    for pid in args.yield_pids:
        handle = kernel.OpenProcess(0x0800 | 0x100000 | 0x1000, False, pid)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        handles.append(handle)
        buf = ctypes.create_unicode_buffer(32768)
        size = wintypes.DWORD(len(buf))
        if not kernel.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        if Path(buf.value).name.lower() not in ['pwsh.exe', 'powershell.exe', 'python.exe', 'colmap.exe']:
            raise RuntimeError(f'Unexpected process {pid}: {buf.value}')
    for pid, handle in zip(args.yield_pids, handles):
        if kernel.WaitForSingleObject(handle, 0) == 0:
            continue
        code = ntdll.NtSuspendProcess(handle)
        if code != 0:
            raise RuntimeError(f'Cannot suspend {pid}: NTSTATUS {code}')
        paused.append((pid, handle))
        status('yielding_gpu')
    MODEL.mkdir(parents=True)
    files = ['train.py', 'scene/gaussian_model.py', 'scene/dataset_readers.py', 'scene/deformation.py', 'arguments/__init__.py', CONFIG, 'arguments/hypernerf/default.py',
             'deployment/run.py', 'deployment/finish_aligned_run.py']
    manifest = dict(effective_seed=0, start_checkpoint=None, iterations=30000,
                    reg_coef=1, spatial_regularization_unit_scale=1, cpu_threads=4, cpu_affinity_mask=args.affinity_mask,
                    git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                    source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files})
    (MODEL/'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    (MODEL/'source_diff.patch').write_text(subprocess.check_output(['git', 'diff', 'd78d7c6', '--', *files], text=True))
    os.environ['ED3DGS_CPU_THREADS'] = '4'
    os.environ['PYTHONUNBUFFERED'] = '1'
    os.environ['PYTHONFAULTHANDLER'] = '1'
    run('preflight', [sys.executable, 'deployment/run.py', 'deployment/validate_ply_export.py'])
    command = [sys.executable, 'deployment/run.py', 'train.py', '-s', 'data/HairDryerDark',
               '--configs', CONFIG, '--model_path', str(MODEL.relative_to(ROOT)), '-r', '1',
               '--save_iterations', '30000', '--checkpoint_iterations', '30000']
    run('training', command)
    old = cfg(ROOT/'output/hairdryer_dark_native_s6666/cfg_args')
    new = cfg(MODEL/'cfg_args')
    old.setdefault('spatial_regularization_unit_scale', 1.0)
    differences = {k:[old.get(k),new.get(k)] for k in old.keys()|new.keys() if old.get(k)!=new.get(k)}
    assert set(differences) <= {'model_path'}, differences
    assert new['start_checkpoint'] is None and new['reg_coef']==1 and new['spatial_regularization_unit_scale']==1
    run('evaluation', [sys.executable, 'deployment/run.py', 'deployment/finish_aligned_run.py',
                       '--model', str(MODEL.relative_to(ROOT)), '--config', CONFIG,
                       '--iteration', '30000', '--test-count', '736'])
    baseline = json.loads((ROOT/'deployment/results.json').read_text())
    repeat = json.loads((MODEL/'completed_results.json').read_text())
    v4 = json.loads((ROOT/'deployment/hairdryer_units30k_s0_v4_results.json').read_text())
    comparison = dict(status='completed', model=str(MODEL), config_changes=differences,
                      v1=baseline['metrics'], repeat=repeat['metrics'], v4=v4['metrics'],
                      repeat_minus_v1_psnr=repeat['metrics']['PSNR']-baseline['metrics']['PSNR'],
                      repeat_minus_v4_psnr=repeat['metrics']['PSNR']-v4['metrics']['PSNR'],
                      scope='One effective seed; current code, old regularization configuration; CPU threads 4.')
    RESULT.write_text(json.dumps(comparison, indent=2))
    status('completed', result=str(RESULT), metrics=repeat['metrics'])
except BaseException as error:
    status('failed', error=str(error))
    raise
finally:
    resumed = []
    errors = []
    for pid, handle in reversed(paused):
        if kernel.WaitForSingleObject(handle, 0) != 0:
            code = ntdll.NtResumeProcess(handle)
            if code != 0:
                errors.append(dict(pid=pid, ntstatus=code))
            else:
                resumed.append(pid)
    for handle in handles:
        kernel.CloseHandle(handle)
    # Preserve completion/failure stage while recording the scheduling outcome.
    if STATUS.exists():
        state = json.loads(STATUS.read_text())
        state.update(paused_pids=[], resumed_pids=resumed, resume_errors=errors)
        STATUS.write_text(json.dumps(state, indent=2))
    if errors:
        print('RESUME ERRORS: '+json.dumps(errors), flush=True)
