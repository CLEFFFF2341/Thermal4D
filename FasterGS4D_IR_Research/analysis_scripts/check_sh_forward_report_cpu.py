"""Synthetic boundary and counterexample checks, no real images or checkpoints."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTER = ROOT/'analysis_scripts/report_sh_direction_forward.py'
OUT = ROOT/'reports/sh_forward_report_cpu_attempt2'
spec = importlib.util.spec_from_file_location('checked_sh_reporter', REPORTER)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
checks = []


def require(value, name):
    if not value:
        raise AssertionError(name)
    checks.append(name)


def vectors(n=0., b=0., c=0.):
    return {k: np.full(m.REPEATS[k], v, np.float64) for k, v in zip(m.MODES, (n,b,c))}


v = vectors()
r = m.compare_scalars(v)
require(r['bridge_passed'] and not r['numeric_resolution_condition'], 'no change stays unresolved')
r = m.compare_scalars(vectors(b=1e-6))
require(r['bridge_passed'], 'bridge inclusive absolute boundary')
r = m.compare_scalars(vectors(b=np.nextafter(1e-6, np.inf)))
require(not r['bridge_passed'], 'bridge next representable value fails')
r = m.compare_scalars(vectors(c=.01))
require(r['numeric_resolution_condition'] and r['observed_difference_range'] == [.01,.01], 'large constant direction resolved')
m.label(r, False)
require(r['direction_label'] == 'uninterpretable_bridge_failed_for_history', 'history failure overrides large direction')
r = m.compare_scalars(vectors(c=-.01)); m.label(r, True)
require(r['direction_label'] == 'lower', 'lower direction label')
r = m.compare_scalars(vectors(c=10*1e-8))
require(not r['numeric_resolution_condition'], 'strict ten times floor boundary')
v = vectors(c=.003)
v['native'][12:] = .02
r = m.compare_scalars(v)
require(r['modes']['native']['max'] == .02 and r['native_block_drift'] == .02
        and not r['numeric_resolution_condition'], 'native post block retained in noise and drift')
v = vectors(c=.002)
v['conditional_dc'][0] = -.001
r = m.compare_scalars(v)
require(r['observed_difference_range'] == [-.001,.002] and not r['numeric_resolution_condition'], 'full range crossing zero stays unresolved')
v = vectors(b=.0001,c=.0002)
r = m.compare_scalars(v)
require(r['e'] == .0001 and not r['numeric_resolution_condition'], 'bridge bias included in e')
for length in (8,12,15,17):
    v=vectors();v['native']=np.zeros(length)
    try:
        m.compare_scalars(v)
    except ValueError:
        checks.append('reject native repetition count '+str(length))
    else:
        raise AssertionError('Missing native repetition rejection')
try:
    m.compare_scalars(vectors(c=np.nan))
except ValueError:
    checks.append('nonfinite rejection')
else:
    raise AssertionError('Nonfinite accepted')
require(m.difference_stats(np.array([1.,-1.]), np.zeros(2))['mean_abs'] == 1.,
        'image L1 does not cancel signed channel errors')
require(m.quantized_difference(np.full((3,2,2),2.), np.ones((3,2,2)))['maximum_integer_step'] == 0,
        'quantization clamp remains descriptive only')
require('torch' not in sys.modules and 'PIL.Image' not in sys.modules, 'no Torch or image decoder imported')
metadata = ROOT/'reports/synthetic_forward_metadata/metadata.json'
output = ROOT/'reports/synthetic_forward_run'
model = m.RUNS[0]
artifacts = ROOT/'artifacts/sh_direction_forward/synthetic'/model
command = [str(ROOT.parent/'FasterGS4D_IR/.conda/nerficg/python.exe'), '-B', '-u',
           'analysis_scripts/probe_sh_direction_forward.py', 'run', '--gpu',
           '--metadata', str(metadata), '--metadata-sha256', 'a'*64, '--model', model,
           '--out', str(output), '--artifacts', str(artifacts)]
receipt = {'actual_exit_code':0, 'cwd':str(ROOT), 'command':command}
require(m.verify_process(receipt, model, metadata, 'a'*64, output) == artifacts, 'actual worker identity accepted')
import copy
for key, value in (('--model', m.RUNS[1]), ('--metadata', str(ROOT/'wrong.json')),
                   ('--metadata-sha256', 'b'*64), ('--out', str(ROOT/'reports/wrong')),
                   ('--artifacts', str(ROOT/'artifacts/sh_direction_forward/wrong'))):
    changed = copy.deepcopy(receipt)
    changed['command'][command.index(key)+1] = value
    try:
        m.verify_process(changed, model, metadata, 'a'*64, output)
    except ValueError:
        checks.append('reject receipt mismatch '+key)
    else:
        raise AssertionError('Receipt mismatch accepted '+key)
for position in (0,3,4):
    changed=copy.deepcopy(receipt);changed['command'][position]='wrong'
    try:
        m.verify_process(changed, model, metadata, 'a'*64, output)
    except ValueError:
        checks.append('reject actual process entry identity '+str(position))
    else:
        raise AssertionError('Wrong entry accepted')
OUT.mkdir(exist_ok=False)
(OUT/'result.json').write_text(json.dumps({'schema':'sh_forward_report.synthetic_checks.v1',
    'synthetic_only':True,'all_passed':True,'checks':checks,'reporter_sha256':hashlib.sha256(REPORTER.read_bytes()).hexdigest(),
    'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'torch_imported':False,'real_data_read':False},indent=2)+'\n',encoding='utf-8')
print(json.dumps({'all_passed':True,'checks':len(checks),'out':str(OUT)}))
