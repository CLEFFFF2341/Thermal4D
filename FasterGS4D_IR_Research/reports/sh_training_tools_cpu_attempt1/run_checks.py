"""Actual CPU child supervisor; preserves frozen specification and byte evidence."""
import ast
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
PYTHON = ROOT.parent / 'FasterGS4D_IR/.conda/nerficg/python.exe'
CHECKER = ROOT / 'deployment/check_sh_training_results.py'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def now():
    return datetime.now(timezone.utc).isoformat()

def write(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)

tree = ast.parse(CHECKER.read_text(encoding='utf-8'))
spec = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == 'SELF_TEST_SPEC' for target in node.targets))
write(OUT / 'specification.json', {'specification': spec, 'checker_sha256_before': sha(CHECKER)})
command = [str(PYTHON), '-B', '-u', str(CHECKER), '--self-test', '--out', str(OUT / 'result.json')]
receipt = {'schema': 'actual_process.v1', 'command': command, 'cwd': str(ROOT), 'started_utc': now(),
           'wrapper_path': str(Path(__file__).resolve()), 'wrapper_sha256': sha(__file__),
           'checker_sha256_before': sha(CHECKER), 'specification_sha256': sha(OUT / 'specification.json')}
raw = {kind: OUT / (kind+'.log') for kind in ('stdout', 'stderr')}
with raw['stdout'].open('xb') as stdout, raw['stderr'].open('xb') as stderr:
    process = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr)
    receipt['pid'] = process.pid
    receipt['actual_exit_code'] = process.wait()
receipt['finished_utc'] = now()
receipt['log'] = {'encoding': 'gzip'}
for kind, path in raw.items():
    dest = OUT / (kind+'.log.gz')
    with gzip.open(dest, 'xb') as target:
        target.write(path.read_bytes())
    receipt['log'].update({kind+'_path': str(dest), kind+'_sha256': sha(dest), kind+'_uncompressed_sha256': sha(path)})
receipt['checker_sha256_after'] = sha(CHECKER)
receipt['result_sha256'] = sha(OUT / 'result.json') if (OUT / 'result.json').exists() else None
write(OUT / 'process.json', receipt)
print(json.dumps(receipt, indent=2))
sys.exit(receipt['actual_exit_code'])
