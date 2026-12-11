"""Record source hashes and prove the added rasterizer matches pinned E-D3DGS."""
import hashlib
import json
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
ed = root.parent / 'E-D3DGS'
commit = 'a68543ed76e6627df2b8ec07a450c4632eb86f94'
prefix = 'submodules/diff-gaussian-rasterization/'
tracked = subprocess.check_output(['git','-C',str(ed),'ls-tree','-r','--name-only',commit,prefix],text=True).splitlines()
manifest_path = root / 'deployment/source_manifest.json'
cache = {}
if manifest_path.exists():
    prior = json.loads(manifest_path.read_text())['compatible_rasterizer']
    if prior['commit'] == commit:
        cache = {entry['path']:entry for entry in prior['verified_files']}
checked = []
for relative in tracked:
    target = root / 'submodules/standard-gaussian-rasterization' / relative.removeprefix(prefix)
    actual = target.read_bytes()
    local_relative = str(target.relative_to(root))
    digest = hashlib.sha256(actual).hexdigest()
    if local_relative in cache and cache[local_relative]['sha256'] == digest:
        checked.append(cache[local_relative])
        continue
    expected = subprocess.check_output(['git','-C',str(ed),'show',f'{commit}:{relative}'])
    assert actual.replace(b'\r\n', b'\n') == expected.replace(b'\r\n', b'\n'), f'Rasterizer differs from pinned upstream: {relative}'
    checked.append({'path':str(target.relative_to(root)), 'sha256':hashlib.sha256(actual).hexdigest(),
                    'comparison':'identical' if actual == expected else 'identical after CRLF normalization'})
assert checked
source = []
files = subprocess.check_output(['git','-C',str(root),'ls-files','--cached','--others','--exclude-standard'],text=True).splitlines()
for relative in sorted(set(files)):
    path = root / relative
    if path.suffix.lower() not in {'.py','.cu','.cpp','.h','.hpp','.yml','.sh','.ps1','.txt','.md'}:
        continue
    source.append({'path':relative,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
report = {'dtg_commit':subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
          'compatible_rasterizer':{'url':'https://github.com/JeongminB/E-D3DGS',
             'commit':commit,'source_path':prefix,'verified_files':checked},
          'local_source_files':source}
(root / 'deployment/source_manifest.json').write_text(json.dumps(report,indent=2))
print(f'Verified {len(checked)} rasterizer files against upstream; hashed {len(source)} source files.')
