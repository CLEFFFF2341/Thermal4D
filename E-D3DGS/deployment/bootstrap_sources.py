"""Fallback installation of official dependency sources when PyPI is unavailable.

Run with the target Python 3.11 / PyTorch CUDA 12.8 interpreter.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

root=Path(__file__).resolve().parents[1]
os.chdir(root)
runtime=root/'.runtime'
(runtime/'tmp').mkdir(parents=True,exist_ok=True)
(runtime/'wheels').mkdir(exist_ok=True)
os.environ['TEMP']=os.environ['TMP']=str(runtime/'tmp')
lock=json.loads((root/'deployment/dependency_sources.json').read_text())
def run(*args): subprocess.run(args,check=True)
for name,source in lock['sources'].items():
    directory=runtime/'sources'/name
    if not directory.exists(): run('git','clone',source['url'],str(directory))
    current=subprocess.check_output(['git','-C',str(directory),'rev-parse','HEAD'],text=True).strip()
    if current!=source['commit']:
        run('git','-C',str(directory),'checkout','--detach',source['commit'])
    run(sys.executable,'-m','pip','install','--no-deps','--no-build-isolation','--target',str(runtime/'packages'),str(directory))
url=lock['open3d_wheel']
wheel=runtime/'wheels'/url.rsplit('/',1)[-1]
if not wheel.exists():
    with urlopen(url,timeout=180) as response: wheel.write_bytes(response.read())
run(sys.executable,'-m','pip','install','--no-deps','--target',str(runtime/'packages'),str(wheel))
