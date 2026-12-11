"""Preload PyTorch extension tooling before the pinned DTG native dependencies.

On this Windows host, the original import chain twice crashed in python311.dll
and once raised inside hipify's regex compilation. Explicit early preloading
passed a staged import probe. This changes import order only; it is not a known
root-cause fix or a guarantee against further runtime faults. Training/checkpoint
sources stay byte-for-byte frozen and still perform their own RNG restoration.
"""
import json
import runpy
import sys
from pathlib import Path


def main():
    if len(sys.argv)<2:
        raise SystemExit('usage: run_canonical_preloaded.py SCRIPT [SCRIPT_ARGS...]')
    script=Path(sys.argv[1]).resolve(strict=True)
    if script.parent!=Path(__file__).resolve().parent:
        raise SystemExit('Expected an existing deployment script')
    import torch.utils.cpp_extension
    print(json.dumps(dict(bootstrap='cpp_extension_preloaded',script=script.name)),flush=True)
    sys.path.insert(0,str(script.parent))
    sys.argv=[str(script),*sys.argv[2:]]
    runpy.run_path(str(script),run_name='__main__')


if __name__=='__main__':
    main()
