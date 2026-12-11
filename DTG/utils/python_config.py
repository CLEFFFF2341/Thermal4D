"""Load this project's Python dict configs without requiring legacy MMCV binaries.

Supports recursive _base_ and dictionary merge used by upstream configurations.
Only load trusted local Python files, as with mmcv.Config.fromfile.
"""
from pathlib import Path
import runpy
import copy

def merge(parent, child):
    result = copy.deepcopy(parent)
    for key, value in child.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result

def load_python_config(path):
    path = Path(path).resolve()
    values = runpy.run_path(str(path))
    bases = values.get('_base_', [])
    if isinstance(bases, str):
        bases = [bases]
    result = {}
    for base in bases:
        result = merge(result, load_python_config(path.parent / base))
    return merge(result, {k:v for k,v in values.items() if not k.startswith('_')})
