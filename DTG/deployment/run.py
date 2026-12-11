"""Use local DTG dependencies and CUDA extensions with the existing Torch runtime."""
import json
import os
from pathlib import Path
import runpy
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
if os.name == 'nt':
    conda_bin = Path(sys.prefix) / 'Library/bin'
    dll_directory = os.add_dll_directory(str(conda_bin))
    os.environ['PATH'] = str(conda_bin) + os.pathsep + os.environ['PATH']
sys.path[:0] = [str(ROOT), str(ROOT / '.runtime/packages')]
os.environ.setdefault('TORCH_HOME', str(ROOT / '.runtime/torch'))
import torch
torch.set_num_threads(int(os.environ.get('DTG_CPU_THREADS', '8')))
torch.set_num_interop_threads(4)
entry = sys.argv.pop(1)
sys.argv[0] = entry
started = time.monotonic()
runpy.run_path(entry, run_name='__main__')
if entry == 'train.py':
    model = Path(sys.argv[sys.argv.index('--model_path') + 1])
    (model / 'runtime.json').write_text(json.dumps({
        'wall_seconds_including_loading': time.monotonic() - started,
        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
        'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
        'python': sys.version, 'python_executable': sys.executable,
        'torch': torch.__version__, 'cuda': torch.version.cuda,
        'cpu_threads': torch.get_num_threads(),
        'gpu': torch.cuda.get_device_name(0)}, indent=2))
