"""Run upstream entry points with project-local packages, without changing base env."""
import os
from pathlib import Path
import runpy
import sys
import time
import json

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
conda_bin = Path(sys.prefix) / 'Library/bin'
if os.name == 'nt' and conda_bin.exists():
    dll_directory = os.add_dll_directory(str(conda_bin))
    os.environ['PATH'] = str(conda_bin) + os.pathsep + os.environ['PATH']
sys.path.insert(0, str(ROOT))
for directory in ['.runtime/packages', '.runtime/sources/lpips', '.runtime/sources/imageio', '.runtime/sources/imageio-ffmpeg']:
    sys.path.insert(0, str(ROOT / directory))
local_paths = ROOT / '.runtime/local_paths.json'
if local_paths.exists():
    for key, value in json.loads(local_paths.read_text()).items():
        os.environ.setdefault(key, value)
os.environ.setdefault('TORCH_HOME', str(ROOT / '.runtime/torch'))
entry = sys.argv.pop(1)
sys.argv[0] = entry
if 'ED3DGS_CPU_THREADS' in os.environ:
    import torch
    cpu_threads=int(os.environ['ED3DGS_CPU_THREADS'])
    torch.set_num_threads(cpu_threads)
    torch.set_num_interop_threads(cpu_threads)
started = time.monotonic()
runpy.run_path(entry, run_name='__main__')
if entry == 'train.py':
    import torch
    model_path = Path(sys.argv[sys.argv.index('--model_path') + 1])
    (model_path / 'runtime.json').write_text(json.dumps({
        'wall_seconds_including_loading': time.monotonic() - started,
        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
        'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
        'torch': torch.__version__, 'cuda': torch.version.cuda,
        'cpu_threads':torch.get_num_threads(),
        'gpu': torch.cuda.get_device_name(0)}, indent=2))
