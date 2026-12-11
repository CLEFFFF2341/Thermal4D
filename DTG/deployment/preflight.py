import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import platform
import subprocess
import sys
import torch
import diff_gaussian_rasterization as raster
from simple_knn import _C as simple_knn
from utils.python_config import load_python_config
from utils.extra_utils import o3d, o3d_knn
from torch.utils.tensorboard import SummaryWriter
import numpy as np

root = Path.cwd()
assert 'shs' in inspect.signature(raster.GaussianRasterizer.forward).parameters
assert str(root / '.runtime/packages') in raster.__file__
assert str(root / '.runtime/packages') in simple_knn.__file__
config = load_python_config('arguments/MeetingRoom/HairDryerDark.py')
assert config['OptimizationParams']['iterations'] == 30000
assert config['OptimizationParams']['batch_size'] == 4
assert config['OptimizationParams']['dynamic_loss_th'] is False
assert config['ModelHiddenParams']['change_thermal_geo'] is True
assert config['ModelHiddenParams']['total_num_frames'] == 736
d, idx = o3d_knn(np.random.default_rng(0).random((24, 3)), 20)
assert d.shape == idx.shape == (24, 20) and np.isfinite(d).all()
weights = {}
for path in (root / '.runtime/torch/hub/checkpoints').glob('*.pth'):
    weights[path.name] = {'bytes': path.stat().st_size,
                          'sha256': hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()}
versions = {}
for name in ['torch','torchvision','numpy','scipy','Pillow','tensorboard','lpips','open3d','plyfile','kornia']:
    try: versions[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError: versions[name] = 'local source copy'
report = {'upstream': 'https://github.com/LinLif1869/DTG',
          'commit': subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
          'platform': platform.platform(), 'python':sys.version,'executable':sys.executable,
          'packages': versions,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),
          'rasterizer':raster.__file__,'simple_knn':simple_knn.__file__,
          'open3d_backend':str(o3d),'config':config,'weights':weights,
          'effective_seed':0}
Path('deployment/environment.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
