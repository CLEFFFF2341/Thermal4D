"""CPU roundtrip of all fields from a real trained cloud using the export path."""
from pathlib import Path
import json
import numpy as np
import torch
from plyfile import PlyData
from scene.gaussian_model import GaussianModel

source = Path('output/hairdryer_dark_native_s6666/point_cloud/iteration_30000/point_cloud.ply')
target = Path('.runtime/ply_export_roundtrip.ply')
vertex = PlyData.read(source)['vertex']
model = GaussianModel.__new__(GaussianModel)
def tensor(names):
    return torch.from_numpy(np.stack([vertex[n] for n in names], axis=1).copy())
model._xyz = tensor(['x','y','z'])
model._features_dc = tensor([f'f_dc_{i}' for i in range(3)]).reshape(-1,3,1).transpose(1,2)
model._features_rest = tensor([f'f_rest_{i}' for i in range(45)]).reshape(-1,3,15).transpose(1,2)
model._opacity = tensor(['opacity'])
model._scaling = tensor([f'scale_{i}' for i in range(3)])
model._rotation = tensor([f'rot_{i}' for i in range(4)])
model._embedding = tensor([f'embedding_{i}' for i in range(32)])
model.save_ply(str(target))
actual = PlyData.read(target)['vertex']
assert actual.data.dtype.names == vertex.data.dtype.names
assert len(actual) == len(vertex)
assert all(np.array_equal(actual[n], vertex[n]) for n in vertex.data.dtype.names)
result = dict(status='passed', vertices=len(vertex), fields=len(vertex.data.dtype.names), all_fields_bitwise_equal=True)
Path('deployment/ply_export_validation.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result))
