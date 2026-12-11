"""Check finite final weights, both saved model formats, and all test outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
import numpy as np
from plyfile import PlyData
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

parser = argparse.ArgumentParser()
parser.add_argument('--model', required=True)
args = parser.parse_args()
model = Path(args.model)
checkpoint = model / 'chkpnt30000.pth'
state, iteration = torch.load(checkpoint, map_location='cpu', weights_only=False)
assert iteration == 30000 and len(state) == 23
def finite(value):
    if torch.is_tensor(value):
        assert torch.isfinite(value).all(), 'non-finite checkpoint tensor'
    elif isinstance(value, dict):
        for item in value.values(): finite(item)
    elif isinstance(value, (list, tuple)):
        for item in value: finite(item)
finite(state)
point_path = model / 'point_cloud/iteration_30000/point_cloud.ply'
points = PlyData.read(point_path)['vertex']
assert len(points) == len(state[1])
for field in points.data.dtype.names:
    assert np.isfinite(points[field]).all(), f'non-finite PLY field: {field}'
deformation = torch.load(point_path.parent / 'deformation.pth', map_location='cpu', weights_only=True)
assert deformation.keys() == state[2].keys()
for key, value in deformation.items():
    assert torch.equal(value, state[2][key]), f'deformation checkpoint/export mismatch: {key}'
for axis in ['x', 'y', 'z']:
    np.testing.assert_array_equal(points[axis], state[1][:, 'xyz'.index(axis)].detach().numpy())
results = {}
events = EventAccumulator(str(model / 'tensorboard'), size_guidance={'scalars': 0}).Reload()
training_scalars = {}
for tag in ['loss/total', 'loss/rgb', 'loss/thermal', 'psnr/rgb', 'psnr/thermal']:
    values = events.Scalars(tag)
    assert values and all(np.isfinite(x.value) for x in values), tag
    training_scalars[tag] = {'count':len(values), 'first_step':values[0].step,
                            'last_step':values[-1].step, 'last_value':values[-1].value}
for modality in ['rgb', 'thermal']:
    base = model / f'test/ours_30000/test_{modality}'
    renders = {p.name for p in (base / 'renders').glob('*.png')}
    gt = {p.name for p in (base / 'gt').glob('*.png')}
    assert renders == gt and len(renders) == 736
    metrics = json.loads((model / f'results_{modality}.json').read_text())['ours_30000']
    assert all(np.isfinite(v) for v in metrics.values())
    results[modality] = metrics
summary = {'iteration': iteration, 'gaussians': len(points), 'test_pairs': 736,
           'metrics': results, 'routing_counts': torch.bincount(state[11].argmax(-1), minlength=3).tolist(),
           'runtime': json.loads((model / 'runtime.json').read_text()),
           'training_scalars': training_scalars,
           'lpips_input_convention': 'Official DTG evaluator: [0,1], normalize=False',
           'checkpoint_sha256': hashlib.file_digest(checkpoint.open('rb'), 'sha256').hexdigest()}
(model / 'audit.json').write_text(json.dumps(summary, indent=2))
Path('deployment/results.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
