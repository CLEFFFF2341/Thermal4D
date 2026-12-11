"""Copy the original complete scene into DTG; never alter the shared dataset."""
import hashlib
import json
from pathlib import Path
import shutil
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
source = ROOT.parent / 'dataset/dtg/HairDryerDark'
target = ROOT / 'data/HairDryerDark'
if not target.exists():
    shutil.copytree(source, target)
summary = {'source': str(source), 'target': str(target), 'modalities': {}}
splits = []
for modality in ['rgb', 'thermal']:
    path = target / modality
    data = json.loads((path / 'dataset.json').read_text())
    assert len(data['train_ids']) == len(data['val_ids']) == 736
    assert not set(data['train_ids']) & set(data['val_ids'])
    assert len(data['ids']) == 1472
    sizes = set()
    for frame in data['ids']:
        with Image.open(path / 'images/1x' / (frame + '.png')) as im:
            sizes.add(im.size)
        assert (path / 'camera' / (frame + '.json')).exists()
    splits.append(data)
    summary['modalities'][modality] = {
        'train_frames': 736, 'test_frames': 736, 'original_sizes': sorted(sizes),
        'dataset_json_sha256': hashlib.sha256((path / 'dataset.json').read_bytes()).hexdigest()}
for split in ['ids', 'train_ids', 'val_ids']:
    assert [x.replace('_rgb_', '_MOD_') for x in splits[0][split]] == [
        x.replace('_thermal_', '_MOD_') for x in splits[1][split]], 'RGB/thermal split mismatch'
(ROOT / 'deployment/data_validation.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
