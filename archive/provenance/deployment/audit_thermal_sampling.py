"""Check sampling independence and pickle continuation using real split indices."""
import hashlib
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from Methods.FasterGS4D.ResearchSampling import ReplayViewSampler
ids = json.loads((ROOT/'reports/thermal_v2/round3_prefix500_s0/protocol.json').read_text())['training_indices']
class Dataset:
    mode = 'train'
    def __len__(self): return len(ids)
    def __getitem__(self,index): return SimpleNamespace(frame_idx=ids[index])
dataset = Dataset()
a,b = ReplayViewSampler(0,2000,len(ids)),ReplayViewSampler(0,2000,len(ids))
for i in range(2048):
    one = a.get(dataset)['view'].frame_idx
    np.random.random(i%73+1)
    two = b.get(dataset)['view'].frame_idx
    assert one==two
restored = pickle.loads(pickle.dumps(a))
for _ in range(1000):
    assert a.get(dataset)['view'].frame_idx==restored.get(dataset)['view'].frame_idx
result = dict(independent_global_random_consumption=True,pickle_continuation=True,
              comparison_draws=2048,continuation_draws=1000,training_view_count=len(ids),
              trace_sha256=hashlib.sha256(np.asarray(a.trace,dtype='<i4').tobytes()).hexdigest())
(ROOT/'reports/thermal_v2/sampling_audit.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
