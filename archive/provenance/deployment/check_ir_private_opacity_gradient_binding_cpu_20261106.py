"""One CPU-only staged startup diagnostic; never calls Framework.setup or run."""
import os
import sys

print('stage=wrapper_started pid='+str(os.getpid()),flush=True)
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA = 'e321871a1ee130773d0f4568bff9d704ce494de952988ebf660fe4052a625693'
PLAN_SHA = '2bf0f14e0a3aee54b6e860477f2c82d5cdec1b28e10e2c57ddf760eaa97923c2'
COMPLETE_SHA = '981e11c01cc9d637918322d9ffb736cf0ea1bf33a68781debc73085c251e52d5'
sys.path.insert(0,str(ROOT/'deployment'))

def emit(stage,**metadata):
    print(json.dumps(dict(stage=stage,**metadata)),flush=True)

emit('import_before',cwd=os.getcwd(),executable=sys.executable,
     pythonioencoding=os.environ.get('PYTHONIOENCODING'),torch_home=os.environ.get('TORCH_HOME'))
import diagnose_ir_private_opacity_shared_gradients as diagnostic
emit('import_after',cuda_initialized=diagnostic.torch.cuda.is_initialized())
assert not diagnostic.torch.cuda.is_initialized()
assert diagnostic.sha(Path(diagnostic.__file__)) == SOURCE_SHA
assert diagnostic.sha(diagnostic.OUT/'protocol.json') == PLAN_SHA
plan = diagnostic.read(diagnostic.OUT/'protocol.json')
emit('verify_source_before',entries=len(plan['source_sha256']))
diagnostic.verify_files(plan['source_sha256'])
emit('verify_source_after',cuda_initialized=diagnostic.torch.cuda.is_initialized())
emit('verify_input_before',entries=len(plan['input_sha256']))
diagnostic.verify_files(plan['input_sha256'])
emit('verify_input_after',cuda_initialized=diagnostic.torch.cuda.is_initialized())
assert not diagnostic.torch.cuda.is_initialized()
emit('full_binding_before',explicit_complete_sha256=COMPLETE_SHA)
delta,binding = diagnostic.full_binding(COMPLETE_SHA)
emit('full_binding_after',delta_shape=list(delta.shape),delta_dtype=str(delta.dtype),delta_device=str(delta.device),
     delta_bytes_sha256=binding['delta']['sha256'],bound_files=len(binding['files_sha256']),
     cuda_initialized=diagnostic.torch.cuda.is_initialized())
assert not diagnostic.torch.cuda.is_initialized()
assert diagnostic.sha(Path(diagnostic.__file__)) == SOURCE_SHA
assert diagnostic.sha(diagnostic.OUT/'protocol.json') == PLAN_SHA
emit('complete',checks_passed=True,cuda_initialized=False,framework_setup_called=False,
     gpu_run_called=False,source_sha256=SOURCE_SHA,protocol_sha256=PLAN_SHA)
