"""Phase10 engineering checks; CPU by default, GPU only via explicit --gpu.

Outputs are immutable attempts. The root may promote a completed GPU attempt to
shape_topology_engineering_checks.json; this program never writes that canonical
name. No reconstruction-quality metrics or held-out pixels are used.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
METHOD = ROOT / 'src/Methods/FasterGS4D'
PROTOCOL = ROOT / 'reports/PROTOCOL_10_CONDITIONAL_SHAPE_TRAINING.md'
BASE_CONFIG = ROOT / 'configs/val_ir_s0.yaml'
BASELINE_COMMIT = '2e3fe6e'
NUMERIC_CONTRACT = {'relative': 1e-8, 'zero_absolute': 1e-12,
                    'comparison': 'abs(actual-reference)/abs(reference) for nonzero reference; absolute error only for exact zero',
                    'threshold_epsilon': 0.0}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


C = load('_shape_engineering_common', ROOT / 'deployment/check_moment_training.py')
require, sha, read_json, write_new = C.require, C.sha, C.read_json, C.write_new


def source_bindings():
    paths = {ROOT / name for name in subprocess.check_output(
        ['git', 'ls-files', 'src'], cwd=ROOT, text=True).splitlines()}
    paths.update([Path(__file__).resolve(), Path(__file__).with_name('shape_topology_checks_gpu.py'),
        ROOT / 'deployment/check_moment_training.py', ROOT / 'deployment/moment_training_checks_gpu.py',
        METHOD / 'ShapeTopology.py', PROTOCOL, BASE_CONFIG,
        ROOT / 'analysis_scripts/probe_topology_parameterization_cpu.py'])
    # Installed native modules are bounded to the same known packages, not an
    # assertion that every byte in the Python/CUDA environment is covered.
    site = Path(sys.prefix) / 'Lib/site-packages'
    for package in ('FasterGS4DCudaBackend', 'MortonEncoding', 'simple_knn', 'fused_ssim'):
        paths.update((site / package).glob('*.pyd'))
    return {str(p.resolve()): sha(p) for p in sorted(paths)}


def geometry(log_scales, left=None, right=None, device='cpu'):
    torch = C.torch
    scales = torch.as_tensor(log_scales, dtype=torch.float32, device=device)
    n = len(scales)
    identity = torch.tensor([1., 0., 0., 0.], device=device).expand(n, 4).clone()
    return SimpleNamespace(_spatial_means=torch.zeros(n, 3, device=device),
        _temporal_means=torch.zeros(n, 1, device=device), _opacities=torch.zeros(n, 1, device=device),
        _spatial_scales=scales[:, :3].contiguous(), _temporal_scales=scales[:, 3:].contiguous(),
        _left_isoclinic_rotations=identity if left is None else torch.as_tensor(left, dtype=torch.float32, device=device),
        _right_isoclinic_rotations=identity.clone() if right is None else torch.as_tensor(right, dtype=torch.float32, device=device))


def reference_radii(g):
    """Independent NumPy algebra from the earlier frozen algebra experiment."""
    np = C.np
    algebra = load('_shape_independent_algebra', ROOT / 'analysis_scripts/probe_topology_parameterization_cpu.py')
    scales = np.concatenate([g._spatial_scales.detach().cpu().numpy(), g._temporal_scales.detach().cpu().numpy()], axis=1)
    left = g._left_isoclinic_rotations.detach().cpu().numpy()
    right = g._right_isoclinic_rotations.detach().cpu().numpy()
    out = []
    for s, l, r in zip(scales, left, right):
        rotation = algebra.rotations(l.astype(np.float64), r.astype(np.float64))
        sigma = algebra.covariance(rotation, np.exp(s.astype(np.float64)))
        q = algebra.conditional(sigma)[2]
        out.append(np.sqrt(np.linalg.eigvalsh(q)[-1]))
    return np.array(out, dtype=np.float64)


def error_contract(actual, expected):
    np = C.np
    actual, expected = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    require(actual.shape == expected.shape and np.isfinite(actual).all() and np.isfinite(expected).all(), 'Invalid numerical comparison')
    nonzero = expected != 0
    relative = np.abs((actual[nonzero] - expected[nonzero]) / expected[nonzero])
    absolute = np.abs(actual[~nonzero] - expected[~nonzero])
    rmax = float(relative.max(initial=0)); amax = float(absolute.max(initial=0))
    require(rmax <= NUMERIC_CONTRACT['relative'] and amax <= NUMERIC_CONTRACT['zero_absolute'], 'Frozen Q readout tolerance failed')
    return {'max_relative_error_nonzero': rmax, 'max_absolute_error_zero': amax, 'count': int(actual.size)}


def fixtures():
    np = C.np
    rng = np.random.default_rng(10)  # synthetic data only, never training seed selection
    scales = rng.uniform(-4, .5, size=(19, 4)).astype(np.float32)
    left = rng.normal(size=(19, 4)).astype(np.float32)
    right = rng.normal(size=(19, 4)).astype(np.float32)
    return geometry(scales, left, right)


def numerical_checks(shape, device='cpu'):
    torch, np = C.torch, C.np
    cpu = fixtures(); g = SimpleNamespace(**{k:v.to(device) for k,v in vars(cpu).items()})
    rng_before = torch.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state_all() if device == 'cuda' else []
    parameters = {k:v.clone() for k,v in vars(g).items()}
    radii, degenerate, info = shape.conditional_radii(g)
    require(radii.dtype == torch.float64 and not bool(degenerate.any()), 'Q dtype/validity differs')
    reference = reference_radii(cpu)
    errors = error_contract(radii.detach().cpu().numpy(), reference)
    require(all(C.bits(v, parameters[k]) for k,v in vars(g).items()), 'Readout modified raw parameters')
    require(C.bits(torch.get_rng_state(), rng_before), 'Readout consumed CPU RNG')
    if device == 'cuda':
        require(C.tree_equal(torch.cuda.get_rng_state_all(), cuda_before), 'Readout consumed CUDA RNG')
    # Exact normalized threshold 1: raw log=0 represents equality exactly.
    epsilon = np.float32(1e-6)
    boundary = geometry([[-epsilon]*3+[0], [0]*4, [epsilon]*3+[0]], device=device)
    small, _ = shape.conditional_size_mask(boundary, 1., small=True)
    large, _ = shape.conditional_size_mask(boundary, 1., small=False)
    require(small.tolist() == [True, True, False] and large.tolist() == [False, False, True], 'Threshold equality/boundary failed')
    counter = geometry(np.log([[.5,.5,.5,2], [2,.5,.5,.5]]),
        [[1,0,0,0],[0,1,0,0]], [[1,0,0,0],[0,0,1,0]], device)
    q, _, _ = shape.conditional_radii(counter)
    qsmall, _ = shape.conditional_size_mask(counter, 1., small=True)
    raw = counter._spatial_scales.max(1).values <= 0
    require(C.bits(q[:1],q[1:]) and qsmall.tolist()==[True,True] and raw.tolist()==[True,False], 'Same-Sigma counterexample failed')
    deg = geometry([[0]*4], device=device); deg._left_isoclinic_rotations.zero_()
    rd, invalid, _ = shape.conditional_radii(deg)
    require(invalid.tolist()==[True] and torch.isnan(rd).all(), 'Native degenerate classification differs')
    dm, _ = shape.conditional_size_mask(deg, 1., small=True)
    require(dm.tolist()==[True], 'Degenerate point did not use original raw fallback')
    rejected=[]
    for field in ('_spatial_means','_temporal_means','_opacities','_spatial_scales','_temporal_scales','_left_isoclinic_rotations','_right_isoclinic_rotations'):
        bad=geometry([[0]*4],device=device); getattr(bad,field).flatten()[0]=float('nan')
        rejected.append({'case':field+'_nonfinite', **C.expect_failure(lambda:shape.conditional_radii(bad), ValueError)})
    for name, values in [('zero_b',[0,0,0,-1000]),('zero_Q',[-1000,-1000,-1000,0]),('overflow',[1000]*4)]:
        bad=geometry([values],device=device)
        rejected.append({'case':name, **C.expect_failure(lambda:shape.conditional_radii(bad), ValueError)})
    result={'all_passed':True,'device':device,'numpy_reference_error':errors,'threshold_sides_and_equality':True,
        'same_sigma_raw_counterexample':True,'degenerate_original_raw_fallback':True,'read_only_rng_unchanged':True,
        'rejections':rejected,'readout_info':info}
    if device=='cuda':
        cpur,_,_=shape.conditional_radii(cpu)
        result['cpu_gpu_error']=error_contract(radii.cpu().numpy(),cpur.numpy())
    return result


def cpu_checks():
    C.cpu_runtime()
    shape=load('_shape_topology_cpu',METHOD/'ShapeTopology.py')
    result=numerical_checks(shape)
    require(not C.torch.cuda.is_initialized(),'CPU checks initialized CUDA')
    result.update(cuda_initialized=False,real_images_or_checkpoints_loaded=False,
        scope='Actual ShapeTopology mathematical module on CPU synthetic geometry; no claim of renderer/optimizer/training lifecycle validation')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',action='store_true')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--cpu-report',type=Path)
    parser.add_argument('--base-config',type=Path,default=BASE_CONFIG)
    args=parser.parse_args();args.out=args.out.resolve()
    require(args.out.name!='shape_topology_engineering_checks.json','Write an immutable attempt; promote canonical only after successful review')
    require(not args.out.exists(),'Refusing to overwrite engineering evidence')
    result={'schema':'shape_topology.engineering_checks.v1','all_passed':False,'gpu_requested':args.gpu,
        'quality_evaluated':False,'training_eligibility':False,'numeric_contract':NUMERIC_CONTRACT,
        'raw_reference_git_commit':BASELINE_COMMIT,'bindings':{}}
    started=time.monotonic()
    try:
        bindings=result['bindings']=source_bindings()
        reference=subprocess.check_output(['git','show',BASELINE_COMMIT+':src/Methods/FasterGS4D/Model.py'],cwd=ROOT)
        result['raw_reference_source_sha256']=hashlib.sha256(reference).hexdigest()
        if args.gpu:
            require(args.cpu_report is not None,'A completed matching CPU report is required')
            cpu=read_json(args.cpu_report)
            require(cpu['all_passed'] and not cpu['gpu_requested'] and cpu['original_bound_files_unchanged']
                and not cpu['cpu']['cuda_initialized'] and cpu['numeric_contract']==NUMERIC_CONTRACT,'CPU prerequisite failed')
            require(all(sha(p)==h for p,h in cpu['bindings'].items()),'CPU bound implementation changed')
            bindings[str(args.cpu_report.resolve())]=sha(args.cpu_report)
            dirty=subprocess.check_output(['git','diff','HEAD','--name-only','--','src','deployment',str(PROTOCOL.relative_to(ROOT))],cwd=ROOT,text=True)
            require(not dirty.strip(),'Commit implementation/protocol before explicit GPU checks')
            for p in (Path(__file__).resolve(),METHOD/'ShapeTopology.py',Path(__file__).with_name('shape_topology_checks_gpu.py')):
                subprocess.check_output(['git','ls-files','--error-unmatch',str(p.relative_to(ROOT))],cwd=ROOT)
            worker=load('_shape_topology_gpu_worker',Path(__file__).with_name('shape_topology_checks_gpu.py'))
            result['gpu']=worker.run(args,result,sys.modules[__name__])
            require(result['gpu']['all_passed'],'GPU lifecycle incomplete')
        else:
            result['cpu']=cpu_checks()
        result['original_bound_files_unchanged']=all(sha(p)==h for p,h in bindings.items())
        require(result['original_bound_files_unchanged'],'Source/dependency changed during checks')
        result['all_passed']=True
    except BaseException as exc:
        result['error']={'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()}
        result['original_bound_files_unchanged']=bool(result['bindings']) and all(Path(p).is_file() and sha(p)==h for p,h in result['bindings'].items())
    finally:
        result['seconds']=time.monotonic()-started
        write_new(args.out,result)
    print(json.dumps({'all_passed':result['all_passed'],'out':str(args.out),'error':result.get('error',{}).get('message')},ensure_ascii=False),flush=True)
    if not result['all_passed']: raise SystemExit(1)


if __name__=='__main__': main()
