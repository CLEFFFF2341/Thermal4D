"""Bounded resource check: one raw and one conditional SH forward/backward.

prepare reads only text/file bytes. run passively loads the single registered
CPU recovery before initializing CUDA, and never reads GT/IR image bytes. This
checks one view's execution resources, not reconstruction quality or training.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
PLAN = ROOT/'reports/CONDITIONAL_SH_OPERATOR_PLAN.md'
PLAN_SHA = '61865123ddbf6a21ef45876eaaf10317f85d42922ff4053d520840a5b450ceff'
PROTOTYPE = ROOT/'prototypes/conditional_sh.py'
FORWARD_HELPER = ROOT/'analysis_scripts/probe_sh_direction_forward.py'
CPU_HELPER = ROOT/'analysis_scripts/audit_sh_direction_cpu.py'
READER = ROOT/'analysis_scripts/passive_recovery_reader.py'
GPU_CHECKER = ROOT/'analysis_scripts/check_conditional_sh_native.py'
CPU_CHECKS = ROOT/'reports/conditional_sh_operator_cpu_attempt1'
FORWARD_METADATA = ROOT/'reports/sh_direction_forward_metadata_attempt1/metadata.json'
FORWARD_METADATA_SHA = '41fa0bed7ef2c2ec597c449092a89fb8f8e3715abad7bb2507f83c7a03c55172'
PREFIX = ROOT.parent/'FasterGS4D_IR/.conda/nerficg'
NATIVE = PREFIX/'Lib/site-packages/FasterGS4DCudaBackend/_C.cp311-win_amd64.pyd'
NATIVE_SHA = 'a6f3241896769cee804dcdcac7b87c08a7cd75f1e2410fd389e28ef8263ff042'
BACKEND = ROOT/'src/Methods/FasterGS4D/FasterGS4DCudaBackend/FasterGS4DCudaBackend'
WRAPPER = BACKEND/'torch_bindings/rasterization.py'
SNAPSHOT_SHA = 'c564cac319f65b6dab7bbb5624d5c80905f36dc96c89789c8bfcb1eab87e119e'
MODEL = 'val_shape_raw_ir_s0'
PARAMETERS = ('_spatial_means', '_temporal_means', '_spatial_scales', '_temporal_scales',
              '_left_isoclinic_rotations', '_right_isoclinic_rotations', '_opacities',
              '_sh_coefficients_0', '_sh_coefficients_rest')
CONTRACT = {'model': MODEL, 'iteration': 30000, 'N': 1499358, 'active_bases': 16,
            'train_row': 80, 'width': 320, 'height': 240, 'order': ['raw', 'conditional'],
            'forward_count': 2, 'backward_count': 2, 'warmup_count': 0,
            'cotangent': 'constant 1/(3*240*320) at every RGB output element',
            'density': 'fresh zero float32 [2,N] for each path; no model buffer used',
            'device_index': 0, 'hash_chunk_rows': 65536,
            'timing': 'synchronized wall time: DC+native forward, then image check/cotangent+autograd.grad; summaries excluded',
            'memory': 'per-path peaks include resident source GPU parameters/camera and path allocations',
            'scope': 'one synthetic-cotangent real-parameter view; no GT, optimizer, update, quality, or training'}


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, data):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def check_files(bindings):
    for path, expected in bindings.items():
        require(sha(path) == expected, 'Bound input changed: '+path)


def no_project_or_image_imports():
    forbidden = [name for name in sys.modules if name == 'PIL.Image' or name == 'Framework'
                 or name.split('.')[0] in ('Methods','Optim','Datasets','Cameras','CudaUtils')]
    require(not forbidden, 'Forbidden import: '+repr(forbidden))


def core_bindings():
    require(sha(PLAN) == PLAN_SHA and sha(FORWARD_METADATA) == FORWARD_METADATA_SHA,
            'Frozen plan/forward metadata changed')
    require(sha(NATIVE) == NATIVE_SHA, 'Native binary changed')
    paths = [SCRIPT, PLAN, PROTOTYPE, FORWARD_HELPER, CPU_HELPER, READER,
             GPU_CHECKER, FORWARD_METADATA, WRAPPER, NATIVE,
             ROOT/'src/Cameras/utils.py', ROOT/'src/Datasets/utils.py']
    paths += [BACKEND/'rasterization/include'/name for name in
              ('kernels_forward.cuh','kernels_backward.cuh','sh_utils.cuh','rasterization_config.h')]
    return {str(p.resolve()):sha(p) for p in paths}


def process_identity(process, script):
    command = process.get('command')
    require(process.get('actual_exit_code') == 0 and isinstance(command,list) and len(command)>=4,
            'Missing successful actual process')
    require(process.get('cwd') is not None and Path(process['cwd']).resolve()==ROOT,
            'Actual process working directory differs')
    require(Path(command[0]).resolve()==(PREFIX/'python.exe').resolve()
            and command[1:3]==['-B','-u'] and Path(command[3]).resolve()==script,
            'Actual interpreter/script differs')
    return command[4:]


def cpu_gate():
    result, process = read(CPU_CHECKS/'result.json'), read(CPU_CHECKS/'process.json')
    require(result['complete'] and result['synthetic_only'] and not result['real_data_read']
            and not result['gpu_used'] and result['cuda_initialized'] is False
            and len(result['checks'])==50 and all(c['passed'] for c in result['checks']),
            'Fixed CPU checks incomplete')
    require(result['source_sha256_before']==result['source_sha256_after'], 'CPU source mutation')
    check_files(result['source_sha256_before'])
    tail=process_identity(process,CPU_CHECKS/'check_cpu.py')
    require(tail==['--plan','reports/CONDITIONAL_SH_OPERATOR_PLAN.md','--plan-sha256',PLAN_SHA],
            'CPU process plan command differs')
    return {str(p.resolve()):sha(p) for p in (CPU_CHECKS/name for name in
            ('check_cpu.py','result.json','process.json','stdout.log','stderr.log'))}


def engineering_gate(directory):
    """Strict synthetic result/process binding; no Torch import or execution."""
    result, process = read(directory/'result.json'), read(directory/'process.json')
    require(result['schema']=='conditional_sh_native_result.v1' and result['synthetic_only']
            and result['real_data_read'] is False and result['gpu_used'] is True
            and result['complete'] and result['all_passed']
            and result['forward_count']==50 and result['backward_count']==50,
            'GPU synthetic matrix incomplete')
    require(len(result['calls'])==50 and all(c['inputs_unchanged'] for c in result['calls'])
            and result['checks'] and all(c['passed'] for c in result['checks']) and not result['failed_checks'],
            'GPU synthetic call/check evidence incomplete')
    require(result['inputs_unchanged'] and result['rng_unchanged'], 'GPU synthetic state check failed')
    require(result['source_sha256_before']==result['source_sha256_after'], 'GPU synthetic source mutation')
    bindings=dict(result['source_sha256_before']); check_files(bindings)
    for path in (GPU_CHECKER,PROTOTYPE,WRAPPER,NATIVE,PLAN):
        require(bindings.get(str(path.resolve()))==sha(path), 'GPU synthetic missing required source: '+str(path))
    tail=process_identity(process,GPU_CHECKER)
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--metadata',type=Path,required=True)
    parser.add_argument('--metadata-sha256',required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--gpu',type=int,required=True)
    require(len(tail)==8, 'Unexpected GPU synthetic command arguments')
    args=parser.parse_args(tail)
    require(args.gpu==0 and args.out.resolve()==directory and sha(args.metadata)==args.metadata_sha256
            and result['metadata_sha256']==args.metadata_sha256, 'GPU synthetic metadata/output differs')
    require(Path(result['metadata_path']).resolve()==args.metadata.resolve(),'GPU synthetic metadata path differs')
    metadata=read(args.metadata)
    require(metadata['schema']=='conditional_sh_native.v1' and metadata['synthetic_only']
            and metadata['real_data_read'] is False and metadata['expected_call_counts']=={'forward':50,'backward':50}
            and metadata['source_sha256']==bindings,'GPU synthetic metadata scope/source differs')
    check_files(metadata['source_sha256'])
    bindings.update(metadata['source_sha256'])
    require(Path(result['raw_arrays_path']).resolve()==directory/'raw_arrays.npz', 'Unexpected GPU artifact path')
    artifacts=result['artifacts']
    require(len(artifacts)==1 and artifacts[0]['sha256']==result['raw_arrays_sha256'], 'GPU artifact receipts differ')
    for artifact in artifacts:
        path=Path(artifact['path']).resolve()
        require(path==directory/'raw_arrays.npz' and path.is_file()
                and path.stat().st_size==artifact['bytes'] and sha(path)==artifact['sha256'],
                'GPU synthetic raw artifact differs')
        bindings[str(path)]=artifact['sha256']
    bindings.update({str(p.resolve()):sha(p) for p in (directory/'result.json',directory/'process.json',args.metadata)})
    return bindings


def prepare_metadata(engineering):
    require('torch' not in sys.modules,'prepare/metadata binding must precede Torch import')
    no_project_or_image_imports()
    engineering=engineering.resolve()
    bindings={**core_bindings(),**cpu_gate(),**engineering_gate(engineering)}
    forward=read(FORWARD_METADATA)
    model=next(m for m in forward['models'] if m['run']==MODEL)
    require(forward['bound_sha256'].get(model['snapshot'])==SNAPSHOT_SHA,'Wrong fixed snapshot identity')
    snapshot=Path(model['snapshot']); stat=snapshot.stat()
    require(stat.st_size==model['bytes'] and stat.st_mtime_ns==model['mtime_ns'],'Snapshot metadata changed')
    require(sha(snapshot)==SNAPSHOT_SHA,'Snapshot SHA mismatch')
    row=next(v for v in forward['observers'] if v['train_row']==80)
    camera_keys=('train_row','timestamp','c2w','camera_position','focal_x','focal_y','width','height',
                 'center_x','center_y','near_plane','far_plane')
    observer={key:row[key] for key in camera_keys}
    require((observer['width'],observer['height'],observer['center_x'],observer['center_y'],
             observer['near_plane'],observer['far_plane'])==(320,240,160.,120.,.2,100.),'Camera constants differ')
    for path in (Path(model['run_json']),Path(model['config']),ROOT/'data/validation/alignment.json'):
        require(forward['bound_sha256'].get(str(path.resolve()))==sha(path),'Historical text input differs')
        bindings[str(path.resolve())]=sha(path)
    bindings[str(snapshot.resolve())]=SNAPSHOT_SHA
    return {'schema':'conditional_sh_scale.metadata.v1','contract':CONTRACT,'model':model,
            'observer':observer,'engineering_directory':str(engineering),'bound_sha256':bindings,
            'prepare_access':'file SHA/text only; no tensor deserialization or image-file access'}


def tensor_summary(tensor):
    if tensor is None:
        return {'is_none':True,'finite':None,'sha256':None,'l2_norm':None}
    digest=hashlib.sha256(); total=squares=0.; minimum=maximum=None; count=nonzero=0; finite=True
    # Copy bounded chunks for hashing/norms; no extra whole-sized GPU work arrays.
    for first in range(0,len(tensor),CONTRACT['hash_chunk_rows']):
        value=tensor[first:first+CONTRACT['hash_chunk_rows']].detach().cpu().contiguous().numpy()
        chunk_finite=bool(np.isfinite(value).all());finite=finite and chunk_finite
        digest.update(value.tobytes())
        if chunk_finite:
            double=value.astype(np.float64)
            total+=float(double.sum()); squares+=float(np.square(double).sum())
        if value.size and chunk_finite:
            low,high=float(value.min()),float(value.max())
            minimum=low if minimum is None else min(minimum,low)
            maximum=high if maximum is None else max(maximum,high)
        count+=value.size; nonzero+=int(np.count_nonzero(value))
    return {'is_none':False,'finite':finite,'shape':list(tensor.shape),'dtype':str(tensor.dtype),
            'sha256':digest.hexdigest(),'l2_norm':squares**.5 if finite else None,'sum':total if finite else None,
            'min':minimum if finite else None,'max':maximum if finite else None,
            'count':count,'nonzero_count':nonzero}


def tensor_hashes(tensors):
    return {name:{k:summary[k] for k in ('shape','dtype','sha256')}
            for name,tensor in tensors.items() for summary in (tensor_summary(tensor),)}


def cuda_memory():
    return {'allocated_bytes':torch.cuda.memory_allocated(0),'reserved_bytes':torch.cuda.memory_reserved(0),
            'peak_allocated_bytes':torch.cuda.max_memory_allocated(0),
            'peak_reserved_bytes':torch.cuda.max_memory_reserved(0)}


def run_scale(metadata,result,out):
    global torch,np
    forward=load_module('scale_camera_and_runtime',FORWARD_HELPER)
    forward.cpu_runtime(); torch,np=forward.torch,forward.np
    helper=forward.helper
    cpu_rng=forward.rng()
    reader=load_module('scale_passive_reader',READER)
    bundle,cpu,bases,info=helper.inspect_model(reader,metadata['model'])
    require(len(cpu['_spatial_means'])==CONTRACT['N'] and bases==16,'Wrong saved count/SH order')
    require(forward.rng()==cpu_rng,'Passive loading changed CPU RNG')
    result.update(reader=info,cpu_parameters_before=helper.allowed_tensor_fingerprints(cpu),paths=[])
    parameters=camera=None
    run_error=None
    try:
        forward.gpu_runtime()
        wrapper=load_module('scale_native_autograd',WRAPPER)
        prototype=load_module('scale_conditional_sh',PROTOTYPE)
        parameters={name:cpu[name].detach().to(device='cuda',copy=True).contiguous().requires_grad_(True) for name in PARAMETERS}
        camera=forward.camera_tensors(metadata['observer']['c2w'])
        result['gpu_parameters_before']=tensor_hashes(parameters)
        result['camera_before']=tensor_hashes(camera)
        frozen_rng=forward.rng()
        require(all(frozen_rng[k]==v for k,v in cpu_rng.items()),'Setup changed CPU RNG')
        result['rng_before']=frozen_rng
        view=metadata['observer']
        settings=wrapper.RasterizerSettings(camera['w2c'],camera['camera_position'],camera['background'],1,
            view['width'],view['height'],view['focal_x'],view['focal_y'],view['center_x'],view['center_y'],
            view['near_plane'],view['far_plane'],float(view['timestamp']))
        for mode in CONTRACT['order']:
            gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(0)
            entry={'mode':mode,'complete':False,'memory_before':cuda_memory()}
            result['paths'].append(entry);result['in_progress_mode']=mode
            start=time.perf_counter()
            density=torch.zeros((2,CONTRACT['N']),dtype=torch.float32,device='cuda')
            dc=prototype.dc_coefficients(*(parameters[name] for name in PARAMETERS[:6]),
                parameters['_sh_coefficients_0'],parameters['_sh_coefficients_rest'],camera['camera_position'],
                float(view['timestamp']),16,mode)
            empty=torch.empty((CONTRACT['N'],0,3),dtype=torch.float32,device='cuda')
            result['forward_attempt_count']+=1
            image=wrapper.diff_rasterize(*(parameters[name] for name in PARAMETERS[:7]),dc,empty,density,settings)
            result['forward_count']+=1
            torch.cuda.synchronize();forward_end=time.perf_counter()
            require(image.shape==(3,240,320) and torch.isfinite(image).all(),'Invalid raw image')
            cotangent=torch.full_like(image,1./(3*240*320))
            result['backward_attempt_count']+=1
            grads=torch.autograd.grad(image,tuple(parameters.values()),grad_outputs=cotangent,
                                      allow_unused=True,create_graph=False,retain_graph=False)
            result['backward_count']+=1
            torch.cuda.synchronize();backward_end=time.perf_counter()
            entry.update(forward_seconds=forward_end-start,backward_seconds=backward_end-forward_end,
                         forward_backward_seconds=backward_end-start,memory_after_backward=cuda_memory(),
                         gradients={name:tensor_summary(grad) for name,grad in zip(PARAMETERS,grads)},
                         output=tensor_summary(image),density=tensor_summary(density),
                         density_rows=[tensor_summary(density[i:i+1]) for i in range(2)])
            require(all(grad is not None for grad in grads),'SH16/full geometry left a parameter group disconnected')
            require(all(g['finite'] for g in entry['gradients'].values()) and entry['output']['finite']
                    and entry['density']['finite'],'Nonfinite gradient/output/density; summaries preserved')
            require(all(p.grad is None for p in parameters.values()),'Unexpected leaf .grad accumulation')
            require(tensor_hashes(parameters)==result['gpu_parameters_before'] and tensor_hashes(camera)==result['camera_before'],
                    'GPU parameters/camera changed')
            require(forward.rng()==frozen_rng,'Forward/backward consumed RNG')
            entry['complete']=True
            # All graph/output/gradient buffers are released before the next path.
            del grads,image,cotangent,density,dc,empty
            gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
            entry['memory_after_release']=cuda_memory()
            write(out/f'partial_{mode}.json',result)
        result['in_progress_mode']=None
        require(result['forward_count']==2 and result['backward_count']==2,'Wrong fixed invocation count')
    except BaseException as caught:
        run_error=caught
        try:
            if torch.cuda.is_initialized(): result['memory_at_failure']=cuda_memory()
        except BaseException as memory_error:
            result['memory_at_failure_error']=str(memory_error)
        raise
    finally:
        try:
            result['cpu_parameters_after']=helper.allowed_tensor_fingerprints(cpu)
            result['cpu_parameters_unchanged']=result['cpu_parameters_before']==result['cpu_parameters_after']
            require(result['cpu_parameters_unchanged'],'CPU parameter values changed')
            if parameters is not None:
                result['gpu_parameters_after']=tensor_hashes(parameters)
                result['gpu_parameters_unchanged']=result.get('gpu_parameters_before')==result['gpu_parameters_after']
                require(result['gpu_parameters_unchanged'],'GPU parameter values changed')
            if camera is not None:
                result['camera_after']=tensor_hashes(camera)
                require(result.get('camera_before')==result['camera_after'],'Camera inputs changed')
            result['rng_after']=forward.rng()
            result['rng_unchanged']=result.get('rng_before')==result['rng_after']
            require(result['rng_unchanged'],'RNG changed or run failed before a valid RNG checkpoint')
            no_project_or_image_imports()
        except BaseException as verification_error:
            result['parameter_final_check_error']={'type':type(verification_error).__name__,'message':str(verification_error)}
            if run_error is None:
                raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    prepare=commands.add_parser('prepare');prepare.add_argument('--engineering',type=Path,required=True)
    run=commands.add_parser('run');run.add_argument('--metadata',type=Path,required=True)
    run.add_argument('--metadata-sha256',required=True);run.add_argument('--gpu',action='store_true')
    for command in (prepare,run): command.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    require(args.command=='prepare' or args.gpu,'Explicit --gpu required')
    require(Path.cwd().resolve()==ROOT,'Run from the repository root')
    out=args.out.resolve();require(out.is_relative_to(ROOT/'reports') and out!=ROOT/'reports','Output outside reports')
    out.mkdir(exist_ok=False)
    result={'schema':'conditional_sh_scale.'+args.command+'.v1','complete':False,
            'started_utc':datetime.now(timezone.utc).isoformat(),'forward_count':0,'backward_count':0,
            'forward_attempt_count':0,'backward_attempt_count':0,'model_saved':False,'optimizer_used':False,
            'gt_or_ir_image_access':False,'quality_evaluated':False,'contract':CONTRACT}
    error=metadata=None;start=time.monotonic()
    try:
        result['source_sha256_before']=core_bindings()
        if args.command=='prepare':
            metadata=prepare_metadata(args.engineering)
            require(metadata==prepare_metadata(args.engineering),'Inputs changed during prepare')
            write(out/'metadata.json',metadata);result['metadata_sha256']=sha(out/'metadata.json')
        else:
            require(sha(args.metadata)==args.metadata_sha256,'Metadata SHA differs')
            metadata=read(args.metadata)
            require(metadata==prepare_metadata(Path(metadata['engineering_directory'])),'Frozen metadata differs')
            result.update(metadata_path=str(args.metadata.resolve()),metadata_sha256=args.metadata_sha256,
                          bound_sha256_before=metadata['bound_sha256'])
            run_scale(metadata,result,out)
        result['complete']=True
    except BaseException as caught:
        error=caught;result['error']={'type':type(caught).__name__,'message':str(caught),'traceback':traceback.format_exc()}
    finally:
        try:
            result['source_sha256_after']=core_bindings()
            require(result.get('source_sha256_before')==result['source_sha256_after'],'Source mutation')
            if metadata is not None:
                check_files(metadata['bound_sha256']);result['bound_sha256_after']=metadata['bound_sha256']
                if args.command=='run': require(sha(args.metadata)==args.metadata_sha256,'Metadata mutation')
            no_project_or_image_imports();result['inputs_unchanged']=True
        except BaseException as final_error:
            error=error or final_error
            result['final_check_error']={'type':type(final_error).__name__,'message':str(final_error)}
        if error is not None:result['complete']=False
        result['elapsed_seconds']=time.monotonic()-start
        write(out/'result.json',result)
    print(json.dumps({'complete':result['complete'],'forward_count':result['forward_count'],
                      'backward_count':result['backward_count'],'result':str(out/'result.json')}),flush=True)
    if error is not None:raise RuntimeError('Resource check failed; evidence preserved') from error


if __name__=='__main__':main()
