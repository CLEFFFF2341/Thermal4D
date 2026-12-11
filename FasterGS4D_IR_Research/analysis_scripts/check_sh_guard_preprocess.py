"""Independent registered D1--D4 engineering; never retries the failed old B.

Uses unchanged staged guard and original native/autograd/Adam. Old worker is
imported only for pure helpers; its globals and CONTRACT are never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
OLD_PATH = ROOT/'analysis_scripts/check_sh_zero_direction_guard.py'
PLAN = ROOT/'reports/SH_ZERO_GUARD_PREPROCESS_ENGINEERING_PLAN.md'
MATH = ROOT/'analysis_scripts/check_conditional_sh_native.py'
CPU = ROOT/'reports/sh_zero_guard_cpu_attempt1/result.json'
CPU_PROCESS = ROOT/'reports/sh_zero_guard_cpu_attempt1_process.json'
FAILED = ROOT/'reports/sh_zero_guard_gpu_attempt1/result.json'
FAILED_PROCESS = ROOT/'reports/sh_zero_guard_gpu_attempt1_process.json'
MATH_CPU = ROOT/'reports/conditional_sh_operator_cpu_attempt1/result.json'
MATH_GPU = ROOT/'reports/conditional_sh_native_attempt1/result.json'
INSTALL = ROOT/'reports/sh_training_integration_install.json'
INTEGRATION_MANIFEST = ROOT/'prototypes/sh_training_integration/manifest.json'
PINS = {OLD_PATH:'effcc5cc7ad845a4a3807f34383fd22c5a533a4a418065c1a50096a6abd1cdd2',
 PLAN:'9a207fceb8273b8d9a6c9412b9d4709d89b604dcdb5ad4e9850f84a86cbb08bd',
 CPU:'fb37e71788a9fc3b2d7f74a73f509889e6ebd8f1b85a56388e76198b9c949588',
 FAILED:'96537b5af7213d24936fe6bca5572833e21d7535dc5c0b57780ba11bf970b26d',
 MATH_CPU:'706a3b0a98cfb85c72cc84abeacefaa9ca5f52a6cdb562548acebebbff34d79d',
 MATH_GPU:'3a8d2d268fe21934914c3dac29bf34a28b18349923c8a331e586b95b6d2e1759',
 INSTALL:'534e5d32b83f094d31086fb6a21d70557192c33bc938eb30f1bb7522c7f770ec',
 INTEGRATION_MANIFEST:'95fbe36e277d74c1de15b8bf00df719eb359feb2762cb96adb60ccd750d09771'}
C0 = .28209479177387814
CONTRACT = {'main_forward':9,'guard_forward':7,'total_forward':16,'native_backward':9,'adam_steps':3,
            'gpu_color_vjp':2,'cpu_reference_vjp':2,'forward_atol':5e-6,'gradient_atol':2e-5,
            'gradient_rtol':2e-4,'pixel_cotangent':[1/6,1/3,1/2],
            'primitive_cotangent':[1/6,1/3,1/2],'active_bases':4,'gpu':0,
            'order':['D1_native','D1_raw_bridge','D1_conditional','D2_native','D2_raw_bridge',
                     'D2_conditional','D3_active_zero','D4_native','D4_raw_bridge','D4_conditional']}


def load(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


old=load('_sh_guard_original_engineering_helpers',OLD_PATH)
require,sha,read,write,check=old.require,old.sha,old.read,old.write,old.check


def resolve(path):
    path=Path(path)
    return (path if path.is_absolute() else ROOT/path).resolve()


def sources_and_prerequisites():
    for path,digest in PINS.items():
        require(sha(path)==digest,'Pinned source/history differs: '+str(path))
    sources=old.source_bindings()
    cpu_binding=old.verify_cpu_receipt(CPU,CPU_PROCESS)
    records=[]
    def bind(path, expected=None):
        path=resolve(path); actual=sha(path)
        require(expected is None or actual==expected,'Historical bound bytes changed: '+str(path))
        sources[str(path)]=actual
    for path in (Path(__file__),*PINS,MATH): bind(path)
    def evidence(path,process_path,exit_code,legacy=False):
        value,process=read(path),read(process_path)
        require(process['actual_exit_code']==exit_code and resolve(process['cwd'])==ROOT
                and process.get('started_utc') and process.get('finished_utc'),'Historical process status incomplete')
        command=process['command']
        require(resolve(command[0])==old.PYTHON.resolve() and command[1:3]==['-B','-u'],'Historical Python command differs')
        bind(resolve(command[3]))
        if not legacy:
            require(process['pid']==value['pid'] and resolve(process['result_path'])==resolve(path)
                    and process['result_sha256']==sha(path),'Actual receipt PID/result binding differs')
        if exit_code==0:
            require(value.get('complete') is True and value.get('all_passed',True) is True
                    and all(row['passed'] for row in value['checks']),'Historical prerequisite did not pass')
        else:
            require(value['complete'] is False and value['all_passed'] is False
                    and value['actual_counts']['total_forward_attempts']==2
                    and value['actual_counts']['guard_forward_attempts']==0,'Original failed B was reclassified')
        before=value.get('source_sha256_before',{})
        require(before==value.get('source_sha256_after',{}),'Historical sources changed during execution')
        for name,digest in before.items():bind(name,digest)
        for item in value.get('artifacts',[]):bind(item['path'],item['sha256'])
        if value.get('metadata_path'):bind(value['metadata_path'],value['metadata_sha256'])
        if '--metadata' in command:
            meta=resolve(command[command.index('--metadata')+1])
            bind(meta,command[command.index('--metadata-sha256')+1])
        if '--plan' in command:bind(command[command.index('--plan')+1],command[command.index('--plan-sha256')+1])
        logs=list(process.get('logs',{}).values())
        logs += [process[key] for key in ('stdout_path','stderr_path','log') if key in process]
        require(bool(logs),'Historical process logs missing')
        for log in logs:bind(log)
        bind(path);bind(process_path)
        records.append({'result':str(resolve(path)),'result_sha256':sha(path),'process':str(resolve(process_path)),
                        'process_sha256':sha(process_path),'actual_exit_code':exit_code,
                        'legacy_receipt_pid_available':'pid' in process})
    evidence(CPU,CPU_PROCESS,0)
    evidence(FAILED,FAILED_PROCESS,1)
    evidence(MATH_CPU,MATH_CPU.parent/'process.json',0,True)
    evidence(MATH_GPU,MATH_GPU.parent/'process.json',0,True)
    visibility=read(old.VISIBILITY)
    process_path=ROOT/'reports/sh_direction_visibility_attempt1_process.json'
    process=read(process_path)
    require(process['actual_exit_code']==0 and process['pid']==visibility['pid']
            and resolve(process['cwd'])==ROOT and process.get('started_utc') and process.get('finished_utc'),
            'Actual old visibility process differs')
    require(resolve(process['command'][3])==ROOT/'analysis_scripts/probe_sh_direction_visibility.py',
            'Visibility command source differs')
    bind(process['command'][3]);bind(process_path)
    bind(visibility['metadata'],visibility['metadata_sha256'])
    for log in process['logs'].values():bind(log)
    install=read(INSTALL)
    require(install['complete'] is True and install['manifest_sha256']==PINS[INTEGRATION_MANIFEST],
            'Strict helper installation provenance differs')
    for item in install['files']:
        # The installation receipt, not pre-install manifest target state,
        # establishes the current original Renderer and pure operators.
        bind(item['source'],item['sha256']);bind(item['target'],item['sha256'])
    prototype=ROOT/'prototypes/conditional_sh.py'
    require(sha(prototype)==sha(old.FROZEN/'ConditionalSH.py'),'Old mathematical prototype differs from installed strict helper')
    bind(prototype)
    return dict(sorted(sources.items())),{'cpu':cpu_binding,'history':records,
                'strict_math_inheritance':'prototype -> staged integration -> installed strict helper; original bytes equal',
                'original_B_remains_failed':True}


def layout(n):
    fields=(('depth0',4*n),('depth1',4*n),('indices0',4*n),('indices1',4*n),
            ('tiles',4*n),('offset',4*n),('screen_bounds',8*n),('cov3d',24*n),('mean3d',12*n),
            ('mean2d',8*n),('conic_opacity',16*n),('color',12*n))
    out,cursor={},0
    for name,size in fields:
        cursor=(cursor+127)&~127;out[name]=(cursor,size);cursor+=size
    return out


def cpu_layout_check():
    cases=[]
    for n in (1,2,33,54325):
        positions=layout(n); blob=bytearray(sum(positions['color']))
        require(positions['tiles'][0]==4*((4*n+127)//128*128),'Wrong tile offset')
        for index in (0,n-1):
            struct.pack_into('<I',blob,positions['tiles'][0]+4*index,index+1)
            for channel in range(3):struct.pack_into('<f',blob,positions['mean3d'][0]+4*(channel*n+index),channel+index+.25)
            for channel in range(3):struct.pack_into('<f',blob,positions['color'][0]+4*(3*index+channel),channel+index+.5)
        require(struct.unpack_from('<I',blob,positions['tiles'][0]+4*(n-1))[0]==n,'Tile uint parsing differs')
        for channel in range(3):
            require(struct.unpack_from('<f',blob,positions['mean3d'][0]+4*(channel*n+n-1))[0]==channel+n-1+.25,'SoA differs')
            require(struct.unpack_from('<f',blob,positions['color'][0]+4*(3*(n-1)+channel))[0]==channel+n-1+.5,'AoS differs')
        cases.append({'n':n,'tiles_offset':positions['tiles'][0],'mean3d_offset':positions['mean3d'][0],
                      'color_offset':positions['color'][0]})
    require(layout(54325)['tiles'][0]==869376,'Registered N offset differs')
    return {'complete':True,'scope':'Synthetic CPU byte arithmetic; not native buffer validation','cases':cases}


def reference_color(torch, math_source, p, camera, timestamp, mode, bases=4):
    """Independent full matrix covariance and standard SH basis, active slice.

    Adapted mathematical construction from old independent_reference_dc;
    raw never forms covariance. No candidate/Guard/helper call occurs here.
    """
    position=p['spatial_means']
    if mode=='conditional':
        a,b,c,d=(p['left']/torch.linalg.vector_norm(p['left'],dim=1,keepdim=True)).unbind(1)
        u,v,w,z=(p['right']/torch.linalg.vector_norm(p['right'],dim=1,keepdim=True)).unbind(1)
        stack=lambda rows:torch.stack([torch.stack(row,1) for row in rows],1)
        left=stack([[a,-b,-c,-d],[b,a,-d,c],[c,d,a,-b],[d,-c,b,a]])
        right=stack([[u,-v,-w,-z],[v,u,z,-w],[w,-z,u,v],[z,w,-v,u]])
        rotation=left@right
        variance=torch.exp(2*torch.cat((p['spatial_scales'],p['temporal_scales']),1))
        covariance=(rotation*variance[:,None,:])@rotation.transpose(1,2)
        position=position+covariance[:,:3,3]/covariance[:,3:4,3]*(timestamp-p['temporal_means'])
    else:require(mode=='raw_bridge','Unknown independent reference mode')
    vector=position-camera
    direction=vector/torch.linalg.vector_norm(vector,dim=1,keepdim=True)
    basis=torch.stack(math_source.standard_basis(*direction.unbind(1))[:bases],1)
    coefficients=torch.cat((p['sh0'],p['shrest']),1)[:,:bases]
    return .5+(basis[:,:,None]*coefficients).sum(1)


def compare(torch,result,name,actual,reference,*,forward=False,exact=False,gating=True):
    if gating:return old.compare(torch,result,name,actual,reference,forward,exact)
    temporary={'checks':[]}
    try:old.compare(torch,temporary,name,actual,reference,forward,exact)
    except AssertionError:
        require(len(temporary['checks'])==1 and temporary['checks'][0]['passed'] is False,
                'Non-gate comparison failed before producing numerical diagnostics')
    row=temporary['checks'][0];row['gating']=False
    row['meets_original_numeric_rule']=row.pop('passed')
    result['non_gating_diagnostics'].append(row)


def extract_buffers(torch,image,n,settings):
    ctx=image.grad_fn
    require(ctx is not None and hasattr(ctx,'buffer_state'),'Original native autograd context missing')
    saved=ctx.saved_tensors
    require(len(saved)==13,'Original saved_tensors ABI changed')
    instances,buckets,selector=ctx.buffer_state
    require(type(instances) is int and instances>=0 and type(buckets) is int and buckets>=0 and selector in (0,1),
            'Original returned buffer state invalid')
    blob=saved[9]
    require(blob.dtype==torch.uint8 and blob.ndim==1 and blob.is_contiguous() and blob.is_cuda
            and blob.data_ptr()%128==0,'Original primitive byte buffer invalid')
    positions=layout(n)
    require(blob.numel()>=sum(positions['color']),'Original primitive buffer too short')
    def view(name,dtype):
        offset,size=positions[name]
        return blob.narrow(0,offset,size).view(dtype)
    tiles=view('tiles',torch.int32).cpu().to(torch.int64)
    maximum=((settings.width+15)//16)*((settings.height+15)//16)
    require(bool(((tiles>=0)&(tiles<=maximum)).all()) and int(tiles.sum())==instances,'Native tile proof invalid')
    ids=(tiles>0).nonzero().flatten();device_ids=ids.to(blob.device)
    result={'n':n,'n_touched_tiles':tiles,'active_ids':ids,'active_mask':tiles>0,
            'n_instances':instances,'n_buckets':buckets,'instance_selector':selector,
            'layout':positions,'buffer_bytes':blob.numel(),'buffer_base_mod128':blob.data_ptr()%128}
    for field,channels,soa in (('cov3d',6,True),('mean3d',3,True),('mean2d',2,False),
                               ('conic_opacity',4,False),('color',3,False)):
        values=view(field,torch.float32)
        values=values.reshape(channels,n).T if soa else values.reshape(n,channels)
        result[field]=values.index_select(0,device_ids).cpu().clone()
        require(bool(torch.isfinite(result[field]).all()),'Nonfinite active native field: '+field)
    result['screen_bounds']=view('screen_bounds',torch.int16).reshape(n,4).index_select(0,device_ids).cpu().to(torch.int32)&65535
    return result


def count_all(result):
    value=old.counts(result)
    for key in ('gpu_color_vjp_attempts','gpu_color_vjp_returns','cpu_reference_vjp_attempts','cpu_reference_vjp_returns'):
        value[key]=result[key]
    return value


def color_vjp(torch,math_source,result,p,dc,buffer,mode,timestamp,payload):
    ids=buffer['active_ids'];n=len(p['spatial_means']);device_ids=ids.to(dc.device)
    gpu_color=.5+C0*dc[:,0,:]
    cotangent=torch.zeros_like(gpu_color)
    cotangent[device_ids]=torch.tensor(CONTRACT['primitive_cotangent'],dtype=dc.dtype,device=dc.device)
    full_cpu={};full_gpu={}
    record={'color_cotangent':cotangent.detach().cpu().clone(),
            'GPU_full_gradients':full_gpu,'CPU_full_gradients':full_cpu,
            'active_GPU_color':gpu_color.detach().cpu().index_select(0,ids),
            'active_ids':ids,
            'scope':'Independent color graph VJP; no native backward; not full rasterizer VJP proof'}
    payload['color_vjp']=record
    require(result['gpu_color_vjp_attempts']<2,'GPU color VJP budget exhausted')
    require(all(p[key].grad is None for key in old.KEYS),'Main grads exist before color VJP')
    result['gpu_color_vjp_attempts']+=1
    gpu_grads=torch.autograd.grad(gpu_color,tuple(p[key] for key in old.KEYS),cotangent,
                                  retain_graph=True,allow_unused=True,materialize_grads=False)
    result['gpu_color_vjp_returns']+=1
    full_gpu.update({key:None if value is None else value.detach().cpu().clone()
                     for key,value in zip(old.KEYS,gpu_grads)})
    check(result,'D1_'+mode+'/color_VJP_did_not_write_leaf_grad',all(p[key].grad is None for key in old.KEYS))
    cpu={key:p[key].detach().cpu().index_select(0,ids).double().requires_grad_() for key in old.KEYS}
    camera=p['camera_position'].detach().cpu().double()
    color=reference_color(torch,math_source,cpu,camera,timestamp,mode)
    record['active_CPU_color']=color.detach().clone()
    require(result['cpu_reference_vjp_attempts']<2,'CPU reference VJP budget exhausted')
    result['cpu_reference_vjp_attempts']+=1
    cpu_grads=torch.autograd.grad(color,tuple(cpu.values()),
                torch.tensor(CONTRACT['primitive_cotangent'],dtype=torch.float64).expand_as(color),allow_unused=True)
    result['cpu_reference_vjp_returns']+=1
    record['CPU_active_gradients']={key:None if value is None else value.detach().clone()
                                    for key,value in zip(old.KEYS,cpu_grads)}
    for key,reference in zip(old.KEYS,cpu_grads):
        tensor=None
        if reference is not None:
            tensor=torch.zeros(p[key].shape,dtype=torch.float64)
            tensor.index_copy_(0,ids,reference)
        full_cpu[key]=tensor
    expected_tensor={0,7,8} if mode=='raw_bridge' else set(range(9))-{6}
    for index,(key,gpu,reference) in enumerate(zip(old.KEYS,gpu_grads,cpu_grads)):
        expected=index in expected_tensor
        check(result,'D1_'+mode+'/color_None_semantics/'+key,(gpu is not None)==expected and (reference is not None)==expected)
        if reference is None:continue
        tensor=full_cpu[key]
        compare(torch,result,'D1_'+mode+'/color_VJP/'+key,full_gpu[key],tensor)
        check(result,'D1_'+mode+'/color_inactive_zero/'+key,bool((full_gpu[key][~buffer['active_mask']]==0).all())
              and bool((tensor[~buffer['active_mask']]==0).all()))
        nonzero=bool((tensor!=0).any())
        result['color_reference_signal'].append({'mode':mode,'group':key,'nonzero':nonzero})
        if key in ('spatial_means','sh0','shrest'):check(result,'D1_'+mode+'/color_reference_nonzero/'+key,nonzero)
    active_color=gpu_color.detach().cpu().index_select(0,ids)
    compare(torch,result,'D1_'+mode+'/GPU_color_vs_independent_CPU',active_color,color.detach(),forward=True)
    compare(torch,result,'D1_'+mode+'/bridge_native_preclamp_color',buffer['color'],active_color,forward=True)
    compare(torch,result,'D1_'+mode+'/native_preclamp_vs_independent_CPU',buffer['color'],color.detach(),forward=True)
    check(result,'D1_'+mode+'/independent_clamp_mask',torch.equal(active_color>=0,color.detach()>=0)
          and torch.equal(buffer['color']>=0,active_color>=0))


def gpu_matrix(torch,result,out):
    guard=old.load_guard()
    wrapper=load('_sh_preprocess_original_wrapper',old.WRAPPER)
    adam=load('_sh_preprocess_original_adam',old.ADAM)
    math_source=load('_sh_preprocess_independent_math',MATH)
    require(resolve(wrapper._C.__file__)==old.NATIVE.resolve() and sha(wrapper._C.__file__)==old.PINNED[old.NATIVE]
            and adam._C is wrapper._C,'Actually loaded backend differs')
    torch.cuda.set_device(0);torch.cuda.init()
    result['gpu_used']=True
    result['runtime']={'python':sys.executable,'torch':torch.__version__,'torch_cuda':torch.version.cuda,
                       'native_path':str(resolve(wrapper._C.__file__)),'native_sha256':sha(wrapper._C.__file__),
                       'native':{'path':str(resolve(wrapper._C.__file__)),'sha256':sha(wrapper._C.__file__),
                                 'bytes':Path(wrapper._C.__file__).stat().st_size},
                       'gpu':0,'device_name':torch.cuda.get_device_name(0)}
    result['rng_before']=old.rng_state(torch,True)
    snapshot=torch.load(old.CAPTURE,map_location='cpu',weights_only=False)
    require(snapshot['schema']=='sh_direction_failure.capture.v1' and snapshot['iteration']==1114
            and snapshot['rgb_slot']==2 and snapshot['frame_idx']==208 and snapshot['active_bases']==4
            and snapshot['mode']=='raw','Original capture identity differs')
    initial={key:snapshot['operator_tensors'][key] for key in (*old.KEYS,'w2c','camera_position','background')}
    require(initial['spatial_means'].shape==(54325,3) and all(v.device.type=='cpu' and v.dtype==torch.float32 for v in initial.values()),
            'Capture dtype/shape/device differs')
    settings_data=dict(snapshot['camera'],timestamp=snapshot['timestamp'])
    require(settings_data['width']==320 and settings_data['height']==240,'Full capture dimensions differ')
    initial_hash=old.input_hashes(initial)
    old.artifact(torch,result,out/'fixed_inputs.pt',{'D1':initial,'D1_settings':settings_data,
                 'D2_D4_initial':old.synthetic(torch),'D3_initial':old.synthetic(torch,True),'contract':CONTRACT})
    del snapshot

    def render(stage,mode,values,camera_settings,bad_index,update=False):
        label=stage+'_'+mode
        p={key:value.detach().clone().to('cuda').contiguous().requires_grad_(key in old.KEYS) for key,value in values.items()}
        n=len(p['spatial_means']);stats=guard.new_guard_statistics()
        row={'label':label,'mode':mode,'n':n,'guard_statistics':stats,'completed':False}
        result['calls'].append(row)
        payload={'inputs':{key:value.detach().cpu().clone() for key,value in p.items()},'settings':camera_settings}
        density=torch.zeros((2,n),device='cuda',dtype=torch.float32)
        hashes=old.input_hashes(p)
        payload['density_before']=density.cpu().clone()
        try:
            with torch.no_grad():
                position=p['spatial_means'] if mode!='conditional' else guard._conditional_position(
                    p['spatial_means'],p['temporal_means'],p['spatial_scales'],p['temporal_scales'],
                    p['left'],p['right'],p['spatial_means'].new_tensor(camera_settings['timestamp']))
                vector=position-p['camera_position'];norm=torch.linalg.vector_norm(vector,dim=1)
                bad=(~torch.isfinite(norm)|(norm<=0)).nonzero().flatten().cpu().tolist()
                check(result,label+'/registered_zero_row',bad==[bad_index] and bool((vector[bad_index]==0).all())
                      and bool(torch.isfinite(vector).all()))
            row['bad_indices']=bad
            settings=wrapper.RasterizerSettings(p['w2c'],p['camera_position'],p['background'],4,**camera_settings)
            require(count_all(result)['total_forward_attempts']<16,'Native forward budget exhausted')
            dc,rest,bases=guard.prepare_rgb_sh_guarded(*(p[key] for key in old.PREP),p['camera_position'],
                  camera_settings['timestamp'],4,mode,policy='native_culled_exact_zero',
                  opacities=p['raw_opacities'],rasterizer_settings=settings,statistics=stats)
            expected=int(mode!='native')
            check(result,label+'/actual_production_probe',stats['native_forward_attempts']==expected
                  and stats['native_forward_returns']==expected and stats['native_probe_validations']==expected
                  and stats['accepted_events']==expected and stats['excluded_row_events']==expected
                  and stats['max_excluded_rows']==expected)
            row['guard_zero_proof']='Production guard accepted this sole exact-zero id only after actual full-N tile==0 check' if expected else 'native mode: no Guard proof required'
            payload['prepared_dc'],payload['prepared_rest']=dc.detach().cpu().clone(),rest.detach().cpu().clone()
            check(result,label+'/probe_left_density_zero',bool((density==0).all()))
            require(result['main_forward_attempts']<9 and count_all(result)['total_forward_attempts']<16,'Main forward budget exhausted')
            result['main_forward_attempts']+=1
            image=wrapper.diff_rasterize(*(p[key] for key in old.KEYS[:7]),dc,rest,density,settings._replace(active_sh_bases=bases))
            result['main_forward_returns']+=1
            torch.cuda.synchronize()
            payload['image']=image.detach().cpu().clone()
            buffers=extract_buffers(torch,image,n,settings)
            payload['native_active_buffers']=buffers
            check(result,label+'/main_bad_tile_zero',int(buffers['n_touched_tiles'][bad_index])==0)
            if stage in ('D2','D4'):
                check(result,label+'/sole_active_no_tie',buffers['active_ids'].tolist()==[1])
            if stage=='D1' and mode!='native':
                color_vjp(torch,math_source,result,p,dc,buffers,mode,camera_settings['timestamp'],payload)
                check(result,label+'/color_VJP_did_not_write_density',bool((density==0).all()))
            cotangent=torch.zeros_like(image) if stage=='D2' else torch.tensor(CONTRACT['pixel_cotangent'],device='cuda',dtype=torch.float32)[:,None,None].expand_as(image)
            payload['pixel_cotangent']=cotangent.detach().cpu().clone()
            loss=(image*cotangent).sum()
            require(result['backward_attempts']<9,'Native backward budget exhausted')
            result['backward_attempts']+=1
            loss.backward()
            result['backward_returns']+=1
            torch.cuda.synchronize()
            gradients={key:None if p[key].grad is None else p[key].grad.detach().cpu().clone() for key in old.KEYS}
            payload['gradients']=gradients;payload['density_after']=density.cpu().clone()
            row['gradient_is_none']={key:gradient is None for key,gradient in gradients.items()}
            check(result,label+'/nine_gradients_present',all(value is not None for value in gradients.values()))
            check(result,label+'/finite_outputs_gradients_density',bool(torch.isfinite(image).all() and torch.isfinite(density).all())
                  and all(bool(torch.isfinite(value).all()) for value in gradients.values()))
            check(result,label+'/bad_gradients_density_zero',all(bool((value[bad_index]==0).all()) for value in gradients.values())
                  and bool((density[:,bad_index]==0).all()))
            check(result,label+'/unchanged_render_inputs',old.input_hashes(p)==hashes)
            row['inputs_sha256_before']=hashes;row['inputs_sha256_after_render']=old.input_hashes(p)
            row['inputs_unchanged_except_registered_update']=True
            if stage=='D2':check(result,label+'/all_zero_real_grad_tensors',all(bool((value==0).all()) for value in gradients.values()))
            if mode=='native' and stage in ('D1','D4'):
                for key in ('spatial_means','shrest')+ (('sh0',) if stage=='D4' else ()):
                    check(result,label+'/nonzero_reference/'+key,bool((gradients[key]!=0).any()))
                check(result,label+'/nonzero_image',bool((image!=0).any()))
            if update:
                optimizer=adam.FusedAdam([{'params':[p['sh0']],'name':'sh_coefficients_0','lr':.0025},
                                          {'params':[p['shrest']],'name':'sh_coefficients_rest','lr':.000125}],lr=0.,eps=1e-15)
                payload['adam_before']={};payload['adam_after']={}
                for group in optimizer.param_groups:
                    require(group['betas']==(.9,.999) and group['eps']==1e-15,'Original Adam defaults differ')
                    parameter=group['params'][0]
                    optimizer.state[parameter]={'step':7,'exp_avg':torch.full_like(parameter,.03),'exp_avg_sq':torch.full_like(parameter,.04)}
                for key in ('sh0','shrest'):
                    state=optimizer.state[p[key]]
                    payload['adam_before'][key]={'parameter':p[key].detach().cpu().clone(),'step':7,
                                                 'm':state['exp_avg'].cpu().clone(),'v':state['exp_avg_sq'].cpu().clone()}
                require(result['adam_step_attempts']<3,'Adam budget exhausted')
                result['adam_step_attempts']+=1;optimizer.step();result['adam_step_returns']+=1
                torch.cuda.synchronize()
                for key in ('sh0','shrest'):
                    state=optimizer.state[p[key]]
                    check(result,label+'/'+key+'/integer_step8',type(state['step']) is int and state['step']==8)
                    after={'parameter':p[key].detach().cpu().clone(),'step':state['step'],
                           'm':state['exp_avg'].cpu().clone(),'v':state['exp_avg_sq'].cpu().clone()}
                    payload['adam_after'][key]=after
                    compare(torch,result,label+'/'+key+'/m_decay',after['m'],payload['adam_before'][key]['m']*.9,exact=True)
                    compare(torch,result,label+'/'+key+'/v_decay',after['v'],payload['adam_before'][key]['v']*.999,exact=True)
                    check(result,label+'/'+key+'/history_kept',bool((after['m'][bad_index]!=0).all())
                          and bool((after['v'][bad_index]!=0).all()))
                    check(result,label+'/'+key+'/parameter_updated',not torch.equal(after['parameter'],payload['adam_before'][key]['parameter']))
                check(result,label+'/geometry_camera_unchanged_after_Adam',all(old.tensor_digest(p[key])==hashes[key]
                      for key in p if key not in ('sh0','shrest')))
            row['completed']=True
            return payload
        finally:
            payload['density_final']=density.detach().cpu().clone()
            row['actual_counts_so_far']=count_all(result)
            old.artifact(torch,result,out/(label+'.pt'),payload)

    def end_to_end(actual,reference,prefix,gating):
        compare(torch,result,prefix+'/image',actual['image'],reference['image'],forward=True,gating=gating)
        for key in old.KEYS:
            require((actual['gradients'][key] is None)==(reference['gradients'][key] is None),'End-to-end None semantics differ')
            compare(torch,result,prefix+'/gradient/'+key,actual['gradients'][key],reference['gradients'][key],gating=gating)
        compare(torch,result,prefix+'/density_count',actual['density_after'][0],reference['density_after'][0],exact=True,gating=gating)
        compare(torch,result,prefix+'/density_stat',actual['density_after'][1],reference['density_after'][1],gating=gating)

    d1={}
    for mode in old.MODES:
        d1[mode]=render('D1',mode,initial,settings_data,7383)
        if mode!='native':
            current,reference=d1[mode]['native_active_buffers'],d1['native']['native_active_buffers']
            for field in ('n_touched_tiles','active_ids','mean3d','cov3d','mean2d','conic_opacity','screen_bounds'):
                compare(torch,result,'D1_'+mode+'/primitive_id_geometry/'+field,current[field],reference[field],exact=True)
                check(result,'D1_'+mode+'/primitive_id_geometry_bytes/'+field,old.tensor_digest(current[field])==old.tensor_digest(reference[field]))
            if mode=='raw_bridge':
                compare(torch,result,'D1_raw/native_preclamp_color',current['color'],reference['color'],forward=True)
                check(result,'D1_raw/native_clamp_mask',torch.equal(current['color']>=0,reference['color']>=0))
                end_to_end(d1[mode],d1['native'],'D1_raw_native_non_gate',False)
    check(result,'D1_original_CPU_inputs_unchanged',old.input_hashes(initial)==initial_hash)
    del d1
    values,small_settings=old.synthetic(torch);small_hash=old.input_hashes(values)
    d2={}
    for mode in old.MODES:
        d2[mode]=render('D2',mode,values,small_settings,0,True)
        if mode!='native':
            for key in ('sh0','shrest'):
                for field in ('parameter','m','v'):
                    first,second=d2[mode]['adam_after'][key][field],d2['native']['adam_after'][key][field]
                    compare(torch,result,'D2_'+mode+'/'+key+'/'+field,first,second,exact=True)
                    check(result,'D2_'+mode+'/'+key+'/'+field+'/bytes',old.tensor_digest(first)==old.tensor_digest(second))
                check(result,'D2_'+mode+'/'+key+'/same_step',d2[mode]['adam_after'][key]['step']==d2['native']['adam_after'][key]['step']==8)
    check(result,'D2_CPU_initial_values_unchanged',old.input_hashes(values)==small_hash)
    del d2

    values3,settings3=old.synthetic(torch,True)
    p={key:value.detach().clone().to('cuda').contiguous().requires_grad_(key in old.KEYS) for key,value in values3.items()}
    hashes=old.input_hashes(p);stats=guard.new_guard_statistics()
    row={'label':'D3_active_zero','mode':'raw_bridge','n':2,'guard_statistics':stats,'completed':False}
    result['calls'].append(row)
    settings=wrapper.RasterizerSettings(p['w2c'],p['camera_position'],p['background'],4,**settings3)
    payload={'inputs':values3,'settings':settings3,'proof_source':'Actual production guard expected-error frame; no substitute or additional call'}
    try:
        require(count_all(result)['total_forward_attempts']==10,'D3 must follow exactly 10 native forwards')
        try:
            guard.prepare_rgb_sh_guarded(*(p[key] for key in old.PREP),p['camera_position'],settings3['timestamp'],4,
                 'raw_bridge',policy='native_culled_exact_zero',opacities=p['raw_opacities'],rasterizer_settings=settings,statistics=stats)
        except ValueError as error:
            require(str(error)=='Exact-zero SH direction remains active in native preprocessing','Unexpected D3 rejection')
            trace=error.__traceback__;frames=[]
            while trace is not None:
                if resolve(trace.tb_frame.f_code.co_filename)==old.STAGE/'SHVisibilityGuard.py' and trace.tb_frame.f_code.co_name=='prepare_rgb_sh_guarded':frames.append(trace.tb_frame)
                trace=trace.tb_next
            require(len(frames)==1 and 'proof' in frames[0].f_locals,'Actual guard proof missing')
            proof=frames[0].f_locals['proof'];payload['n_touched_tiles']=proof['n_touched_tiles'].clone()
            payload['n_instances']=int(proof['n_instances']);row['rejection']=str(error)
            del trace,frames,proof
        else:raise AssertionError('D3 active zero incorrectly accepted')
        check(result,'D3_target_active',payload['n_touched_tiles'].shape==(2,) and bool((payload['n_touched_tiles']>0).all()))
        check(result,'D3_exact_production_probe',stats['native_forward_attempts']==stats['native_forward_returns']==stats['native_probe_validations']==1
              and stats['active_zero_rejections']==1 and stats['accepted_events']==0)
        check(result,'D3_no_backward_or_input_change',all(p[key].grad is None for key in old.KEYS) and old.input_hashes(p)==hashes)
        row.update(completed=True,inputs_unchanged_except_registered_update=True)
    finally:old.artifact(torch,result,out/'D3_active_zero.pt',payload)

    d4={};fresh,fresh_settings=old.synthetic(torch)
    check(result,'D4_reconstructed_update_free_initials',old.input_hashes(fresh)==small_hash)
    for mode in old.MODES:
        d4[mode]=render('D4',mode,fresh,fresh_settings,0)
        if mode!='native':end_to_end(d4[mode],d4['native'],'D4_'+mode+'_native',True)
    result['rng_after']=old.rng_state(torch,True)
    result['rng_unchanged']=result['rng_before']==result['rng_after']
    result['inputs_unchanged']=all(row.get('inputs_unchanged_except_registered_update') is True for row in result['calls'])
    check(result,'inputs_unchanged_except_registered_SH_Adam_updates',result['inputs_unchanged'])
    check(result,'RNG_unchanged',result['rng_unchanged'])
    expected={'main_forward_attempts':9,'main_forward_returns':9,'guard_forward_attempts':7,'guard_forward_returns':7,
              'total_forward_attempts':16,'total_forward_returns':16,'backward_attempts':9,'backward_returns':9,
              'adam_step_attempts':3,'adam_step_returns':3,'gpu_color_vjp_attempts':2,'gpu_color_vjp_returns':2,
              'cpu_reference_vjp_attempts':2,'cpu_reference_vjp_returns':2}
    check(result,'exact_registered_counts',count_all(result)==expected)
    check(result,'fixed_execution_order',[row['label'] for row in result['calls']]==CONTRACT['order'])


def prepare(args):
    require('torch' not in sys.modules,'prepare must not import Torch')
    source,prerequisites=sources_and_prerequisites()
    require(args.run_out is not None and not args.run_out.resolve().exists()
            and args.run_out.resolve().parent==ROOT/'reports','Fresh direct reports run directory required')
    for name in source:
        if resolve(name).is_relative_to(ROOT):old.committed(name)
    args.out.mkdir()
    metadata={'schema':'sh_guard_preprocess.metadata.v1','created_utc':old.utc(),'source_sha256':source,
              'prerequisites':prerequisites,'contract':CONTRACT,'layout_cpu_check':cpu_layout_check(),
              'python':str(old.PYTHON.resolve()),'cwd':str(ROOT),'output_directory':str(args.run_out.resolve()),
              'git_commit':old.git('rev-parse','HEAD').decode().strip(),
              'original_B_remains_failed':True,'staging_installation_authorized':False}
    write(args.out/'metadata.json',metadata)
    print(json.dumps({'metadata':str(args.out/'metadata.json'),'sha256':sha(args.out/'metadata.json')}))


def run(args):
    require(args.metadata is not None and args.metadata_sha256 is not None and args.gpu==0,'Bound metadata and --gpu 0 required')
    require(sha(args.metadata)==args.metadata_sha256,'Metadata digest differs')
    metadata=read(args.metadata);source,prerequisites=sources_and_prerequisites()
    require(metadata['schema']=='sh_guard_preprocess.metadata.v1' and metadata['contract']==CONTRACT
            and metadata['source_sha256']==source and metadata['prerequisites']==prerequisites
            and metadata['layout_cpu_check']==cpu_layout_check(),'Frozen metadata contract/source differs')
    require(resolve(metadata['output_directory'])==args.out and resolve(metadata['python'])==old.PYTHON.resolve()
            and resolve(metadata['cwd'])==ROOT,'Frozen execution identity differs')
    old.committed(args.metadata)
    for name in source:
        if resolve(name).is_relative_to(ROOT):old.committed(name)
    args.out.mkdir()
    result={'schema':'sh_guard_preprocess.result.v1','pid':os.getpid(),'started_utc':old.utc(),
            'python':str(Path(sys.executable).resolve()),'cwd':str(ROOT),'argv':sys.argv,
            'metadata_path':str(args.metadata.resolve()),'metadata_sha256':args.metadata_sha256,
            'source_sha256_before':source,'prerequisites':prerequisites,'contract':CONTRACT,
            'complete':False,'all_passed':False,'checks':[],'non_gating_diagnostics':[],
            'calls':[],'artifacts':[],'color_reference_signal':[],'gpu_used':False,
            'inputs_unchanged':False,'rng_unchanged':False,'original_B_remains_failed':True,
            'quality_evaluated':False,'GT_read':False,'staging_installed':False,'training_executed':False,
            'main_forward_attempts':0,'main_forward_returns':0,'backward_attempts':0,'backward_returns':0,
            'adam_step_attempts':0,'adam_step_returns':0,'gpu_color_vjp_attempts':0,'gpu_color_vjp_returns':0,
            'cpu_reference_vjp_attempts':0,'cpu_reference_vjp_returns':0}
    dll=os.add_dll_directory(str(old.PYTHON.parent/'Library/bin')) if os.name=='nt' else None
    try:
        import torch
        torch.set_num_threads(2);torch.set_num_interop_threads(2)
        gpu_matrix(torch,result,args.out)
        result['complete']=True
    except BaseException as error:
        result['error']={'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc()}
    finally:
        try:
            after,after_prior=sources_and_prerequisites();result['source_sha256_after']=after
            check(result,'all_sources_inputs_unchanged',after==source and after_prior==prerequisites)
            check(result,'metadata_unchanged',sha(args.metadata)==args.metadata_sha256)
        except BaseException:result['finalization_error']=traceback.format_exc()
        result['actual_counts']=count_all(result)
        result['finished_utc']=old.utc()
        result['failed_checks']=[row['name'] for row in result['checks'] if not row['passed']]
        result['all_passed']=result['complete'] and not result['failed_checks'] and 'error' not in result and 'finalization_error' not in result
        # Non-gating full-scene diagnostics are deliberately excluded above.
        write(args.out/'result.json',result)
        if dll is not None:dll.close()
    print(json.dumps({'result':str(args.out/'result.json'),'sha256':sha(args.out/'result.json'),
                      'complete':result['complete'],'all_passed':result['all_passed'],'actual_counts':result['actual_counts']}))
    return 0 if result['all_passed'] else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','run'))
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--run-out',type=Path)
    parser.add_argument('--metadata',type=Path);parser.add_argument('--metadata-sha256');parser.add_argument('--gpu',type=int)
    args=parser.parse_args()
    require(Path(sys.executable).resolve()==old.PYTHON.resolve() and Path.cwd().resolve()==ROOT,'Registered interpreter/cwd required')
    args.out=args.out.resolve()
    require(args.out.parent==ROOT/'reports' and not args.out.exists(),'Fresh direct reports output directory required')
    if args.action=='prepare':
        require(args.metadata is None and args.metadata_sha256 is None and args.gpu is None,'prepare cannot execute GPU')
        prepare(args);return 0
    require(args.run_out is None,'run output is already frozen')
    return run(args)


if __name__=='__main__':
    raise SystemExit(main())
