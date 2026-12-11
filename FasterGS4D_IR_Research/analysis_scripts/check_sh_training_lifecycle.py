"""Two separately launched 1002-update SH integration engineering arms.

No quality evaluation. prepare binds text/bytes and passed bridge receipts;
run executes one frozen cold-start arm, with one real recovery after update
1000 and exactly two additional terminal forwards on training row zero.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import gc
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=Path(__file__).resolve()
PLAN=ROOT/'reports/CONDITIONAL_SH_TRAINING_INTEGRATION_PLAN.md'
PLAN_SHA='d816c17f5f3fb95eeeaac9cb50e10ec8bb6e55d9e1dc669b822063241c60d079'
CLARIFICATION=ROOT/'reports/CONDITIONAL_SH_LIFECYCLE_MORTON_CLARIFICATION.md'
CLARIFICATION_SHA='d123f8e7e150e230f85e77ff7913d4e0f2f585e80427b49f6d5a4663e70f06b4'
BASE_CONFIG=ROOT/'configs/val_ir_s0.yaml'
INSTALL=ROOT/'prototypes/sh_training_integration/manifest.json'
BRIDGE=ROOT/'analysis_scripts/check_sh_training_bridge.py'
STATE_HELPER=ROOT/'deployment/check_moment_training.py'
LOOP_HELPER=ROOT/'deployment/moment_training_checks_gpu.py'
PREFIX=ROOT.parent/'FasterGS4D_IR/.conda/nerficg'
NATIVE=PREFIX/'Lib/site-packages/FasterGS4DCudaBackend/_C.cp311-win_amd64.pyd'
NATIVE_SHA='a6f3241896769cee804dcdcac7b87c08a7cd75f1e2410fd389e28ef8263ff042'
MODES=('raw_bridge','conditional')
BRIDGE_RESULT_SHA={'cpu':'94f789138f486a26c438a9a8858ab73956ee0b9fbf04b277e92de0fb0662f943',
                   'gpu':'28631925c993b2e36b67ede0b5c149035a01450458b0698835d8037b541da465'}
CONTRACT={'modes':list(MODES),'seed':0,'initial_points':14316,'updates_per_arm':1002,
          'training_iterations':[0,1001],'recovery_after_updates':1000,'batch_size':4,
          'rgb_per_update':4,'ir_per_update':1,'phase_order':['rgb','ir','rgb','rgb','rgb'],
          'rgb_coefficient':.25,'ir_coefficient':.1,'thermal_batch_mode':'first',
          'training_forwards_per_arm':5010,'training_backwards_per_arm':5010,
          'terminal_forwards_per_arm':2,'terminal_backwards_per_arm':0,'terminal_train_row':0,
          'total_forwards_per_arm':5012,'total_backwards_per_arm':5010,
          'two_arm_training_forwards':10020,'two_arm_training_backwards':10020,
          'two_arm_additional_terminal_forwards':4,'extra_native_calls':0,
          'density_iterations':[600,700,800,900,1000],'SH_increase_iteration':1000,
          'extra_opacity_callback':500,'actual_opacity_resets':[], 'actual_Morton_events':[0],
          'scope':'engineering callback loop; no BaseTrainer.run host-loop or future CUDA bitwise replay claim'}


def require(condition,message):
    if not bool(condition):raise ValueError(message)


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module


def check_files(bindings):
    for path,expected in bindings.items():require(sha(path)==expected,'Bound bytes changed: '+path)


def source_bindings():
    require(sha(PLAN)==PLAN_SHA and sha(NATIVE)==NATIVE_SHA,'Frozen plan/native differs')
    require(sha(CLARIFICATION)==CLARIFICATION_SHA,'Frozen pre-execution Morton clarification differs')
    manifest=read(INSTALL)
    for item in manifest['files']:
        require(sha(item['source'])==sha(item['target'])==item['sha256'],'Installed staged source differs')
    paths=[SCRIPT,PLAN,CLARIFICATION,INSTALL,BASE_CONFIG,BRIDGE,STATE_HELPER,LOOP_HELPER,NATIVE]
    paths += [Path(item['source']) for item in manifest['files']]
    paths += sorted((ROOT/'src').rglob('*.py'))
    return {str(p.resolve()):sha(p) for p in paths}


def check_process(process,phase,directory,cpu_directory=None):
    command=process.get('command',[])
    require(process.get('actual_exit_code')==0 and bool(process.get('cwd')) and Path(process['cwd']).resolve()==ROOT
            and process.get('started_utc') and process.get('finished_utc'),'Invalid actual bridge process')
    require(len(command)>=4 and Path(command[0]).resolve()==(PREFIX/'python.exe').resolve()
            and command[1:3]==['-B','-u'] and Path(command[3]).resolve()==BRIDGE,'Bridge process entry differs')
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--phase',required=True);parser.add_argument('--plan-sha256',required=True)
    parser.add_argument('--out',type=Path,required=True)
    if phase=='gpu':
        parser.add_argument('--gpu',type=int,required=True)
        parser.add_argument('--cpu-result',type=Path,required=True)
        parser.add_argument('--cpu-process',type=Path,required=True)
        parser.add_argument('--cpu-result-sha256',required=True)
    require(len(command)==(10 if phase=='cpu' else 18),'Unexpected bridge command arguments')
    args=parser.parse_args(command[4:])
    require(args.phase==phase and args.plan_sha256==PLAN_SHA and args.out.resolve()==directory,'Bridge command identity differs')
    if phase=='gpu':
        require(args.gpu==0 and args.cpu_result.resolve()==cpu_directory/'result.json'
                and args.cpu_process.resolve()==cpu_directory/'process.json'
                and args.cpu_result_sha256==sha(args.cpu_result),'GPU bridge CPU prerequisite command differs')


def bridge_bindings(cpu_directory,gpu_directory):
    bindings={}
    for phase,directory in (('cpu',cpu_directory),('gpu',gpu_directory)):
        require(sha(directory/'result.json')==BRIDGE_RESULT_SHA[phase],'Not the frozen passed A-stage receipt')
        result,process=read(directory/'result.json'),read(directory/'process.json')
        require(result['schema']=='sh_training_bridge.v1' and result['phase']==phase
                and result['complete'] and result['all_passed'] and result['inputs_unchanged']
                and result['rng_unchanged'],'Bridge prerequisite incomplete')
        require(result['checks'] and all(c['passed'] for c in result['checks']),'Bridge assertion failed')
        require(result['source_sha256_before']==result['source_sha256_after'],'Bridge source mutation')
        check_files(result['source_sha256_before']);bindings.update(result['source_sha256_before'])
        check_process(process,phase,directory,cpu_directory)
        if phase=='gpu':
            require(result['forward_count']==9 and result['backward_count']==9
                    and result['optimizer_step_count']==9,'Wrong synthetic bridge call count')
            require(Path(result['cpu_result_path']).resolve()==cpu_directory/'result.json'
                    and Path(result['cpu_process_path']).resolve()==cpu_directory/'process.json'
                    and result['cpu_result_sha256']==sha(cpu_directory/'result.json')
                    and result['cpu_process_sha256']==sha(cpu_directory/'process.json'),'Bridge prerequisite receipt differs')
        for artifact in result.get('artifacts',[]):
            path=Path(artifact['path']).resolve()
            require(path.is_relative_to(directory) and path.stat().st_size==artifact['bytes']
                    and sha(path)==artifact['sha256'],'Bridge artifact changed')
            bindings[str(path)]=artifact['sha256']
        for path in (directory/'result.json',directory/'process.json'):bindings[str(path)]=sha(path)
    return bindings


def config_for(base,mode):
    value=copy.deepcopy(base)
    value['RENDERER']['RGB_SH_MODE']=mode
    value['TRAINING']['MODEL_NAME']='engineering_sh_lifecycle_'+mode+'_ir_s0'
    value['TRAINING']['NUM_ITERATIONS']=1002
    return value


def build_metadata(out,cpu_directory,gpu_directory,*,create):
    import yaml
    require('torch' not in sys.modules,'Preparation must not import Torch')
    bindings={**source_bindings(),**bridge_bindings(cpu_directory,gpu_directory)}
    base=yaml.safe_load(BASE_CONFIG.read_text(encoding='utf-8'))
    require(base['GLOBAL']['RANDOM_SEED']==0 and base['TRAINING']['NUM_ITERATIONS']==30000
            and base['TRAINING']['BATCH_SIZE']==4 and base['TRAINING']['THERMAL_WEIGHT']==.1
            and not base['TRAINING']['RUN_VALIDATION'],'Wrong base configuration')
    data_root=Path(base['DATASET']['PATH']).resolve();thermal_root=Path(base['TRAINING']['THERMAL_ROOT']).resolve()
    manifest_path=data_root/'alignment.json';manifest=read(manifest_path)
    require((len(manifest['train']),len(manifest['test']),manifest['width'],manifest['height'])==(644,92,320,240),
            'Wrong fixed training manifest')
    images={}
    for frame in manifest['train']:
        for path in (data_root/'rgb'/frame['rgb'],thermal_root/frame['thermal']):images[str(path.resolve())]=sha(path)
    require(len(images)==1288,'Training RGB/IR path set differs')
    bindings.update(images)
    for path in (manifest_path,data_root/'points3d.ply'):bindings[str(path)]=sha(path)
    configs={}
    if create:(out/'configs').mkdir(exist_ok=False)
    for mode in MODES:
        path=out/'configs'/(mode+'.yaml');text=yaml.safe_dump(config_for(base,mode),sort_keys=False)
        if create:
            with path.open('x',encoding='utf-8',newline='\n') as stream:stream.write(text)
        require(path.read_text(encoding='utf-8')==text,'Engineering configuration changed beyond allowed fields')
        configs[mode]={'path':str(path),'sha256':sha(path),'value':config_for(base,mode)}
        bindings[str(path)]=sha(path)
    return {'schema':'sh_training_lifecycle.metadata.v1','contract':CONTRACT,'plan_sha256':PLAN_SHA,
            'preparation_directory':str(out),'bridge_cpu_directory':str(cpu_directory),
            'bridge_gpu_directory':str(gpu_directory),'configs':configs,'bound_sha256':bindings,
            'input_image_sha256':images,'manifest_path':str(manifest_path),'data_root':str(data_root),
            'thermal_root':str(thermal_root),'runtime_root':str(ROOT/'.runtime/sh_training_lifecycle'/out.name),
            'scope':'Cold-start integration only; all checkpoint artifacts are engineering states, not quality candidates'}


def rng_state():
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state_all()}


def loaded_backends():
    result={}
    for name,module in sorted(sys.modules.items()):
        if not any(key in name.lower() for key in ('fastergs','ssim','morton','knn')):continue
        filename=getattr(module,'__file__',None)
        if isinstance(filename,(str,Path)) and Path(filename).suffix.lower()=='.pyd':
            path=Path(filename).resolve();result[name]={'path':str(path),'sha256':sha(path)}
    return result


def check_mode(renderer,expected):
    require(Framework.config.RENDERER.RGB_SH_MODE==expected,'Frozen runtime configuration mode mismatch')
    require('RGB_SH_MODE' in vars(renderer),'Candidate renderer lacks an explicit saved mode')
    require(renderer.RGB_SH_MODE==expected and renderer._rgb_sh_mode()==expected,'Renderer/config mode mismatch')


def state_signature(trainer):
    g=trainer.model.gaussians;s=trainer.train_sampler
    require(s.img_samplers is None,'Unexpected image sampler state')
    payload={'model':trainer.model.state_dict(),'optimizer':C.optimizer_snapshot(g.optimizer),
             'density':g._densification_info,'sampler':{'mode':s.mode,'id_sampler':vars(s.id_sampler)},
             'SH':[g.active_sh_degree,g.active_sh_bases,g.max_sh_degree],
             'mode':vars(trainer.renderer).get('RGB_SH_MODE'),'iteration':trainer.model.num_iterations_trained,
             'training':[trainer.training,trainer.model.training,trainer.loss.training],
             'thermal_targets':trainer.thermal_targets,'loss_state':trainer.loss.state_dict(),
             'loss_accumulators':{item.name:{key:getattr(item,key) for key in ('_running_sum','_num_iters')}
                                  for item in trainer.loss.loss_metrics+trainer.loss.quality_metrics},
             'LR_policy':vars(g.lr_spatial_means_scheduler),
             'training_extent':g.training_cameras_extent,'percent_dense':g.percent_dense}
    return {name:H.digest(value) for name,value in payload.items()}


def aliases_and_steps(trainer,expected_step):
    g=trainer.model.gaussians
    require(trainer.renderer.model is trainer.model and C.identities(g),'Model/renderer/optimizer aliases differ')
    require({id(p) for p in trainer.model.parameters()}=={id(x['params'][0]) for x in g.optimizer.param_groups},
            'Optimizer/model parameter set differs')
    require(C.no_hooks(g.optimizer),'Persistent parameter hooks found')
    steps={group['name']:g.optimizer.state.get(group['params'][0],{}).get('step') for group in g.optimizer.param_groups}
    require(all(type(step) is int and step==expected_step for step in steps.values()),'Native Adam integer clocks differ')
    return steps


def finite_state(trainer):
    g=trainer.model.gaussians
    require(all(torch.isfinite(p).all() for p in trainer.model.parameters()),'Nonfinite model parameter')
    require(all(torch.isfinite(value).all() for state in g.optimizer.state.values()
                for value in state.values() if torch.is_tensor(value)),'Nonfinite Adam state')


class Observer:
    """Temporary class/module wrappers; never stored on a serialized trainer."""
    def __init__(self,trainer,mode,result):
        self.trainer,self.mode,self.result=trainer,mode,result
        self.iteration=None;self.entry=None;self.last_render=None;self.active_render=None
        self.terminal=False;self.pending_ir=None

    def begin(self,iteration):
        self.iteration=iteration;self.pending_ir=None
        self.entry={'iteration':iteration,'renders':[],'thermal_observations':[],
                    'native_forwards':0,'native_backwards':0,'optimizer_steps':0}
        self.result['steps'].append(self.entry)

    def finish(self,called):
        e=self.entry;g=self.trainer.model.gaussians
        require([r['phase'] for r in e['renders']]==CONTRACT['phase_order'],'Wrong actual RGB/IR order')
        require(e['renders'][1]['train_row']==e['renders'][0]['train_row'],'IR did not use first RGB view')
        require(all(r['density_enabled']==(r['phase']=='rgb') and r['native_backwards']==1 for r in e['renders']),
                'Wrong training density/backward routing')
        require(e['native_forwards']==e['native_backwards']==5 and e['optimizer_steps']==1,'Wrong actual call count')
        require([x['slot'] for x in e['thermal_observations']]==[0,1,2,3]
                and [x['observation'] for x in e['thermal_observations']]==[[0,1.],None,None,None],
                'Thermal schedule differs')
        e.update(callbacks=called,N=len(g.spatial_means),active_bases=g.active_sh_bases,
                 group_steps_after=aliases_and_steps(self.trainer,self.iteration+1),
                 learning_rates={group['name']:float(group['lr']) for group in g.optimizer.param_groups})
        require(e['learning_rates']['spatial_means']==g.lr_spatial_means_scheduler(self.iteration+1),
                'Original spatial LR schedule differs')
        require(all(p.grad is None for p in self.trainer.model.parameters()),'Iteration did not clear gradients')
        require(g.active_sh_bases==(1 if self.iteration<1000 else 4),'Natural SH schedule differs')
        if self.iteration>=1000:
            require(all(r['rgb_route']['active_input']==4 for r in e['renders'] if r['phase']=='rgb'),
                    'Higher-order RGB path not called after SH increase')
            finite_state(self.trainer)

    @contextmanager
    def installed(self):
        RM=importlib.import_module('Methods.FasterGS4D.Renderer')
        TB=importlib.import_module('Methods.FasterGS4D.ThermalBatch')
        native=importlib.import_module('FasterGS4DCudaBackend._C')
        renderer_class=type(self.trainer.renderer);optimizer_class=type(self.trainer.model.gaussians.optimizer)
        gaussians_class=type(self.trainer.model.gaussians)
        saved=[]
        def patch(owner,name,replacement):saved.append((owner,name,getattr(owner,name)));setattr(owner,name,replacement)
        old_render,old_infer=renderer_class.render_image_training,renderer_class.render_image_inference
        old_route,old_observation=RM.prepare_rgb_sh,TB.observation
        old_step,old_forward,old_backward=optimizer_class.step,native.forward,native.backward
        old_density,old_reset,old_morton=gaussians_class.adaptive_density_control,gaussians_class.reset_opacities,gaussians_class.apply_morton_ordering

        def rendered(renderer,view,update_densification_info,bg_color,thermal=False):
            require(renderer is self.trainer.renderer,'Unexpected renderer instance');check_mode(renderer,self.mode)
            phase='ir' if thermal else 'rgb'
            coefficient=(.1*self.pending_ir[1]) if thermal and self.pending_ir is not None else (None if self.terminal else .25)
            event={'phase':phase,'train_row':int(view.frame_idx),'density_enabled':bool(update_densification_info),
                   'coefficient':coefficient,'native_backwards':0}
            require(not thermal or self.pending_ir==[0,1.],'Unexpected IR call')
            (self.result['terminal_renders'] if self.terminal else self.entry['renders']).append(event)
            self.last_render=self.active_render=event
            try:return old_render(renderer,view,update_densification_info,bg_color,thermal=thermal)
            finally:self.active_render=None

        def inferred(renderer,view,to_chw=False):
            require(self.terminal and int(view.frame_idx)==0,'Unexpected inference call');check_mode(renderer,self.mode)
            event={'phase':'inference','train_row':0,'density_enabled':False,'coefficient':None,'native_backwards':0}
            self.result['terminal_renders'].append(event);self.last_render=self.active_render=event
            try:return old_infer(renderer,view,to_chw=to_chw)
            finally:self.active_render=None

        def routed(*args,**kwargs):
            require(not kwargs and self.active_render is not None and self.active_render['phase']!='ir','Unexpected RGB helper call')
            require(args[-1]==self.mode,'RGB helper received wrong mode')
            output=old_route(*args)
            active=args[-2]
            if active==1:
                require(output[0] is args[6] and output[1] is args[7] and output[2]==1,'SH0 tensor identity path changed')
            else:require(output[1].shape==(len(args[0]),0,3) and output[2]==1,'High-order bridge output differs')
            self.active_render['rgb_route']={'mode':args[-1],'active_input':active,'active_native':output[2],
                                            'SH0_identity':active==1,'rest_shape':list(output[1].shape)}
            return output

        def observed(mode,batch_size,rgb_slot):
            value=old_observation(mode,batch_size,rgb_slot)
            require(mode=='first' and batch_size==4,'Thermal observation configuration changed')
            self.pending_ir=list(value) if value is not None else None
            self.entry['thermal_observations'].append({'slot':rgb_slot,'observation':self.pending_ir})
            return value

        def forward(*args):
            require(self.active_render is not None,'Unregistered native forward')
            self.result['native_forward_attempts']+=1
            output=old_forward(*args);self.result['native_forwards']+=1
            require(torch.isfinite(output[0]).all() and output[0].shape==(3,240,320),'Nonfinite/malformed native image')
            if not self.terminal:self.entry['native_forwards']+=1
            return output

        def backward(*args):
            require(not self.terminal and self.last_render is not None,'Unregistered native backward')
            self.result['native_backward_attempts']+=1
            value=old_backward(*args);self.result['native_backwards']+=1
            self.entry['native_backwards']+=1;self.last_render['native_backwards']+=1
            return value

        def step(optimizer):
            require(optimizer is self.trainer.model.gaussians.optimizer,'Unexpected optimizer')
            require(self.trainer.BATCH_SIZE==4 and self.trainer.THERMAL_WEIGHT==.1,'Live loss coefficients changed')
            g=self.trainer.model.gaussians;rest=g._sh_coefficients_rest
            require(C.identities(g) and all(p.grad is not None and torch.isfinite(p.grad).all()
                    for group in optimizer.param_groups for p in group['params']),'Missing/nonfinite optimizer gradient or alias')
            zero=bool(torch.count_nonzero(rest.grad)==0)
            before=optimizer.state.get(rest,{}).get('step',0)
            require(type(before) is int and before==self.iteration,'SHrest warmup clock differs before update')
            if self.iteration<1000:require(zero,'SH0 rest gradient is not a complete zero tensor')
            old_step(optimizer);self.entry['optimizer_steps']+=1;self.result['optimizer_updates']+=1
            state=optimizer.state[rest]
            require(type(state['step']) is int and state['step']==self.iteration+1,'SHrest Adam clock differs after update')
            if self.iteration<1000:
                require(torch.count_nonzero(state['exp_avg'])==0 and torch.count_nonzero(state['exp_avg_sq'])==0,
                        'SH0 rest Adam moments are nonzero')
            self.entry['SHrest']={'gradient_is_none':False,'gradient_zero':zero,'step_before':before,'step_after':state['step'],
                                  'moments_zero':bool(torch.count_nonzero(state['exp_avg'])==0 and torch.count_nonzero(state['exp_avg_sq'])==0)}

        def density(gaussians,*args,**kwargs):
            before=len(gaussians.spatial_means);value=old_density(gaussians,*args,**kwargs)
            self.result['density_events'].append({'iteration':self.iteration,'N_before':before,'N_after':len(gaussians.spatial_means)})
            return value

        def reset(gaussians,*args,**kwargs):
            self.result['actual_opacity_resets'].append(self.iteration)
            return old_reset(gaussians,*args,**kwargs)

        def morton(gaussians,*args,**kwargs):
            self.result['actual_morton_events'].append(self.iteration)
            return old_morton(gaussians,*args,**kwargs)

        patch(renderer_class,'render_image_training',rendered);patch(renderer_class,'render_image_inference',inferred)
        patch(RM,'prepare_rgb_sh',routed);patch(TB,'observation',observed);patch(optimizer_class,'step',step)
        patch(native,'forward',forward);patch(native,'backward',backward)
        patch(gaussians_class,'adaptive_density_control',density);patch(gaussians_class,'reset_opacities',reset)
        patch(gaussians_class,'apply_morton_ordering',morton)
        try:yield self
        finally:
            for owner,name,original in reversed(saved):setattr(owner,name,original)
            require(all(getattr(owner,name) is original for owner,name,original in saved),'Observation wrapper was not removed')


def recover(trainer,dataset,recovery,path,mode,result):
    """No observation wrapper is installed while saving/loading object graphs."""
    check_mode(trainer.renderer,mode);aliases_and_steps(trainer,1000)
    require(trainer.model.gaussians.active_sh_bases==1,'Recovery boundary is not SH0')
    before=state_signature(trainer);rng_before=H.digest(rng_state())
    bundle=recovery.snapshot(trainer);recovery.atomic_torch_save(bundle,path)
    restored_bundle=torch.load(path,weights_only=False)
    restored=recovery.prepare_restored_trainer(restored_bundle)
    require(restored_bundle['config_sha256']==sha(Framework.config.path),'Restored config identity differs')
    check_mode(restored.renderer,mode);aliases_and_steps(restored,1000)
    require(state_signature(restored)==before,'Complete state changed in real recovery')

    def next_probe(t):
        saved=copy.deepcopy(t.train_sampler)
        recovery.restore_rng(bundle)
        try:
            return {'views':[int(t.train_sampler.get(dataset)['view'].frame_idx) for _ in range(4)],
                    'python':random.random(),'numpy':np.random.rand(5),'torch':torch.rand(5,device='cpu'),
                    'cuda':torch.rand(3,device='cuda')}
        finally:t.train_sampler=saved
    left,right=next_probe(trainer),next_probe(restored)
    require(C.tree_equal(left,right),'Next four samples/RNG do not match after recovery')
    recovery.restore_rng(bundle)
    require(H.digest(rng_state())==rng_before and state_signature(trainer)==state_signature(restored)==before,
            'Recovery inspection failed to restore original state/RNG')
    invalid=copy.copy(restored.renderer);invalid.RGB_SH_MODE=MODES[1] if mode==MODES[0] else MODES[0]
    errors={}
    try:check_mode(invalid,mode)
    except ValueError as caught:errors['wrong_mode']=str(caught)
    else:raise ValueError('Wrong saved mode accepted')
    del invalid.RGB_SH_MODE
    require(invalid._rgb_sh_mode()=='native','Legacy absent field does not default to native')
    try:check_mode(invalid,mode)
    except ValueError as caught:errors['candidate_missing_mode']=str(caught)
    else:raise ValueError('Candidate silently fell back to native')
    result['recovery']={'complete':True,'state_signature_before':before,'state_signature_after':state_signature(restored),
        'rng_sha256_before_after':rng_before,'next_four_rows':left['views'],'next_rng_probe':H.fingerprint(left),
        'aliases_and_integer_steps':True,'mode_rejections':errors,'observer_wrappers_removed_before_pickle':True,
        'path':str(path),'sha256':sha(path),'bytes':path.stat().st_size,
        'continued_trainer':'actual deserialized trainer; no claim of future CUDA bitwise replay'}
    return restored


def run_arm(args,metadata,result,out):
    global C,H,torch,np,Framework
    C=load_module('sh_lifecycle_state_tools',STATE_HELPER);C.cpu_runtime();torch,np=C.torch,C.np
    H=load_module('sh_lifecycle_loop_tools',LOOP_HELPER);H.C,H.torch,H.np=C,torch,np
    sys.path.insert(0,str(ROOT/'src'))
    Framework=importlib.import_module('Framework')
    from Implementations import Datasets,Methods
    config=metadata['configs'][args.mode]
    runtime=Path(metadata['runtime_root'])/args.mode;runtime.mkdir(parents=True,exist_ok=False)
    Framework.setup(config_path=Path(config['path']),require_custom_config=True)
    torch.cuda.reset_peak_memory_stats(0)
    result['memory_scope']='Peaks since Framework.setup; includes initialization, all train prefetch, recovery copies and engineering state checks'
    Framework.Directories.OUTPUT_DIR=runtime/'models'
    loaded={};result.update(loaded_training_image_sha256=loaded,runtime_directory=str(runtime),steps=[],
        terminal_renders=[],density_events=[],actual_opacity_resets=[],actual_morton_events=[],
        native_forwards=0,native_backwards=0,native_forward_attempts=0,native_backward_attempts=0,optimizer_updates=0)
    manifest=read(metadata['manifest_path'])
    with H.image_boundary(manifest,Path(metadata['data_root']),Path(metadata['thermal_root']),loaded):
        dataset=Datasets.get_dataset(Framework.config.GLOBAL.DATASET_TYPE,Framework.config.DATASET.PATH)
        require(dataset.point_cloud.n_points==14316,'Cold-start PLY was changed/subsampled')
        trainer=Methods.get_training_instance(Framework.config.GLOBAL.METHOD_TYPE)
        from Methods.FasterGS4D import Recovery as recovery
        from Methods.FasterGS4D.FasterGS4DCudaBackend import FusedAdam
        native=importlib.import_module('FasterGS4DCudaBackend._C')
        require(Path(native.__file__).resolve()==NATIVE and sha(native.__file__)==NATIVE_SHA,'Loaded native binary differs')
        result['loaded_backend_sha256_before']=loaded_backends()
        check_mode(trainer.renderer,args.mode)
        require(not trainer.loss.activate_logging and trainer.NUM_ITERATIONS==1002 and trainer.BATCH_SIZE==4
                and trainer.THERMAL_WEIGHT==.1 and trainer.THERMAL_BATCH_MODE=='first'
                and not trainer.THERMAL_DYNAMIC and not trainer.THERMAL_PROJECT,'Training contract differs')
        result['loss_weights']={item.name:float(item.weight) for item in trainer.loss.loss_metrics}
        require(result['loss_weights']=={'L1_Color':.8,'DSSIM_Color':.2},'Original RGB loss weights differ')
        require(trainer.MOMENT_MODE=='native' and trainer.DENSIFICATION_SHAPE_MODE=='raw'
                and not trainer.DENSIFICATION_SHAPE_AUDIT and trainer.CAPACITY_MODE=='none'
                and trainer.GUIDANCE_MODE=='none','An old experimental mechanism was enabled')
        result['pretraining_callbacks']=[]
        for callback in trainer._gather_callbacks(-1):
            if callback.__name__=='_prepare_dataset':
                require(trainer.DATA.PRELOADING_LEVEL==2 and trainer.DATA.FIELDS==['rgb']
                        and not trainer.DATA.PRECOMPUTE_RAYS,'Unexpected preloading contract')
                for view in dataset.train():view._rgb.prefetch(True)
                result['preloading_execution']='same train RGB VRAM prefetch, sequential under pixel boundary; no multiprocessing'
            else:callback(trainer,0,dataset)
            result['pretraining_callbacks'].append(callback.__name__)
        require(isinstance(trainer.model.gaussians.optimizer,FusedAdam) and C.identities(trainer.model.gaussians),
                'Not the original native optimizer/aliases')
        require(len(trainer.model.gaussians.spatial_means)==14316 and trainer.model.gaussians.active_sh_bases==1,
                'Wrong true cold-start state')
        require(trainer.model.gaussians.lr_spatial_means_scheduler.max_steps==30000,'LR horizon was shortened')
        result['initial_state_signature']=state_signature(trainer)
        result['initial_rng_sha256']=H.digest(rng_state())
        events=[]
        with (out/'steps.jsonl').open('x',encoding='utf-8') as steps_log:
            for first,stop in ((0,1000),(1000,1002)):
                observer=Observer(trainer,args.mode,result)
                with observer.installed():
                    for iteration in range(first,stop):
                        observer.begin(iteration)
                        called=H.execute_iteration(trainer,dataset,iteration,events)
                        observer.finish(called)
                        steps_log.write(json.dumps(observer.entry,allow_nan=False)+'\n');steps_log.flush()
                        if iteration%100==0 or iteration in (999,1000,1001):
                            print(f'{args.mode} actual iteration {iteration}; N={len(trainer.model.gaussians.spatial_means)}',flush=True)
                if stop==1000:
                    trainer=recover(trainer,dataset,recovery,runtime/'recovery_before_SH4.resume',args.mode,result)
                    gc.collect();torch.cuda.empty_cache()
        require([e['iteration'] for e in result['density_events']]==CONTRACT['density_iterations'],'Wrong actual density events')
        require(result['actual_opacity_resets']==[] and result['actual_morton_events']==[0],'Unexpected actual reset/Morton')
        require('morton_ordering' in result['steps'][0]['callbacks'],'Natural iteration-0 Morton callback missing')
        require('reset_opacities_extra' in result['steps'][500]['callbacks'],'500 callback was not reached')
        require('increase_sh_degree' in result['steps'][1000]['callbacks'],'1000 SH callback was not reached')
        result['extra_reset_500']={'callback_executed':True,'actual_reset':False,'reason':'fixed black background'}
        result['helper_callback_events']=events
        finite_state(trainer);aliases_and_steps(trainer,1002);check_mode(trainer.renderer,args.mode)
        require(all(item._num_iters==[0,0] for item in trainer.loss.quality_metrics),'A quality metric was evaluated')
        # All observation closures are removed before the real terminal dispatch serializes anything.
        save_before=state_signature(trainer);save_rng=H.digest(rng_state())
        trainer.save_recovery()
        require(state_signature(trainer)==save_before and H.digest(rng_state())==save_rng,'Final recovery save changed live state/RNG')
        result['terminal_save_state_signature_before_after']=save_before
        result['terminal_save_rng_sha256_before_after']=save_rng
        terminal_path=trainer.checkpoint_directory/'recovery_00001002.resume'
        require(terminal_path.is_file(),'Actual final save_recovery dispatch did not save')
        result['terminal_recovery']={'path':str(terminal_path),'sha256':sha(terminal_path),'bytes':terminal_path.stat().st_size}
        before=state_signature(trainer);rng_before=H.digest(rng_state())
        observer=Observer(trainer,args.mode,result);observer.terminal=True
        view=dataset.train().data['train'][0]
        with observer.installed(),torch.no_grad():
            image,density=trainer.renderer.render_image_training(view,False,view.camera.background_color)
            require(torch.isfinite(image).all() and density.numel()==0,'Terminal training interface invalid')
            output=trainer.renderer.render_image_inference(view,to_chw=True)
            require(output['rgb'].shape==(3,240,320) and torch.isfinite(output['rgb']).all(),'Terminal inference invalid')
        require(state_signature(trainer)==before and H.digest(rng_state())==rng_before,'Terminal rendering changed training state/RNG')
        result['terminal_render_state_signature']=before;result['terminal_render_rng_sha256']=rng_before
        require(result['native_forwards']==5012 and result['native_backwards']==5010
                and result['optimizer_updates']==1002,'Native calls/updates differ from frozen contract')
        result['observed_training_calls']={'rgb':4008,'ir':1002,'forward':5010,'backward':5010}
        result['terminal_training_state_unchanged']=True
        before_count=len(trainer.model.gaussians.spatial_means)
        trainer.finalize(1002,dataset)
        result['finalize']={'executed':True,'N_before':before_count,'N_after':len(trainer.model.gaussians.spatial_means),
                            'optimizer_removed':trainer.model.gaussians.optimizer is None,
                            'original_training_cleanup_includes_prune_and_Morton':True,
                            'not_a_scheduled_iteration_5000_Morton_event':True}
        result['actual_model_output_directory']=str(trainer.output_directory)
    require(loaded==metadata['input_image_sha256'],'Training image boundary did not cover exactly the frozen train pairs')
    result['all_loaded_training_images_unchanged']=all(sha(path)==value for path,value in loaded.items())
    require(result['all_loaded_training_images_unchanged'],'Loaded training image bytes changed')


def main():
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest='command',required=True)
    prepare=commands.add_parser('prepare');prepare.add_argument('--bridge-cpu',type=Path,required=True)
    prepare.add_argument('--bridge-gpu',type=Path,required=True)
    run=commands.add_parser('run');run.add_argument('--metadata',type=Path,required=True)
    run.add_argument('--metadata-sha256',required=True);run.add_argument('--mode',choices=MODES,required=True)
    run.add_argument('--gpu',type=int,required=True)
    for sub in (prepare,run):sub.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();require(Path.cwd().resolve()==ROOT,'Run from repository root')
    if args.command=='run':require(args.gpu==0 and Path(sys.prefix).resolve()==PREFIX,'Explicit frozen GPU/environment required')
    out=args.out.resolve();require(out.is_relative_to(ROOT/'reports') and out!=ROOT/'reports','Output outside reports')
    out.mkdir(exist_ok=False)
    result={'schema':'sh_training_lifecycle.'+args.command+'.v1','complete':False,'all_passed':False,
            'contract':CONTRACT,'quality_evaluated':False,'validation_or_test_pixels_read':False,
            'started_utc':datetime.now(timezone.utc).isoformat()}
    metadata=error=None;start=time.monotonic()
    try:
        result['source_sha256_before']=source_bindings()
        if args.command=='prepare':
            metadata=build_metadata(out,args.bridge_cpu.resolve(),args.bridge_gpu.resolve(),create=True)
            require(metadata==build_metadata(out,args.bridge_cpu.resolve(),args.bridge_gpu.resolve(),create=False),'Prepare binding changed')
            write(out/'metadata.json',metadata);result['metadata_sha256']=sha(out/'metadata.json')
        else:
            require(sha(args.metadata)==args.metadata_sha256,'Metadata SHA mismatch');metadata=read(args.metadata)
            require(metadata==build_metadata(Path(metadata['preparation_directory']),Path(metadata['bridge_cpu_directory']),
                    Path(metadata['bridge_gpu_directory']),create=False),'Frozen metadata/config differs')
            result.update(mode=args.mode,metadata_path=str(args.metadata.resolve()),metadata_sha256=args.metadata_sha256,
                          bound_sha256_before=metadata['bound_sha256'])
            run_arm(args,metadata,result,out)
        result['complete']=result['all_passed']=True
    except BaseException as caught:
        error=caught;result['error']={'type':type(caught).__name__,'message':str(caught),'traceback':traceback.format_exc()}
    finally:
        try:
            runtime_torch=sys.modules.get('torch')
            if runtime_torch is not None and runtime_torch.cuda.is_initialized():
                result['peak_allocated_bytes']=runtime_torch.cuda.max_memory_allocated(0)
                result['peak_reserved_bytes']=runtime_torch.cuda.max_memory_reserved(0)
            if 'loaded_backend_sha256_before' in result:
                result['loaded_backend_sha256_after']=loaded_backends()
                require(result['loaded_backend_sha256_before']==result['loaded_backend_sha256_after'],'Loaded backend set/bytes changed')
            result['source_sha256_after']=source_bindings()
            require(result.get('source_sha256_before')==result['source_sha256_after'],'Source changed during worker')
            if metadata is not None:
                check_files(metadata['bound_sha256']);result['bound_sha256_after']=metadata['bound_sha256']
                if args.command=='run':require(sha(args.metadata)==args.metadata_sha256,'Metadata changed during worker')
            result['inputs_unchanged']=True
        except BaseException as final_error:
            error=error or final_error;result['final_check_error']={'type':type(final_error).__name__,'message':str(final_error)}
        if error is not None:result['complete']=result['all_passed']=False
        result['elapsed_seconds']=time.monotonic()-start;write(out/'result.json',result)
    print(json.dumps({'complete':result['complete'],'mode':result.get('mode'),'result':str(out/'result.json')}),flush=True)
    if error is not None:raise RuntimeError('Lifecycle engineering failed; evidence preserved') from error


if __name__=='__main__':main()
