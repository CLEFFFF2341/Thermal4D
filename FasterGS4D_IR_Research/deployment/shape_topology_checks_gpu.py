"""Explicit GPU worker for phase10. Importing it does not initialize CUDA.

Calls real Trainer methods and Recovery. No training formula is copied here;
the raw topology reference is read from the pre-intervention Git commit.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from contextlib import contextmanager

ROOT=Path(__file__).resolve().parents[1]
ITERATIONS=601


def rng_state():
    return (random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state[0]);np.random.set_state(state[1])
    torch.set_rng_state(state[2].cpu());torch.cuda.set_rng_state_all([x.cpu() for x in state[3]])


def signature(trainer):
    g=trainer.model.gaussians;s=trainer.train_sampler.id_sampler
    return W.digest({'model':trainer.model.state_dict(),'optimizer':C.optimizer_snapshot(g.optimizer),
        'density':g._densification_info,'iteration':trainer.model.num_iterations_trained,
        'sh':[g.active_sh_degree,g.active_sh_bases],'sampler':[s.current_id,s.indices],
        'mode':trainer.DENSIFICATION_SHAPE_MODE,'audit':getattr(trainer,'shape_topology_audit',None)})


def isolated_gaussians(trainer,count=8):
    g=copy.deepcopy(trainer.model.gaussians)
    for state in g.optimizer.state.values():
        if torch.is_tensor(state.get('step')):state['step']=int(state['step'].item())
    keep=torch.arange(len(g.spatial_means),device='cuda')<count
    g.prune(~keep)
    C.require(C.identities(g),'Copied model/optimizer aliases differ')
    return g


def set_fixture(g):
    extent=g.training_cameras_extent
    with torch.no_grad():
        g._spatial_scales.fill_(float(np.log(.005*extent)))
        g._temporal_scales.fill_(float(np.log(.2)))
        g._left_isoclinic_rotations.zero_();g._right_isoclinic_rotations.zero_()
        g._left_isoclinic_rotations[:,0]=1;g._right_isoclinic_rotations[:,0]=1
        for index,radius in enumerate((.005,.02,.12,.2)):
            g._spatial_scales[index].fill_(float(np.log(radius*extent)))
        g._opacities.zero_();g._opacities[4]=-10;g._left_isoclinic_rotations[5].zero_()
        g.reset_densification_info();g._densification_info[0].fill_(1)
        g._densification_info[1,:4]=.0004


def raw_reference_check(trainer,shape):
    """Same S/RNG old body vs current raw including audit-on path."""
    import Methods.FasterGS4D.Model as model_module
    source=subprocess.check_output(['git','show',A.BASELINE_COMMIT+':src/Methods/FasterGS4D/Model.py'],cwd=ROOT,text=True)
    cls=next(x for x in ast.parse(source).body if isinstance(x,ast.ClassDef) and x.name=='Gaussians')
    method=copy.deepcopy(next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='adaptive_density_control'))
    method.decorator_list=[]
    scope=dict(vars(model_module));exec(compile(ast.Module(body=[method],type_ignores=[]),'<frozen-raw-reference>','exec'),scope)
    old=scope['adaptive_density_control']
    current=isolated_gaussians(trainer);set_fixture(current)
    reference=copy.deepcopy(current)
    for state in reference.optimizer.state.values():
        if torch.is_tensor(state.get('step')):state['step']=int(state['step'].item())
    initial=rng_state();before=signature(trainer)
    original=shape.conditional_radii
    def forbidden(*args,**kwargs):raise AssertionError('Raw path entered Q readout')
    try:
        shape.conditional_radii=forbidden
        with torch.no_grad():
            old(reference,.0002,.005,True)
            reference_rng=rng_state();restore_rng(initial)
            event={};current.adaptive_density_control(.0002,.005,True,shape_mode='raw',audit_event=event)
        C.require(C.tree_equal(C.optimizer_snapshot(current.optimizer),C.optimizer_snapshot(reference.optimizer)),
                  'Raw implementation changed parameters/m/v/steps/groups for same S/RNG')
        C.require(C.tree_equal(rng_state(),reference_rng),'Raw topology RNG consumption changed')
        C.require(C.tree_equal(current._densification_info,reference._densification_info),'Raw density state differs')
        C.require(C.identities(current) and C.identities(reference),'Raw parameter aliases differ')
    finally:
        shape.conditional_radii=original;restore_rng(initial)
        C.require(signature(trainer)==before,'Raw reference test changed actual trainer')
    return {'all_passed':True,'reference_git_commit':A.BASELINE_COMMIT,
        'reference_method_sha256':hashlib.sha256(ast.get_source_segment(source,next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='adaptive_density_control')).encode()).hexdigest(),
        'parameter_m_v_step_group_density_rng_bitwise':True,'raw_never_entered_Q':True,
        'audit_event':event,'scope':'Isolated copied 8-point fixture; old raw method, not independent stochastic rerender equivalence'}


def topology_check(trainer,dataset,trainer_class,shape):
    initial=rng_state();before=signature(trainer);g=isolated_gaussians(trainer);set_fixture(g)
    prior={x['name']:g.optimizer.state[x['params'][0]]['step'] for x in g.optimizer.param_groups}
    before_topology=C.optimizer_snapshot(g.optimizer)
    calls=[];original=shape.conditional_size_mask
    def inspect(gaussians,threshold,*,small):
        mask,info=original(gaussians,threshold,small=small)
        radii,degenerate,_=shape.conditional_radii(gaussians)
        valid=~degenerate
        # Comparison includes actual post-append float32 parameter rows.
        rows={k:getattr(gaussians,k)[valid].detach().cpu() for k in vars(A.geometry([[0]*4]))}
        expected=A.reference_radii(__import__('types').SimpleNamespace(**rows))
        errors=A.error_contract(radii[valid].cpu().numpy(),expected)
        calls.append({'small':small,'N':len(mask),'threshold':threshold,'selected':int(mask.sum()),'reference_error':errors})
        return mask,info
    try:
        shape.conditional_size_mask=inspect
        with torch.no_grad():
            event={'N_before':len(g.spatial_means)}
            g.adaptive_density_control(.0002,.005,True,shape_mode='conditional',audit_event=event)
            event['N_after']=len(g.spatial_means)
        C.require([c['N'] for c in calls]==[8,15] and [c['small'] for c in calls]==[True,False],
                  'Oversize criterion was not recomputed on actual appended children')
        C.require(event['clone_count']==1 and event['split_parent_count']==3 and event['split_child_count']==6,
                  'Conditional clone/split branch count differs')
        C.require(event['N_before']==8 and event['N_after_append']==15 and event['N_after']==8
                  and event['prune_counts']['union']==7 and len(g.spatial_means)==8,'Conditional prune union differs')
        C.require(event['prune_counts']['oversize']==4,'Post-append oversize parents/children differ')
        C.require(C.identities(g),'Conditional topology broke optimizer aliases')
        for group in g.optimizer.param_groups:
            parameter=group['params'][0];state=g.optimizer.state[parameter];saved=before_topology[group['name']]
            C.require(state['step']==prior[group['name']],'Topology reset group step')
            C.require(all(torch.count_nonzero(state[k][-5:]).item()==0 for k in ('exp_avg','exp_avg_sq')),'New child moments not zero')
            retained=torch.tensor([0,6,7],device='cuda')
            C.require(all(C.bits(state[k][:3],saved['state'][k][retained]) for k in ('exp_avg','exp_avg_sq')),'Retained parent moments changed')
            if group['name'] in ('sh_coefficients_0','sh_coefficients_rest','thermal_dc','opacities',
                                  'left_isoclinic_rotations','right_isoclinic_rotations'):
                parents=torch.tensor([0,6,7,0,1,2,1,2],device='cuda')
                C.require(C.bits(parameter,saved['parameter'][parents]),'Copied appearance/opacity/rotation differs from parent')
        with torch.no_grad():
            snapshot=C.optimizer_snapshot(g.optimizer);order=torch.arange(7,-1,-1,device='cuda')
            g.sort(order)
            for group in g.optimizer.param_groups:
                p=group['params'][0];old=snapshot[group['name']]
                C.require(C.bits(p,old['parameter'][order]),'Sort changed parameters')
                C.require(all(C.bits(g.optimizer.state[p][k],old['state'][k][order]) for k in ('exp_avg','exp_avg_sq')),'Sort misaligned m/v')
                C.require(g.optimizer.state[p]['step']==old['state']['step'],'Sort changed optimizer step')
            from types import SimpleNamespace
            proxy=SimpleNamespace(model=SimpleNamespace(gaussians=g))
            trainer_class.morton_ordering(proxy,5000,dataset)
            C.require(C.identities(g),'Morton callback broke aliases')
            p=g._opacities;oldptr=p.data_ptr();step=g.optimizer.state[p]['step']
            trainer_class.reset_opacities(proxy,3000,dataset)
            C.require(p is g._opacities and p.data_ptr()!=oldptr and g.optimizer.state[p]['step']==step,'Reset object/storage/step differs')
            C.require(all(torch.count_nonzero(g.optimizer.state[p][k]).item()==0 for k in ('exp_avg','exp_avg_sq')),'Reset m/v not zero')
            identities=[id(p) for p in g.parameters()];old_degree=g.active_sh_degree
            trainer_class.increase_sh_degree(proxy,1000,dataset)
            C.require(identities==[id(p) for p in g.parameters()] and g.active_sh_degree==old_degree+1,'SH lifecycle changed parameters/degree')
        C.require(C.identities(g),'Synthetic topology final aliases differ')
    finally:
        shape.conditional_size_mask=original;restore_rng(initial)
        C.require(signature(trainer)==before,'Synthetic topology altered actual trainer')
    return {'all_passed':True,'audit_event':event,'readout_calls':calls,'new_five_surviving_children_m_v_zero':True,
        'retained_parent_m_v_exact':True,'copied_private_heads_opacity_rotations_exact':True,
        'group_steps_preserved':True,'sort_m_v_exact':True,'morton_aliases':True,'opacity_reset_semantics':True,'SH_semantics':True,
        'actual_trainer_and_rng_restored':True,'scope':'Explicit isolated events; labels 1000/3000/5000 are not elapsed training steps'}


def recovery_check(trainer,dataset,shape,recovery,directory):
    initial=signature(trainer);bundle=recovery.snapshot(trainer)
    directory.mkdir(parents=True,exist_ok=False);path=directory/'complete_state.resume'
    recovery.atomic_torch_save(bundle,path)
    restored_bundle=torch.load(path,weights_only=False);restored=recovery.prepare_restored_trainer(restored_bundle)
    C.require(C.identities(restored.model.gaussians) and signature(restored)==initial,'Full-state restore changed aliases/state')
    restored.output_directory=directory/'restored_audit';restored.output_directory.mkdir()
    shape.initialize(restored,dataset)
    def next_values(t):
        sampler=copy.deepcopy(t.train_sampler);recovery.restore_rng(bundle)
        values={'views':[int(t.train_sampler.get(dataset)['view'].frame_idx) for _ in range(4)],
            'python':random.random(),'numpy':np.random.rand(5),'torch':torch.rand(5,device='cpu'),'cuda':torch.rand(5,device='cuda')}
        t.train_sampler=sampler;return values
    left,right=next_values(trainer),next_values(restored)
    C.require(C.tree_equal(left,right),'Next sampler/RNG differs after full restore')
    recovery.restore_rng(bundle);C.require(signature(trainer)==initial,'Recovery check changed live state')
    C.require(all(isinstance(st['step'],int) for st in restored.model.gaussians.optimizer.state.values()),'Recovered native Adam step not integer')
    restored.DENSIFICATION_SHAPE_MODE='conditional' if trainer.DENSIFICATION_SHAPE_MODE=='raw' else 'raw'
    rejected=C.expect_failure(lambda:shape.initialize(restored,dataset),ValueError)
    return {'all_passed':True,'path':str(path),'sha256':C.sha(path),'state_signature':initial,
        'next_views':left['views'],'next_sampler_and_all_rng_exact':True,'optimizer_aliases_and_integer_steps':True,
        'mode_change_rejected':rejected,'same_process_full_deserialization':True,
        'limits':'No assertion of bitwise future CUDA renders/gradients in a separate process; no optimizer step after restoration here'}


@contextmanager
def observe_renderer(trainer,state):
    had_instance_attribute='render_image_training' in trainer.renderer.__dict__
    original=trainer.renderer.render_image_training
    def observed(*args,**kwargs):
        view=kwargs.get('view',args[0] if args else None)
        thermal=bool(kwargs.get('thermal',False))
        density=kwargs.get('update_densification_info',args[1] if len(args)>1 else None)
        state.append({'task':'ir' if thermal else 'rgb','frame':int(view.frame_idx),'density':bool(density)})
        return original(*args,**kwargs)
    trainer.renderer.render_image_training=observed
    try:yield
    finally:
        if had_instance_attribute:trainer.renderer.render_image_training=original
        else:del trainer.renderer.render_image_training


def run(args,parent,A_module):
    global A,C,W,torch,np
    A=A_module;C=A.C;C.cpu_runtime();torch,np=C.torch,C.np
    W=A.load('_shape_reused_lifecycle_utilities',ROOT/'deployment/moment_training_checks_gpu.py')
    W.C,W.torch,W.np=C,torch,np
    import yaml
    sys.path.insert(0,str(ROOT/'src'))
    os.environ['PATH']=str(Path(sys.prefix)/'Library/bin')+os.pathsep+os.environ.get('PATH','')
    import Framework
    from Implementations import Datasets,Methods
    directory=args.out.with_name(args.out.stem+'_artifacts');directory.mkdir(parents=True,exist_ok=False)
    runtime=(ROOT/'.runtime/shape_topology_checks'/args.out.stem).resolve()
    C.require(not runtime.exists() and runtime.is_relative_to((ROOT/'.runtime').resolve()),'Recovery directory reused/escaped')
    C.require(subprocess.run(['git','check-ignore','--quiet','--',str(runtime)],cwd=ROOT).returncode==0,'Recovery artifacts must be Git ignored')
    C.require(args.base_config.resolve()==A.BASE_CONFIG.resolve(),'Unexpected engineering base config')
    base=yaml.safe_load(args.base_config.read_text(encoding='utf-8'))
    manifest_path=Path(base['DATASET']['PATH'])/'alignment.json';manifest=C.read_json(manifest_path)
    C.require(len(manifest['train'])==644 and (manifest['width'],manifest['height'])==(320,240),'Training dataset contract differs')
    inputs={str(manifest_path):C.sha(manifest_path),str(manifest_path.parent/'points3d.ply'):C.sha(manifest_path.parent/'points3d.ply')}
    loaded={};configs={};outputs=[]
    result={'all_passed':False,'mode_results':outputs,'input_metadata_sha256':inputs,'input_image_sha256':loaded,
        'temporary_configs':configs,'quality_evaluated':False,'validation_or_official_pixels_read':False,
        'initial_points':14316,'real_iterations_per_IR_mode':ITERATIONS,'original_schedule_unchanged':True,
        'coverage':'Two real 0..600 IR loops; synthetic copy events and numerical cases identified separately'}
    parent['gpu']=result
    # Import only after explicit --gpu. Bind the native modules before any training.
    Framework.setup(config_path=args.base_config,require_custom_config=True)
    Methods.import_method(base['GLOBAL']['METHOD_TYPE'])
    from Methods.FasterGS4D import ShapeTopology as shape,Recovery as recovery
    from Methods.FasterGS4D.Trainer import FasterGS4DTrainer
    native={str(Path(m.__file__).resolve()):C.sha(m.__file__) for name,m in list(sys.modules.items())
        if getattr(m,'__file__',None) and Path(m.__file__).suffix=='.pyd'
        and any(k in name.lower() for k in ('fastergs','morton','knn','ssim'))}
    C.require(any('fastergs' in p.lower() for p in native),'Actual native renderer binding missing')
    parent['bindings'].update(native);result['native_backend_sha256']=native
    result['numerical']=A.numerical_checks(shape,'cuda')
    wrong_path=ROOT/'data/validation_wrongtime/alignment.json';wrong=C.read_json(wrong_path)
    C.require(wrong['test']==manifest['test'] and len(wrong['train'])==644
        and wrong['width']==manifest['width'] and wrong['height']==manifest['height'],'Wrongtime non-training metadata differs')
    train_ir={Path(f['thermal']).resolve() for f in manifest['train']}
    for correct,shuffled in zip(manifest['train'],wrong['train']):
        C.require({k:v for k,v in correct.items() if k!='thermal'}=={k:v for k,v in shuffled.items() if k!='thermal'},'Wrongtime changed RGB/pose/time')
        source=Path(correct['thermal']);target=Path(shuffled['thermal'])
        prefix,index=source.stem.rsplit('_',1)
        C.require(target.stem==prefix+'_'+f'{(int(index)+368)%736:04d}' and target.resolve() in train_ir,'Wrongtime mapping/optimization membership differs')
    inputs[str(wrong_path)]=C.sha(wrong_path)
    wrong_ply=wrong_path.parent/'points3d.ply';inputs[str(wrong_ply)]=C.sha(wrong_ply)
    C.require(inputs[str(wrong_ply)]==inputs[str(manifest_path.parent/'points3d.ply')],'Wrongtime PLY differs')
    plans=[('raw_ir','raw',.1,manifest_path,manifest,ITERATIONS),
           ('conditional_ir','conditional',.1,manifest_path,manifest,ITERATIONS),
           ('conditional_rgb','conditional',0.,manifest_path,manifest,2),
           ('conditional_wrongtime','conditional',.1,wrong_path,wrong,2)]
    for label,mode,weight,data_manifest,active_manifest,iterations in plans:
        config=copy.deepcopy(base);config['TRAINING'].update(MODEL_NAME='engineering_shape_'+mode,
            DENSIFICATION_SHAPE_MODE=mode,DENSIFICATION_SHAPE_AUDIT=True,THERMAL_BATCH_MODE='first',MOMENT_MODE='native',THERMAL_WEIGHT=weight)
        config['TRAINING']['MODEL_NAME']='engineering_shape_'+label
        config['DATASET']['PATH']=str(data_manifest.parent)
        path=directory/(label+'.yaml')
        with path.open('x',encoding='utf-8') as f:yaml.safe_dump(config,f,sort_keys=False)
        configs[str(path)]=C.sha(path);Framework.setup(config_path=path,require_custom_config=True)
        Framework.Directories.OUTPUT_DIR=directory/'models'
        dataset=Datasets.get_dataset(Framework.config.GLOBAL.DATASET_TYPE,Framework.config.DATASET.PATH)
        C.require(dataset.point_cloud.n_points==14316,'Engineering must start from all original 14316 PLY points')
        item={'label':label,'mode':mode,'supervision':'rgb_only' if not weight else 'first_ir_0.1','actual_iterations':0,'callback_events':[],
            'first_eight_observed_steps':[],'rgb_observations':0,'ir_observations':0,'all_passed':False}
        outputs.append(item);started=time.monotonic()
        with W.image_boundary(active_manifest,data_manifest.parent,Path(base['TRAINING']['THERMAL_ROOT']),loaded):
            trainer=Methods.get_training_instance(Framework.config.GLOBAL.METHOD_TYPE)
            C.require(not trainer.loss.activate_logging,'Quality logging enabled')
            for view in dataset.train():view._rgb.prefetch(True)
            trainer.create_sampler(0,dataset);trainer.setup_gaussians(0,dataset)
            C.require(trainer.MOMENT_MODE=='native' and trainer.THERMAL_WEIGHT==weight and trainer.THERMAL_BATCH_MODE=='first','Training semantics differ')
            observations=[];sequence=hashlib.sha256()
            with observe_renderer(trainer,observations):
                for iteration in range(iterations):
                    observations.clear();W.execute_iteration(trainer,dataset,iteration,item['callback_events'])
                    # BaseTrainer.run calls this after advancing the completed
                    # iteration. At 1..601 the unchanged 5000 interval writes no
                    # checkpoint, while exercising the new audit dispatch.
                    trainer.save_recovery()
                    expected_tasks=['rgb','ir','rgb','rgb','rgb'] if weight else ['rgb']*4
                    C.require([x['task'] for x in observations]==expected_tasks,'Real renderer task order differs')
                    C.require([x['density'] for x in observations]==([True,False,True,True,True] if weight else [True]*4),'IR entered density buffer')
                    if weight:C.require(observations[0]['frame']==observations[1]['frame'],'First IR view not paired')
                    audit_step=trainer.shape_topology_audit['last_step']
                    expected_phases=[{'task':x['task'],'frame_index':x['frame'],'coefficient':.25 if x['task']=='rgb' else .1} for x in observations]
                    C.require(audit_step['iteration']==iteration and audit_step['phases']==expected_phases,'Real renderer and training phase audit disagree')
                    sequence.update(json.dumps([iteration,observations],sort_keys=True).encode())
                    item['rgb_observations']+=4;item['ir_observations']+=int(bool(weight));item['actual_iterations']=iteration+1
                    if iteration<8:item['first_eight_observed_steps'].append(copy.deepcopy(observations))
                    if iteration%50==0 or iteration==600:print(f'SHAPE_ENGINEERING {label} iteration {iteration} N={len(trainer.model.gaussians.spatial_means)}',flush=True)
            if iterations==ITERATIONS:
                C.require(any(x['actual_iteration']==600 and 'densify' in x['callbacks'] for x in item['callback_events']),'Actual density callback not covered')
            C.require(C.identities(trainer.model.gaussians) and C.no_hooks(trainer.model.gaussians.optimizer),'Native aliases/hooks invalid')
            item['observed_sequence_sha256']=sequence.hexdigest()
            item['real_save_recovery_dispatch_calls']=iterations
            C.require(not list(trainer.checkpoint_directory.glob('recovery_*.resume')),'Unexpected intermediate recovery in short original schedule')
            item['audit']=copy.deepcopy(trainer.shape_topology_audit)
            shape.write_audit(trainer)
            item['audit_path']=str(trainer.output_directory/'shape_topology_audit.json');item['audit_sha256']=C.sha(item['audit_path'])
            C.require(item['audit']['completed_steps']==iterations and not item['audit']['failures'],'Audit completed steps/failures mismatch')
            C.require(item['audit']['phase_counts']=={'rgb':4*iterations,'ir':int(bool(weight))*iterations}
                and item['audit']['rgb_view_observations']==item['rgb_observations'] and item['audit']['ir_view_observations']==item['ir_observations'],
                'Independent real render observation count disagrees with audit')
            C.require(item['audit']['max_step_coefficient_error']==0 and abs(item['audit']['thermal_loss_coefficient_sum']-weight*iterations)<1e-10,
                'IR coefficient count differs')
            if label=='raw_ir':item['raw_reference']=raw_reference_check(trainer,shape)
            if label=='conditional_ir':item['conditional_topology']=topology_check(trainer,dataset,FasterGS4DTrainer,shape)
            if iterations==ITERATIONS:item['recovery']=recovery_check(trainer,dataset,shape,recovery,runtime/label)
            finite=all(torch.isfinite(p).all().item() for p in trainer.model.parameters()) and all(torch.isfinite(v).all().item()
                for state in trainer.model.gaussians.optimizer.state.values() for v in state.values() if torch.is_tensor(v))
            C.require(finite,'Nonfinite actual training state')
            torch.cuda.synchronize();item.update(parameters_and_state_finite=True,all_passed=True,
                terminal_signature=signature(trainer),gaussians_after_real_steps=len(trainer.model.gaussians.spatial_means),
                seconds_including_copy_checks=time.monotonic()-started)
            C.write_new(directory/(label+'_receipt.json'),item)
        del trainer,dataset;torch.cuda.empty_cache()
    C.require({Path(p).resolve() for p in loaded}=={Path(f[k]).resolve() for f in manifest['train'] for k in ('rgb','thermal')},
        'Loaded image set differs from the declared 644 optimization RGB/IR paths')
    C.require(all(C.sha(p)==h for mapping in (inputs,loaded,configs,native) for p,h in mapping.items()),'Bound training input/backend changed')
    result.update(all_passed=True,q_cpu_gpu_passed=True,raw_reference_bitwise_passed=True,
        conditional_topology_passed=True,recovery_checks_passed=True,real_density_callback_passed=True,
        training_semantics_passed=True,all_inputs_unchanged=True,cuda_initialized=torch.cuda.is_initialized(),
        cold_start_rgb_wrongtime_short_checks_passed=True,
        torch_version=torch.__version__,cuda_version=torch.version.cuda,
        limits=['No 30k quality result; no held-out/official pixels.',
            'SH/reset/Morton/forced prune checked on isolated copies, not elapsed 1000/3000/5000 iterations.',
            'Full recovery is same-process serialization/deserialization and next sampler/RNG, not stochastic future-render equivalence.',
            'Runtime dependency binding is a bounded source/native-module list, not the entire environment.'])
    return result
