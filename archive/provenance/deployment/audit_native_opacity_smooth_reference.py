"""Read-only, standard-library-only audit of the completed smooth opacity probe.

No torch, original driver, native extension, CUDA, renderer, or experiment rerun.
Reconstructs the tiny mathematical reference with Python double arithmetic.
"""
import argparse
import hashlib
import json
import math
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT/'reports/thermal_v2'
RUN = REPORTS/'native_opacity_smooth_reference_20261106'
OUT = REPORTS/'native_opacity_smooth_reference_audit_20261106.json'
MD = REPORTS/'native_opacity_smooth_reference_analysis_20261106.md'
PROTOCOL_SHA = 'db159077a232c2ec7b0556139943e23626e587db25e958884b098dd3bf813e5b'
DRIVER_SHA = '6570cbce837bf1a9867cfc9e958da639a3577409f1c56f1949e6986df7b8220b'
TOL = dict(explicit_atol=1e-12, explicit_rtol=1e-10,
    gradcheck_eps=1e-6, gradcheck_atol=1e-9, gradcheck_rtol=1e-6,
    forward_max_abs=2e-6, native_gradient_atol=2e-7, native_gradient_rtol=.002,
    same_graph_atol=1e-8, same_graph_weighted_rtol=2e-6,
    native_fd_atol=1e-6, native_fd_rtol=.005)
PROTECTED = {
    'reports/thermal_v2/ir_feature_conditioned_opacity_smoke_20261106/native_gradient_audit.json':
        '1390c3f37b9002aea86b851ee77676701f6da417a6f48ea80d026ead823f4aa7',
    'reports/thermal_v2/ir_feature_conditioned_opacity_smoke_20261106/execution_failure.json':
        'cc52496ba98bff46c14b6703902409b571135506b7a1dd548c9ec03729e921cd',
    'reports/thermal_v2/ir_feature_conditioned_opacity_smoke_failure_audit_20261106.json':
        '44038a90dd3bb1e735a3cf03d161ce9841494c9365c2aca5caf675475bf77d83'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def flat(value):
    if isinstance(value, list):
        return [x for item in value for x in flat(item)]
    return [float(value)]


def dot(a, b):
    assert len(a)==len(b)
    return sum(x*y for x, y in zip(a, b))


def q32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def matvec_transpose(x, g):
    return [sum(row[j]*v for row, v in zip(x, g)) for j in range(len(x[0]))]


def comparison(actual, expected, atol, rtol, scale=None):
    a, e = flat(actual), flat(expected)
    assert len(a)==len(e)
    s = [abs(v) for v in e] if scale is None else flat(scale)
    assert len(s)==len(e)
    errors = [abs(x-y) for x, y in zip(a, e)]
    budgets = [atol+rtol*v for v in s]
    finite = all(math.isfinite(v) for v in a+e+s)
    ratios=[err/limit if limit else (0. if err==0 else math.inf) for err,limit in zip(errors,budgets)]
    return dict(checks_passed=finite and all(err<=limit for err, limit in zip(errors, budgets)),
        max_abs_error=max(errors), max_budget_fraction=max(ratios),
        atol=atol, rtol=rtol)


class Audit:
    def __init__(self):
        self.check_count, self.failures, self.files = 0, [], {}
        self.maximum, self.minimum = {}, {}

    def require(self, condition, context):
        self.check_count += 1
        if not condition:
            self.failures.append(context)
        return bool(condition)

    def close(self, actual, expected, context, atol=1e-12, rtol=1e-10):
        result = comparison(actual, expected, atol, rtol)
        self.require(result['checks_passed'], context)
        return result

    def load(self, path, expected=None):
        path = Path(path)
        before = path.stat()
        data = path.read_bytes()
        after = path.stat()
        assert (before.st_size, before.st_mtime_ns)==(after.st_size, after.st_mtime_ns), path
        digest = hashlib.sha256(data).hexdigest()
        if expected is not None:
            self.require(digest==expected, f'file SHA mismatch: {path}')
        self.files[path.relative_to(ROOT).as_posix()] = dict(sha256=digest,
            size_bytes=len(data), mtime_ns=after.st_mtime_ns)
        return json.loads(data)

    def metric(self, key, value, context, minimum=False):
        assert math.isfinite(value), (key, value, context)
        table = self.minimum if minimum else self.maximum
        if key not in table or (value<table[key]['value'] if minimum else value>table[key]['value']):
            table[key] = dict(value=value, location=context)


def unpack_scene(record):
    return {k: v['values'] if isinstance(v, dict) and 'raw_bytes_sha256' in v else v
            for k, v in record.items()}


def geometry(scene):
    """Independent scalar projection; no tensor library and no driver helpers."""
    n, camera, constants = scene['n'], scene['camera'], scene['constants']
    assert scene['w2c']==[[1.,0,0,0],[0,1.,0,0],[0,0,1.,0],[0,0,0,1.]]
    assert scene['left_isoclinic_rotations']==[[1.,0,0,0]]*n
    assert scene['right_isoclinic_rotations']==[[1.,0,0,0]]*n
    assert scene['temporal_means']==[[camera['timestamp']]]*n
    assert scene['roi_xyxy']==[22,22,26,26]
    assert [row[2] for row in scene['spatial_means']]==[2.,3.,4.][:n]
    rows=[]
    for mean, raw_scale, sh in zip(scene['spatial_means'], scene['spatial_scales'], scene['sh_coefficients_0']):
        z=mean[2]; x, y=mean[0]/z, mean[1]/z
        xc=max((-.15*camera['width']-camera['center_x'])/camera['focal_x'],
            min(x,(1.15*camera['width']-camera['center_x'])/camera['focal_x']))
        yc=max((-.15*camera['height']-camera['center_y'])/camera['focal_y'],
            min(y,(1.15*camera['height']-camera['center_y'])/camera['focal_y']))
        assert x==xc and y==yc
        jx=[camera['focal_x']/z,0.,-camera['focal_x']/z*xc]
        jy=[0.,camera['focal_y']/z,-camera['focal_y']/z*yc]
        variance=[math.exp(2*v) for v in raw_scale]
        a=sum(u*u*v for u,v in zip(jx,variance))+constants['dilation']
        b=sum(u*v*w for u,v,w in zip(jx,jy,variance))
        c=sum(u*u*v for u,v in zip(jy,variance))+constants['dilation']
        determinant=a*c-b*b
        qxx,qxy,qyy=c/determinant,-b/determinant,a/determinant
        mu=[x*camera['focal_x']+camera['center_x'],y*camera['focal_y']+camera['center_y']]
        gaussians=[]
        for py in range(22,26):
            for px in range(22,26):
                dx,dy=px+.5-mu[0],py+.5-mu[1]
                exponent=-.5*(qxx*dx*dx+qyy*dy*dy)-qxy*dx*dy
                gaussians.append(math.exp(min(exponent,0.)))
        colors=[max(.5+constants['c0']*v,0.) for v in sh[0]]
        assert min(colors)>0
        rows.append(dict(mu=mu, variance_2d=[a,c], determinant=determinant,
            gaussians=gaussians, colors=colors, depth=z))
    return rows


def reference(scene, geom, raw, loss_name):
    n=scene['n']; probabilities=[1/(1+math.exp(-r)) for r in raw]
    colors=[g['colors'] for g in geom]; background=scene['bg_color']
    loss, gradient=0.,[0.]*n
    alphas_all, transmittances_all=[],[]
    for pixel in range(16):
        alphas=[p*g['gaussians'][pixel] for p,g in zip(probabilities,geom)]
        before=[]; transmittance=1.; image=[0.,0.,0.]
        for alpha,color in zip(alphas,colors):
            before.append(transmittance)
            image=[v+transmittance*alpha*c for v,c in zip(image,color)]
            transmittance*=1-alpha
            transmittances_all.append(transmittance)
        image=[v+transmittance*b for v,b in zip(image,background)]
        if loss_name=='linear':
            loss+=dot(image,[1.,.5,.25])/16
            upstream=[1/16,.5/16,.25/16]
        else:
            assert loss_name=='mse'
            error=[v-y for v,y in zip(image,[.25,.35,.45])]
            loss+=sum(v*v for v in error)/48
            upstream=[2*v/48 for v in error]
        suffix=list(background)
        for i in reversed(range(n)):
            p=probabilities[i]
            factor=before[i]*geom[i]['gaussians'][pixel]*p*(1-p)
            gradient[i]+=factor*dot([c-r for c,r in zip(colors[i],suffix)],upstream)
            suffix=[alphas[i]*c+(1-alphas[i])*r for c,r in zip(colors[i],suffix)]
        alphas_all.extend(alphas)
    tile_margins,bounds=[],[]
    for p,g in zip(probabilities,geom):
        extent=[max(math.sqrt(2*v*math.log(255*p))-.5,0.) for v in g['variance_2d']]
        low=[m-e for m,e in zip(g['mu'],extent)]; high=[m+e for m,e in zip(g['mu'],extent)]
        tile_margins.extend([v-16 for v in low]+[32-v for v in high])
        bounds.append([math.floor(low[0]/16),math.ceil(high[0]/16),math.floor(low[1]/16),math.ceil(high[1]/16)])
    margins=dict(minimum_p=min(probabilities),minimum_alpha=min(alphas_all),maximum_alpha=max(alphas_all),
        minimum_alpha_threshold_distance=min(alphas_all)-scene['constants']['min_alpha'],
        minimum_one_minus_alpha=1-max(alphas_all),minimum_transmittance=min(transmittances_all),
        minimum_determinant=min(g['determinant'] for g in geom),minimum_tile_margin_pixels=min(tile_margins),
        minimum_near_distance=min(g['depth']-scene['camera']['near_plane'] for g in geom),
        minimum_far_distance=min(scene['camera']['far_plane']-g['depth'] for g in geom))
    margins_ok=(margins['minimum_p']-scene['constants']['min_alpha']>.24 and margins['minimum_alpha']>.14
        and margins['minimum_one_minus_alpha']>.44 and margins['minimum_transmittance']>.19
        and margins['minimum_determinant']>18 and margins['minimum_tile_margin_pixels']>1.4
        and margins['minimum_near_distance']>=1.89 and margins['minimum_far_distance']>=1.89
        and bounds==[[1,2,1,2]]*n)
    return dict(loss=loss,gradient=gradient,margins=margins,bounds=bounds,margins_passed=margins_ok)


def expected_directions(n):
    raw={f'raw_{i}':('raw',[float(j==i) for j in range(n)]) for i in range(n)}
    raw['raw_global']=('raw',[1.]*n)
    raw.update({f'beta_{i}':('beta',[float(j==i) for j in range(6)]) for i in range(6)})
    raw['beta_mixed']=('beta',[0.,1.,-1.,0.,0.,0.])
    return raw


def expected_input(scene,family,direction,amplitude):
    offset=[q32(q32(amplitude)*v) for v in direction]
    raw0=flat(scene['raw_opacities'])
    if family=='raw':
        parameter=[q32(r+d) for r,d in zip(raw0,offset)]
        return parameter,parameter
    raw=[]
    for r,f in zip(raw0,scene['features']):
        total=0.
        for v,w in zip(f,offset[1:]):
            total=q32(total+q32(v*w))
        raw.append(q32(q32(r+offset[0])+total))
    return offset,raw


def check_saved_comparison(audit,saved,actual,expected,atol,rtol,where,scale=None):
    recomputed=comparison(actual,expected,atol,rtol,scale)
    audit.require(saved['atol']==atol and saved['rtol']==rtol,where+' threshold')
    audit.close(saved['actual'],actual,where+' actual',atol=0,rtol=0)
    audit.close(saved['expected'],expected,where+' expected')
    audit.require(saved['checks_passed']==recomputed['checks_passed'],where+' pass classification')
    audit.close(saved['max_abs_error'],recomputed['max_abs_error'],where+' error',atol=2e-12,rtol=1e-7)
    # The ratio can amplify last-bit differences in an independent reference.
    audit.close(saved['max_budget_fraction'],recomputed['max_budget_fraction'],where+' budget fraction',atol=2e-6,rtol=1e-7)
    return recomputed


def update_metrics(summary,key,metric,location):
    for field in ('max_abs_error','max_budget_fraction'):
        name=key+'_'+field
        if name not in summary or metric[field]>summary[name]['value']:
            summary[name]=dict(value=metric[field],location=location)


def repeat_spread(values):
    rows=[flat(value) for value in values]
    lo=[min(row[j] for row in rows) for j in range(len(rows[0]))]
    hi=[max(row[j] for row in rows) for j in range(len(rows[0]))]
    result=dict(minimum=lo,maximum=hi,max_minus_min=[b-a for a,b in zip(lo,hi)],
        all_repeats_equal=all(row==rows[0] for row in rows))
    if not isinstance(values[0],list):
        for key in ('minimum','maximum','max_minus_min'):
            result[key]=result[key][0]
    return result


def audit_run():
    assert 'torch' not in sys.modules
    audit=Audit()
    plan=audit.load(RUN/'protocol.json',PROTOCOL_SHA)
    complete=audit.load(RUN/'complete.json')
    audit.load(RUN/'runtime.json'); audit.load(RUN/'execution_started.json')
    audit.require(plan['driver_sha256']==DRIVER_SHA and plan['tolerances']==TOL,'frozen driver/tolerances')
    audit.require(plan['epsilons']==[.01,.003,.001] and plan['losses']==['linear','mse'] and plan['repeats']==5,'fixed enumeration')
    audit.require(plan['protected_evidence_sha256']==PROTECTED,'protected evidence binding')
    manifest=dict(plan['source_sha256'],**PROTECTED)
    for path,expected in manifest.items():
        audit.require(sha(ROOT/path)==expected,'before source/evidence hash: '+path)
    audit.require(complete['status']=='complete' and complete['native_calls']==1890 and complete['total_groups']==126,'complete enumeration')
    audit.require(complete['optimizer_steps']==0 and complete['all_fixed_tests_completed'],'execution mode')
    audit.require(not (RUN/'execution_failure.json').exists(),'no execution exception')
    scenes={record['n']:unpack_scene(record) for record in plan['scene_inputs']}
    audit.require(set(scenes)=={2,3},'two fixed scenes')
    scene_digest=hashlib.sha256(json.dumps(plan['scene_inputs'],sort_keys=True,separators=(',',':'),
        ensure_ascii=False,allow_nan=False).encode('utf-8')).hexdigest()
    audit.require(scene_digest==plan['scene_inputs_sha256'],'full scene-input identity')
    for scene_record in plan['scene_inputs']:
        for field,record in scene_record.items():
            if isinstance(record,dict) and 'raw_bytes_sha256' in record:
                values=flat(record['values'])
                audit.require(record['dtype']=='torch.float32' and math.prod(record['shape'])==len(values),'input dtype/shape '+field)
                packed=struct.pack('<'+str(len(values))+'f',*values)
                audit.require(hashlib.sha256(packed).hexdigest()==record['raw_bytes_sha256'],'input tensor bytes '+field)
    geometries={n:geometry(scene) for n,scene in scenes.items()}
    expected_files={f'n{n}_{loss}_{direction}_eps{eps}.json'
        for n in (2,3) for loss in ('linear','mse') for direction in expected_directions(n) for eps in (.01,.003,.001)}
    output_hashes={row['path']:row['sha256'] for row in complete['outputs']}
    audit.require(set(output_hashes)==expected_files and len(complete['outputs'])==126,'all126 unique group paths')
    cache={}; evaluations_count=0; rows_count=0; failed_groups=[]
    groups,classes,repetitions=[],{},[]
    reported_global_same_calls={}
    for name in sorted(expected_files):
        group=audit.load(RUN/name,output_hashes[name])
        n,loss,epsilon=group['n'],group['loss'],group['epsilon']
        direction_name=group['direction']; family,direction=expected_directions(n)[direction_name]
        scene=scenes[n]; x=[[1.]+f for f in scene['features']]
        audit.require(group['family']==family and group['vector']==direction and group['required_repeats']==5,name+' direction')
        audit.require(name==f'n{n}_{loss}_{direction_name}_eps{epsilon}.json',name+' filename identity')
        audit.require(len(group['rows'])==5 and [r['repeat'] for r in group['rows']]==list(range(5)),name+' five repeats')
        category=classes.setdefault(f'n{n}_{loss}',dict(n=n,loss=loss,groups=0,evaluations=0,fd_rows=0,failed_groups=[],metrics={}))
        category['groups']+=1; group_ok=True; group_metrics={}
        for row in group['rows']:
            rows_count+=1; evs=row['evaluations']; reference_evaluations={}; eval_status=[]
            audit.require(set(evs)=={'base','plus','minus'},name+' base/plus/minus')
            for label,amplitude in [('base',0.),('plus',epsilon),('minus',-epsilon)]:
                evaluation=evs[label]; evaluations_count+=1; category['evaluations']+=1
                where=f'{name}:repeat{row["repeat"]}:{label}'
                parameter,raw=expected_input(scene,family,direction,amplitude)
                audit.close(evaluation['actual_parameter'],parameter,where+' fixed parameter',atol=0,rtol=0)
                audit.close(evaluation['actual_raw'],raw,where+' actual raw value',atol=0,rtol=0)
                audit.require(evaluation['raw_matches_cpu_planned_input'],where+' planned equality flag')
                key=(n,loss,tuple(evaluation['actual_raw']))
                if key not in cache:
                    cache[key]=reference(scene,geometries[n],list(key[-1]),loss)
                ref=cache[key]; reference_evaluations[label]=ref
                reference_raw=ref['gradient']
                reference_param=reference_raw if family=='raw' else matvec_transpose(x,reference_raw)
                native_raw=evaluation['native_raw_gradient']; native_param=evaluation['native_parameter_gradient']
                for field,value in [('reference_loss',ref['loss']),('reference_raw_gradient',reference_raw),
                    ('reference_parameter_gradient',reference_param)]:
                    check=audit.close(evaluation[field],value,where+' independent '+field)
                    audit.metric('independent_'+field+'_max_abs_error',check['max_abs_error'],where)
                numerical_checks={}
                for role,actual,expected in [('raw',native_raw,reference_raw),('parameter',native_param,reference_param),
                    ('directional',dot(native_param,direction),dot(reference_param,direction))]:
                    check=check_saved_comparison(audit,evaluation['gradient_checks'][role],actual,expected,
                        TOL['native_gradient_atol'],TOL['native_gradient_rtol'],where+' '+role)
                    numerical_checks[role]=check['checks_passed']
                    for summary in (group_metrics,category['metrics']): update_metrics(summary,role,check,where)
                    audit.metric(role+'_max_abs_error',check['max_abs_error'],where)
                    audit.metric(role+'_max_budget_fraction',check['max_budget_fraction'],where)
                if family=='beta':
                    chain=matvec_transpose(x,native_raw)
                    scale=[sum(abs(r[j]*g) for r,g in zip(x,native_raw)) for j in range(6)]
                    check=check_saved_comparison(audit,evaluation['gradient_checks']['same_graph_chain'],native_param,chain,
                        TOL['same_graph_atol'],TOL['same_graph_weighted_rtol'],where+' chain',scale)
                    numerical_checks['chain']=check['checks_passed']
                    for summary in (group_metrics,category['metrics']): update_metrics(summary,'chain',check,where)
                    audit.metric('chain_max_abs_error',check['max_abs_error'],where)
                    audit.metric('chain_max_budget_fraction',check['max_budget_fraction'],where)
                audit.close(evaluation['directional_analytic'],dot(native_param,direction),where+' native direction',atol=1e-15,rtol=1e-12)
                audit.close(evaluation['reference_directional_analytic'],dot(reference_param,direction),where+' ref direction')
                audit.close(evaluation['sum_abs_directional_contributions'],sum(abs(a*b) for a,b in zip(native_param,direction)),where+' cancellation scale')
                forward_error=evaluation['forward_max_abs_error']
                forward_pass=math.isfinite(forward_error) and 0<=forward_error<=TOL['forward_max_abs']
                forward=dict(max_abs_error=forward_error,max_budget_fraction=forward_error/TOL['forward_max_abs'])
                for summary in (group_metrics,category['metrics']): update_metrics(summary,'reported_forward',forward,where)
                audit.metric('reported_forward_max_abs_error',forward_error,where)
                audit.metric('reported_forward_max_budget_fraction',forward['max_budget_fraction'],where)
                saved_margins=evaluation['branch_margins']['dtypes']['float64']
                for metric,value in ref['margins'].items():
                    audit.close(saved_margins[metric],value,where+' independent margin '+metric)
                    if metric!='maximum_alpha': audit.metric(metric,value,where,minimum=True)
                audit.require(saved_margins['bounds']==ref['bounds'],where+' tile bounds')
                audit.require(ref['margins_passed'] and evaluation['branch_margins']['checks_passed'],where+' independent smooth margins')
                audit.require(evaluation['branch_margins']['cpu_float32_float64_branch_classifications_equal'],where+' stored float32/64 classification')
                audit.require(all(v==0 for v in evaluation['nonfinite_counts'].values()),where+' finite native values')
                audit.require(evaluation['checks']['forward']==forward_pass,where+' forward classification')
                audit.require(evaluation['checks']['gradients']==all(numerical_checks.values()),where+' gradient classification')
                audit.require(evaluation['checks']['frozen_gradients_none'],where+' reported frozen gradients')
                ok=forward_pass and all(numerical_checks.values()) and ref['margins_passed'] and evaluation['checks']['frozen_gradients_none']
                audit.require(evaluation['checks_passed']==ok,where+' evaluation classification')
                eval_status.append(ok)
                if direction_name in ('raw_global','beta_0') and label=='base':
                    reported_global_same_calls.setdefault((n,loss,epsilon,row['repeat']),{})[direction_name]=evaluation['directional_analytic']
            native_fd=(evs['plus']['loss']-evs['minus']['loss'])/(2*epsilon)
            ref_fd=(reference_evaluations['plus']['loss']-reference_evaluations['minus']['loss'])/(2*epsilon)
            audit.close(row['native_fd'],native_fd,name+' saved FD',atol=0,rtol=0)
            audit.close(row['reference_fd_same_quantized_inputs'],ref_fd,name+' independent FD',atol=2e-12,rtol=1e-9)
            check=check_saved_comparison(audit,row['finite_difference_check'],native_fd,ref_fd,
                TOL['native_fd_atol'],TOL['native_fd_rtol'],name+' FD')
            category['fd_rows']+=1
            for summary in (group_metrics,category['metrics']): update_metrics(summary,'fd',check,name)
            audit.metric('fd_max_abs_error',check['max_abs_error'],name)
            audit.metric('fd_max_budget_fraction',check['max_budget_fraction'],name)
            audit.close(row['native_fd_minus_native_analytic'],native_fd-evs['base']['directional_analytic'],name+' native FD-analytic')
            audit.close(row['reference_fd_minus_reference_analytic'],ref_fd-evs['base']['reference_directional_analytic'],name+' ref FD-analytic',atol=2e-12,rtol=1e-9)
            audit.metric('native_fd_minus_native_analytic_abs_max',abs(native_fd-evs['base']['directional_analytic']),name)
            audit.metric('reference_fd_minus_analytic_abs_max',abs(ref_fd-evs['base']['reference_directional_analytic']),name)
            ok=all(eval_status) and check['checks_passed']
            audit.require(row['checks_passed']==ok,name+' row classification')
            group_ok &= ok
        for label in ('base','plus','minus'):
            state=dict(group=name,label=label)
            for saved_key,field in [('loss','loss'),('raw_gradient','native_raw_gradient'),('parameter_gradient','native_parameter_gradient')]:
                values=[r['evaluations'][label][field] for r in group['rows']]
                computed=repeat_spread(values); saved=group['repeat_spread'][label][saved_key]
                for key in ('minimum','maximum','max_minus_min'):
                    audit.close(saved[key],computed[key],name+' repeat '+label+' '+saved_key+' '+key,atol=0,rtol=0)
                audit.require(saved['all_repeats_equal']==computed['all_repeats_equal'],name+' repeat equality')
                state[saved_key]=computed
                audit.metric('repeat_'+saved_key+'_max_spread',max(flat(computed['max_minus_min'])),name+':'+label)
            state['distinct_image_hashes']=len({r['evaluations'][label]['native_roi_image_sha256'] for r in group['rows']})
            repetitions.append(state)
        audit.require(group['checks_passed']==group_ok,name+' group classification')
        if not group_ok:
            failed_groups.append(name[:-5]); category['failed_groups'].append(name)
        groups.append(dict(path=name,n=n,loss=loss,direction=direction_name,epsilon=epsilon,
            checks_passed=group_ok,metrics=group_metrics))
    audit.require(evaluations_count==1890 and rows_count==630 and len(repetitions)==378,'all calls/repetitions traversed')
    audit.require(sorted(complete['failed_groups'])==sorted(failed_groups),'complete failed groups reproduced')
    audit.require(complete['checks_passed']==(not failed_groups),'complete pass classification reproduced')
    audit.require(complete['protected_evidence_sha256']==PROTECTED and complete['protected_evidence_before_after_identical'],'complete protected evidence')
    for key,values in reported_global_same_calls.items():
        audit.require(set(values)=={'raw_global','beta_0'},'global/bias pair present')
        difference=abs(values['raw_global']-values['beta_0'])
        audit.metric('native_bias_vs_raw_global_max_abs_difference',difference,str(key))
    for path,expected in manifest.items():
        audit.require(sha(ROOT/path)==expected,'after source/evidence hash: '+path)
    for path,record in audit.files.items():
        stat=(ROOT/path).stat()
        audit.require(stat.st_size==record['size_bytes'] and stat.st_mtime_ns==record['mtime_ns'] and sha(ROOT/path)==record['sha256'],
            'artifact stable through audit: '+path)
    assert 'torch' not in sys.modules
    return dict(status='completed_independent_cpu_audit',created_utc=datetime.now(timezone.utc).isoformat(),
        audit_checks_passed=not audit.failures,native_numerical_checks_passed=not failed_groups,
        checks_performed=audit.check_count,failures=audit.failures,driver_sha256=DRIVER_SHA,
        audit_script_sha256=sha(Path(__file__)),protocol_sha256=PROTOCOL_SHA,
        complete_sha256=sha(RUN/'complete.json'),source_sha256=plan['source_sha256'],protected_evidence_sha256=PROTECTED,
        artifacts=audit.files,tolerances=TOL,groups=groups,scene_loss_summary=classes,
        maxima=audit.maximum,minima=audit.minimum,repeat_groups=repetitions,
        counts=dict(groups=len(groups),fd_replicates=rows_count,native_evaluations=evaluations_count,
            repeat_groups=len(repetitions),independent_reference_states=len(cache)),
        independent_reference='Python standard-library double projection, explicit 2x2 inverse, compositing, suffix gradient; no original driver import.',
        forward_scope='Rechecked the saved maximum pixel error against 2e-6. Original native pixels were not saved, so the pixel error itself cannot be independently reconstructed.',
        float32_branch_scope='Independently recalculated float64 actual-input margins. CPU float32 classification flag retained as reported; not a CUDA intermediate-buffer observation.',
        runtime_frozen_scope='Immutable file hashes verified. Runtime frozen-gradient flag is reported evidence, not a post-hoc GPU-state inspection.',
        torch_imported=False,native_calls_by_audit=0,optimizer_steps=0,
        peak_allocated_vram_mib_as_reported=complete['peak_allocated_vram_mib'],
        conclusion_boundary='Only the fixed small smooth scene is tested. FD-only mismatch does not establish a backward bug. Real R10 failed gate remains unchanged.')


def markdown(result):
    m=result['maxima']; minimum=result['minima']
    value=lambda key:m[key]['value']
    rows=[]
    for key,item in result['scene_loss_summary'].items():
        metrics=item['metrics']; get=lambda metric:metrics[metric]['value']
        rows.append(f"| {key} | {item['groups']} / {item['evaluations']} | {get('reported_forward_max_abs_error'):.6g} | {get('raw_max_abs_error'):.6g} | {get('fd_max_budget_fraction'):.6g} | {len(item['failed_groups'])} |")
    changed=sum(not all(row[k]['all_repeats_equal'] for k in ('loss','raw_gradient','parameter_gradient')) for row in result['repeat_groups'])
    return f'''# 原 native opacity 平滑微场景：独立 CPU 复核

完整读取并核对126组、630个FD重复、1890次已保存native调用；独立审计通过：{result['audit_checks_passed']}；按预设数值预算全部通过：{result['native_numerical_checks_passed']}。审计没有导入 torch/原driver/native，没有调用GPU、训练或重跑实验。

已核对 protocol、全部126个组文件与 complete 的hash，逐组核对固定场景、方向、epsilon、5次重复及base/+/-输入。输入参数按float32加法与乘法重建；另用纯Python double投影、2×2协方差逆、alpha合成和显式suffix导数独立复算{result['counts']['independent_reference_states']}个reference状态，再检查所有1890条保存的梯度。原23个backend源码、原安装native及三份旧六参数失败证据运行后仍匹配冻结hash；所有读取产物在本审计前后稳定。

| scene/loss | groups / native calls | 已报forward最大绝对误差 | 独立raw梯度最大绝对误差 | FD最大预算占比 | 失败groups |
|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

全局原生raw梯度最大绝对误差为 {value('raw_max_abs_error'):.12g}，参数梯度为 {value('parameter_max_abs_error'):.12g}，方向导数为 {value('directional_max_abs_error'):.12g}。这些比较沿用 `2e-7+.002*abs(reference)`。同图六参数链最大绝对误差 {value('chain_max_abs_error'):.12g}，最大预算占比 {value('chain_max_budget_fraction'):.9g}，预算为 `1e-8+2e-6*sum(abs(X_ij*g_raw_i))`。独立参考与原报告reference raw梯度最大差为 {value('independent_reference_raw_gradient_max_abs_error'):.12g}，reference loss最大差为 {value('independent_reference_loss_max_abs_error'):.12g}。

FD从每次保存的scalar L+、L−重新计算，参考FD使用同一实际float32 raw±，三种epsilon均保留。native FD与独立参考FD最大绝对差 {value('fd_max_abs_error'):.12g}，最大预算占比 {value('fd_max_budget_fraction'):.9g}；预算保持 `1e-6+.005*abs(reference_FD)`。native FD对native解析方向的最大差另报为 {value('native_fd_minus_native_analytic_abs_max'):.12g}，它不是本微场景FD预算的定义；不能用量化/截断差替换原R10的门控。

五次重复逐一复算，378个(group,base/plus/minus)重复集合中有 {changed} 个出现loss或梯度数值变化。最大loss spread为 {value('repeat_loss_max_spread'):.12g}，raw梯度spread为 {value('repeat_raw_gradient_max_spread'):.12g}，参数梯度spread为 {value('repeat_parameter_gradient_max_spread'):.12g}；没有按重复选择最好结果或据此增加容差。bias与raw-global在base的最大原生方向差为 {value('native_bias_vs_raw_global_max_abs_difference'):.12g}，记录归约舍入而不要求bitwise相等。

独立double实际输入余量：alpha最小 {minimum['minimum_alpha']['value']:.12g}，1−alpha最小 {minimum['minimum_one_minus_alpha']['value']:.12g}，T最小 {minimum['minimum_transmittance']['value']:.12g}，tile连续边界余量最小 {minimum['minimum_tile_margin_pixels']['value']:.12g} 像素；全部固定在同一tile且每层均贡献。native运行记录的峰值分配显存为 {result['peak_allocated_vram_mib_as_reported']:.9g} MiB，是该进程PyTorch allocator的已报值，不代表显卡总占用。

前向限制必须保留：原组文件保存的是 `forward_max_abs_error` 和native图像hash，没有保存原生像素。本审计可以重新判定每个已报误差是否小于2e−6，无法从hash独立还原逐像素误差；不能声称重新渲染或独立验证了所有前向像素。CPU float32分支分类和运行时冻结grad标志也作为已保存证据核对；本次独立重算的是double余量，不是native隐藏buffer。

结果支持在固定单tile、单bucket、不同深度、m=1、远离alpha/透射率/bounds阈值的小场景中，没有发现opacity平滑backward或六参数链失配。它不证明整个大规模native实现正确，不覆盖跨bucket归约、等深排序、阈值跨越、near-one区域、非平凡temporal因子、几何导数或真实decoder/palette。即使仅FD失败，也不能据此直接判为backward bug；本次全部通过同样不能解释或撤销真实R10原FD失败，也不构成RGB/IR画质收益。

文件：[机器可读审计](E:/4D_Gaussian/reports/thermal_v2/native_opacity_smooth_reference_audit_20261106.json)、[原完整结果](E:/4D_Gaussian/reports/thermal_v2/native_opacity_smooth_reference_20261106/complete.json)、[固定设计](E:/4D_Gaussian/reports/thermal_v2/native_opacity_smooth_micro_reference_proposal_20261106.md)。审计脚本SHA256：`{result['audit_script_sha256']}`；protocol SHA256：`{result['protocol_sha256']}`；complete SHA256：`{result['complete_sha256']}`。
'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--markdown',type=Path,default=MD)
    args=parser.parse_args()
    assert not args.out.exists() and not args.markdown.exists(),'Preserve prior audit artifacts'
    result=audit_run()
    with args.out.open('x',encoding='utf-8',newline='\n') as handle:
        json.dump(result,handle,ensure_ascii=False,indent=2,allow_nan=False);handle.write('\n')
    with args.markdown.open('x',encoding='utf-8',newline='\n') as handle:
        handle.write(markdown(result))
    print(json.dumps(dict(audit_checks_passed=result['audit_checks_passed'],
        native_numerical_checks_passed=result['native_numerical_checks_passed'],
        counts=result['counts'],failures=result['failures'][:20],maxima=result['maxima']),ensure_ascii=False),flush=True)
    if not result['audit_checks_passed']:
        raise SystemExit(1)


if __name__=='__main__':
    main()
