"""Independent CPU-only arithmetic audit and plots of completed directional data.

Does not import torch, the model, or the diagnostic driver. Never changes gates,
original outputs, or parameters. Requires an explicit --run after completion.
"""
import argparse
from collections import Counter
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'reports/thermal_v2/ir_feature_opacity_directional_diagnostic_20261106'
COORDINATES=[0,2]
EPS=[.03,.01,.003,.001,.0003,.0001]
ORIGINAL_EPS=[.01,.003,.001]
ORDERS=[['zero','plus','minus'],['zero','minus','plus'],['zero','plus','minus']]
OUTPUTS=['directional_analysis.md','directional_compact_summary.json','directional_slopes.png','directional_native_counts.png']


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def key(coordinate,epsilon,sign):
    return 'zero' if sign==0 else f'beta{coordinate}_eps{epsilon:g}_{"plus" if sign>0 else "minus"}'


def finite_range(values):
    assert values and all(np.isfinite(x) for x in values)
    return dict(min=min(values),max=max(values),mean=statistics.mean(values),span=max(values)-min(values),values=values)


def relative(a,b):
    denominator=max(abs(a),abs(b))
    return abs(a-b)/denominator if denominator else None


def audit_chain(chain):
    assert len(chain)==3 and [r['repeat'] for r in chain]==[0,1,2]
    records=[]
    for row in chain:
        assert len(row['g_beta'])==len(row['projections'])==6
        coordinates=[]
        for j,p in enumerate(row['projections']):
            assert p['coordinate']==j and p['analytic']==row['g_beta'][j]
            a=p['analytic'];native=p['projection_original_dtype'];double=p['projection_float64']
            recomputed=dict(abs_error_original_dtype=abs(a-native),relative_error_original_dtype=relative(a,native),
                abs_error_float64=abs(a-double),relative_error_float64=relative(a,double),
                original_dtype_minus_float64=native-double,
                cancellation_original_dtype=p['sum_absolute_contributions_original_dtype']/abs(native) if native else None,
                cancellation_float64=p['sum_absolute_contributions_float64']/abs(double) if double else None,
                zero_projection_original_dtype=native==0,zero_projection_float64=double==0)
            for name,value in recomputed.items():assert p[name]==value,(row['repeat'],j,name)
            coordinates.append(dict(coordinate=j,analytic=a,projection_original_dtype=native,
                projection_float64=double,**recomputed))
        records.append(dict(repeat=row['repeat'],coordinates=coordinates))
    summaries=[]
    for j in range(6):
        summary=dict(coordinate=j)
        for name in ['analytic','projection_original_dtype','projection_float64','abs_error_original_dtype',
                     'relative_error_original_dtype','abs_error_float64','relative_error_float64',
                     'original_dtype_minus_float64','cancellation_original_dtype','cancellation_float64']:
            values=[r['coordinates'][j][name] for r in records]
            valid=[v for v in values if v is not None]
            summary[name]=dict(**finite_range(valid),undefined_count=len(values)-len(valid)) if valid else dict(undefined_count=3)
        summaries.append(summary)
    return dict(recomputed=records,coordinate_summary=summaries,
        scope='Recomputed scalar errors/cancellation ratios from saved signed projections and absolute-contribution sums. N-dimensional g_z/features are not saved, so their underlying GPU reductions cannot be independently reconstructed from hashes.')


def recompute(chain,captures,replays):
    expected=['zero']+[key(c,e,s) for c in COORDINATES for e in EPS for s in [1,-1]]
    assert len(captures)==25 and set(captures)==set(expected)
    assert len(replays)==108
    sequence=[]
    for c in COORDINATES:
        for e in EPS:
            for repeat,order in enumerate(ORDERS):
                for position,label in enumerate(order):
                    sign={'zero':0,'plus':1,'minus':-1}[label]
                    sequence.append(dict(coordinate=c,epsilon=e,repeat=repeat,within_group=position,
                        label=label,state=key(c,e,sign),original_gate_epsilon=e in ORIGINAL_EPS))
    for number,(row,spec) in enumerate(zip(replays,sequence)):
        assert row['number']==number
        for name,value in spec.items():assert row[name]==value,(number,name)
        assert len(row['counts'])==2
    states={}
    for state in expected:
        rows=[captures[state]]+[r for r in replays if r['state']==state]
        losses=[r['mse'] for r in rows]
        counts=[]
        for p in [0,1]:
            count=dict(pass_index=p)
            for name in ['n_instances','n_buckets']:
                values=[r['counts'][p][name] for r in rows]
                assert all(isinstance(v,int) and v>=0 for v in values)
                count[name+'_min']=min(values);count[name+'_max']=max(values)
            counts.append(count)
        states[state]=dict(observations=len(rows),mse_min=min(losses),mse_max=max(losses),mse_span=max(losses)-min(losses),
            image_hashes=sorted({r['image']['float_sha256'] for r in rows}),
            maximum_image_difference_from_first=max(r['image']['maximum_float_difference'] for r in rows),counts=counts)
    assert states['zero']['observations']==37
    assert all(v['observations']==4 for k,v in states.items() if k!='zero')
    groups=[];extra=[]
    for c in COORDINATES:
        analytic=[r['g_beta'][c] for r in chain]
        for e in EPS:
            triplets=[]
            for repeat in range(3):
                rows=[r for r in replays if r['coordinate']==c and r['epsilon']==e and r['repeat']==repeat]
                loss={r['label']:r['mse'] for r in rows}
                sp=(loss['plus']-loss['zero'])/e
                sm=(loss['zero']-loss['minus'])/e
                central=(loss['plus']-loss['minus'])/(2*e)
                triplets.append(dict(repeat=repeat,order=[r['label'] for r in rows],losses=loss,
                    slope_plus=sp,slope_minus=sm,central=central,plus_minus_gap=sp-sm,
                    central_minus_chain_analytic=[central-a for a in analytic]))
            z=states['zero'];p=states[key(c,e,1)];m=states[key(c,e,-1)]
            observed=dict(plus=[(p['mse_min']-z['mse_max'])/e,(p['mse_max']-z['mse_min'])/e],
                minus=[(z['mse_min']-m['mse_max'])/e,(z['mse_max']-m['mse_min'])/e],
                central=[(p['mse_min']-m['mse_max'])/(2*e),(p['mse_max']-m['mse_min'])/(2*e)])
            groups.append(dict(coordinate=c,epsilon=e,original_gate_epsilon=e in ORIGINAL_EPS,
                analytic_same_graph_repeats=analytic,triplets=triplets,empirical_slope_ranges=observed))
            count_changes=[]
            for pass_index in [0,1]:
                values={label:states[state]['counts'][pass_index] for label,state in
                    [('zero','zero'),('plus',key(c,e,1)),('minus',key(c,e,-1))]}
                changes={name:len({(v[name+'_min'],v[name+'_max']) for v in values.values()})>1
                         for name in ['n_instances','n_buckets']}
                count_changes.append(dict(pass_index=pass_index,states=values,intervals_differ_across_parameter_states=changes))
            a0,a1=min(analytic),max(analytic);n0,n1=observed['central']
            extra.append(dict(coordinate=c,epsilon=e,original_gate_epsilon=e in ORIGINAL_EPS,
                analytic=finite_range(analytic),slopes={name:finite_range([t[name] for t in triplets])
                    for name in ['slope_plus','slope_minus','central','plus_minus_gap']},
                empirical_slope_ranges=observed,
                empirical_central_range_intersects_analytic_range=max(a0,n0)<=min(a1,n1),
                distance_between_empirical_central_and_analytic_ranges=max(0.,a0-n1,n0-a1),
                central_relative_errors_vs_each_analytic=[[relative(t['central'],a) for a in analytic] for t in triplets],
                count_changes=count_changes))
    return dict(state_ranges=states,directional_groups=groups),extra,sequence


def verify_image_archive(path,chain,captures,replays):
    def record(image,reference):
        d=np.abs(image-reference)
        return dict(float_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
            reference_float_sha256=hashlib.sha256(reference.tobytes()).hexdigest(),
            strict_bitwise_equal=image.tobytes()==reference.tobytes(),
            changed_float_values=int(np.count_nonzero(image!=reference)),
            maximum_float_difference=float(d.max()),mean_float_difference=float(d.mean()))
    checked=0
    with np.load(path,allow_pickle=False) as archive:
        assert len(archive.files)==139
        for row in chain:
            i=row['repeat']
            assert record(archive[f'chain{i}_image'],archive[f'chain{i}_reference'])==row['independent_image']
            checked+=2
        for name,row in captures.items():
            image=archive['capture_'+name]
            assert image.dtype==np.float32 and np.isfinite(image).all()
            assert record(image,image)==row['image'];checked+=1
        for row in replays:
            image=archive[f"replay{row['number']:03d}"]
            assert record(image,archive['capture_'+row['state']])==row['image'];checked+=1
    assert checked==139
    return dict(arrays=139,pixel_hashes_and_differences_exactly_reproduced=True,
        mse_scope='MSE values are audited as saved scalars; target pixels are not decoded by this analysis.')


def plot(summary,states,directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'central':'#1763a6','plus':'#c25b16','minus':'#2d8b57'}
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True)
    for ax,c in zip(axes,COORDINATES):
        rows=sorted([r for r in summary if r['coordinate']==c],key=lambda r:r['epsilon'])
        x=np.array([r['epsilon'] for r in rows]);analytic=rows[0]['analytic']
        ax.axhline(analytic['mean'],color='#20252b',ls='--',lw=1.5,label='Same-graph backward (3 repeats)')
        ax.axhspan(analytic['min'],analytic['max'],color='#20252b',alpha=.12)
        for label,metric,marker in [('central','central','o'),('plus','slope_plus','^'),('minus','slope_minus','v')]:
            values=np.array([r['slopes'][metric]['mean'] for r in rows])
            lower=np.array([r['empirical_slope_ranges'][label][0] for r in rows])
            upper=np.array([r['empirical_slope_ranges'][label][1] for r in rows])
            ax.plot(x,values,color=colors[label],marker=marker,label=label+' slope')
            ax.fill_between(x,lower,upper,color=colors[label],alpha=.13)
            for xx,row in zip(x,rows):
                ax.scatter([xx]*3,row['slopes'][metric]['values'],color=colors[label],s=11,alpha=.6)
        for e in ORIGINAL_EPS:ax.axvline(e,color='#777',lw=.7,ls=':',zorder=0)
        ax.set_xscale('log');ax.set_xticks(x)
        ax.set_xticklabels([f'{e:g}'+('*' if e in ORIGINAL_EPS else '') for e in x],rotation=25)
        ax.set_title(f'Beta coordinate {c}'+(' (bias)' if c==0 else ' (feature weight 2)'))
        ax.set_xlabel('epsilon (* = original failed gate epsilon)');ax.set_ylabel('d(double crop MSE) / d beta')
        ax.grid(alpha=.18);ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0))
    axes[0].legend(fontsize=8)
    fig.suptitle('Frozen frame 8: derivative observations; bands are finite empirical ranges, not CI',fontsize=12)
    fig.savefig(directory/'directional_slopes.png',dpi=180);plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True,constrained_layout=True)
    for col,c in enumerate(COORDINATES):
        x=sorted(EPS)
        for row,metric in enumerate(['n_instances','n_buckets']):
            ax=axes[row,col]
            for sign,color,label in [(1,'#c25b16','plus'),(-1,'#2d8b57','minus')]:
                for p,style in [(0,'-'),(1,'--')]:
                    zero=states['zero']['counts'][p]
                    baseline=(zero[metric+'_min']+zero[metric+'_max'])/2
                    entries=[states[key(c,e,sign)]['counts'][p] for e in x]
                    low=np.array([v[metric+'_min']-baseline for v in entries])
                    high=np.array([v[metric+'_max']-baseline for v in entries])
                    ax.plot(x,(low+high)/2,color=color,ls=style,marker='o',ms=4,label=f'{label}, pass {p}')
                    ax.fill_between(x,low,high,color=color,alpha=.12)
            ax.axhline(0,color='#777',lw=.6);ax.set_xscale('log');ax.grid(alpha=.15)
            ax.set_ylabel(metric+' minus zero-state midpoint')
            ax.set_title(f'Beta coordinate {c}: returned {metric}')
            for e in ORIGINAL_EPS:ax.axvline(e,color='#777',lw=.6,ls=':')
            ax.set_xticks(x);ax.set_xticklabels([f'{e:g}'+('*' if e in ORIGINAL_EPS else '') for e in x],rotation=25)
            if row==1:ax.set_xlabel('epsilon (* original gate)')
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Observed native counts only; no opaque-buffer hashes or inferred mechanism',fontsize=12)
    fig.savefig(directory/'directional_native_counts.png',dpi=180);plt.close(fig)


def analyze(directory):
    assert all(not (directory/name).exists() for name in OUTPUTS),'Preserve previous analysis outputs'
    result=read(directory/'result.json');plan=read(directory/'protocol.json')
    assert result['status']=='complete' and result['checks_passed'] and result['optimizer_steps']==0
    assert not result['old_smoke_gate_passed'] and result['old_gate_threshold']==.05
    assert not result['automatic_training_authorization'] and result['no_new_chain_or_fd_acceptance_tolerance']
    assert plan['directions']==COORDINATES and plan['epsilons']==EPS and plan['original_gate_epsilons']==ORIGINAL_EPS
    assert result['protocol_sha256']==sha(directory/'protocol.json')
    names=['result.json','protocol.json','execution.json','chain.json','captures.json','replays.jsonl',
        'native_counts.json','native_counts.jsonl','state_before.json','state_after.json','cache_info.json','images_local.npz']
    inputs={name:sha(directory/name) for name in names}
    chain=read(directory/'chain.json');captures=read(directory/'captures.json')
    replays=[json.loads(line) for line in (directory/'replays.jsonl').read_text().splitlines() if line.strip()]
    assert chain==result['chain']
    assert all(row['common_latent_decoder_exact'] and row['z_still_zero_and_original_leaf_grad_fields_none'] for row in chain)
    chain_audit=audit_chain(chain)
    measurements,summary,schedule=recompute(chain,captures,replays)
    assert measurements['state_ranges']==result['measurements']['state_ranges']
    assert measurements['directional_groups']==result['measurements']['directional_groups']
    assert [{k:r[k] for k in spec} for r,spec in zip(replays,plan['replay_schedule'])]==plan['replay_schedule']
    counts=read(directory/'native_counts.json')
    counts_jsonl=[json.loads(line) for line in (directory/'native_counts.jsonl').read_text().splitlines() if line.strip()]
    assert counts==counts_jsonl
    expected=[]
    for row in chain:expected.extend(row['reference_counts']+row['counts'])
    for state in plan['parameter_states']:expected.extend(captures[state['id']]['counts'])
    for row in replays:expected.extend(row['counts'])
    assert counts==expected and len(counts)==result['native_forward_calls']==278
    assert Counter(row['stage'] for row in counts)==dict(chain_reference=6,chain_graph=6,cache_capture=50,fixed_object_replay=216)
    before,after=read(directory/'state_before.json'),read(directory/'state_after.json')
    for name in ['model','rng_sha256','beta_sha256']:assert before[name]==after[name]
    assert sha(directory/'images_local.npz')==result['image_arrays_local_only']['sha256']
    image_audit=verify_image_archive(directory/'images_local.npz',chain,captures,replays)
    for name in ['native_observer_restored','original_model_optimizer_sampler_flags_grad_rng_unchanged',
        'decoder_unchanged','beta_and_z_zero','source_input_native_files_unchanged','only_ir_frame8_pixels_decoded']:
        assert result[name],name
    assert not result['opaque_buffers_hashed']
    same_input_count_variations=[k for k,v in measurements['state_ranges'].items() if any(
        p[name+'_min']!=p[name+'_max'] for p in v['counts'] for name in ['n_instances','n_buckets'])]
    compact=dict(status='independently_recomputed',input_sha256=inputs,analysis_source_sha256=sha(Path(__file__)),
        cpu_only=True,model_loaded=False,checks_passed=True,old_gate_passed=False,new_acceptance_threshold=False,
        chain=chain_audit,directional_groups=summary,state_ranges=measurements['state_ranges'],
        replay_order_exact=True,replay_images=108,cache_states=25,native_counts=278,
        state_evidence_equal=True,image_archive_audit=image_audit,
        states_with_observed_same_input_mse_variation=[k for k,v in measurements['state_ranges'].items() if v['mse_span']>0],
        states_with_observed_same_input_count_variation=same_input_count_variations,
        groups_with_observed_parameter_state_count_change=[dict(coordinate=r['coordinate'],epsilon=r['epsilon'])
            for r in summary if any(any(p['intervals_differ_across_parameter_states'].values()) for p in r['count_changes'])],
        groups_whose_empirical_central_interval_intersects_analytic=[dict(coordinate=r['coordinate'],epsilon=r['epsilon'])
            for r in summary if r['empirical_central_range_intersects_analytic_range']],
        scope='One frame, two preselected coordinates, six fixed epsilons and finite repeats. Intervals are observed envelopes, not CI, exhaustive variability bounds, or new acceptance gates. Decoder/palette are part of the end-to-end derivative.')
    plot(summary,measurements['state_ranges'],directory)
    compact['figures_sha256']={name:sha(directory/name) for name in OUTPUTS if name.endswith('.png')}
    (directory/'directional_compact_summary.json').write_text(json.dumps(compact,indent=2),encoding='utf-8')
    lines=['# 六参数 IR opacity 方向导数：独立 CPU 复核','',
        '本分析仅读取完成后的诊断文件和本地保存图像，不加载模型、不调用 GPU、不改变旧 5% 门槛。旧 smoke 仍失败，不产生训练授权。',
        '', '25 个缓存状态、108 次重放、三次同图链式测量和 278 次 native forward 计数已逐项核对；保存图像的全部 139 个数组及其差异/哈希得到复算。原模型/RNG/β 状态记录一致。',
        '', '**链式核验边界：**依据保存的有符号投影及绝对贡献和，重算六维链误差、相对误差与取消比。没有 N 维 g_z/features 原数组，无法独立重建其 GPU 归约；不会把标量自洽误称为 native backward 正确。',
        '', '| 坐标 | gβ 三次范围 | 与 float64 投影最大绝对差 | float64 取消比范围 |', '|---|---:|---:|---:|']
    def fmt_range(value):
        return '未定义' if 'min' not in value else f"[{value['min']:.7g}, {value['max']:.7g}]"
    for row in chain_audit['coordinate_summary']:
        lines.append(f"| {row['coordinate']} | {fmt_range(row['analytic'])} | {row['abs_error_float64']['max']:.7g} | {fmt_range(row['cancellation_float64'])} |")
    lines+=['','图中 * 标记旧门槛的三档 epsilon；中心/单边斜率点为三次均值，小点为全部重复，带状区间由实际各状态 min/max 做区间减法得到。零状态共享全部 37 次观测；其余状态各四次。区间不是 CI，也不是穷尽运行波动。',
        '', f"![方向导数]({(directory/'directional_slopes.png').resolve().as_posix()})",'', '| 坐标 | epsilon | 中心斜率均值 | 实测中心区间 | 单边 + 均值 | 单边 − 均值 |', '|---|---:|---:|---:|---:|---:|']
    for row in summary:
        low,high=row['empirical_slope_ranges']['central'];s=row['slopes']
        lines.append(f"| {row['coordinate']} | {row['epsilon']:g}{'*' if row['original_gate_epsilon'] else ''} | {s['central']['mean']:.8g} | [{low:.8g}, {high:.8g}] | {s['slope_plus']['mean']:.8g} | {s['slope_minus']['mean']:.8g} |")
    overlap=len(compact['groups_whose_empirical_central_interval_intersects_analytic'])
    changed=len(compact['groups_with_observed_parameter_state_count_change'])
    lines+=['',f'12 组中，{overlap} 组实测中心区间与三次 analytic 范围相交；这是区间位置描述，不是通过率或重新验收。{changed} 组在零/正/负参数状态间出现返回计数区间不同；同输入计数变化的状态数为 {len(same_input_count_variations)}。',
        '', f"![原生返回计数]({(directory/'directional_native_counts.png').resolve().as_posix()})",'',
        '端到端响应同时包含 native 可见性/阈值、冻结 decoder 及 palette 的 floor/分段插值。计数不同支持存在分支变化的可能，不能证明其解释了全部导数偏差；计数相同也不能排除像素级阈值或 palette 分段变化。高曲率也会造成单边斜率不合。有限重复波动包络覆盖某一差异，只能作为可能解释，不能自动放行原 gate。',
        '',f"原 result SHA256：`{inputs['result.json']}`。独立分析源码 SHA256：`{compact['analysis_source_sha256']}`。完整逐组/逐坐标重算保存在 `directional_compact_summary.json`。"]
    (directory/'directional_analysis.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    for name,expected in inputs.items():assert sha(directory/name)==expected,name
    print(json.dumps(dict(status='complete',analysis=str(directory/'directional_analysis.md'),summary=str(directory/'directional_compact_summary.json'),old_gate_passed=False,model_loaded=False),indent=2))


def self_test():
    chain=[dict(repeat=i,g_beta=[.2,0.,-.3,0.,0.,0.]) for i in range(3)]
    captures={}
    states=[(None,0.,0)]+[(c,e,s) for c in COORDINATES for e in EPS for s in [1,-1]]
    for c,e,s in states:
        state=key(c,e,s)
        captures[state]=dict(mse=2.+s*e*({0:.2,2:-.3}.get(c,0))+4*e*e,
            image=dict(float_sha256=state,maximum_float_difference=0.),counts=[dict(n_instances=8,n_buckets=2)]*2)
    replays=[]
    for c in COORDINATES:
        for e in EPS:
            for repeat,order in enumerate(ORDERS):
                for position,label in enumerate(order):
                    state=key(c,e,{'zero':0,'plus':1,'minus':-1}[label])
                    replays.append(dict(number=len(replays),coordinate=c,epsilon=e,repeat=repeat,within_group=position,
                        label=label,state=state,original_gate_epsilon=e in ORIGINAL_EPS,**captures[state]))
    result,summary,_=recompute(chain,captures,replays)
    assert result['state_ranges']['zero']['observations']==37
    for row in summary:
        assert abs(row['slopes']['central']['mean']-({0:.2,2:-.3}[row['coordinate']]))<1e-10
        assert abs(row['slopes']['plus_minus_gap']['mean']-8*row['epsilon'])<1e-10
    assert relative(0.,0.) is None and relative(1.,0.)==1.
    bad=[dict(row) for row in replays];bad[1],bad[2]=bad[2],bad[1]
    try:recompute(chain,captures,bad)
    except AssertionError:pass
    else:raise AssertionError('Replay order corruption was not detected')
    print(json.dumps(dict(self_test_passed=True,quadratic_slopes_verified=True,zero_denominator_explicit=True,
        order_corruption_detected=True,real_results_read=False,model_imported=False,gpu_used=False)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test',action='store_true');mode.add_argument('--run',action='store_true')
    parser.add_argument('--directory',type=Path,default=RUN)
    args=parser.parse_args()
    if args.self_test:self_test()
    else:analyze(args.directory)
