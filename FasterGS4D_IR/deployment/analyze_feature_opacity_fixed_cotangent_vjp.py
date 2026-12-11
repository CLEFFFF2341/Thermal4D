"""Compact stdlib-only scalar analysis; no model/native import or experiment rerun."""
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REPORTS=ROOT/'reports/thermal_v2'
RUN=REPORTS/'ir_feature_opacity_fixed_cotangent_vjp_20261106'
OLD=REPORTS/'ir_feature_opacity_directional_diagnostic_20261106'
OUT=REPORTS/'ir_feature_opacity_fixed_cotangent_vjp_analysis_20261106.json'
MD=OUT.with_suffix('.md')
PROTOCOL_SHA='9fbadfa228fb1865c9609059396f344308892d43a966c6e47171c9dc0a407a79'
DRIVER_SHA='a1262fdd115d34673a340c3b7829fa422ac164a8c27aada50e35c73c42882b87'
OLD_RESULT_SHA='5f8af4d01bdc0cae0865a572488b5ae47cba182abfe9bffc49a4a2cb2666a631'
EPS=(.03,.01,.003,.001,.0003,.0001)
ORDERS=[['zero','plus','minus'],['zero','minus','plus'],['zero','plus','minus']]


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative(a,b):
    denominator=max(abs(a),abs(b))
    return abs(a-b)/denominator if denominator else None


def close(a,b):
    if a is None or b is None: return a is b
    return math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-15)


def sid(c,e,s): return 'zero' if s==0 else f'beta{c}_eps{e:g}_{"plus" if s>0 else "minus"}'


def main():
    assert not OUT.exists() and not MD.exists(),'Do not replace an earlier analysis'
    assert 'torch' not in sys.modules
    files={}
    def load(path,lines=False):
        before=path.stat();data=path.read_bytes();after=path.stat()
        assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),path
        files[path.relative_to(ROOT).as_posix()]=dict(sha256=hashlib.sha256(data).hexdigest(),
            size_bytes=len(data),mtime_ns=after.st_mtime_ns)
        return [json.loads(line) for line in data.decode('utf-8').splitlines() if line] if lines else json.loads(data)
    plan=load(RUN/'protocol.json');result=load(RUN/'result.json')
    chain=load(RUN/'chain.json');q0=load(RUN/'q0.json')
    captures=load(RUN/'captures.json');replays=load(RUN/'replays.jsonl',True)
    counts=load(RUN/'native_counts.json');before=load(RUN/'state_before.json');after=load(RUN/'state_after.json')
    old=load(OLD/'result.json');old_replays=load(OLD/'replays.jsonl',True)
    assert sha(RUN/'protocol.json')==PROTOCOL_SHA and sha(ROOT/'deployment/diagnose_feature_opacity_fixed_cotangent_vjp.py')==DRIVER_SHA
    assert sha(OLD/'result.json')==OLD_RESULT_SHA and result['previous_directional_result_sha256']==OLD_RESULT_SHA
    assert result['status']=='complete' and result['checks_passed'] and result['optimizer_steps']==0
    assert result['old_gate_passed'] is False and not result['automatic_training_authorization']
    assert len(chain)==3 and len(captures)==25 and len(replays)==108 and len(counts)==result['native_forward_calls']==278
    assert chain==result['chain'] and result['protocol_sha256']==PROTOCOL_SHA
    assert plan['directions']==[0,2] and plan['epsilons']==list(EPS) and plan['chain_graphs']==3
    assert [r['repeat'] for r in chain]==[0,1,2]
    assert [r['baseline_for_fixed_q0_replays'] for r in chain]==[True,False,False]
    assert all(before[k]==after[k] for k in ('model','rng_sha256','beta_sha256'))
    assert after['q0']==result['q0'] and q0['source']=='first differentiable zero graph (repeat=0)' and q0['detached']
    qhash=result['q0']['sha256']
    assert q0['sha256']==qhash==chain[0]['q_j']['sha256']
    baseline=chain[0]['local_vjp']['g_beta']
    assert result['analytic_baseline_first_graph_only']==dict(local_vjp=baseline,mse=chain[0]['mse']['g_beta'])
    chain_rows=[]
    for row in chain:
        differences=[v-m for v,m in zip(row['local_vjp']['g_beta'],row['mse']['g_beta'])]
        maximum=max(abs(v) for v in differences)
        assert close(maximum,row['gradient_comparison']['g_beta']['maximum_float_difference'])
        assert row['q0_bytes_sha256']==qhash
        projections=[]
        for kind in ('mse','local_vjp'):
            for p in row[kind]['projections']:
                a=row[kind]['g_beta'][p['coordinate']]
                assert a==p['analytic']
                for suffix in ('original_dtype','float64'):
                    b=p['projection_'+suffix]
                    assert close(abs(a-b),p['abs_error_'+suffix]) and close(relative(a,b),p['relative_error_'+suffix])
                projections.append(dict(kind=kind,coordinate=p['coordinate'],
                    float64_relative_error=relative(a,p['projection_float64'])))
        chain_rows.append(dict(repeat=row['repeat'],baseline_used=row['repeat']==0,
            q_j_sha256=row['q_j']['sha256'],q_j_equals_first_hash=row['q_j']['sha256']==qhash,
            q_j_vs_q0_reported=row['q_j_vs_fixed_q0'],
            beta_mse_minus_local_vjp=[-v for v in differences],beta_max_abs_difference=maximum,
            beta_strict_flag_reported=row['gradient_comparison']['g_beta']['strict_bitwise_equal'],
            g_z_comparison_reported=row['gradient_comparison']['g_z'],projections_recomputed=projections))
    expected_schedule=[dict(coordinate=c,epsilon=e,repeat=r,within_group=k,label=label,
        state=sid(c,e,{'zero':0,'plus':1,'minus':-1}[label]))
        for c in (0,2) for e in EPS for r,order in enumerate(ORDERS) for k,label in enumerate(order)]
    for number,(row,spec) in enumerate(zip(replays,expected_schedule)):
        assert row['number']==number and all(row[k]==v for k,v in spec.items())
        assert row['q0_bytes_sha256']==qhash and row['objective']=='fixed_q0_linear_latent_sum'
        assert row['decoder_palette_warp_crop_called'] is False
        assert all(c in counts for c in row['counts'])
    assert all(row['q0_bytes_sha256']==qhash for row in captures.values())
    states={}
    for state,cap in captures.items():
        rows=[cap]+[r for r in replays if r['state']==state];values=[r['linear_j'] for r in rows]
        state_counts=[dict(pass_index=p,**{key+'_'+suffix:fn(r['counts'][p][key] for r in rows)
            for key in ('n_instances','n_buckets') for suffix,fn in [('min',min),('max',max)]}) for p in (0,1)]
        record=dict(observations=len(rows),objective_min=min(values),objective_max=max(values),objective_span=max(values)-min(values),
            latent_hashes=sorted({r['latent']['float_sha256'] for r in rows}),
            maximum_latent_difference_from_first=max(r['latent']['maximum_float_difference'] for r in rows),counts=state_counts)
        reported=result['measurements']['state_ranges'][state]
        assert all(record[k]==reported[k] for k in record)
        states[state]=record
    assert set(states)=={'zero'}|{sid(c,e,s) for c in (0,2) for e in EPS for s in (1,-1)}
    groups=[]
    reported_groups={(g['coordinate'],g['epsilon']):g for g in result['measurements']['directional_groups']}
    old_groups={(g['coordinate'],g['epsilon']):g for g in old['measurements']['directional_groups']}
    assert len(reported_groups)==len(old_groups)==12
    for c in (0,2):
        for e in EPS:
            triplets=[];reported=reported_groups[(c,e)];old_group=old_groups[(c,e)]
            old_analytic=old_group['analytic_same_graph_repeats'][0]
            assert reported['first_graph_fixed_q0_analytic']==baseline[c]
            assert reported['previous_end_to_end_mse']==old_group
            for repeat in range(3):
                rows=[r for r in replays if r['coordinate']==c and r['epsilon']==e and r['repeat']==repeat]
                old_rows=[r for r in old_replays if r['coordinate']==c and r['epsilon']==e and r['repeat']==repeat]
                assert [r['label'] for r in rows]==ORDERS[repeat] and len(old_rows)==3
                v={r['label']:r['linear_j'] for r in rows};m={r['label']:r['mse'] for r in old_rows}
                central=(v['plus']-v['minus'])/(2*e);plus=(v['plus']-v['zero'])/e;minus=(v['zero']-v['minus'])/e
                old_fd=(m['plus']-m['minus'])/(2*e)
                calculated=dict(slope_plus=plus,slope_minus=minus,central=central,plus_minus_gap=plus-minus,
                    central_minus_first_graph_fixed_q0_analytic=central-baseline[c],
                    relative_error_vs_first_graph_fixed_q0=relative(central,baseline[c]))
                saved=reported['triplets'][repeat]
                assert saved['linear_j']==v and saved['order']==ORDERS[repeat]
                assert all(close(value,saved[key]) for key,value in calculated.items())
                assert close(old_fd,old_group['triplets'][repeat]['central'])
                triplets.append(dict(repeat=repeat,order=ORDERS[repeat],linear_j=v,**calculated,
                    old_mse_first_graph_analytic=old_analytic,old_mse_fd=old_fd,
                    old_mse_signed_gap=old_fd-old_analytic,old_mse_relative_error=relative(old_fd,old_analytic)))
            z,p,m=states['zero'],states[sid(c,e,1)],states[sid(c,e,-1)]
            envelopes=dict(plus=[(p['objective_min']-z['objective_max'])/e,(p['objective_max']-z['objective_min'])/e],
                minus=[(z['objective_min']-m['objective_max'])/e,(z['objective_max']-m['objective_min'])/e],
                central=[(p['objective_min']-m['objective_max'])/(2*e),(p['objective_max']-m['objective_min'])/(2*e)])
            assert all(all(close(a,b) for a,b in zip(envelopes[k],reported['empirical_slope_ranges'][k])) for k in envelopes)
            count_delta=[dict(pass_index=i,
                instances_plus_minus=p['counts'][i]['n_instances_min']-m['counts'][i]['n_instances_min'],
                buckets_plus_minus=p['counts'][i]['n_buckets_min']-m['counts'][i]['n_buckets_min']) for i in (0,1)]
            groups.append(dict(coordinate=c,epsilon=e,original_gate_epsilon=e in (.01,.003,.001),
                analytic_first_graph_q0=baseline[c],triplets=triplets,empirical_slope_ranges=envelopes,
                counts_plus_minus_delta=count_delta))
    for path,record in files.items():
        st=(ROOT/path).stat()
        assert st.st_size==record['size_bytes'] and st.st_mtime_ns==record['mtime_ns'] and sha(ROOT/path)==record['sha256'],path
    assert 'torch' not in sys.modules
    output=dict(status='independent_scalar_recomputation',created_utc=datetime.now(timezone.utc).isoformat(),checks_passed=True,
        analysis_source_sha256=sha(Path(__file__)),input_files=files,
        driver_sha256=DRIVER_SHA,protocol_sha256=PROTOCOL_SHA,
        analytic_baseline='chain[0].local_vjp.g_beta only; no average over three q_j graphs',q0_sha256=qhash,
        first_graph_q0_analytic=baseline,first_graph_mse_analytic=chain[0]['mse']['g_beta'],chain=chain_rows,
        state_ranges=states,directional_groups=groups,counts=dict(chain_graphs=3,captures=25,replays=108,native_calls_reported=278),
        state_model_rng_beta_identical=True,zero_optimizer_steps=True,old_gate_passed=False,
        new_threshold_or_training_authorization=False,torch_imported=False,native_calls_by_analysis=0,
        full_source_manifest_reaudited=False,npz_opened_or_rehashed=False,
        limits='Scalar JSON recomputation only. q/latent/g_z array differences and guard outcomes retained as reported; no independent NPZ tensor comparison or new GPU observation. Count differences identify schedule changes, not their causal contribution.')
    table=[]
    for g in groups:
        t=g['triplets'][0]
        table.append(f"| {g['coordinate']} | {g['epsilon']:g} | {g['analytic_first_graph_q0']:.9g} | {t['central']:.9g} | {100*t['relative_error_vs_first_graph_fixed_q0']:.5f}% | {100*t['old_mse_relative_error']:.5f}% | {g['counts_plus_minus_delta'][0]['instances_plus_minus']:+d} |")
    max_span=max(s['objective_span'] for s in states.values())
    changed=sum(s['objective_span']!=0 or len(s['latent_hashes'])!=1 for s in states.values())
    md=f'''# 固定 q0 latent VJP：独立标量复核

已独立复算12组方向/epsilon、36个三次重放中心与单边差分。解析基准严格取第一张零状态图的 q0 与 `chain[0].local_vjp.g_beta`；没有取三张图的平均，也没有把局部 q_j 用于后续固定重放。q0 SHA256 为 `{qhash}`。

下表列每组三次固定顺序中的第一次；完整三次结果与有限观测范围保存在JSON，不筛选结果。相对误差定义为 `abs(FD−analytic)/max(abs(FD),abs(analytic))`。旧MSE也使用其第一张同图梯度，避免用三次平均改变对照。

| beta坐标 | epsilon | 首图fixed-q解析 | fixed-q中心FD | fixed-q相对误差 | 旧MSE相对误差 | 两pass相同规则下pass0实例数(+−−) |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

25个固定状态中，{changed} 个在capture及同状态重放之间出现scalar J或latent哈希变化；最大实测J范围为 {max_span:.12g}。范围只描述已观测波动，不是统计置信区间，也不用于增加容差。两pass的实例/桶数量及正负差分别保存于JSON；这些数量只能证明调度发生变化，不能单独量化其对FD误差的贡献。

三张零图的q_j是否与第一q0同hash：{[r['q_j_equals_first_hash'] for r in chain_rows]}。原MSE与局部q_j线性目标在同一保存的native前向图上的beta梯度最大差分别为 {[r['beta_max_abs_difference'] for r in chain_rows]}；g_z的比较保留原记录，未从JSON虚构150万维数组重算。同图Xᵀg_z投影的误差均由保存的解析值与投影值重新计算。模型状态、RNG、beta的前后JSON完全一致；q0与缓存的字节保护及opaque buffer未检查范围沿用原运行记录。

固定q重放移除了跨beta状态重新经过decoder/palette/warp/crop的非线性，却仍包含native筛选、排序、浮点计算和反传。若fixed-q仍明显失配，则下游非线性不是充分解释；不能仅凭这一结果判定native backward实现错误，也不能把n_instances改变认作已定位根因。若fixed-q改善，只能说明该点/方向的线性化更一致，不能直接归因palette。微场景通过与真实场景失败应共同保留；旧smoke仍失败，不形成full或训练授权，也不代表RGB/IR重建收益。

本分析仅用标准库读取JSON/JSONL，未导入torch/原driver/native，未运行GPU，未读取或重新哈希大NPZ，也未重复全源manifest审计。关键protocol、driver、旧directional result与本次输入产物hash已绑定，所有读取文件前后稳定。[机器可读结果](E:/4D_Gaussian/reports/thermal_v2/ir_feature_opacity_fixed_cotangent_vjp_analysis_20261106.json)包含全部三次FD、旧MSE gap、同图差异和25状态范围。
'''
    with OUT.open('x',encoding='utf-8',newline='\n') as f: json.dump(output,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    with MD.open('x',encoding='utf-8',newline='\n') as f: f.write(md)
    print(json.dumps(dict(checks_passed=True,q0_sha256=qhash,groups=12,max_state_J_span=max_span,
        same_state_changed_count=changed,chain_beta_differences=[r['beta_max_abs_difference'] for r in chain_rows]),ensure_ascii=False))


if __name__=='__main__': main()
