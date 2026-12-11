"""CPU/std-library summary of the fixed eight-batch gradient diagnostic."""
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/thermal_v2/ir_private_opacity_shared_gradients_20261106'
GROUPS = ['features','shared_encoder','shared_prior']
PATHS = {'delta0':'rgb_vs_delta0','delta2000':'rgb_vs_delta2000'}
KEYS = ['left_norm','right_norm','weighted_right_over_left_norm','dot','cosine','signed_projection','negative_projection']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def range_record(values):
    defined = [v for v in values if v is not None]
    return dict(mean=statistics.mean(defined) if defined else None,
        min=min(defined) if defined else None,max=max(defined) if defined else None,
        defined_count=len(defined),values=values)


result_path = OUT/'result.json'
r = json.loads(result_path.read_text(encoding='utf-8'))
assert r['status'] == 'complete' and r['checks_passed'] and r['optimizer_steps'] == 0
assert len(r['rows']) == 24 and r['forward_calls'] == 144 and r['native_passes_with_exact_values_layout_checks'] == 288
for name,expected in r['output_sha256'].items():
    assert sha(OUT/name) == expected,name
assert sha(OUT/'protocol.json') == r['protocol_sha256']
for name in ['compact_summary.json','analysis.md']:
    assert not (OUT/name).exists(), 'Preserve existing analysis'

batches = []
for batch in range(8):
    rows = [row for row in r['rows'] if row['batch'] == batch]
    assert [row['repeat'] for row in rows] == [0,1,2]
    record = dict(batch=batch+1,frames=rows[0]['frames'],ir_frame=rows[0]['ir_frame'],
        sampling_scope=rows[0]['scope'],losses={key:range_record([row[key] for row in rows])
            for key in ['rgb_loss','ir_delta0_loss','ir_delta2000_loss']},groups={})
    before,after = record['losses']['ir_delta0_loss']['mean'],record['losses']['ir_delta2000_loss']['mean']
    record['ir_loss_change'] = after-before
    record['ir_loss_relative_change_percent'] = 100*(after-before)/before
    for group in GROUPS:
        record['groups'][group] = {
            label:{key:range_record([row[path][group][key] for row in rows]) for key in KEYS}
            for label,path in PATHS.items()}
        record['groups'][group]['ir_delta0_vs_delta2000_cosine'] = range_record([
            row['ir_delta0_vs_delta2000'][group]['cosine'] for row in rows])
        record['groups'][group]['within_repeat_vs_fixed0'] = {
            path:{key:range_record([row['vs_fixed_repeat0'][path][group][key] for row in rows])
                for key in ['cosine','difference_norm','maximum_absolute_difference']}
            for path in ['rgb','delta0','delta2000']}
    batches.append(record)

def mean_value(batch,group,condition,key):
    return batch['groups'][group][condition][key]['mean']

group_summary = {}
for group in GROUPS:
    get = lambda b,c,k:mean_value(b,group,c,k)
    group_summary[group] = dict(
        negative_projection_batches_delta0=[b['batch'] for b in batches if get(b,'delta0','negative_projection')>0],
        negative_projection_batches_delta2000=[b['batch'] for b in batches if get(b,'delta2000','negative_projection')>0],
        negative_projection_removed=[b['batch'] for b in batches if get(b,'delta0','negative_projection')>0 and get(b,'delta2000','negative_projection')==0],
        negative_projection_created=[b['batch'] for b in batches if get(b,'delta0','negative_projection')==0 and get(b,'delta2000','negative_projection')>0],
        ir_norm_decreased_batches=[b['batch'] for b in batches if get(b,'delta2000','right_norm')<get(b,'delta0','right_norm')],
        positive_projection_weakened_batches=[b['batch'] for b in batches if get(b,'delta0','signed_projection')>0 and 0<get(b,'delta2000','signed_projection')<get(b,'delta0','signed_projection')],
        max_observed_within_triplet_cosine_span=max(
            b['groups'][group][c]['cosine']['max']-b['groups'][group][c]['cosine']['min']
            for b in batches for c in PATHS),
        max_observed_within_triplet_h_span=max(
            b['groups'][group][c]['negative_projection']['max']-b['groups'][group][c]['negative_projection']['min']
            for b in batches for c in PATHS))

summary = dict(status='descriptive_summary',result_sha256=sha(result_path),
    protocol_sha256=r['protocol_sha256'],summary_source_sha256=sha(Path(__file__)),
    repeats_averaged=3,batches=batches,group_summary=group_summary,
    loss_improved_batches=[b['batch'] for b in batches if b['ir_loss_change']<0],
    loss_worsened_batches=[b['batch'] for b in batches if b['ir_loss_change']>0],
    interpretation=r['interpretation'],projection_scope=r['projection_scope'],
    aggregation_scope='Descriptive means/ranges of the three scheduled repeats in each of eight fixed batches; no confidence interval, acceptance threshold, sequence-level or RGB-benefit estimate.')
(OUT/'compact_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')

lines = [
    '# 固定 IR 私有 opacity 后的共享梯度：八批诊断',
    '',
    '同一 R10 30k 模型，δ=0 与完成 2000 步的固定 δ；八批各三次，未进行任何模型优化。以下数值是三次重复均值，逐次值、范围、norm/dot/s 和梯度哈希保留在 JSON。',
    '',
    '24 次重复、144 次 forward 与 288 次 native 参数值/布局核验全部完成；共同 latent 的 decoder、RGB 共同 latent+SH 和纯 loss 的 prediction 导数均严格核验。原模型、两个 optimizer、loss 计数器、flags、`.grad`、sampler、RNG、固定 δ 与绑定文件未变。首批两种 δ 的 geometry/raw-opacity/δ 导数均 unused。',
    '',
    f"实际独立调用仍有 {r['independently_unequal_image_calls']}/144 图像不逐位相同，最大差 {r['maximum_independent_image_difference']:.9g}；旧 strict 失败保留，没有新增容差。成功仅指控制项完成。首次启动崩溃与随后 CPU 定位、显式授权重试证据另存原目录，未覆盖。",
    '',
    '批次 1–4 的 IR 首帧属于 δ-fit；其 RGB 批含内部 check，不能把整批称为 fit-only。批次 5–8 属固定内部 δ-check，原 R10 已见过；没有主验证或官方测试像素。',
    '',
    '| 批次 / IR 帧 | RGB loss | IR loss：δ0 → δ2000 | 相对变化 |',
    '|---|---:|---:|---:|',
]
for b in batches:
    loss=b['losses']
    lines.append(f"| {b['batch']} / {b['ir_frame']} | {loss['rgb_loss']['mean']:.7f} | {loss['ir_delta0_loss']['mean']:.7f} → {loss['ir_delta2000_loss']['mean']:.7f} | {b['ir_loss_relative_change_percent']:+.2f}% |")
lines += ['',
    '下表每格为 `cosine / h×100%`，箭头为 δ0 → δ2000；`s=.03〈gR,gI〉/‖gR‖²`，`h=max(0,-s)`。只有 RGB-vs-IR 的 s/h 表示相对 RGB 的局部反向分量。',
    '', '| 批次 | Gaussian features | Shared encoder | Prior |', '|---|---|---|---|']
for b in batches:
    cells=[]
    for group in GROUPS:
        before=b['groups'][group]['delta0']; after=b['groups'][group]['delta2000']
        cells.append(f"{before['cosine']['mean']:+.4f} / {100*before['negative_projection']['mean']:.3f}% → {after['cosine']['mean']:+.4f} / {100*after['negative_projection']['mean']:.3f}%")
    lines.append('| '+str(b['batch'])+' | '+' | '.join(cells)+' |')
lines += ['',
    '四个历史 IR 首帧的 loss 全部降低，四个内部 check 首帧全部升高。该局部采样呈现拟合转移不一致；不是对整个序列或训练过拟合机制的独立证明。',
    '',
    'Features 在批次 1、4、8 的负投影减小，但批次 3 新增负投影；encoder 在批次 1、2 消除负投影，却在批次 3 新增负投影。不能概括为所有共享梯度冲突都下降。',
    '',
    'Prior 的 IR 梯度范数八批均下降：批次 5、8 的负投影减弱，同时其余六批原有正投影也全部减弱。批次 8 的 prior cosine 反而更负，说明仅看范数或 h 减小不足以判断方向改善。',
    '',
    '三次重复的全部范围已保存，不将有限重复的数值范围用作容差。这些是固定模型、有限批次的欧氏偏导；没有 Adam 预条件、训练增长规则或未来优化的因果结论，不能据此声称 RGB/暗部/轮廓改善。',
    '',
    f"原始结果 SHA256：`{sha(result_path)}`。紧凑 JSON SHA256：`{sha(OUT/'compact_summary.json')}`。",
]
(OUT/'analysis.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps(dict(summary=str(OUT/'compact_summary.json'),analysis=str(OUT/'analysis.md'),
    result_sha256=sha(result_path),group_summary=group_summary),indent=2))
