"""CPU audit of immutable reviewed R10 opacity-only probe artifacts; no model load/render."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from ir_probe_support_stats import merge_support_statistics

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / 'reports/thermal_v2'
RUN = R / 'ir_shared_feature_private_opacity_reviewed2000_20261106'
SMOKE = R / 'ir_shared_feature_private_opacity_reviewed_smoke_20261106'
OLD = R / 'ir_shared_feature_private_opacity_smoke_20261106'
REPEAT = R / 'ir_shared_opacity_ir_repeatability_20261106'
OUT = R / 'ir_shared_feature_private_opacity_reviewed2000_audit_20261106.json'
MD = R / 'ir_shared_feature_private_opacity_reviewed2000_analysis_20261106.md'
METRICS = ['psnr', 'ssim', 'mae', 'mse']
TRACE_SHA = 'a1f7869362af88413213b9fdf13867fc8c421ba97373eba0c4d99e28262aaa81'
HASHES = {}
SIGNATURES = {}


def sha(path):
    a = path.stat()
    with path.open('rb') as stream:
        value = hashlib.file_digest(stream, 'sha256').hexdigest()
    b = path.stat()
    assert (a.st_size, a.st_mtime_ns, a.st_ino) == (b.st_size, b.st_mtime_ns, b.st_ino), path
    return value


def record(path, expected=None):
    key = str(path.relative_to(ROOT)).replace('\\', '/')
    value = sha(path)
    if expected is not None:
        assert value == expected, key
    if key in HASHES:
        assert HASHES[key] == value, key
    HASHES[key] = value
    stat = path.stat()
    SIGNATURES[key] = [stat.st_size, stat.st_mtime_ns, stat.st_ino]
    return value


def read(path):
    record(path)
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def audit_external(path, steps, count, checkpoint_hash):
    record(path)
    state = torch.load(path, map_location='cpu', weights_only=True)
    assert set(state) == {'delta', 'optimizer', 'step', 'source_checkpoint_sha256'}
    assert state['step'] == steps and state['source_checkpoint_sha256'] == checkpoint_hash
    delta, optimizer = state['delta'], state['optimizer']
    assert delta.shape == (count, 1) and delta.dtype == torch.float32 and delta.device.type == 'cpu'
    assert not delta.requires_grad and torch.isfinite(delta).all()
    assert len(optimizer['param_groups']) == 1 and set(optimizer['state']) == {0}
    group = optimizer['param_groups'][0]
    assert group['params'] == [0] and group['lr'] == .05 and group['betas'] == (.9, .999)
    assert group['eps'] == 1e-8 and group['weight_decay'] == 0
    assert not any(group[k] for k in ['amsgrad', 'maximize', 'capturable', 'differentiable'])
    moments = optimizer['state'][0]
    assert set(moments) == {'step', 'exp_avg', 'exp_avg_sq'} and float(moments['step']) == steps
    for name in ['exp_avg', 'exp_avg_sq']:
        assert moments[name].device.type == 'cpu' and moments[name].dtype == delta.dtype
        assert moments[name].shape == delta.shape and torch.isfinite(moments[name]).all()
    assert (moments['exp_avg_sq'] >= 0).all()
    values = delta.flatten()
    result = dict(step=steps, shape=list(delta.shape), dtype=str(delta.dtype), finite_delta_and_adam=True,
        one_parameter_binding=True, parameter_count=delta.numel(), delta_sha256=hashlib.sha256(delta.numpy().tobytes()).hexdigest(),
        nonzero_delta_count=int(torch.count_nonzero(delta)), min=float(values.min()), max=float(values.max()),
        mean_float64=float(values.double().mean()), absolute_mean_float64=float(values.double().abs().mean()),
        quantiles_float64=torch.quantile(values.double(), torch.tensor([0, .1, .5, .9, 1], dtype=torch.float64)).tolist(),
        optimizer_group=group, source_checkpoint_sha256=checkpoint_hash)
    record(path)
    return result


def main():
    torch.set_num_threads(2)
    assert not torch.cuda.is_initialized() and not OUT.exists() and not MD.exists()
    # Hash immutable run outputs before calculation, including files not otherwise parsed.
    for directory in [RUN, SMOKE, OLD]:
        for path in sorted(directory.iterdir()):
            if path.is_file():
                record(path)
    complete, protocol = read(RUN/'complete.json'), read(RUN/'protocol.json')
    smoke_complete, smoke_protocol = read(SMOKE/'complete.json'), read(SMOKE/'protocol.json')
    review = read(R/'ir_shared_opacity_repeatability_review_20261106.json')
    smoke_review = read(R/'ir_shared_feature_private_opacity_smoke_review_20261106.json')
    assert complete['checks_passed'] and complete['phase'] == 'full' and complete['steps'] == 2000
    assert protocol['phase'] == 'full' and protocol['steps'] == 2000 and protocol['seed'] == 0
    assert smoke_complete['checks_passed'] and smoke_complete['steps'] == 2 and smoke_complete['phase'] == 'smoke'
    assert smoke_review['checks_passed'] and smoke_review['status'] == 'reviewed_for_fixed_2000_step_probe'
    for name, value in smoke_review['smoke_output_sha256'].items():
        record(SMOKE/name, value)
    for name, value in protocol['reviewed_smoke_sha256'].items():
        record(SMOKE/name, value)
    for key in ['source_sha256', 'checkpoint_sha256', 'design_sha256', 'review_sha256', 'audit_result_sha256',
            'audit_protocol_sha256', 'old_failure_sha256', 'reviewed_input_sha256', 'input_file_sha256', 'input_manifest_sha256',
            'fit_indices', 'check_indices', 'adam', 'crop_xy', 'loss', 'initialization', 'full_sampling_sha256',
            'equivalence_policy', 'native_binary_sha256', 'runtime', 'frozen_state_initial_sha256', 'gaussian_count',
            'initial_rng_sha256', 'initial_delta_sha256', 'decoder_copy_sha256']:
        assert protocol[key] == smoke_protocol[key], key
    assert protocol['adam'] == dict(lr=.05, betas=[.9,.999], eps=1e-8, weight_decay=0)
    assert protocol['crop_xy'] == [48,40] and protocol['loss'] == '.8 L1 + .2 fused_DSSIM'
    assert not protocol['main_validation_evaluated'] and not protocol['official_test_pixels_loaded']
    assert protocol['runtime'] == review['runtime_expected']
    assert complete['native_binary_sha256'] == protocol['native_binary_sha256'] == review['native_binary_sha256']
    assert record(ROOT/'deployment/probe_shared_feature_private_opacity_reviewed.py') == complete['source_sha256'] == smoke_review['driver_sha256']
    assert record(ROOT/'deployment/probe_shared_feature_private_opacity.py') == complete['original_driver_sha256'] == review['original_driver_sha256']
    assert record(R/'ir_shared_feature_private_opacity_design_20261106.md') == complete['design_sha256'] == protocol['design_sha256']
    for name, value in protocol['source_sha256'].items():
        record(ROOT/name, value)
    assert protocol['reviewed_input_sha256'] == review['audited_input_sha256']
    for name, value in protocol['reviewed_input_sha256'].items():
        record(ROOT/name, value)
    for files in protocol['input_file_sha256'].values():
        for name, value in files.items():
            record(ROOT/name, value)
    source_protocol = read(R/'round10_feature_ir_s0/protocol.json')
    ids = source_protocol['training_indices']
    split = {'fit': [i for i in ids if i%64 >= 8], 'check': [i for i in ids if i%64 < 8]}
    assert [len(split['fit']),len(split['check'])] == [544,96]
    assert all(protocol[s+'_indices'] == split[s] for s in split)
    assert len(set(ids)) == 640 and set(ids).isdisjoint(source_protocol['validation_indices'])
    expected_trace = []
    for epoch in range(4):
        permutation = np.random.default_rng(np.random.SeedSequence([0,epoch])).permutation(544)
        expected_trace.extend(split['fit'][int(i)] for i in permutation)
    expected_trace = expected_trace[:2000]
    sampling = read(RUN/'sampling_audit.json')
    assert sampling['draws'] == 2000 and sampling['frames'] == expected_trace
    actual_sha = hashlib.sha256(np.asarray(sampling['frames'],dtype='<i4').tobytes()).hexdigest()
    assert actual_sha == TRACE_SHA == sampling['trace_sha256'] == protocol['expected_sampling_sha256'] == complete['sampling_sha256']
    smoke_sampling = read(SMOKE/'sampling_audit.json')
    assert smoke_sampling['frames'] == expected_trace[:2] == [151,589]
    checkpoint_hash = record(R/'round10_feature_ir_s0/prefix.train', protocol['checkpoint_sha256'])
    assert checkpoint_hash == complete['checkpoint_sha256'] == review['original_checkpoint_sha256']
    external = audit_external(RUN/'external_parameters.pt',2000,protocol['gaussian_count'],checkpoint_hash)
    smoke_external = audit_external(SMOKE/'external_parameters.pt',2,protocol['gaussian_count'],checkpoint_hash)
    zero_record = dict(shape=[protocol['gaussian_count'],1],dtype='float32',
        sha256=hashlib.sha256(np.zeros((protocol['gaussian_count'],1),dtype=np.float32).tobytes()).hexdigest())
    assert digest_json(zero_record) == protocol['initial_delta_sha256']
    assert external['min'] == complete['private_opacity_delta_distribution']['min']
    assert external['max'] == complete['private_opacity_delta_distribution']['max']

    frozen = read(RUN/'frozen_state_before.json')
    assert frozen['gradients_all_none'] and digest_json(frozen) == protocol['frozen_state_initial_sha256']
    for directory, suffixes in [(RUN,['after_initial','after_preflight','after_fit','after']),
            (SMOKE,['before','after_initial','after_preflight','after_fit','after']), (OLD,['before','after_initial'])]:
        for suffix in suffixes:
            assert read(directory/f'frozen_state_{suffix}.json') == frozen
    assert all(complete[k] for k in ['frozen_model_optimizer_sampler_flags_unchanged', 'frozen_model_gradients_all_none', 'decoder_copy_unchanged', 'rng_unchanged'])
    initial_meta = {k: frozen['existing_snapshot'][k] for k in ['model_iterations','active_sh_degree','active_sh_bases','shared_feature_start','shared_feature_warmup_until','shared_feature_thermal','sampler_position']}
    assert initial_meta['model_iterations'] == 30000 and initial_meta['sampler_position'] == 120000
    old_failure = read(OLD/'strict_equivalence_failure.json')
    assert not old_failure['strict_bitwise_equal'] and old_failure['optimizer_steps'] == 0
    assert not any((OLD/name).exists() for name in ['complete.json','training.jsonl','external_parameters.pt'])
    record(OLD/'strict_equivalence_failure.json',review['old_failure_sha256'])
    repeat = read(REPEAT/'result.json')
    record(REPEAT/'result.json',review['audit_result_sha256'])
    record(REPEAT/'protocol.json',review['audit_protocol_sha256'])
    assert repeat['checks_passed'] and repeat['status'] == 'complete' and not repeat['accepted_strict_mismatch']
    assert repeat['optimizer_steps'] == repeat['gradient_tests'] == 0
    for name, value in repeat['output_files'].items():
        record(REPEAT/name,value['sha256'])
    equality, decision = read(RUN/'initial_equivalence.json'), read(RUN/'structural_equivalence_decision.json')
    assert equality['images'] == 640 and equality['native_calls_with_all_arguments_compared'] == 1280
    assert equality['native_arguments_bitwise_equal'] and equality['common_input_decoder_observation_bitwise_equal']
    assert not equality['strict_bitwise_equal'] and not complete['strict_initial_image_equality']
    assert decision['structural_equivalence_accepted'] and complete['structural_equivalence_accepted']
    assert not decision['numerical_tolerance_added'] and not decision['finite_repeatability_range_used_as_acceptance']
    assert decision['current_changed_frames'] == equality['changed_frames']
    assert len(equality['changed_frames']) == sum(not r['strict_bitwise_equal'] for r in equality['frame_rows'])
    assert all(r['native_arguments_bitwise_equal'] and r['common_input_decoder_observation_bitwise_equal'] for r in equality['frame_rows'])
    assert decision['current_maximum_float_difference'] == equality['maximum_float_difference']
    assert max(r['max_float_difference'] for r in equality['frame_rows']) == equality['maximum_float_difference']
    assert record(R/'ir_shared_opacity_repeatability_review_20261106.json') == decision['review_sha256'] == complete['review_sha256']
    math_audit = read(RUN/'cpu_math_audit.json')
    assert math_audit['checks_passed'] and math_audit['double_gradcheck'] and not math_audit['cuda_initialized']
    fd = read(SMOKE/'native_gradient_audit.json')
    inherited = read(RUN/'inherited_native_gradient_gate.json')
    assert fd['checks_passed'] and fd['rng_restored'] and fd['frozen_model_gradients_all_none'] and fd['optimizer_steps'] == 0
    assert fd['frame'] == 8 and [r['epsilon'] for r in fd['finite_differences']] == [.01,.003,.001]
    assert any(r['relative_error'] < .05 for r in fd['finite_differences'])
    assert inherited['checks_passed'] and inherited['same_representation_dependencies_native_runtime']
    assert record(SMOKE/'native_gradient_audit.json') == inherited['audit_sha256']

    measurements = {label: read(RUN/f'{label}_metrics.json') for label in ['initial','final']}
    saved_paired = read(RUN/'paired_metrics.json')
    paired, objectives = {}, {}
    for subset, frame_ids in split.items():
        objectives[subset] = {}
        for label in ['initial','final']:
            metric = measurements[label][subset]
            assert metric['frames'] == len(frame_ids) and [r['frame'] for r in metric['frame_rows']] == frame_ids
            for name in METRICS:
                value = float(np.mean([r[name] for r in metric['frame_rows']]))
                assert math.isfinite(value) and value == metric[name] == complete[label][subset][name]
            objectives[subset][label] = .8*metric['mae']/255+.2*(1-metric['ssim'])
        before, after = measurements['initial'][subset], measurements['final'][subset]
        differences = [dict(frame=a['frame'], **{name:b[name]-a[name] for name in METRICS}) for a,b in zip(before['frame_rows'],after['frame_rows'])]
        assert differences == saved_paired[subset]['frame_rows']
        aggregate = {name:after[name]-before[name] for name in METRICS}
        assert aggregate == saved_paired[subset]['difference']
        positive = sum(r['psnr']>0 for r in differences)
        assert positive == saved_paired[subset]['positive_psnr_frames']
        objectives[subset]['delta'] = objectives[subset]['final']-objectives[subset]['initial']
        objectives[subset]['relative_change_percent'] = 100*(objectives[subset]['final']/objectives[subset]['initial']-1)
        objectives[subset]['improved_frames'] = sum(.8*r['mae']/255-.2*r['ssim'] < 0 for r in differences)
        paired[subset] = dict(delta=aggregate, psnr_positive_frames=positive,
            ssim_positive_frames=sum(r['ssim']>0 for r in differences),
            mae_improved_frames=sum(r['mae']<0 for r in differences),
            mse_improved_frames=sum(r['mse']<0 for r in differences),
            mae_reduction_percent=100*(1-after['mae']/before['mae']),
            mse_reduction_percent=100*(1-after['mse']/before['mse']),
            psnr_delta_quantiles=np.quantile([r['psnr'] for r in differences],[0,.1,.5,.9,1]).tolist())

    support, support_cross = {}, {}
    for label in ['initial','final']:
        loaded = read(RUN/f'{label}_support.json')
        support[label], support_cross[label] = {}, {}
        for subset, frame_ids in split.items():
            original = loaded[subset]
            assert [r['frame'] for r in original['frame_rows']] == frame_ids
            aggregate = merge_support_statistics([r['statistics'] for r in original['frame_rows']])
            assert aggregate == original['aggregate'], (label,subset,'support reaggregation')
            assert aggregate['metadata']['supplied_support_weights_present'] and aggregate['metadata']['warped_alpha_origin'] == 'supplied_actual_warp'
            assert aggregate['metadata']['gradients_detached'] and aggregate['metadata']['arithmetic_device'] == 'cpu'
            total, summary = aggregate['totals'], aggregate['summary']
            assert total['source']['exact_zero_pixels'] == total['sensor']['exact_zero_pixels'] == 0
            assert all(g['pixels'] == 0 for g in total['supplied_support_groups'].values())
            assert total['padding_neighbor_assignment']['target_pixels_touched'] == 0
            assert all(v == 0 for k,v in aggregate['checks'].items() if k.endswith('_pixels'))
            assert aggregate['checks']['cpu_manual_vs_cpu_grid_sample_max_abs_error'] == 0
            assert total['frames'] == len(frame_ids) and total['source']['pixels'] == len(frame_ids)*296*216
            assert total['sensor']['pixels'] == len(frame_ids)*27200
            assert sum(v['pixels'] for v in total['source_bins'].values()) == total['source']['pixels']
            assert sum(v['pixels'] for v in total['warped_bins'].values()) == total['sensor']['pixels']
            assert all(set(v) == {'pixels','alpha_sum'} for v in total['source_bins'].values())
            assert total['source']['exact_zero_pixels'] == total['source_bins']['exact_zero']['pixels']
            assert total['sensor']['exact_zero_pixels'] == total['warped_bins']['exact_zero']['pixels']
            assert total['neighbor_entry_counts']['all_four_candidate_entries'] == 4*total['sensor']['pixels']
            assert sum(v for k,v in total['neighbor_entry_counts'].items() if k!='all_four_candidate_entries') == 4*total['sensor']['pixels']
            anomaly = sum(r['statistics']['feature_nonzero_channels_at_source_zero_alpha'] for r in original['frame_rows'])
            assert anomaly == original['feature_nonzero_channels_at_source_zero_alpha']
            source_assignment = list(total['source_neighbor_bins'].values()) + [total['padding_neighbor_assignment']]
            cross = dict(aggregate_recomputed_exactly=True, feature_nonzero_channels_at_source_zero_alpha=anomaly,
                sensor_double_minus_saved_float32_mae=summary['sensor_mae']-measurements[label][subset]['mae'],
                sensor_double_minus_saved_float32_mse=summary['sensor_mse']-measurements[label][subset]['mse'],
                warped_bins_sse_partition_residual=sum(v['squared_error_sum'] for v in total['warped_bins'].values())-total['sensor']['squared_error_sum'],
                neighbor_weight_sum_minus_sensor_pixels=sum(v['bilinear_weight_sum'] for v in source_assignment)-total['sensor']['pixels'],
                neighbor_assigned_sensor_sse_minus_sensor_sse=sum(v['weighted_squared_error_sum'] for v in source_assignment)-total['sensor']['squared_error_sum'])
            support[label][subset], support_cross[label][subset] = aggregate, cross

    record(R/'ir_shared_feature_private_opacity_reviewed2000_changes_20261106.png')
    record(Path(__file__))
    for name, value in HASHES.items():
        path = ROOT/name
        stat = path.stat()
        assert [stat.st_size,stat.st_mtime_ns,stat.st_ino] == SIGNATURES[name], name
        assert sha(path) == value, name
    assert not torch.cuda.is_initialized()
    result = dict(checks_passed=True, run=RUN.name, steps=2000, cpu_threads=2, cuda_initialized=False,
        source_model_loaded=False, output_files_modified=False,
        external_parameters=external, reviewed_smoke_external_parameters=smoke_external,
        frozen_snapshot_files_exactly_equal=True, frozen_snapshot_digest=digest_json(frozen), frozen_metadata=initial_meta,
        frozen_snapshot_scope='Recompared recorded complete snapshots and their hashes; original model file remains hash-identical. No model deserialization or GPU rerender. End RNG and decoder-copy preservation are driver assertions bound to immutable source/results; no independent end RNG buffer was saved.',
        source_manifest_entries=len(protocol['source_sha256']), reviewed_input_entries=len(protocol['reviewed_input_sha256']),
        all_source_data_native_and_old_smoke_hashes_unchanged=True,
        split=dict(fit=544,check=96,check_scope=protocol['check_scope'],main_validation_or_test_evaluated=False),
        sampling=dict(draws=2000,sha256=actual_sha,actual_trace_available=True,actual_trace_matches_expected_elementwise=True,smoke_prefix=[151,589]),
        strict_initial_image_equality=False, structural_equivalence_review_preserved=True,
        equality_observations=dict(changed_frames=len(equality['changed_frames']),images=640,
            max_float_difference=equality['maximum_float_difference'],metric_differences=equality['metric_differences'],
            native_arguments_bitwise_equal=True,common_input_decoder_observation_bitwise_equal=True,numerical_tolerance_added=False),
        native_gradient_smoke=fd, cpu_math=math_audit,
        initial={s:{k:measurements['initial'][s][k] for k in METRICS} for s in split},
        final={s:{k:measurements['final'][s][k] for k in METRICS} for s in split},paired=paired,
        evaluation_objective_derived_from_saved_clamped_metrics=objectives,
        objective_scope='Derived .8*mean_MAE_8bit/255 + .2*(1-mean_SSIM) from saved clamped evaluation predictions; not a newly computed unclamped native training loss.',
        support=support, support_arithmetic_checks=support_cross,
        support_scope='Source histogram has no target SSE. Warped bins have target-pixel channel-mean SSE. source_neighbor_bins allocate that SENSOR SSE by CPU reference positive bilinear weights, not actual source-coordinate supervision. Supplied GPU indicator groups identify zero-source influence; zero-weight candidates and OOB padding stay separate. Bin membership changes with delta, so bin changes are not paired causal effects.',
        original_strict_failed_smoke_preserved_without_training=True, inputs_sha256=HASHES)
    lines = ['原 R10 私有 IR opacity：reviewed 2000 步分析（2026-11-06）','',
        '该探针明显改善 544 帧 fit 拟合，但 96 帧内部 check 的收益较小且指标互相冲突：PSNR 增加 0.106718 dB、MAE 降低约 1.556%，SSIM 却下降 0.009321。按保存评估指标重构的既定 L1+DSSIM 目标在 check 上变差，因此不能把结果称为整体重建改善，也没有依据立即延长训练。','',
        '| 子集/阶段 | 平均逐帧 PSNR ↑ | SSIM ↑ | MAE（8-bit）↓ | MSE（8-bit²）↓ |',
        '|---|---:|---:|---:|---:|']
    for subset in split:
        for label in ['initial','final']:
            m=result[label][subset]
            lines.append(f'| {subset} / {label} | '+' | '.join(f'{m[k]:.9f}' for k in METRICS)+' |')
    lines += ['', '| 子集 | ΔPSNR | ΔSSIM | MAE 降低 | MSE 降低 | PSNR 改善帧 | SSIM 改善帧 |', '|---|---:|---:|---:|---:|---:|---:|']
    for subset, p in paired.items():
        lines.append(f"| {subset} | {p['delta']['psnr']:+.9f} | {p['delta']['ssim']:+.9f} | {p['mae_reduction_percent']:.6f}% | {p['mse_reduction_percent']:.6f}% | {p['psnr_positive_frames']}/{len(split[subset])} | {p['ssim_positive_frames']}/{len(split[subset])} |")
    lines += ['', '上述 paired 差值、逐帧计数、初末均值均独立重算并与原 JSON 精确一致。PSNR 是逐帧 dB 的平均，不能由总 MSE 的变化直接替代。check 是本次外部 δ 拟合留出的开发子集；原 30k R10 已见过全部 640 帧，不能当作原模型未见测试集。本次没有重新测 RGB，既有模型参数保持冻结，所有结论仅限 IR 伪彩观测拟合。','',
        '| 子集 | 初始派生评估目标 | 最终派生评估目标 | 相对变化（↑变差） |', '|---|---:|---:|---:|']
    for subset,o in objectives.items():
        lines.append(f"| {subset} | {o['initial']:.12f} | {o['final']:.12f} | {o['relative_change_percent']:+.6f}% |")
    lines += ['', '这里按 `.8 × MAE/255 + .2 × (1−SSIM)` 从保存的裁剪、clamp 后评估统计派生，没有追加 GPU 推理，也没有声称它是新测得的未 clamp 训练 loss。fit 降低而 check 升高，与“训练拟合增强、验证结构指标受损”一致；单个 2000 步终点不能证明后续走势，也不能把原因确定为过拟合、遮挡或表达上限。','',
        f"check 仅 {objectives['check']['improved_frames']}/96 帧的派生目标改善。[逐帧变化图](E:/4D_Gaussian/reports/thermal_v2/ir_shared_feature_private_opacity_reviewed2000_changes_20261106.png)由根代理绘制并查看：固定 12 个 check 时间带，未筛选帧；多数 check 簇目标向上、fit 向下，448 block 是例外。本 CPU 审计独立复算逐帧计数，图像观察归属根代理。", '',
        '| 支持统计 | 初始 fit | 最终 fit | 初始 check | 最终 check |', '|---|---:|---:|---:|---:|']
    for title, get in [('源网格平均 A',lambda a:a['summary']['source_mean_alpha']),('warped 裁剪平均 A',lambda a:a['summary']['sensor_mean_alpha']),('源 A=0 像素',lambda a:a['totals']['source']['exact_zero_pixels']),('warped A=0 像素',lambda a:a['totals']['sensor']['exact_zero_pixels']),('受正权 zero-A 源邻点影响的目标像素',lambda a:a['totals']['supplied_support_groups']['any_positive_weight_zero_source_neighbor']['pixels'])]:
        values=[get(support[l][s]) for s in ['fit','check'] for l in ['initial','final']]
        lines.append('| '+title+' | '+' | '.join(f'{v:.9f}' if isinstance(v,float) else str(v) for v in values)+' |')
    lines += ['', '源网格分母为 fit 34781184 / check 6137856 像素；目标安全裁剪分母为 fit 14796800 / check 2611200 像素。全部四组的源 A=0、warped A=0、GPU 实测正权 zero-A 邻点影响、全有效邻点为零以及 padding-only 都为零；CPU 正权 OOB padding 也为零。零权但非零 A 的候选邻点分别为 fit 640、check 108 个，两阶段相同，按规则不计作影响。zero-A 源位置的非零 feature 异常计数也均为零。原 R10 在 A=0 使用原 decoder 的响应，本轮没有新增 fallback；这些零计数不支持用精确零支持/fallback 改变来解释收益，更不证明物理遮挡正确。','',
        'source 直方图只包含像素数和 A 累积，没有源坐标目标/SSE。下表只使用 warped A 分组对应的传感器裁剪目标 SSE/像素数。`source_neighbor_bins` 则把同一目标 SSE 按 CPU 参考正双线性权重分摊，属于误差归属统计，不是源坐标真实监督误差；其全部固定 bins 和加和残差保存在审计 JSON。组别随 opacity 改变，组内 MSE 变化不是对同一批像素的配对因果结论。','',
        '| check 的 warped A 区间 | 初始像素数 | 最终像素数 | 初始 MSE | 最终 MSE |', '|---|---:|---:|---:|---:|']
    for name in ['.05_to_.2','.2_to_.5','.5_to_.8','.8_to_1']:
        a,b=support['initial']['check'],support['final']['check']
        lines.append(f"| {name} | {a['totals']['warped_bins'][name]['pixels']} | {b['totals']['warped_bins'][name]['pixels']} | {a['summary']['warped_bins'][name]['mse']:.6f} | {b['summary']['warped_bins'][name]['mse']:.6f} |")
    max_warp=max(support[l][s]['checks']['cpu_manual_vs_used_warp_max_abs_error'] for l in support for s in split)
    lines += ['', f'所有 support 逐帧记录重新调用冻结 helper 聚合，与保存 aggregate 精确一致。CPU 手算与 CPU grid_sample 的 A 最大差为 0；与实际 GPU warp 的最大差为 {max_warp:.9g}，zero 分类和正权邻点分类分歧均为 0。CPU/GPU 数值不宣称逐位等价。双精度支持统计与 GPU float32 指标的 MSE/MAE 小幅归约差异原样记录，不混入原指标。','',
        '完整状态审计通过：外部 δ 为 `[1499747,1]` float32，唯一 Adam 参数绑定正确，δ 和两组矩有限、形状匹配，Adam step=2000，LR=.05，betas=(.9,.999)，eps=1e−8。实际 2000 帧序列保存完整，逐项匹配固定 seed=0 重放及 SHA256 `'+TRACE_SHA+'`；full 从零 δ/空 Adam 独立开始，不能把 reviewed smoke 的两步算入预算。外部 δ 范围 '+f"[{external['min']:.6f}, {external['max']:.6f}]"+'，只表示 raw-opacity 偏移，不直接等于 alpha 或几何位移。','',
        'full 的前检、初始评估、优化后、最终评估五份完整 frozen-state JSON 相同，且与 reviewed smoke 及原失败 smoke 的初始快照相同。记录覆盖模型、Gaussian/decoder Adam、densification、迭代/SH/warmup、sampler、requires_grad/training flags 与 grad=None。原 30k checkpoint、40 项源依赖、1290 项已审阅输入及两个 smoke 文件哈希均未变；旧 strict failure 保留且没有训练或 complete。此次 CPU 审计没有加载原模型：RNG 末态和 decoder 副本保持不变属于被冻结源代码及结果绑定的运行时断言，没有独立末态 RNG 文件可再恢复核验。','',
        f"严格图像相等仍为 false：本次 δ=0 与独立原路径的 640 帧中有 {len(equality['changed_frames'])} 帧不同，最大 float 差 {equality['maximum_float_difference']:.12f}。1280 次 native 调用输入和同一 latent 输入下的 decoder/observation 路径逐位一致；只按先前独立重复性审阅接受结构等价，没有添加数值容差或把有限次重复范围当作通过阈值。不能把严格失败改写为逐位等价。", '',
        'CPU double gradcheck 已通过；full 继承同 manifest/native/runtime 的 reviewed smoke 原生有限差分门槛，frame=8，eps=.01/.003/.001 的相对误差为 0.381824%/0.223600%/0.854215%，均低于预定 5%。该梯度检查使用 double-reduced MSE，拟合仍使用既定 L1+DSSIM。此次没有追加 GPU 梯度或画质实验。','',
        '建议保留 2000 步固定终点，先审阅另行固定的梯度诊断，区分 opacity 对预乘幅值、混合及共享参数梯度的作用。当前证据不足以立即长训、称为 RGB 收益、正确遮挡或 SOTA 提升。精确数值、全部 bins、浮点残差与哈希见[CPU 审计 JSON](E:/4D_Gaussian/reports/thermal_v2/ir_shared_feature_private_opacity_reviewed2000_audit_20261106.json)。']
    with OUT.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2,ensure_ascii=False)
    with MD.open('x',encoding='utf-8') as stream:
        stream.write('\n'.join(lines)+'\n')
    print(json.dumps(dict(checks_passed=True,output=str(OUT),report=str(MD),paired=paired,evaluation_objective=objectives,verified_files=len(HASHES)),ensure_ascii=False))


if __name__ == '__main__':
    main()
