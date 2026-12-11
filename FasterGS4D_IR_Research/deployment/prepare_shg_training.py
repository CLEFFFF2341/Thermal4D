"""Register seven fresh SHG arms after native-precision E, exact installation and C.

No Torch/model/quality parsing. C is engineering evidence, never initialization.
All writes occur after admission; incomplete C or an unfrozen protocol rejects.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'deployment'), str(ROOT)]
import prepare_moment_training as common
import prepare_shape_training as support
from prototypes import prepare_shg_configs as configs
from prototypes import shg_quality as quality
from analysis_scripts import check_sh_guard_trainer as c_gate
from shg_entry_checks import entry_sources, check_guard_statistics, guard_progress, file_record, RGB_GROUPS

require, sha, read_json = common.require, common.sha, common.read_json
git, committed, source_hashes = common.git, common.committed, common.source_hashes
verify_hashes, merge_hashes = common.verify_hashes, common.merge_hashes
PYTHON = c_gate.PYTHON
PROTOCOL = ROOT / 'reports/SH_GUARD_TRAINING_PROTOCOL.md'
# Root freezes the independently reviewed formal protocol before registration.
PROTOCOL_SHA = '88b9561121e47cc2d0de95eeb3cd64e422838537e907819d66b16ccffb82c5b8'
METADATA = ROOT / 'reports/shg_training_metadata.json'
SEED0_DECISION = ROOT / 'reports/shg_training_seed0_decision.json'
CHECKER = ROOT / 'deployment/check_shg_training_results.py'
ARMS = quality.ARMS
NAMES = tuple(configs.name(seed, arm) for seed in (0, 1) for arm in ARMS)
BASELINES = tuple(f'val_{arm}_s{seed}' for seed in (0, 1) for arm in ('ir', 'uniform', 'rgb'))
PHASE10 = tuple(f'val_shape_raw_{arm}_s0' for arm in ('rgb', 'ir', 'wrongtime'))
C_METADATA = ROOT / 'reports/sh_guard_trainer_c_attempt1/metadata.json'
C_METADATA_SHA = 'f15f65e8944d0865e8a781c009dce5850b2c5e8310f6c12d195d7fa5d1a597fa'
DRAFT_CPU = ROOT / 'reports/shg_training_preparation_draft/cpu_attempt1/result.json'
DRAFT_MANIFEST = DRAFT_CPU.parent / 'configs/manifest.json'
TOOLS = ('deployment/prepare_shg_training.py', 'deployment/check_shg_training_results.py',
         'deployment/shg_run_receipts.py', 'deployment/run_shg.py', 'deployment/shg_entry_checks.py',
         'deployment/pipeline_shg.py', 'deployment/evaluate.py', 'deployment/archive_checkpoint.py',
         'deployment/sh_entry_checks.py', 'deployment/prepare_moment_training.py', 'deployment/prepare_shape_training.py',
         'deployment/prepare_ir_wrongtime.py', 'deployment/check_moment_training_results.py',
         'deployment/check_phase05_controls.py', 'deployment/compare_results.py',
         'deployment/check_sh_training_results.py', 'deployment/prepare_sh_training.py', 'deployment/sh_run_receipts.py',
         'prototypes/shg_quality.py', 'prototypes/prepare_shg_configs.py',
         'prototypes/sh_quality.py', 'prototypes/prepare_sh_configs.py',
         'analysis_scripts/check_shg_config_quality_cpu.py', 'analysis_scripts/check_sh_guard_trainer.py')


def resolved(path):
    value = Path(path)
    return (value if value.is_absolute() else ROOT / value).resolve()


def bind(paths, hashes):
    merge_hashes(hashes, {str(resolved(path)): sha(resolved(path)) for path in paths})


def identity(name):
    match = re.fullmatch(r'val_shg_('+'|'.join(ARMS)+r')_s([01])', name)
    require(match is not None, 'Unregistered SHG arm: '+str(name))
    return match[1], int(match[2])


def recovery_evidence(value, arm, step, hashes):
    c_gate.verify_record(value['file'])
    bind([value['file']['path']], hashes)
    require(type(value['next_iteration']) is int and value['next_iteration'] == step, 'C recovery iteration differs')
    optimizer = value['optimizer']
    groups = set(RGB_GROUPS) | ({'thermal_dc'} if arm.endswith('_ir') else set())
    require(set(optimizer['group_steps']) == groups and
            all(type(n) is int and n == step for n in optimizer['group_steps'].values()) and
            optimizer['aliases_valid'] is True and optimizer['parameters_and_moments_finite'] is True,
            'C full precleanup optimizer evidence differs')
    n = optimizer['gaussians_before_cleanup']
    require(type(n) is int and n > 0 and optimizer['density_shape'] == [2, n] and
            (optimizer['active_sh_degree'], optimizer['active_sh_bases']) == ((0, 1) if step == 1000 else (1, 4)),
            'C density/SH lifecycle evidence differs')
    require(value['state_signature'] and len(value['saved_rng_sha256']) == 64, 'C full-state/RNG signature missing')
    guard = check_guard_statistics(value['guard'])
    if step == 1000:
        require(guard['accepted_events'] == 0 and len(value['next_four_sample_ids']) == 4,
                'C saved SH0/next sampler evidence differs')


def engineering_inputs():
    """Inspect all eight actual process receipts, never C tensors or quality."""
    # Missing any branch rejects before expensive source/image verification.
    raw = read_json(C_METADATA)
    sequence = [(arm, branch) for arm in c_gate.ARMS for branch in c_gate.BRANCHES]
    require(all((Path(raw['report_root']) / arm / branch / filename).is_file()
                for arm, branch in sequence for filename in ('result.json', 'process.json')),
            'C four-arm fresh/resume matrix is incomplete; formal registration is forbidden')
    metadata = c_gate.validate_metadata(C_METADATA, C_METADATA_SHA)
    hashes, prior, fresh, total = {}, [], {}, 0
    merge_hashes(hashes, metadata['source_sha256'])
    merge_hashes(hashes, metadata['input_sha256'])
    bind([C_METADATA, *[row['path'] for row in metadata['configs'].values()]], hashes)
    evidence = {'installation': file_record(c_gate.INSTALL), 'C_metadata': file_record(C_METADATA), 'C_branches': []}
    installation = read_json(c_gate.INSTALL)
    # E historical source bytes are checked through the exact two-file bridge in
    # C.validate_metadata, never merged as if they were today's installed source.
    for key in ('engineering_E_result', 'engineering_E_process', 'engineering_E_metadata', 'engineering_E_worker',
                'engineering_plan', 'installer', 'staging_manifest', 'decoder_CPU_result', 'decoder_CPU_process',
                'historical_failed_D_result', 'historical_failed_D_process'):
        row = installation[key]
        c_gate.verify_record(row)
        bind([row['path']], hashes)
        evidence[key] = row
    for arm, branch in sequence:
        directory = Path(metadata['report_root']) / arm / branch
        result_path, process_path = directory / 'result.json', directory / 'process.json'
        result = read_json(result_path)
        require(result['schema'] == 'sh_guard_trainer.result.v1' and result['complete'] is True and
                result['all_passed'] is True and not result.get('error') and not result.get('postflight_error') and
                result['arm'] == arm and result['branch'] == branch and result['contract'] == c_gate.CONTRACT and
                result['metadata_sha256'] == C_METADATA_SHA and resolved(result['metadata_path']) == C_METADATA and
                result['source_sha256_before'] == result['source_sha256_after'] == metadata['source_sha256'],
                'C branch incomplete, failed, or changed identity')
        process = c_gate.verify_parent_process(process_path, result_path,
            c_gate.command_for(metadata, C_METADATA_SHA, arm, branch), result)
        require(result['prior_branch_receipts'] == prior and result['quality_evaluated'] is False and
                result['formal_training_eligible'] is False and type(result['extra_render_calls']) is int and
                result['extra_render_calls'] == 0, 'C branch order/scope differs')
        updates = result['actual_completed_updates']
        require(type(updates) is int and updates == (1200 if branch == 'fresh' else 200), 'C update budget differs')
        runtime = result['loaded_runtime']
        require(resolved(runtime['python']) == PYTHON.resolve() and
                c_gate.verify_record(runtime['native']) == c_gate.NATIVE.resolve() and
                runtime['native']['sha256'] == c_gate.NATIVE_SHA, 'C actually loaded runtime differs')
        launch = result['launch']
        require(launch['schema'] == 'sh_guard_trainer.launch.v1' and launch['pid'] == result['pid'] and
                launch['arm'] == arm and launch['branch'] == branch and launch['metadata_sha256'] == C_METADATA_SHA and
                launch['config_sha256'] == metadata['configs'][arm]['sha256'] and
                launch['source_sha256'] == metadata['source_sha256'], 'C launch identity differs')
        recovery_evidence(result['recovery_1200'], arm, 1200, hashes)
        progress = guard_progress(result['guard_at_start'], result['guard_at_end'])
        require(progress['before']['accepted_events'] == 0 and
                result['recovery_1200']['guard'] == progress['after'] and
                result['guard_additive_delta'] == progress['additive_delta'] and
                result['guard_max_excluded_rows'] == progress['max_excluded_rows_at_end'] and
                result['nonzero_guard_serialization_observed'] is (progress['after']['accepted_events'] > 0),
                'C actual live/saved Guard evidence differs')
        require(result['derived_observations'] == {'independently_observed': False, 'completed_updates': updates,
                'rgb': updates*4, 'ir': updates if arm.endswith('_ir') else 0}, 'C derived exposure label differs')
        if branch == 'fresh':
            recovery_evidence(result['recovery_1000'], arm, 1000, hashes)
            require(launch['parent_recovery'] is None, 'C fresh branch used a recovery')
            fresh[arm] = result
        else:
            saved, restored = fresh[arm]['recovery_1000'], result['restoration']
            require(launch['parent_recovery'] == saved['file'] and restored['complete'] is True and
                    restored['saved_file_cpu_summary_equals_actual_restored_summary'] is True and
                    restored['state_signature'] == saved['state_signature'] and restored['rng_sha256'] == saved['saved_rng_sha256'] and
                    restored['next_four_sample_ids'] == saved['next_four_sample_ids'] and
                    restored['guard'] == saved['guard'] == result['guard_at_start'] and
                    resolved(result['output_directory']) != resolved(fresh[arm]['output_directory']) and
                    resolved(restored['old_output']) == resolved(fresh[arm]['output_directory']) and
                    resolved(restored['new_output']) == resolved(result['output_directory']), 'C restoration evidence differs')
        c_gate.verify_record(result['final_checkpoint'])
        bind([result_path, process_path, process['stdout_path'], process['stderr_path'], result['final_checkpoint']['path']], hashes)
        committed([result_path, process_path])
        row = {'result': file_record(result_path), 'process': file_record(process_path), 'completed_updates': updates}
        prior.append(row); evidence['C_branches'].append(row); total += updates
    require(total == 5600 and result['matrix_complete'] is True and
            type(result['matrix_completed_updates']) is int and result['matrix_completed_updates'] == 5600,
            'C complete fixed matrix has not passed')
    evidence['C_matrix_completed_updates'] = total
    evidence['inventory_only_source_sha256'] = metadata['inventory_only_source_sha256']
    verify_hashes(hashes)
    return evidence, hashes


def cpu_inputs():
    """Bind the completed 193 synthetic adapter checks; no new engineering layer."""
    require(sha(DRAFT_CPU) == 'abdfb926a21b553d6e5fdf03db6ad098bceea7e50f34f2e9abe70777c1f91d69', 'Adapter CPU result changed')
    process_path = DRAFT_CPU.parent / 'process.json'
    require(sha(process_path) == '26d331c8102be0e9251696170534977b0ddc2ad4a074a6ecb6545af8007ef98a', 'Adapter CPU process changed')
    result, process = read_json(DRAFT_CPU), read_json(process_path)
    require(result['schema'] == 'shg.config_quality.synthetic_cpu.v1' and result['synthetic_only'] is True and
            result['all_passed'] is True and len(result['checks']) == 193 and all(row['passed'] is True for row in result['checks']) and
            result['real_quality_read'] is False and result['gpu_executed'] is False and result['torch_imported'] is False and
            result['source_sha256_before'] == result['source_sha256_after'], 'Synthetic adapter checks incomplete')
    require(process['schema'] == 'shg.config_quality.synthetic_cpu_process.v1' and
            type(process['actual_exit_code']) is int and process['actual_exit_code'] == 0 and process['success'] is True and
            process['pid'] == result['pid'] and process['command'] == result['command'] and
            process['result_sha256'] == sha(DRAFT_CPU) and resolved(process['result_path']) == DRAFT_CPU and
            process['source_sha256_before'] == process['source_sha256_after'], 'Adapter actual process binding differs')
    hashes = {}
    merge_hashes(hashes, result['source_sha256_before']); merge_hashes(hashes, process['source_sha256_before'])
    bind([DRAFT_CPU, process_path, DRAFT_MANIFEST], hashes)
    require(sha(DRAFT_MANIFEST) == '92f7bf91685fa76ed220087a3eeb8ea921d7aae4e46ed8db322776f1e3fad5ed', 'Draft config manifest changed')
    for stem in ('stdout', 'stderr', 'launch'):
        require(sha(process[stem+'_path']) == process[stem+'_sha256'], 'Adapter log/launch changed')
        bind([process[stem+'_path']], hashes)
    for row in read_json(DRAFT_MANIFEST)['configs']:
        require(sha(row['path']) == row['sha256'] and sha(row['template_path']) == row['template_sha256'], 'Draft config/template changed')
        bind([row['path'], row['template_path']], hashes)
    verify_hashes(hashes)
    return hashes


def planned_configs():
    import yaml
    configs.legacy.verify_default_source()
    rows, payloads = {}, {}
    draft = {row['name']: row for row in read_json(DRAFT_MANIFEST)['configs']}
    require(set(draft) == set(NAMES), 'Draft config matrix differs')
    for seed in (0, 1):
        base = configs.load_template(seed)
        for arm in ARMS:
            name = f'val_shg_{arm}_s{seed}'
            value = configs.config(seed, arm, base)
            path = ROOT / 'configs' / (name+'.yaml')
            payloads[path] = yaml.safe_dump(value, sort_keys=False).encode('utf-8')
            require(payloads[path] == Path(draft[name]['path']).read_bytes() and sha(draft[name]['path']) == draft[name]['sha256'],
                    'Formal configuration bytes differ from CPU-tested draft')
            mode, supervision = arm.rsplit('_', 1)
            rows[name] = {'name': name, 'arm': arm, 'mode': mode, 'seed': seed, 'supervision': supervision,
                          'thermal_weight': value['TRAINING']['THERMAL_WEIGHT'], 'rgb_sh_direction_policy': configs.POLICY, 'config_path': str(path),
                          'manifest_path': str(resolved(value['DATASET']['PATH']) / 'alignment.json')}
    return rows, payloads


def prepare():
    require(not METADATA.exists(), 'SH metadata already exists; never overwrite registration')
    require(PROTOCOL.is_file() and sha(PROTOCOL) == PROTOCOL_SHA, 'Frozen formal SH protocol is required')
    require(all(not (ROOT / 'reports' / name).exists() for name in NAMES), 'Prepare must precede all SH launches')
    evidence, inputs = engineering_inputs()
    merge_hashes(inputs, cpu_inputs())
    rows, payloads = planned_configs()
    require(all(not path.exists() for path in payloads), 'Fresh formal configuration destinations required')
    sources = source_hashes()
    bind([PROTOCOL, *[ROOT / path for path in TOOLS], ROOT / 'configs/val_ir_s0.yaml', ROOT / 'configs/val_ir_s1.yaml'], inputs)
    merge_hashes(inputs, {str(ROOT / path): digest for path, digest in sources.items()})
    wrongtime, original, derived = support.verify_wrongtime_mapping(inputs)
    require(len(original['train']) == 644 and len(original['test']) == 92 and
            original['width'] == 320 and original['height'] == 240, 'Dataset split/resolution changed')
    images = {str(resolved(frame[key])): sha(resolved(frame[key])) for subset in ('train', 'test')
              for frame in original[subset] for key in ('rgb', 'thermal')}
    base = configs.load_template(0)
    manifest = ROOT / 'data/validation/alignment.json'
    dataset = {'path': str(manifest.parent), 'manifest_path': str(manifest), 'manifest_sha256': sha(manifest),
               'ply_path': str(manifest.parent / 'points3d.ply'), 'ply_sha256': sha(manifest.parent / 'points3d.ply'),
               'thermal_root': str(resolved(base['TRAINING']['THERMAL_ROOT'])),
               'train_views': 644, 'eval_views': 92, 'resolution': [320, 240]}
    evaluation = support.evaluation_dependencies()
    merge_hashes(inputs, evaluation['file_sha256'])
    references = {}
    for name in (*BASELINES, *PHASE10):
        paths = [ROOT / 'configs' / (name+'.yaml'), *[ROOT / 'reports' / name / f for f in
                 ('run.json', 'metrics.json', 'metrics_per_view.json', 'git_lfs_checkpoint.json')]]
        # Read only provenance fields; metrics are bound as opaque bytes.
        run = read_json(ROOT / 'reports' / name / 'run.json')
        archive = read_json(ROOT / 'reports' / name / 'git_lfs_checkpoint.json')
        paths += [resolved(run['checkpoint']['path']), ROOT / archive['path']]
        require(sha(paths[-2]) == sha(paths[-1]) == run['checkpoint']['sha256'] == archive['sha256'], 'Old final checkpoint identity changed')
        references[name] = {str(path.resolve()): sha(path) for path in paths}
        merge_hashes(inputs, references[name])
    verify_hashes(inputs); verify_hashes(images)
    committed([PROTOCOL, *[ROOT / path for path in TOOLS], *[ROOT / path for path in sources]])
    # Mutations happen only after all preconditions pass; x-mode retains partial preparation on failure.
    for path, raw in payloads.items():
        with path.open('xb') as stream:
            stream.write(raw)
    for row in rows.values():
        row['config_sha256'] = sha(row['config_path'])
        row['manifest_sha256'] = sha(row['manifest_path'])
        bind([row['config_path'], row['manifest_path']], inputs)
    result = {'schema': 'shg_training.metadata.v1', 'family': 'sh_guard_training', 'registered': True, 'prepared_before_launches': True,
              'protocol_path': str(PROTOCOL), 'protocol_sha256': PROTOCOL_SHA, 'engineering_evidence': evidence,
              'source_hashes': sources, 'runs': rows, 'dataset': dataset, 'dataset_image_sha256': images,
              'wrongtime': wrongtime, 'reference_files': references, 'phase10_seed0_only_names': list(PHASE10),
              'historical_scope': 'Old IR seed0 launch provenance remains incomplete; byte rebinding does not repair it. Phase10 seed1 does not exist.',
              'inputs_sha256': inputs, 'evaluation_dependencies': evaluation,
              'seed0_order': [f'val_shg_{arm}_s0' for arm in ARMS], 'seed1_requires': str(SEED0_DECISION),
              'quality_values_read': False, 'new_training_launched': False,
              'git_commit_at_preparation': git('rev-parse', 'HEAD').decode().strip()}
    require('torch' not in sys.modules, 'Preparation imported Torch')
    with METADATA.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    return {'prepared': True, 'metadata': str(METADATA), 'metadata_sha256': sha(METADATA)}


def verify_metadata(*, require_committed=True, images=True):
    require(PROTOCOL.is_file() and sha(PROTOCOL) == PROTOCOL_SHA, 'Formal frozen SH protocol not registered')
    value = read_json(METADATA)
    require(value['schema'] == 'shg_training.metadata.v1' and value['family'] == 'sh_guard_training' and value['registered'] is True and
            value['prepared_before_launches'] is True and set(value['runs']) == set(NAMES) and
            value['protocol_sha256'] == PROTOCOL_SHA, 'Invalid SH registration')
    evidence, engineering = engineering_inputs()
    merge_hashes(engineering, cpu_inputs())
    require(value['engineering_evidence'] == evidence, 'Engineering binding differs')
    require(all(value['inputs_sha256'].get(path) == digest for path, digest in engineering.items()), 'Engineering source omitted from registration')
    verify_hashes(value['inputs_sha256'])
    require(source_hashes() == value['source_hashes'] and support.evaluation_dependencies() == value['evaluation_dependencies'],
            'Registered source/dependency set changed')
    import yaml
    for name, row in value['runs'].items():
        arm, seed = identity(name)
        configs.validate_config(seed, arm, yaml.safe_load(Path(row['config_path']).read_text()), configs.load_template(seed))
        require(row['config_sha256'] == sha(row['config_path']) and row['manifest_sha256'] == sha(row['manifest_path']),
                'Config/manifest row differs')
    if images:
        verify_hashes(value['dataset_image_sha256'])
    if require_committed:
        committed([METADATA, PROTOCOL, *[ROOT / path for path in TOOLS], *[ROOT / path for path in value['source_hashes']],
                   *[row['config_path'] for row in value['runs'].values()]])
    return value


def validate_seed0_decision(value):
    require(value['schema'] == 'shg_training.decision.v1' and value['stage'] == 'seed0' and
            value['status'] == 'eligible' and value['candidate_quality_gates_evaluated'] is True and
            value['all_inputs_unchanged_after_check'] is True and value['all_nineteen_passed'] is True,
            'Seed1 requires complete eligible seed0')
    decision = quality.decide(value['unrounded_metrics'], 0)
    require(decision == value['scalar_decision'] and decision['accepted'] is True and
            value['metadata_sha256'] == sha(METADATA) and value['checker_sha256'] == sha(CHECKER), 'Seed0 decision identity differs')
    verify_hashes(value['input_sha256'])


def launch_binding(name, metadata, seed0_hash=None):
    arm, seed = identity(name)
    row = metadata['runs'][name]
    mode, supervision = arm.rsplit('_', 1)
    require(row['mode'] == mode and row['supervision'] == supervision and row['seed'] == seed and row['rgb_sh_direction_policy'] == configs.POLICY, 'Run identity differs')
    return {'schema': 'shg_training.launch_binding.v1', 'name': name, 'mode': mode, 'seed': seed,
            'thermal_weight': 0.0 if supervision == 'rgb' else .1, 'supervision': supervision,
            'rgb_sh_direction_policy': configs.POLICY,
            'config_path': row['config_path'], 'config_sha256': row['config_sha256'],
            'manifest_path': row['manifest_path'], 'manifest_sha256': row['manifest_sha256'],
            'protocol_path': str(PROTOCOL), 'protocol_sha256': metadata['protocol_sha256'],
            'source_hashes': metadata['source_hashes'], 'entrypoint_sha256': sha(ROOT / 'deployment/run_shg.py'),
            'entry_sources': entry_sources(),
            'metadata_sha256': sha(METADATA), 'seed0_decision_sha256': seed0_hash if seed else None}


def validate_launch(name):
    _, seed = identity(name)
    metadata = verify_metadata()
    seed0_hash = None
    if seed:
        validate_seed0_decision(read_json(SEED0_DECISION))
        committed([SEED0_DECISION]); seed0_hash = sha(SEED0_DECISION)
    return launch_binding(name, metadata, seed0_hash)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'verify'))
    args = parser.parse_args()
    result = prepare() if args.action == 'prepare' else {'verified': bool(verify_metadata())}
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
