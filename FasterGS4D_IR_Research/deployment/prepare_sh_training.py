"""Register frozen seven-arm SH training after completed A/B engineering.

No Torch import, model loading, metric parsing or training. validate_launch is
also the pre-import guard used by the real training/render entrypoint.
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
from prototypes import prepare_sh_configs as configs
from prototypes import sh_quality as quality
from sh_run_receipts import resolved, PYTHON

require, sha, read_json = common.require, common.sha, common.read_json
git, committed, source_hashes = common.git, common.committed, common.source_hashes
verify_hashes, merge_hashes = common.verify_hashes, common.merge_hashes
PROTOCOL = ROOT / 'reports/CONDITIONAL_SH_TRAINING_PROTOCOL.md'
PROTOCOL_SHA = 'f92120e6b82aee061466e63205942658b929f226854d9b39d0478e99cabbc64b'
METADATA = ROOT / 'reports/sh_training_metadata.json'
SEED0_DECISION = ROOT / 'reports/sh_training_seed0_decision.json'
CHECKER = ROOT / 'deployment/check_sh_training_results.py'
ARMS = quality.ARMS
NAMES = tuple(f'val_sh_{arm}_s{seed}' for seed in (0, 1) for arm in ARMS)
BASELINES = tuple(f'val_{arm}_s{seed}' for seed in (0, 1) for arm in ('ir', 'uniform', 'rgb'))
PHASE10 = tuple(f'val_shape_raw_{arm}_s0' for arm in ('rgb', 'ir', 'wrongtime'))
A_SHA = {'cpu': '94f789138f486a26c438a9a8858ab73956ee0b9fbf04b277e92de0fb0662f943',
         'gpu': '28631925c993b2e36b67ede0b5c149035a01450458b0698835d8037b541da465'}
B_SHA = {'raw_bridge': '6869a17ce697274a0c658152cdf15990db3de20f05a0518c055350c33369d488',
         'conditional': '9d07813ca597143494ebb5c6aef336037229ed180052c9300a01a49c0444d268'}
INTEGRATION_SHA = 'd816c17f5f3fb95eeeaac9cb50e10ec8bb6e55d9e1dc669b822063241c60d079'
B_METADATA = ROOT / 'reports/sh_training_lifecycle_metadata_attempt1/metadata.json'
B_METADATA_SHA = '9f5776dcb34b0eab5d05e62c8e75a2882298e9be581511b36723bfe73bb76093'
DRAFT_CPU = ROOT / 'reports/sh_training_preparation_draft/cpu_attempt1/result.json'
DRAFT_MANIFEST = DRAFT_CPU.parent / 'configs/manifest.json'
ENTRY_CPU = ROOT / 'reports/sh_entry_check_cpu/result.json'
TOOLS_CPU = ROOT / 'reports/sh_training_tools_cpu_attempt1/result.json'
TOOLS = ('deployment/prepare_sh_training.py', 'deployment/check_sh_training_results.py',
         'deployment/sh_run_receipts.py', 'deployment/run_sh.py', 'deployment/sh_entry_checks.py',
         'deployment/pipeline_sh.py', 'deployment/evaluate.py', 'deployment/archive_checkpoint.py',
         'deployment/prepare_moment_training.py', 'deployment/prepare_shape_training.py',
         'deployment/prepare_ir_wrongtime.py', 'deployment/check_moment_training_results.py',
         'deployment/check_phase05_controls.py', 'deployment/compare_results.py',
         'prototypes/sh_quality.py', 'prototypes/prepare_sh_configs.py', 'analysis_scripts/check_sh_entry.py')


def bind(paths, hashes):
    merge_hashes(hashes, {str(resolved(path)): sha(resolved(path)) for path in paths})


def identity(name):
    match = re.fullmatch(r'val_sh_('+'|'.join(ARMS)+r')_s([01])', name)
    require(match is not None, 'Unregistered SH arm: '+str(name))
    return match[1], int(match[2])


def engineering_process(path, script, arguments):
    value = read_json(path)
    require(type(value.get('actual_exit_code')) is int and value['actual_exit_code'] == 0 and
            bool(value.get('cwd')) and resolved(value['cwd']) == ROOT, 'Missing actual engineering exit/cwd')
    command = value.get('command', [])
    require(len(command) == 4+len(arguments) and resolved(command[0]) == PYTHON.resolve() and
            command[1:3] == ['-B', '-u'] and resolved(command[3]) == ROOT / script,
            'Engineering actual command identity differs')
    for actual, expected in zip(command[4:], arguments):
        require(resolved(actual) == expected if isinstance(expected, Path) else actual == expected,
                'Engineering actual argument differs')
    return value


def engineering_inputs():
    hashes, evidence = {}, {}
    for phase in ('cpu', 'gpu'):
        directory = ROOT / f'reports/sh_training_bridge_{phase}_attempt1'
        path = directory / 'result.json'
        require(sha(path) == A_SHA[phase], 'Frozen A result changed')
        result = read_json(path)
        require(result['schema'] == 'sh_training_bridge.v1' and result['phase'] == phase and
                result['complete'] is True and result['all_passed'] is True and result['inputs_unchanged'] is True and
                result['rng_unchanged'] is True and result['failed_checks'] == [], 'A engineering incomplete')
        require(result['source_sha256_before'] == result['source_sha256_after'], 'A source changed during execution')
        merge_hashes(hashes, result['source_sha256_before'])
        args = ['--phase', phase, '--plan-sha256', INTEGRATION_SHA, '--out', directory]
        if phase == 'gpu':
            require(result['forward_count'] == result['backward_count'] == result['optimizer_step_count'] == 9,
                    'A native count differs')
            cpu_dir = ROOT / 'reports/sh_training_bridge_cpu_attempt1'
            args += ['--cpu-result', cpu_dir / 'result.json', '--cpu-process', cpu_dir / 'process.json',
                     '--cpu-result-sha256', A_SHA['cpu'], '--gpu', '0']
        engineering_process(directory / 'process.json', 'analysis_scripts/check_sh_training_bridge.py', args)
        bind([path, directory / 'process.json'], hashes)
        for item in result['artifacts']:
            require(sha(item['path']) == item['sha256'], 'A artifact changed')
            bind([item['path']], hashes)
        evidence['A_'+phase] = {'path': str(path), 'sha256': A_SHA[phase]}
    require(sha(B_METADATA) == B_METADATA_SHA, 'B metadata changed')
    bind([B_METADATA], hashes)
    for mode in ('raw_bridge', 'conditional'):
        directory = ROOT / f'reports/sh_training_lifecycle_{mode}_attempt1'
        path = directory / 'result.json'
        require(sha(path) == B_SHA[mode], 'Frozen B result changed')
        result = read_json(path)
        require(result['complete'] is True and result['all_passed'] is True and result['mode'] == mode and
                result['inputs_unchanged'] is True and result['all_loaded_training_images_unchanged'] is True and
                result['native_forwards'] == 5012 and result['native_backwards'] == 5010 and
                result['optimizer_updates'] == 1002 and result['actual_morton_events'] == [0] and
                result['actual_opacity_resets'] == [] and result['recovery']['complete'] is True and
                result['quality_evaluated'] is False and result['validation_or_test_pixels_read'] is False,
                'B lifecycle incomplete or wrong scope')
        require(result['source_sha256_before'] == result['source_sha256_after'] and
                result['bound_sha256_before'] == result['bound_sha256_after'] and
                result['loaded_backend_sha256_before'] == result['loaded_backend_sha256_after'], 'B input/backend mutated')
        merge_hashes(hashes, result['source_sha256_before'])
        for item in result['loaded_backend_sha256_before'].values():
            merge_hashes(hashes, {item['path']: item['sha256']})
        engineering_process(directory / 'process.json', 'analysis_scripts/check_sh_training_lifecycle.py',
            ['run', '--metadata', B_METADATA, '--metadata-sha256', B_METADATA_SHA, '--mode', mode,
             '--out', directory, '--gpu', '0'])
        bind([path, directory / 'process.json'], hashes)
        evidence['B_'+mode] = {'path': str(path), 'sha256': B_SHA[mode]}
    staged = ROOT / 'prototypes/sh_training_integration/manifest.json'
    bind([staged], hashes)
    for item in read_json(staged)['files']:
        require(sha(item['source']) == sha(item['target']) == item['sha256'], 'Installed SH implementation differs from tested bytes')
        bind([item['source'], item['target']], hashes)
    verify_hashes(hashes)
    return evidence, hashes


def cpu_inputs(*, include_tools=True):
    """Existing independent CPU checks; read their JSON, never import Torch."""
    hashes = {}
    draft = read_json(DRAFT_CPU)
    require(draft['complete'] is True and draft['all_passed'] is True and len(draft['checks']) == 162 and
            all(item['passed'] is True for item in draft['checks']) and draft['failed_checks'] == [] and
            draft['real_quality_read'] is False and draft['gpu_used'] is False and
            draft['source_sha256_before'] == draft['source_sha256_after'], 'Frozen draft CPU checks incomplete')
    require(resolved(draft['configuration_manifest_path']) == DRAFT_MANIFEST and
            sha(DRAFT_MANIFEST) == draft['configuration_manifest_sha256'], 'Draft configuration manifest changed')
    merge_hashes(hashes, draft['source_sha256_before'])
    process_path = ROOT / 'reports/sh_training_preparation_draft/cpu_attempt1.process.json'
    process = engineering_process(process_path, 'reports/sh_training_preparation_draft/check_cpu.py',
        ['--spec-sha256', draft['spec_sha256'], '--out', DRAFT_CPU.parent])
    bind([DRAFT_CPU, DRAFT_MANIFEST, process_path], hashes)
    for row in read_json(DRAFT_MANIFEST)['configs']:
        require(sha(row['path']) == row['sha256'] and sha(row['template_path']) == row['template_sha256'], 'Draft config/template changed')
        bind([row['path'], row['template_path']], hashes)
    require(sha(ENTRY_CPU) == '705210f44d86c85b0036d344bed97acac07d92e3a05929cb828674cfeea7fdfb', 'Entry CPU result changed')
    entry = read_json(ENTRY_CPU)
    require(entry['schema'] == 'sh_training.entry_cpu_check.v1' and entry['complete'] is True and entry['count'] == 20 and
            entry['cuda_initialized'] is False and entry['real_model_or_image_read'] is False and entry['synthetic_cpu_tensors_only'] is True,
            'Entry synthetic CPU checks incomplete')
    entry_process = engineering_process(ENTRY_CPU.parent / 'process.json', 'analysis_scripts/check_sh_entry.py', ['--out', ENTRY_CPU])
    require(entry_process['result_sha256'] == sha(ENTRY_CPU) and
            entry_process['source_sha256_before'] == entry_process['source_sha256_after'] == entry['source_sha256'],
            'Entry CPU result/source/process binding differs')
    merge_hashes(hashes, {str(ROOT / path): digest for path, digest in entry['source_sha256'].items()})
    bind([ENTRY_CPU, ENTRY_CPU.parent / 'process.json'], hashes)
    for stem in ('stdout', 'stderr'):
        path = resolved(entry_process['log'][stem+'_path'])
        require(sha(path) == entry_process['log'][stem+'_sha256'], 'Entry CPU log changed')
        bind([path], hashes)
    pipeline_dir = ROOT / 'reports/sh_pipeline_cpu_final_attempt1'
    pipeline = read_json(pipeline_dir / 'result.json')
    require(pipeline['complete'] is True and pipeline['all_passed'] is True and len(pipeline['checks']) == 19 and
            all(item['passed'] is True for item in pipeline['checks']) and pipeline['real_gpu_or_training_processes'] == 0 and
            pipeline['source_sha256_before'] == pipeline['source_sha256_after'], 'Pipeline CPU checks incomplete')
    process = engineering_process(pipeline_dir / 'process.json', 'analysis_scripts/check_sh_pipeline_cpu.py', ['--out', pipeline_dir])
    require(pipeline['pipeline_sha256'] == process['pipeline_sha256'] == sha(ROOT / 'deployment/pipeline_sh.py') and
            process['checker_sha256'] == sha(ROOT / 'analysis_scripts/check_sh_pipeline_cpu.py'), 'Pipeline CPU source/process differs')
    merge_hashes(hashes, pipeline['source_sha256_before'])
    bind([pipeline_dir / 'result.json', pipeline_dir / 'process.json'], hashes)
    if include_tools:
        result = read_json(TOOLS_CPU)
        require(result['schema'] == 'sh_training.tools_cpu.v1' and result['complete'] is True and result['all_passed'] is True and
                result['torch_imported'] is False and result['gpu_used'] is False and result['real_data_read'] is False and
                result['quality_values_read'] is False and result['source_sha256_before'] == result['source_sha256_after'] and
                result['check_count'] == len(result['checks']) > 0 and all(item['passed'] is True for item in result['checks']),
                'SH tools synthetic CPU checks incomplete')
        process = engineering_process(TOOLS_CPU.parent / 'process.json', 'deployment/check_sh_training_results.py',
                                      ['--self-test', '--out', TOOLS_CPU])
        require(process['result_sha256'] == sha(TOOLS_CPU), 'Tools CPU actual result differs')
        merge_hashes(hashes, result['source_sha256_before'])
        bind([TOOLS_CPU, TOOLS_CPU.parent / 'process.json'], hashes)
        require(all(str(ROOT / path) in result['source_sha256_before'] for path in TOOLS), 'Tools CPU source binding incomplete')
    verify_hashes(hashes)
    return hashes


def planned_configs():
    import yaml
    configs.verify_default_source()
    rows, payloads = {}, {}
    draft = {row['name']: row for row in read_json(DRAFT_MANIFEST)['configs']}
    require(set(draft) == set(NAMES), 'Draft config matrix differs')
    for seed in (0, 1):
        base = configs.load_template(seed)
        for arm in ARMS:
            name = f'val_sh_{arm}_s{seed}'
            value = configs.config(seed, arm, base)
            path = ROOT / 'configs' / (name+'.yaml')
            payloads[path] = yaml.safe_dump(value, sort_keys=False).encode('utf-8')
            require(payloads[path] == Path(draft[name]['path']).read_bytes() and sha(draft[name]['path']) == draft[name]['sha256'],
                    'Formal configuration bytes differ from CPU-tested draft')
            mode, supervision = arm.rsplit('_', 1)
            rows[name] = {'name': name, 'arm': arm, 'mode': mode, 'seed': seed, 'supervision': supervision,
                          'thermal_weight': value['TRAINING']['THERMAL_WEIGHT'], 'config_path': str(path),
                          'manifest_path': str(resolved(value['DATASET']['PATH']) / 'alignment.json')}
    return rows, payloads


def prepare():
    require(not METADATA.exists(), 'SH metadata already exists; never overwrite registration')
    require(PROTOCOL.is_file() and sha(PROTOCOL) == PROTOCOL_SHA, 'Frozen formal SH protocol is required')
    require(all(not (ROOT / 'reports' / name).exists() for name in NAMES), 'Prepare must precede all SH launches')
    evidence, inputs = engineering_inputs()
    # Once at registration, include the complete B bound-input verification.
    verify_hashes(read_json(B_METADATA)['bound_sha256'])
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
    result = {'schema': 'sh_training.metadata.v1', 'registered': True, 'prepared_before_launches': True,
              'protocol_path': str(PROTOCOL), 'protocol_sha256': PROTOCOL_SHA, 'engineering_evidence': evidence,
              'source_hashes': sources, 'runs': rows, 'dataset': dataset, 'dataset_image_sha256': images,
              'wrongtime': wrongtime, 'reference_files': references, 'phase10_seed0_only_names': list(PHASE10),
              'historical_scope': 'Old IR seed0 launch provenance remains incomplete; byte rebinding does not repair it. Phase10 seed1 does not exist.',
              'inputs_sha256': inputs, 'evaluation_dependencies': evaluation,
              'seed0_order': [f'val_sh_{arm}_s0' for arm in ARMS], 'seed1_requires': str(SEED0_DECISION),
              'quality_values_read': False, 'new_training_launched': False,
              'git_commit_at_preparation': git('rev-parse', 'HEAD').decode().strip()}
    require('torch' not in sys.modules, 'Preparation imported Torch')
    with METADATA.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    return {'prepared': True, 'metadata': str(METADATA), 'metadata_sha256': sha(METADATA)}


def verify_metadata(*, require_committed=True, images=True):
    require(PROTOCOL.is_file() and sha(PROTOCOL) == PROTOCOL_SHA, 'Formal frozen SH protocol not registered')
    value = read_json(METADATA)
    require(value['schema'] == 'sh_training.metadata.v1' and value['registered'] is True and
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
    require(value['schema'] == 'sh_training.decision.v1' and value['stage'] == 'seed0' and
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
    require(row['mode'] == mode and row['supervision'] == supervision and row['seed'] == seed, 'Run identity differs')
    return {'schema': 'sh_training.launch_binding.v1', 'name': name, 'mode': mode, 'seed': seed,
            'thermal_weight': 0.0 if supervision == 'rgb' else .1, 'supervision': supervision,
            'config_path': row['config_path'], 'config_sha256': row['config_sha256'],
            'manifest_path': row['manifest_path'], 'manifest_sha256': row['manifest_sha256'],
            'protocol_path': str(PROTOCOL), 'protocol_sha256': metadata['protocol_sha256'],
            'source_hashes': metadata['source_hashes'], 'entrypoint_sha256': sha(ROOT / 'deployment/run_sh.py'),
            'entry_sources': {name: sha(ROOT / name) for name in ('deployment/run_sh.py', 'deployment/sh_entry_checks.py')},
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
