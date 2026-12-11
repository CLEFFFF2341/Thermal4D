"""Registered SHG cold-start train/render entry, gated before importing Torch.

Uses the installed BaseTrainer.run unchanged. Successful return is reported
separately from the supervisor's independently observed process exit code.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

from shg_entry_checks import (ROOT, check_binding, check_optimizer, check_renderer,
                             check_trainer, entry_sources, file_record, finite_tensor,
                             read_json, register_segment, require, sha, source_hashes,
                             verify_lineage, write_json, check_guard_statistics, guard_progress)

PYTHON = ROOT.parent / 'FasterGS4D_IR/.conda/nerficg/python.exe'
NATIVE = PYTHON.parent / 'Lib/site-packages/FasterGS4DCudaBackend/_C.cp311-win_amd64.pyd'
NATIVE_SHA = 'a6f3241896769cee804dcdcac7b87c08a7cd75f1e2410fd389e28ef8263ff042'


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def loaded_runtime(torch):
    native = sys.modules.get('FasterGS4DCudaBackend._C')
    require(native is not None and Path(native.__file__).resolve() == NATIVE.resolve() and
            sha(native.__file__) == NATIVE_SHA, 'Actually loaded native backend differs from engineering')
    return {'python': str(Path(sys.executable).resolve()), 'torch_version': torch.__version__,
            'torch_cuda_version': torch.version.cuda, 'native': file_record(native.__file__)}


def check_bundle(bundle, binding):
    require(bundle['version'] == 1 and bundle['config_sha256'] == binding['config_sha256'] and
            bundle['manifest_sha256'] == binding['manifest_sha256'], 'Recovery config/manifest differs')
    require(type(bundle['next_iteration']) is int and 0 < bundle['next_iteration'] <= 30000 and
            bundle['trainer'].model.num_iterations_trained == bundle['next_iteration'], 'Recovery iteration differs')
    for key in ('rng_python', 'rng_numpy', 'rng_torch', 'rng_cuda'):
        require(key in bundle, f'Complete recovery is missing {key}')
    previous = bundle['trainer'].research_launch
    require(previous['sh_launch_binding'] == binding and previous['sh_mode'] == binding['mode'] and
            previous['source_hashes'] == binding['source_hashes'] and
            previous['entrypoint_sha256'] == binding['entrypoint_sha256'] and
            previous['entry_sources'] == binding['entry_sources'], 'Recovery launch/source/mode differs')
    check_trainer(bundle['trainer'], binding)
    check_guard_statistics(bundle['trainer'].renderer.sh_direction_guard_statistics)


def check_complete_recovery(torch, bundle, binding, launch):
    check_bundle(bundle, binding)
    require(bundle['next_iteration'] == 30000 and bundle['trainer'].research_launch == launch,
            'Final recovery/launch differs')
    return check_optimizer(torch, bundle['trainer'], binding, 30000)


def check_resume_recovery(torch, bundle, binding):
    check_bundle(bundle, binding)
    require(bundle['next_iteration'] < 30000,
            'A terminal 30000 snapshot needs completion recovery review, not a new training segment')
    return check_optimizer(torch, bundle['trainer'], binding, bundle['next_iteration'])


def run_action(args, binding, result, validate_launch):
    import yaml
    config_path = Path(binding['config_path']).resolve()
    raw = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    require(raw['RENDERER']['RGB_SH_MODE'] == binding['mode'] and
            raw['RENDERER']['RGB_SH_DIRECTION_POLICY'] == binding['rgb_sh_direction_policy'] and
            raw['GLOBAL']['RANDOM_SEED'] == binding['seed'] and
            raw['TRAINING']['LOAD_CHECKPOINT'] is None, 'Explicit config mode/seed/cold-start differs')
    report_dir = ROOT / 'reports' / args.name
    info_file = report_dir / 'run.json'
    if args.action == 'train':
        require(not info_file.exists() and not (report_dir / 'training_run.json').exists(),
                'Completed training cannot be overwritten')
        require(not (report_dir / 'launches').exists() or args.resume is not None,
                'Existing attempt requires an explicitly identified full-state recovery')
    else:
        from shg_run_receipts import verify_success
        verify_success(report_dir, args.name, 'train', binding=binding)

    dll_handle = None
    dll_directory = Path(sys.prefix) / 'Library/bin'
    if os.name == 'nt':
        dll_handle = os.add_dll_directory(str(dll_directory))
        os.environ['PATH'] = str(dll_directory) + os.pathsep + os.environ.get('PATH', '')
    sys.path.insert(0, str(ROOT / 'src'))
    import torch
    import Framework
    from Implementations import Datasets, Methods
    torch.set_num_threads(8)
    torch.set_num_interop_threads(4)
    Framework.setup(config_path=config_path, require_custom_config=True)
    guard_owner, guard_at_start, phase_started = None, None, None
    try:
        cfg = Framework.config
        require(cfg.GLOBAL.METHOD_TYPE == 'FasterGS4D' and cfg.GLOBAL.DATASET_TYPE == 'DTGAligned' and
                cfg.GLOBAL.RANDOM_SEED == binding['seed'] and cfg.RENDERER.RGB_SH_MODE == binding['mode'] and
                cfg.RENDERER.RGB_SH_DIRECTION_POLICY == binding['rgb_sh_direction_policy'],
                'Resolved framework identity differs')
        dataset = Datasets.get_dataset(cfg.GLOBAL.DATASET_TYPE, cfg.DATASET.PATH)
        require(len(dataset.data['train']) == 644 and len(dataset.data['test']) == 92 and
                dataset.point_cloud is not None and dataset.point_cloud.n_points == 14316, 'Dataset split/initialization differs')
        require((dataset.dataset_path / 'alignment.json').resolve() == Path(binding['manifest_path']).resolve(),
                'Runtime dataset manifest differs')
        manifest = read_json(binding['manifest_path'])
        require(len(manifest['train']) == 644 and len(manifest['test']) == 92, 'Manifest split differs')

        def unchanged():
            check_binding(binding, args.name)
            require(validate_launch(args.name) == binding, 'Registered SH inputs changed during execution')

        unchanged()
        if args.action == 'train':
            torch.cuda.reset_peak_memory_stats()
            launch = {'pid': os.getpid(), 'command': result['command'], 'cwd': str(ROOT),
                      'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                      'git_dirty': subprocess.check_output(['git', 'status', '--porcelain'], text=True).splitlines(),
                      'config_sha256': binding['config_sha256'], 'source_hashes': source_hashes(),
                      'entrypoint_sha256': sha(__file__), 'entry_sources': entry_sources(),
                      'sh_mode': binding['mode'], 'sh_launch_binding': binding,
                      'resume': str(args.resume.resolve()) if args.resume else None}
            started, bundle, resume_iteration = time.monotonic(), None, 0
            phase_started = started
            if args.resume:
                snapshot = args.resume.resolve()
                require(snapshot.is_relative_to(ROOT / 'output') and snapshot.suffix == '.resume', 'Untrusted resume path')
                Methods.import_method(cfg.GLOBAL.METHOD_TYPE)
                from Methods.FasterGS4D.Recovery import prepare_restored_trainer, restore_rng
                before = file_record(snapshot)
                bundle = torch.load(snapshot, weights_only=False)
                require(file_record(snapshot) == before, 'Recovery changed during loading')
                # Validate before prepare_restored_trainer normalizes tensor steps.
                check_resume_recovery(torch, bundle, binding)
                restored_guard = check_guard_statistics(bundle['trainer'].renderer.sh_direction_guard_statistics)
                trainer = prepare_restored_trainer(bundle)
                require(check_guard_statistics(trainer.renderer.sh_direction_guard_statistics) == restored_guard,
                        'Recovery preparation changed cumulative Guard statistics')
                resume_iteration = bundle['next_iteration']
                trainer._prepare_dataset(0, dataset)
                restore_rng(bundle)
            else:
                trainer = Methods.get_training_instance(cfg.GLOBAL.METHOD_TYPE)
            runtime = loaded_runtime(torch)
            launch['loaded_runtime'] = runtime
            check_trainer(trainer, binding)
            guard_owner = trainer.renderer
            guard_at_start = check_guard_statistics(guard_owner.sh_direction_guard_statistics)
            from Methods.Base.Trainer import BaseTrainer
            require(getattr(trainer.run, '__func__', None) is BaseTrainer.run, 'Unexpected host training loop')
            launch, initialization = register_segment(launch, report_dir, trainer=trainer, bundle=bundle,
                                                       snapshot_path=args.resume.resolve() if args.resume else None)
            require(launch['guard_at_start'] == guard_at_start, 'Launch Guard starting state differs')
            trainer.research_launch = launch
            result.update(launch_id=launch['sh_lineage']['launch_id'], immutable_launch=launch['immutable_record'])
            del bundle
            print(f'RUN_DIRECTORY {trainer.output_directory}', flush=True)
            # This is the real, unmodified host callback loop. No observers/hooks.
            trainer.run(dataset)
            train_seconds = time.monotonic() - started
            train_guard = guard_progress(guard_at_start, guard_owner.sh_direction_guard_statistics)
            peak_allocated = torch.cuda.max_memory_allocated() / 2**30
            peak_reserved = torch.cuda.max_memory_reserved() / 2**30
            require(trainer.model.num_iterations_trained == 30000, 'Training ended before 30000 steps')
            check_trainer(trainer, binding)
            require(trainer.model.gaussians.optimizer is None, 'Final cleanup did not remove optimizer')
            unchanged()
            verification_started = time.monotonic()
            recovery = trainer.checkpoint_directory / 'recovery_00030000.resume'
            recovery_record = file_record(recovery)
            # Trusted local complete-state pickle; CPU remapping prevents a second
            # GPU trainer. Inspect after live cleanup and release immediately.
            complete = torch.load(recovery, map_location='cpu', weights_only=False)
            try:
                optimizer_validation = check_complete_recovery(torch, complete, binding, launch)
                require(check_guard_statistics(complete['trainer'].renderer.sh_direction_guard_statistics)
                        == train_guard['after'], 'Final recovery and live cumulative Guard statistics differ')
                require(file_record(recovery) == recovery_record, 'Final recovery changed during inspection')
            finally:
                del complete
                gc.collect()
            checkpoint = trainer.checkpoint_directory / 'final.pt'
            checkpoint_record = file_record(checkpoint)
            saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
            try:
                require(saved['num_iterations_trained'] == 30000 and saved['model_name'] == args.name and
                        saved['SH_DEGREE'] == 3 and Path(saved['output_directory']).resolve() == trainer.output_directory.resolve(),
                        'Saved final checkpoint identity differs')
                live_state = trainer.model.state_dict()
                require(set(saved['model_state_dict']) == set(live_state), 'Saved final parameter set differs')
                for key, tensor in saved['model_state_dict'].items():
                    require(finite_tensor(torch, tensor) and tensor.shape == live_state[key].shape and
                            tensor.dtype == live_state[key].dtype and torch.equal(tensor, live_state[key].detach().cpu()),
                            f'Saved final parameter differs: {key}')
                require(file_record(checkpoint) == checkpoint_record, 'Final checkpoint changed during inspection')
            finally:
                del saved
                gc.collect()
            unchanged()
            report = {'schema': 'shg_training.run.v1', 'complete': True, 'name': args.name,
                      'model_path': str(trainer.output_directory), 'iterations': 30000,
                      'resumed_from': str(args.resume.resolve()) if args.resume else None,
                      'resume_iteration': resume_iteration,
                      'seconds_including_preload_and_save': train_seconds,
                      'wall_time_scope': 'current training process segment; excludes passive completion verification',
                      'wall_time_covers_full_training': resume_iteration == 0,
                      'completion_verification_seconds': time.monotonic() - verification_started,
                      'gaussians': len(trainer.model.gaussians.spatial_means),
                      'peak_allocated_gib': peak_allocated, 'peak_reserved_gib': peak_reserved,
                      'train_views': 644, 'eval_views': 92, 'width': 320, 'height': 240,
                      'thermal_weight': binding['thermal_weight'], 'supervision': binding['supervision'],
                      'guidance_mode': 'none', 'moment_mode': 'native', 'shape_mode': 'raw', 'capacity_mode': 'none',
                      'sh_mode': binding['mode'], 'sh_launch_binding': binding, 'sh_initialization': initialization,
                       'rgb_sh_direction_policy': binding['rgb_sh_direction_policy'], 'guard_progress': train_guard,
                       'guard_cost_scope': 'Current process segment; additive counters are end minus restored start; cumulative max is not subtracted',
                       'probe_seconds': None, 'probe_time_scope': 'Not separately timed; included in training phase wall and GPU memory peaks',
                      'seed': binding['seed'], 'git_commit': launch['git_commit'], 'git_dirty': launch['git_dirty'],
                      'config_sha256': binding['config_sha256'], 'config_unchanged': True,
                      'source_hashes_at_launch': launch['source_hashes'], 'sources_changed_during_run': [],
                      'entrypoint_sha256': sha(__file__), 'entry_sources': entry_sources(),
                      'loaded_runtime': runtime,
                      'checkpoint': checkpoint_record,
                      'final_recovery': dict(recovery_record, next_iteration=30000,
                                             optimizer_validation=optimizer_validation),
                      'derived_training_budget': {'basis': 'completed iteration counter × fixed batch/first-IR configuration',
                          'rgb_view_observations': 120000,
                          'ir_view_observations': 0 if binding['supervision'] == 'rgb' else 30000,
                          'independently_observed': False},
                      'host_loop': 'Methods.Base.Trainer.BaseTrainer.run', 'parameters_finite': True}
            write_json(info_file, report)
            snapshot = report_dir / 'training_run.json'
            with snapshot.open('xb') as stream:
                stream.write(info_file.read_bytes())
            result['run_report'] = {'path': str(snapshot), 'sha256': sha(snapshot)}
        else:
            from torchvision.utils import save_image
            report = read_json(info_file)
            require(report['schema'] == 'shg_training.run.v1' and report['complete'] is True and
                    report['sh_mode'] == binding['mode'] and report['sh_launch_binding'] == binding and
                    report['entry_sources'] == entry_sources(), 'Rendering identity differs from training')
            initialization = verify_lineage(report['sh_initialization']['current_record'], report_dir,
                                             read_json(report['sh_initialization']['current_record']['path']))
            require(initialization == report['sh_initialization'], 'Rendering cold-start ancestry differs')
            result.update(launch_id=initialization['current_launch_id'], immutable_launch=initialization['current_record'])
            model_path = Path(report['model_path']).resolve()
            checkpoint = model_path / 'checkpoints/final.pt'
            require(model_path.is_relative_to(ROOT / 'output') and file_record(checkpoint) == report['checkpoint'],
                    'Final checkpoint changed')
            model = Methods.get_model(cfg.GLOBAL.METHOD_TYPE, checkpoint=str(checkpoint)).eval()
            runtime = loaded_runtime(torch)
            require(runtime == report['loaded_runtime'], 'Inference runtime differs from training')
            require(model.num_iterations_trained == 30000 and model.model_name == args.name and model.SH_DEGREE == 3,
                    'Loaded final model identity differs')
            require(all(finite_tensor(torch, tensor) for tensor in model.state_dict().values()), 'Nonfinite loaded model')
            renderer = Methods.get_renderer(cfg.GLOBAL.METHOD_TYPE, model)
            check_renderer(renderer, binding)
            guard_owner = renderer
            guard_at_start = check_guard_statistics(renderer.sh_direction_guard_statistics)
            require(all(value == 0 for key, value in guard_at_start.items() if key != 'schema'),
                    'Inference requires an independent zero-initialized Guard state')
            require(renderer.model is model and model.gaussians.active_sh_bases == 16, 'Inference model/SH binding differs')
            dst = model_path / 'evaluation'
            receipt_path = report_dir / 'render_receipt.json'
            require(not receipt_path.exists() and not dst.exists(), 'Existing render attempt must be preserved')
            phase_started = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            for kind in ('renders', 'gt', 'thermal'):
                (dst / kind).mkdir(parents=True)
            with torch.no_grad():
                for index, view in enumerate(dataset.test()):
                    check_renderer(renderer, binding)
                    image = renderer.render_image_inference(view, to_chw=True)['rgb']
                    require(tuple(image.shape) == (3, 240, 320) and finite_tensor(torch, image), 'Render shape/nonfinite')
                    filename, frame = f'{index:05d}.png', manifest['test'][index]
                    save_image(image.clamp(0, 1), dst / 'renders' / filename)
                    shutil.copyfile(dataset.dataset_path / 'rgb' / frame['rgb'], dst / 'gt' / filename)
                    shutil.copyfile(Path(cfg.TRAINING.THERMAL_ROOT) / frame['thermal'], dst / 'thermal' / filename)
            file_hashes = {kind: {path.name: sha(path) for path in sorted((dst / kind).glob('*.png'))}
                           for kind in ('renders', 'gt', 'thermal')}
            expected = {f'{index:05d}.png' for index in range(92)}
            require(all(set(mapping) == expected for mapping in file_hashes.values()), 'Rendered frame set differs')
            unchanged()
            require(file_record(checkpoint) == report['checkpoint'], 'Checkpoint changed during rendering')
            render_seconds = time.monotonic() - phase_started
            render_guard = guard_progress(guard_at_start, renderer.sh_direction_guard_statistics)
            receipt = {'schema': 'shg_training.render.v1', 'complete': True, 'name': args.name, 'mode': binding['mode'],
                       'views': 92, 'width': 320, 'height': 240, 'checkpoint': report['checkpoint'],
                       'config_sha256': binding['config_sha256'], 'manifest_sha256': binding['manifest_sha256'],
                       'source_sha256': binding['source_hashes'], 'entrypoint_sha256': sha(__file__),
                       'entry_sources': entry_sources(), 'evaluator_sha256': sha(ROOT / 'deployment/evaluate.py'),
                       'loaded_runtime': runtime,
                        'rgb_sh_direction_policy': binding['rgb_sh_direction_policy'], 'guard_progress': render_guard,
                        'seconds_including_render_and_png_save': render_seconds,
                        'wall_time_scope': '92-view render and PNG-save phase, including Guard probes',
                        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                        'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
                        'probe_seconds': None, 'probe_time_scope': 'Not separately timed; included in render phase wall and GPU memory peaks',
                       'evaluation_path': str(dst), 'file_sha256': file_hashes, 'sh_launch_binding': binding}
            write_json(receipt_path, receipt)
            result['render_receipt'] = {'path': str(receipt_path), 'sha256': sha(receipt_path)}
            report.update(rendered_views=92, evaluation_path=str(dst), render_receipt=result['render_receipt'])
            temporary = info_file.with_suffix('.json.tmp')
            write_json(temporary, report)
            os.replace(temporary, info_file)
            result['run_report'] = {'path': str(info_file), 'sha256': sha(info_file)}
        unchanged()
    finally:
        if guard_owner is not None:
            # Preserve partial/rejected probe counters without a success validator.
            result['guard_attempt'] = {'before': copy.deepcopy(guard_at_start),
                'after': copy.deepcopy(getattr(guard_owner, 'sh_direction_guard_statistics', None)),
                'phase_seconds_including_verification': None if phase_started is None else time.monotonic() - phase_started,
                'scope': 'This entry process only; raw attempt counters include failures; no independent probe timer'}
        Framework.teardown()
        if dll_handle is not None:
            dll_handle.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('train', 'render'))
    parser.add_argument('name')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--validate', action='store_true', help='Verify frozen entry binding only; no report, Torch or training')
    args = parser.parse_args()
    os.chdir(ROOT)
    require(Path(sys.executable).resolve() == PYTHON.resolve(), 'Registered SH interpreter differs')
    require(args.action == 'train' or args.resume is None, 'Rendering cannot resume training')
    # Missing registration/preparer or a failed gate rejects before Torch loads.
    from prepare_shg_training import validate_launch
    binding = validate_launch(args.name)
    check_binding(binding, args.name)
    if args.validate:
        require(args.resume is None and 'torch' not in sys.modules,
                'Binding-only validation neither restores a checkpoint nor imports Torch')
        print(json.dumps({'schema': 'shg_training.entry_validation.v1', 'binding': binding,
                          'runtime_loaded': False, 'training_executed': False, 'rendering_executed': False}))
        return
    report_dir = ROOT / 'reports' / args.name
    report_dir.mkdir(exist_ok=True)
    pointer = report_dir / f'{args.action}_entry_result.json'
    require(not pointer.exists(), 'Existing entry result must be preserved before another process attempt')
    identifier = uuid.uuid4().hex
    destination = report_dir / 'entry_results' / f'{args.action}_{identifier}.json'
    result = {'schema': 'shg_training.entry_result.v1', 'name': args.name, 'action': args.action,
              'pid': os.getpid(), 'entry_id': identifier, 'launch_id': None, 'binding': binding,
              'complete': False, 'success_return_code': None, 'entrypoint_sha256': sha(__file__),
              'command': [str(Path(sys.executable).resolve()), str(Path(__file__).resolve()), *sys.argv[1:]],
              'cwd': str(ROOT), 'started_utc': utc_now(), 'immutable_entry_result_path': str(destination)}
    try:
        run_action(args, binding, result, validate_launch)
        result.update(complete=True, success_return_code=0)
    except BaseException as error:
        result['error'] = {'type': type(error).__name__, 'message': str(error)}
        raise
    finally:
        result['ended_utc'] = utc_now()
        directory = report_dir / 'entry_results'
        directory.mkdir(exist_ok=True)
        write_json(destination, result)
        with pointer.open('xb') as stream:
            stream.write(destination.read_bytes())
        print('SH_ENTRY_RESULT ' + json.dumps({'path': str(destination), 'sha256': sha(destination),
                                              'complete': result['complete']}, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
