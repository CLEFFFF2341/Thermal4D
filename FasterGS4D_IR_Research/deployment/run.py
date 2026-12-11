"""Independent train/render entry, with Git provenance and artifact checksums."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['train', 'render'])
    parser.add_argument('name')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--resume', type=Path, help='Trusted local complete-state .resume snapshot')
    parser.add_argument('--cuda-cache-log', type=Path, help='Bound and trace CUDA caching on a cross-scene FasterGS4D train')
    args = parser.parse_args()
    if args.cuda_cache_log and (args.action != 'train' or not args.name.startswith('dtg_cross_scene/')):
        parser.error('--cuda-cache-log is for cross-scene training')
    os.chdir(ROOT)
    dll_directory = Path(sys.prefix) / 'Library/bin'
    dll_handle = os.add_dll_directory(str(dll_directory))
    os.environ['PATH'] = str(dll_directory) + os.pathsep + os.environ['PATH']
    sys.path.insert(0, str(ROOT / 'src'))
    import torch
    from torchvision.utils import save_image
    import Framework
    from Implementations import Datasets, Methods
    torch.set_num_threads(8)
    torch.set_num_interop_threads(4)
    Framework.setup(config_path=ROOT / 'configs' / f'{args.name}.yaml', require_custom_config=True)
    cfg = Framework.config
    moment_mode = getattr(cfg.TRAINING, 'MOMENT_MODE', 'native')
    if moment_mode not in ('native', 'joint_control', 'sumsq', 'noncancel'):
        raise ValueError(f'Unsupported moment mode: {moment_mode}')
    if args.name.startswith('val_moment_') and moment_mode == 'native':
        raise ValueError('Registered moment trials cannot bypass their bindings through the native path')
    moment_binding = None
    if moment_mode != 'native':
        from prepare_moment_training import validate_launch
        moment_binding = validate_launch(args.name)
    shape_mode = getattr(cfg.TRAINING, 'DENSIFICATION_SHAPE_MODE', 'raw')
    shape_enabled = args.name.startswith('val_shape_')
    shape_audit_enabled = getattr(cfg.TRAINING, 'DENSIFICATION_SHAPE_AUDIT', False)
    if shape_mode not in ('raw', 'conditional'):
        raise ValueError(f'Unsupported shape mode: {shape_mode}')
    shape_binding = None
    if shape_enabled:
        if moment_mode != 'native' or shape_audit_enabled is not True:
            raise ValueError('Registered shape trials require native Adam and their audit')
        from prepare_shape_training import validate_launch
        shape_binding = validate_launch(args.name)
    elif shape_mode != 'raw' or shape_audit_enabled:
        raise ValueError('Shape experiments require a registered val_shape_ launch')
    strict_trial = moment_mode != 'native' or shape_enabled
    dataset = Datasets.get_dataset(cfg.GLOBAL.DATASET_TYPE, cfg.DATASET.PATH)
    report_path = ROOT / 'reports' / args.name
    report_path.mkdir(parents=True, exist_ok=True)
    info_file = report_path / 'run.json'
    if args.action == 'train':
        if info_file.exists():
            raise FileExistsError(f'Run already exists: {info_file}')
        torch.cuda.reset_peak_memory_stats()
        start_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        start_dirty = subprocess.check_output(['git', 'status', '--porcelain'], text=True).splitlines()
        start_config_hash = sha256(ROOT / 'configs' / f'{args.name}.yaml')
        tracked_sources = subprocess.check_output(['git', 'ls-files', 'src'], text=True).splitlines()
        source_hashes = {path: sha256(ROOT / path) for path in tracked_sources}
        launch = {'pid': os.getpid(), 'git_commit': start_commit, 'git_dirty': start_dirty,
                  'config_sha256': start_config_hash, 'source_hashes': source_hashes,
                  'resume': str(args.resume) if args.resume else None,
                  'entrypoint_sha256': sha256(__file__), 'moment_mode': moment_mode,
                  'moment_launch_binding': moment_binding, 'shape_mode': shape_mode,
                  'shape_launch_binding': shape_binding}
        if not strict_trial:
            (report_path / 'launch.json').write_text(json.dumps(launch, indent=2))
        started = time.monotonic()
        bundle = None
        if args.resume:
            Methods.import_method(cfg.GLOBAL.METHOD_TYPE)
            from Methods.FasterGS4D.Recovery import restore_rng, prepare_restored_trainer
            resume_input_sha = sha256(args.resume) if strict_trial else None
            bundle = torch.load(args.resume, weights_only=False)
            if strict_trial and sha256(args.resume) != resume_input_sha:
                raise ValueError('Recovery checkpoint changed while loading')
            assert bundle['config_sha256'] == start_config_hash, 'Recovery config differs'
            assert bundle['manifest_sha256'] == sha256(dataset.dataset_path / 'alignment.json'), 'Recovery dataset differs'
            trainer = prepare_restored_trainer(bundle)
            if getattr(trainer, 'MOMENT_MODE', 'native') != moment_mode:
                raise ValueError('Recovery must not change the moment formula')
            if moment_mode != 'native':
                previous_launch = trainer.research_launch
                if previous_launch.get('moment_mode') != moment_mode or previous_launch.get('source_hashes') != source_hashes:
                    raise ValueError('Moment recovery mode or source identity changed')
                if previous_launch.get('moment_launch_binding') != moment_binding:
                    raise ValueError('Moment recovery launch binding changed')
            if shape_enabled:
                previous_launch = trainer.research_launch
                if (getattr(trainer, 'DENSIFICATION_SHAPE_MODE', 'raw') != shape_mode
                        or getattr(trainer, 'DENSIFICATION_SHAPE_AUDIT', False) is not True
                        or previous_launch.get('shape_mode') != shape_mode
                        or previous_launch.get('source_hashes') != source_hashes
                        or previous_launch.get('shape_launch_binding') != shape_binding):
                    raise ValueError('Shape recovery mode, audit, source or launch binding changed')
            assert trainer.model.num_iterations_trained == bundle['next_iteration']
            assert trainer.model.model_name == cfg.TRAINING.MODEL_NAME
            assert trainer.NUM_ITERATIONS == cfg.TRAINING.NUM_ITERATIONS
            trainer._prepare_dataset(0, dataset)
            restore_rng(bundle)
            resume_iteration = bundle['next_iteration']
            print(f'RESUMED {resume_iteration} {args.resume}', flush=True)
        else:
            trainer = Methods.get_training_instance(cfg.GLOBAL.METHOD_TYPE)
            resume_iteration = 0
        moment_initialization = None
        shape_initialization = None
        if moment_mode != 'native':
            from moment_run_lineage import register_segment
            launch, moment_initialization = register_segment(launch, report_path, trainer=trainer,
                                        bundle=bundle, snapshot_path=args.resume)
            (report_path / 'launch.json').write_text(json.dumps(launch, indent=2))
        if shape_enabled:
            from shape_run_lineage import register_segment
            launch, shape_initialization = register_segment(launch, report_path, trainer=trainer,
                                        bundle=bundle, snapshot_path=args.resume)
            (report_path / 'launch.json').write_text(json.dumps(launch, indent=2))
        trainer.research_launch = launch
        if args.cuda_cache_log:
            import faster_cuda_memory
            faster_cuda_memory.install(trainer, torch, args.cuda_cache_log)
            launch['cuda_cache_policy_sha256'] = sha256(faster_cuda_memory.__file__)
            (report_path / 'launch.json').write_text(json.dumps(launch, indent=2))
        print(f'RUN_DIRECTORY {trainer.output_directory}', flush=True)
        trainer.run(dataset)
        assert trainer.model.num_iterations_trained == cfg.TRAINING.NUM_ITERATIONS
        checkpoint = trainer.checkpoint_directory / 'final.pt'
        report = {'name': args.name, 'model_path': str(trainer.output_directory),
                  'iterations': trainer.model.num_iterations_trained,
                  'resumed_from': str(args.resume) if args.resume else None,
                  'resume_iteration': resume_iteration,
                  'seconds_including_preload_and_save': time.monotonic() - started,
                  'gaussians': len(trainer.model.gaussians.spatial_means),
                  'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                  'train_views': len(dataset.data['train']), 'eval_views': len(dataset.data['test']),
                  'thermal_weight': cfg.TRAINING.THERMAL_WEIGHT, 'guidance_mode': cfg.TRAINING.GUIDANCE_MODE,
                  'moment_mode': moment_mode, 'moment_launch_binding': moment_binding,
                  'moment_initialization': moment_initialization,
                  'shape_mode': shape_mode, 'shape_launch_binding': shape_binding,
                  'shape_initialization': shape_initialization,
                  'seed': cfg.GLOBAL.RANDOM_SEED,
                  'git_commit': start_commit,
                  'git_dirty': start_dirty,
                  'config_sha256': start_config_hash,
                  'config_unchanged': start_config_hash == sha256(ROOT / 'configs' / f'{args.name}.yaml'),
                  'source_hashes_at_launch': source_hashes,
                  'sources_changed_during_run': [path for path, digest in source_hashes.items()
                                                 if sha256(ROOT / path) != digest],
                  'checkpoint': {'path': str(checkpoint), 'bytes': checkpoint.stat().st_size,
                                 'sha256': sha256(checkpoint)}}
        if args.cuda_cache_log:
            report['cuda_cache'] = {'log': str(args.cuda_cache_log), 'sha256': sha256(args.cuda_cache_log),
                                    'policy_sha256': launch['cuda_cache_policy_sha256'],
                                    'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30}
        if moment_mode != 'native':
            audit_path = trainer.output_directory / 'moment_training_audit.json'
            audit = json.loads(audit_path.read_text(encoding='utf-8'))
            if audit.get('schema') != 'moment_training.audit.v1' or audit.get('complete') is not True:
                raise ValueError('Moment training audit is incomplete')
            if audit.get('mode') != moment_mode or audit.get('completed_steps') != cfg.TRAINING.NUM_ITERATIONS:
                raise ValueError('Moment training audit mode/count differs')
            target = report_path / audit_path.name
            if target.exists() and sha256(target) != sha256(audit_path):
                raise FileExistsError(f'Refusing to overwrite different moment audit: {target}')
            if not target.exists():
                shutil.copyfile(audit_path, target)
            report['moment_training_audit'] = {'path': str(target), 'sha256': sha256(target)}
        if shape_enabled:
            audit_path = trainer.output_directory / 'shape_topology_audit.json'
            audit = json.loads(audit_path.read_text(encoding='utf-8'))
            if (audit.get('schema') != 'shape_topology.audit.v1' or audit.get('complete') is not True
                    or audit.get('mode') != shape_mode
                    or audit.get('completed_steps') != cfg.TRAINING.NUM_ITERATIONS):
                raise ValueError('Shape training audit is incomplete or has wrong mode/count')
            target = report_path / audit_path.name
            if target.exists() and sha256(target) != sha256(audit_path):
                raise FileExistsError(f'Refusing to overwrite different shape audit: {target}')
            if not target.exists():
                shutil.copyfile(audit_path, target)
            report['shape_topology_audit'] = {'path': str(target), 'sha256': sha256(target)}
        info_file.write_text(json.dumps(report, indent=2))
        assignment = trainer.output_directory / 'guidance_assignment.json'
        if assignment.exists():
            shutil.copyfile(assignment, report_path / assignment.name)
        thermal_batch_audit = trainer.output_directory / 'thermal_batch_audit.json'
        if thermal_batch_audit.exists():
            shutil.copyfile(thermal_batch_audit, report_path / thermal_batch_audit.name)
    else:
        report = json.loads(info_file.read_text())
        if report.get('moment_mode', 'native') != moment_mode:
            raise ValueError('Rendering cannot change the trained moment mode')
        if report.get('shape_mode', 'raw') != shape_mode:
            raise ValueError('Rendering cannot change the trained shape mode')
        if moment_mode != 'native':
            if report.get('moment_mode') != moment_mode or report.get('moment_launch_binding') != moment_binding:
                raise ValueError('Rendering must use the trained moment mode and frozen launch inputs')
            if report['config_sha256'] != sha256(ROOT / 'configs' / f'{args.name}.yaml'):
                raise ValueError('Moment render configuration changed since training')
        if shape_enabled:
            if (report.get('shape_launch_binding') != shape_binding
                    or report['config_sha256'] != sha256(ROOT / 'configs' / f'{args.name}.yaml')):
                raise ValueError('Shape render inputs differ from the frozen training inputs')
        model_path = Path(report['model_path'])
        checkpoint = model_path / 'checkpoints/final.pt'
        assert sha256(checkpoint) == report['checkpoint']['sha256']
        model = Methods.get_model(cfg.GLOBAL.METHOD_TYPE, checkpoint=str(checkpoint)).eval()
        assert model.num_iterations_trained == cfg.TRAINING.NUM_ITERATIONS
        with torch.no_grad():
            for name, tensor in model.state_dict().items():
                assert torch.isfinite(tensor).all().item(), name
        renderer = Methods.get_renderer(cfg.GLOBAL.METHOD_TYPE, model)
        dst = model_path / 'evaluation'
        manifest = json.loads((dataset.dataset_path / 'alignment.json').read_text())
        render_sources = None
        if strict_trial:
            if args.limit is not None:
                raise ValueError('Registered trial rendering requires all fixed evaluation views')
            if any(any((dst / kind).glob('*.png')) for kind in ('renders', 'gt', 'thermal')) or (report_path / 'render_receipt.json').exists():
                raise FileExistsError('Existing render evidence must be audited or archived before a new render')
            render_sources = {path: sha256(ROOT / path) for path in
                              subprocess.check_output(['git', 'ls-files', 'src'], text=True).splitlines()}
            if render_sources != report['source_hashes_at_launch']:
                raise ValueError('Render sources differ from the trained source tree')
        for kind in ('renders', 'gt', 'thermal'):
            (dst / kind).mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            for index, view in enumerate(dataset.test()):
                if args.limit is not None and index >= args.limit:
                    break
                image = renderer.render_image_inference(view, to_chw=True)['rgb']
                assert tuple(image.shape) == (3, 240, 320) and torch.isfinite(image).all().item()
                name = f'{index:05d}.png'
                save_image(image.clamp(0, 1), dst / 'renders' / name)
                frame = manifest['test'][index]
                shutil.copyfile(dataset.dataset_path / 'rgb' / frame['rgb'], dst / 'gt' / name)
                shutil.copyfile(Path(cfg.TRAINING.THERMAL_ROOT) / frame['thermal'], dst / 'thermal' / name)
                if index % 100 == 0:
                    print(f'Rendered {index+1}/{len(dataset)}', flush=True)
        report.update(rendered_views=min(len(dataset), args.limit or len(dataset)),
                      evaluation_path=str(dst), parameters_finite=True)
        if strict_trial:
            file_hashes = {kind: {path.name: sha256(path) for path in sorted((dst / kind).glob('*.png'))}
                           for kind in ('renders', 'gt', 'thermal')}
            expected = {f'{index:05d}.png' for index in range(len(manifest['test']))}
            if any(set(mapping) != expected for mapping in file_hashes.values()):
                raise ValueError('Moment render file set is incomplete or contains extra frames')
            if sha256(checkpoint) != report['checkpoint']['sha256'] or any(
                    sha256(ROOT / path) != digest for path, digest in render_sources.items()):
                raise ValueError('Moment render model or sources changed during rendering')
            receipt = {'schema': 'shape_training.render.v1' if shape_enabled else 'moment_training.render.v1', 'complete': True,
                       'name': args.name, 'mode': shape_mode if shape_enabled else moment_mode, 'views': len(expected),
                       'checkpoint': report['checkpoint'], 'config_sha256': report['config_sha256'],
                       'manifest_sha256': sha256(dataset.dataset_path / 'alignment.json'),
                       'source_sha256': render_sources, 'entrypoint_sha256': sha256(__file__),
                       'evaluator_sha256': sha256(ROOT / 'deployment/evaluate.py'),
                       'evaluation_path': str(dst), 'file_sha256': file_hashes,
                       **({'shape_launch_binding': shape_binding} if shape_enabled
                          else {'moment_launch_binding': moment_binding})}
            receipt_path = report_path / 'render_receipt.json'
            with receipt_path.open('x', encoding='utf-8') as stream:
                json.dump(receipt, stream, indent=2, allow_nan=False)
            report['render_receipt'] = {'path': str(receipt_path), 'sha256': sha256(receipt_path)}
        info_file.write_text(json.dumps(report, indent=2))
    Framework.teardown()


if __name__ == '__main__':
    main()
