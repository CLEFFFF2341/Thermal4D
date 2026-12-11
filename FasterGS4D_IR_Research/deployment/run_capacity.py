"""Strict protocol12 train/render entry; unavailable before final preparation.

The preparer must validate the complete native engineering gate, all frozen
inputs, and (for seed1) the complete eligible seed0 decision before Torch loads.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('train', 'render'))
    parser.add_argument('name')
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    os.chdir(ROOT)
    from prepare_capacity_training import validate_launch, sha, require, source_hashes, read_json
    binding = validate_launch(args.name)
    require(args.action == 'train' or args.resume is None, 'Rendering cannot resume training')
    config_path = ROOT / 'configs' / f'{args.name}.yaml'
    config_sha, sources = sha(config_path), source_hashes()
    report_dir = ROOT / 'reports' / args.name
    report_dir.mkdir(exist_ok=True)
    info_file = report_dir / 'run.json'
    if args.action == 'train':
        require(not info_file.exists(), 'Completed training cannot be overwritten')
    else:
        from capacity_run_receipts import verify_success
        verify_success(report_dir, args.name, 'train')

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
    Framework.setup(config_path=config_path, require_custom_config=True)
    cfg = Framework.config
    mode = cfg.TRAINING.CAPACITY_MODE
    require(mode == binding['mode'] and cfg.TRAINING.NUM_ITERATIONS == 30000,
            'Registered capacity mode/full duration differs')
    require(getattr(cfg.TRAINING, 'MOMENT_MODE', 'native') == 'native' and
            getattr(cfg.TRAINING, 'DENSIFICATION_SHAPE_MODE', 'raw') == 'raw' and
            not getattr(cfg.TRAINING, 'DENSIFICATION_SHAPE_AUDIT', False), 'Capacity cannot enable other interventions')
    dataset = Datasets.get_dataset(cfg.GLOBAL.DATASET_TYPE, cfg.DATASET.PATH)
    require(len(dataset.data['train']) == 644 and len(dataset.data['test']) == 92, 'Dataset split differs')

    def unchanged():
        require(sha(config_path) == config_sha and source_hashes() == sources,
                'Capacity configuration or source changed during execution')
        require(validate_launch(args.name) == binding, 'Capacity launch inputs changed during execution')

    if args.action == 'train':
        torch.cuda.reset_peak_memory_stats()
        launch = {'pid': os.getpid(), 'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            'git_dirty': subprocess.check_output(['git', 'status', '--porcelain'], text=True).splitlines(),
            'config_sha256': config_sha, 'source_hashes': sources, 'entrypoint_sha256': sha(__file__),
            'capacity_mode': mode, 'capacity_launch_binding': binding,
            'resume': str(args.resume.resolve()) if args.resume else None}
        started, bundle, resume_iteration = time.monotonic(), None, 0
        if args.resume:
            snapshot = args.resume.resolve()
            require(snapshot.is_relative_to(ROOT / 'output') and snapshot.suffix == '.resume', 'Untrusted resume path')
            Methods.import_method(cfg.GLOBAL.METHOD_TYPE)
            from Methods.FasterGS4D.Recovery import restore_rng, prepare_restored_trainer
            snapshot_sha = sha(snapshot)
            bundle = torch.load(snapshot, weights_only=False)
            require(sha(snapshot) == snapshot_sha and bundle['config_sha256'] == config_sha and
                    bundle['manifest_sha256'] == sha(dataset.dataset_path / 'alignment.json'), 'Resume input changed')
            trainer = prepare_restored_trainer(bundle)
            previous = trainer.research_launch
            require(getattr(trainer, 'CAPACITY_MODE', 'none') == mode and previous['capacity_mode'] == mode and
                    previous['capacity_launch_binding'] == binding and previous['source_hashes'] == sources and
                    previous['entrypoint_sha256'] == sha(__file__), 'Resume mode/source/launch binding differs')
            require(trainer.model.num_iterations_trained == bundle['next_iteration'] and
                    trainer.model.model_name == args.name and trainer.NUM_ITERATIONS == 30000, 'Resume identity differs')
            # Same preload order as the established entry. Restore RNG only after
            # preloading; Trainer.run skips pre-training callbacks for a resume.
            trainer._prepare_dataset(0, dataset)
            restore_rng(bundle)
            from Methods.FasterGS4D.CapacityTraining import before_recovery
            before_recovery(trainer)
            resume_iteration = bundle['next_iteration']
        else:
            trainer = Methods.get_training_instance(cfg.GLOBAL.METHOD_TYPE)
        from capacity_run_lineage import register_segment
        launch, initialization = register_segment(launch, report_dir, trainer=trainer, bundle=bundle,
                                                   snapshot_path=args.resume.resolve() if args.resume else None)
        (report_dir / 'launch.json').write_text(json.dumps(launch, indent=2), encoding='utf-8')
        trainer.research_launch = launch
        print(f'RUN_DIRECTORY {trainer.output_directory}', flush=True)
        trainer.run(dataset)
        require(trainer.model.num_iterations_trained == 30000, 'Training ended before 30000 steps')
        unchanged()
        audit_path = trainer.output_directory / 'capacity_training_audit.json'
        audit = read_json(audit_path)
        require(audit['schema'] == 'capacity_training.audit.v1' and audit['complete'] is True and
                audit['mode'] == mode and audit['completed_steps'] == 30000 and
                audit['gaussian_steps'] == 41782659400, 'Completed capacity audit differs')
        checkpoint = trainer.checkpoint_directory / 'final.pt'
        report = {'name': args.name, 'model_path': str(trainer.output_directory), 'iterations': 30000,
            'resumed_from': str(args.resume.resolve()) if args.resume else None, 'resume_iteration': resume_iteration,
            'seconds_including_preload_and_save': time.monotonic() - started,
            'gaussians': len(trainer.model.gaussians.spatial_means),
            'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
            'train_views': 644, 'eval_views': 92, 'thermal_weight': cfg.TRAINING.THERMAL_WEIGHT,
            'guidance_mode': cfg.TRAINING.GUIDANCE_MODE, 'moment_mode': 'native', 'shape_mode': 'raw',
            'capacity_mode': mode, 'capacity_launch_binding': binding, 'capacity_initialization': initialization,
            'seed': cfg.GLOBAL.RANDOM_SEED, 'git_commit': launch['git_commit'], 'git_dirty': launch['git_dirty'],
            'config_sha256': config_sha, 'config_unchanged': True, 'source_hashes_at_launch': sources,
            'sources_changed_during_run': [], 'entrypoint_sha256': sha(__file__),
            'checkpoint': {'path': str(checkpoint), 'bytes': checkpoint.stat().st_size, 'sha256': sha(checkpoint)}}
        target = report_dir / audit_path.name
        require(not target.exists(), 'Existing audit must be preserved before a new attempt')
        shutil.copyfile(audit_path, target)
        report['capacity_training_audit'] = {'path': str(target), 'sha256': sha(target)}
        with info_file.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
    else:
        report = read_json(info_file)
        require(report['capacity_mode'] == mode and report['capacity_launch_binding'] == binding and
                report['config_sha256'] == config_sha and report['source_hashes_at_launch'] == sources and
                report['entrypoint_sha256'] == sha(__file__), 'Rendering identity differs from completed training')
        model_path = Path(report['model_path'])
        checkpoint = model_path / 'checkpoints/final.pt'
        require(sha(checkpoint) == report['checkpoint']['sha256'] and
                checkpoint.stat().st_size == report['checkpoint']['bytes'], 'Final checkpoint changed')
        model = Methods.get_model(cfg.GLOBAL.METHOD_TYPE, checkpoint=str(checkpoint)).eval()
        require(model.num_iterations_trained == 30000, 'Final model has wrong duration')
        with torch.no_grad():
            require(all(torch.isfinite(tensor).all().item() for tensor in model.state_dict().values()), 'Nonfinite model')
        renderer = Methods.get_renderer(cfg.GLOBAL.METHOD_TYPE, model)
        dst = model_path / 'evaluation'
        manifest = read_json(dataset.dataset_path / 'alignment.json')
        receipt_path = report_dir / 'render_receipt.json'
        require(not receipt_path.exists() and not any(any((dst / kind).glob('*.png')) for kind in ('renders', 'gt', 'thermal')),
                'Existing render attempt must be preserved before rerendering')
        for kind in ('renders', 'gt', 'thermal'):
            (dst / kind).mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            for index, view in enumerate(dataset.test()):
                image = renderer.render_image_inference(view, to_chw=True)['rgb']
                require(tuple(image.shape) == (3, 240, 320) and torch.isfinite(image).all().item(), 'Render shape/nonfinite')
                name, frame = f'{index:05d}.png', manifest['test'][index]
                save_image(image.clamp(0, 1), dst / 'renders' / name)
                shutil.copyfile(dataset.dataset_path / 'rgb' / frame['rgb'], dst / 'gt' / name)
                shutil.copyfile(Path(cfg.TRAINING.THERMAL_ROOT) / frame['thermal'], dst / 'thermal' / name)
        file_hashes = {kind: {path.name: sha(path) for path in sorted((dst / kind).glob('*.png'))}
                       for kind in ('renders', 'gt', 'thermal')}
        expected = {f'{index:05d}.png' for index in range(92)}
        require(all(set(mapping) == expected for mapping in file_hashes.values()), 'Render frame set differs')
        unchanged()
        require(sha(checkpoint) == report['checkpoint']['sha256'], 'Checkpoint changed during rendering')
        receipt = {'schema': 'capacity_training.render.v1', 'complete': True, 'name': args.name, 'mode': mode, 'views': 92,
            'checkpoint': report['checkpoint'], 'config_sha256': config_sha,
            'manifest_sha256': sha(dataset.dataset_path / 'alignment.json'), 'source_sha256': sources,
            'entrypoint_sha256': sha(__file__), 'evaluator_sha256': sha(ROOT / 'deployment/evaluate.py'),
            'evaluation_path': str(dst), 'file_sha256': file_hashes, 'capacity_launch_binding': binding}
        with receipt_path.open('x', encoding='utf-8') as stream:
            json.dump(receipt, stream, indent=2, allow_nan=False)
        report.update(rendered_views=92, evaluation_path=str(dst), parameters_finite=True,
                      render_receipt={'path': str(receipt_path), 'sha256': sha(receipt_path)})
        info_file.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    Framework.teardown()


if __name__ == '__main__':
    main()
