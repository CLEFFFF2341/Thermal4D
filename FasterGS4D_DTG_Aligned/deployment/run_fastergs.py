"""Train and reload FasterGS with the aligned dataset."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['train', 'render'])
    parser.add_argument('arm', choices=['rgb', 'ir', 'smoke_ir'])
    args = parser.parse_args()
    os.chdir(ROOT)
    dll_directory = Path(sys.prefix) / 'Library/bin'
    dll_handle = os.add_dll_directory(str(dll_directory))
    os.environ['PATH'] = str(dll_directory) + os.pathsep + os.environ['PATH']
    sys.path.insert(0, str(ROOT / 'src'))
    import torch
    torch.set_num_threads(8)
    torch.set_num_interop_threads(4)
    from torchvision.utils import save_image
    import Framework
    from Implementations import Datasets, Methods

    Framework.setup(config_path=ROOT / 'configs' / f'{args.arm}.yaml', require_custom_config=True)
    cfg = Framework.config
    dataset = Datasets.get_dataset(cfg.GLOBAL.DATASET_TYPE, cfg.DATASET.PATH)
    assert len(dataset.data['train']) == len(dataset.data['test']) == 736
    info_file = ROOT / 'deployment' / f'{args.arm}_run.json'
    if args.action == 'train':
        if info_file.exists():
            raise FileExistsError(f'Completed run already registered in {info_file}')
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        trainer = Methods.get_training_instance(cfg.GLOBAL.METHOD_TYPE)
        print(f'RUN_DIRECTORY {trainer.output_directory}', flush=True)
        trainer.run(dataset)
        assert trainer.model.num_iterations_trained == cfg.TRAINING.NUM_ITERATIONS
        assert (trainer.checkpoint_directory / 'final.pt').stat().st_size > 0
        report = {'model_path': str(trainer.output_directory), 'iterations': trainer.model.num_iterations_trained,
                  'seconds_including_preload_and_save': time.monotonic() - started,
                  'gaussians': len(trainer.model.gaussians.spatial_means),
                  'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
                  'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
                  'thermal_weight': cfg.TRAINING.THERMAL_WEIGHT}
        info_file.write_text(json.dumps(report, indent=2))
    else:
        report = json.loads(info_file.read_text())
        model_path = Path(report['model_path'])
        model = Methods.get_model(cfg.GLOBAL.METHOD_TYPE, checkpoint=str(model_path / 'checkpoints/final.pt')).eval()
        assert model.num_iterations_trained == cfg.TRAINING.NUM_ITERATIONS
        with torch.no_grad():
            for name, tensor in model.state_dict().items():
                assert torch.isfinite(tensor).all().item(), f'Non-finite parameter {name}'
        renderer = Methods.get_renderer(cfg.GLOBAL.METHOD_TYPE, model)
        dst = model_path / 'test' / f'ours_{model.num_iterations_trained}'
        manifest = json.loads((dataset.dataset_path / 'alignment.json').read_text())
        reference = ROOT.parent / 'DTG/output/hairdryer_dark_30k_s0/test/ours_30000'
        kinds = ['rgb', 'thermal'] if cfg.TRAINING.THERMAL_WEIGHT > 0 else ['rgb']
        limit = 3 if args.arm == 'smoke_ir' else 736
        import shutil
        for kind in kinds:
            (dst / f'test_{kind}/renders').mkdir(parents=True, exist_ok=True)
            (dst / f'test_{kind}/gt').mkdir(exist_ok=True)
        with torch.no_grad():
            for index, view in enumerate(dataset.test()):
                if index == limit:
                    break
                assert view._rgb.path.name == manifest['test'][index]['rgb']
                for kind in kinds:
                    if kind == 'rgb':
                        image = renderer.render_image_inference(view, to_chw=True)['rgb']
                    else:
                        image, _ = renderer.render_image_training(view, False, view.camera.background_color, thermal=True)
                    assert tuple(image.shape) == (3, 240, 320) and torch.isfinite(image).all().item()
                    name = f'{index:05d}.png'
                    save_image(image.clamp(0, 1), dst / f'test_{kind}/renders' / name)
                    shutil.copyfile(reference / f'test_{kind}/gt' / name, dst / f'test_{kind}/gt' / name)
                if index % 100 == 0 or index + 1 == limit:
                    print(f'Rendered {index+1}/{limit}', flush=True)
        report['test_views'] = limit
        report['rendered_modalities'] = kinds
        info_file.write_text(json.dumps(report, indent=2))
    Framework.teardown()


if __name__ == '__main__':
    main()
