"""Train the existing shared 4D representation with independent RGB/IR decoders."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import random
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import Framework
from Implementations import Methods
from Methods.FasterGS4D.ResearchSampling import ReplayViewSampler
from Optim.Losses.DSSIM import fused_dssim
from thermalgaussian_data import ThermalGaussianDataset
from thermalgaussian_model import attach


def write_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf8')
    temporary.replace(path)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['cpu'].cpu())
    torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def image_array(value):
    return value.detach().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()


@torch.no_grad()
def evaluate(trainer, dataset, views, destination=None):
    trainer.model.eval()
    rows, panels = [], []
    for i, view in enumerate(views):
        rgb, ir, _ = trainer.renderer.render_pair(view, ir_view=dataset.thermal_views[view.global_frame_idx])
        targets = {'rgb': view.rgb, 'ir': dataset.pairs[view.global_frame_idx].image}
        row = dict(view_id=view.global_frame_idx, name=view._rgb.path.name)
        for name, prediction in [('rgb', rgb), ('ir', ir)]:
            # Report saved 8-bit image metrics, consistently for both modalities.
            prediction = prediction.clamp(0, 1).mul(255).round() / 255
            target = targets[name].to(prediction).mul(255).round() / 255
            row[name + '_psnr'] = float(-10 * torch.log10((prediction-target).square().mean().clamp_min(1e-12)))
            row[name + '_ssim'] = float(1-fused_dssim(prediction, target))
            row[name + '_mae'] = float((prediction-target).abs().mean())
            if destination:
                (destination / name).mkdir(parents=True, exist_ok=True)
                Image.fromarray(image_array(prediction)).save(destination / name / f'{i:04d}.png')
        if destination and i < 3:
            grid = [image_array(targets['rgb']), image_array(rgb), image_array(targets['ir']), image_array(ir)]
            # Only the preview is resized; native-grid metrics above are unchanged.
            grid = [np.asarray(Image.fromarray(a).resize((view.camera.width, view.camera.height))) for a in grid]
            panels.append(np.concatenate(grid, axis=1))
        rows.append(row)
    result = {key: float(np.mean([r[key] for r in rows])) for key in rows[0] if key not in ('view_id', 'name')}
    result['frames'] = rows
    if destination and panels:
        Image.fromarray(np.concatenate(panels, axis=0)).save(destination / 'comparison.png')
    trainer.model.train()
    return result


def gradient_audit(trainer, dataset):
    view = dataset.data['train'][0]
    rgb, ir, _ = trainer.renderer.render_pair(view, ir_view=dataset.thermal_views[view.global_frame_idx])
    decoder = trainer.model.independent_decoders
    rgb_parameters, ir_parameters = list(decoder.rgb.parameters()), list(decoder.ir.parameters())
    assert not ({p.data_ptr() for p in rgb_parameters} & {p.data_ptr() for p in ir_parameters})
    rgb_loss = (rgb-view.rgb).square().mean()
    ir_loss = (ir-dataset.pairs[view.global_frame_idx].image.to(ir)).square().mean()
    rgb_to_ir = torch.autograd.grad(rgb_loss, ir_parameters, retain_graph=True, allow_unused=True)
    ir_to_rgb = torch.autograd.grad(ir_loss, rgb_parameters, retain_graph=True, allow_unused=True)
    assert all(g is None for g in (*rgb_to_ir, *ir_to_rgb)), 'Decoder parameter leak'
    shared = [trainer.model.gaussians.spatial_means, trainer.model.gaussians.raw_opacities, trainer.model.gaussians.thermal_dc]
    norms = {}
    for name, loss in [('rgb', rgb_loss), ('ir', ir_loss)]:
        grads = torch.autograd.grad(loss, shared, retain_graph=True)
        norms[name] = [float(g.norm()) for g in grads]
        assert all(torch.isfinite(g).all() for g in grads), 'Nonfinite shared gradient'
        assert all(n > 0 for n in norms[name]), f'{name} does not reach all shared parameter blocks'
    return dict(checks_passed=True, decoder_storage_overlap=False, cross_decoder_gradients=False,
                shared_blocks=['spatial_means', 'opacity', 'temporal_feature_coefficients'], shared_gradient_norms=norms,
                rgb_decoder_parameters=sum(p.numel() for p in rgb_parameters), ir_decoder_parameters=sum(p.numel() for p in ir_parameters))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--config', default='configs/fastergs4d_thermalgaussian.yaml')
    parser.add_argument('--steps', type=int, default=30000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--thermal-weight', type=float, default=.03)
    parser.add_argument('--max-gaussians', type=int, default=1500000)
    parser.add_argument('--checkpoint-every', type=int, default=1000)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--audit-topology', action='store_true', help='Exercise clone/split/sort/prune/Adam transport on a disposable smoke run')
    args = parser.parse_args()
    sys.argv = [sys.argv[0]]
    Framework.setup(config_path=args.config, require_custom_config=True)
    Framework.config.GLOBAL.RANDOM_SEED = args.seed
    Framework.config.TRAINING.MODEL_NAME = f'thermalgaussian_{args.scene.name}_s{args.seed}'
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    dataset = ThermalGaussianDataset(str(args.scene))
    # The released registered images are already aligned. No HairDryer calibration,
    # palette, masks, or train/test split is transferred to this dataset.
    for view in dataset.data['train'] + dataset.data['test']:
        view._rgb.prefetch(to_default_device=True)
        dataset.pairs[view.global_frame_idx].prefetch(to_default_device=True)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), ROOT/'deployment/thermalgaussian_model.py', ROOT/'deployment/thermalgaussian_data.py',
        ROOT/args.config, ROOT/'src/Methods/FasterGS4D/Model.py', ROOT/'src/Methods/FasterGS4D/Renderer.py',
        ROOT/'src/Methods/FasterGS4D/SharedSpectralFeatures.py', ROOT/'src/Methods/FasterGS4D/ResearchV6.py',
        ROOT/'src/Methods/FasterGS4D/ResearchTemporalBasis.py', ROOT/'src/Methods/FasterGS4D/ResearchSampling.py',
        ROOT/'src/Methods/FasterGS4D/Trainer.py']
    source_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    if args.resume:
        protocol = json.loads((out/'protocol.json').read_text(encoding='utf8'))
        assert protocol['source_sha256'] == source_hashes, 'Source drift on resume'
        assert Path(protocol['scene']).resolve() == args.scene.resolve()
        assert protocol['seed'] == args.seed and protocol['thermal_weight'] == args.thermal_weight
        checkpoint = torch.load(out/'checkpoint.pt', weights_only=False)
        trainer = checkpoint['trainer']
        assert checkpoint['step'] == trainer.model.num_iterations_trained
        restore_rng(checkpoint['rng'])
    else:
        if (out/'protocol.json').exists():
            raise RuntimeError(f'Output already exists; use --resume: {out}')
        trainer = Methods.get_training_instance(method='FasterGS4D', checkpoint=None)
        gs = trainer.model.gaussians
        # The upstream initializer requires a nonzero temporal interval. This is a
        # support prior only; every observation remains at the same static time.
        gs.initialize_from_point_cloud(dataset.point_cloud, 0., 1.)
        with torch.no_grad():
            gs._temporal_means.fill_(.5)
        centers = torch.stack([v.position for v in dataset.data['train']])
        radius = float(1.1 * (centers-centers.mean(0)).norm(dim=1).max())
        gs.training_setup(trainer, radius)
        gs.reset_densification_info()
        # Static data cannot supervise temporal positions or widths.
        gs._temporal_means.requires_grad_(False)
        gs._temporal_scales.requires_grad_(False)
        attach(trainer, args.seed)
        if len(gs.spatial_means) > args.max_gaussians:
            raise RuntimeError('Released initialization exceeds the requested Gaussian limit')
        trainer.train_sampler = ReplayViewSampler(args.seed, 0, len(dataset.data['train']))
        write_json(out/'protocol.json', dict(created_utc=datetime.now(timezone.utc).isoformat(), scene=str(args.scene.resolve()),
            seed=args.seed, planned_steps=args.steps, thermal_weight=args.thermal_weight, max_gaussians=args.max_gaussians,
            splits=dataset.split_audit, source_sha256=source_hashes,
            timestamp=.5, static_dataset=True, temporal_geometry_frozen=['temporal_means', 'temporal_scales'],
            temporal_support_prior=[0., 1.], test_targets_used_for_training=False,
            initialization='released COLMAP sparse points; reconstruction may include test-view SfM observations',
            architecture='Existing shared 4D geometry, shared 5-channel cubic Hermite features, RGB SH base + independent RGB residual MLP, independent 3-channel IR MLP',
            decoder_shared_parameters=False, cross_modal_decoder_connections=False, ir_geometry_gradients=True,
            ir_target='released aligned three-channel thermal JPEG/PNG values, not calibrated temperature',
            loss='RGB (0.8 L1 + 0.2 DSSIM) + 0.03 IR (0.8 L1 + 0.2 DSSIM)',
            density_statistic='RGB SH rasterizer screen gradient, inherited from shared-feature implementation',
            camera_intrinsics='Released PINHOLE intrinsics scaled to image grid; no fitted cross-sensor calibration',
            image_shapes=[dict(width=c.width, height=c.height) for c in dataset.cameras]))
    trainer.output_directory = out
    trainer.model.output_directory = out
    trainer.checkpoint_directory = out
    trainer.NUM_ITERATIONS = args.steps
    start = trainer.model.num_iterations_trained
    callbacks = trainer._gather_callbacks(0)
    started = time.monotonic()
    train_probe = dataset.data['train'][::max(1, len(dataset.data['train'])//8)][:8]
    if start == 0:
        write_json(out/'initial_train.json', evaluate(trainer, dataset, train_probe))

    def save_checkpoint():
        temporary = out/'checkpoint.pt.tmp'
        torch.save(dict(trainer=trainer, rng=rng_state(), step=trainer.model.num_iterations_trained), temporary)
        temporary.replace(out/'checkpoint.pt')

    try:
        for iteration in range(start, args.steps):
            gs = trainer.model.gaussians
            for callback in callbacks:
                if callback.__name__ == 'training_iteration':
                    continue
                if callback.start_iteration is not None and iteration < callback.start_iteration:
                    continue
                if callback.end_iteration is not None and iteration > callback.end_iteration:
                    continue
                if callback.iteration_stride is not None and (iteration-(callback.start_iteration or 0)) % callback.iteration_stride:
                    continue
                if callback.__name__ == 'densify':
                    available = max(0, args.max_gaussians-len(gs.spatial_means))
                    scores = gs.densification_info[1]/gs.densification_info[0].clamp_min(1.)
                    if int((scores >= trainer.DENSIFICATION_GRAD_THRESHOLD).sum()) > available:
                        keep = torch.zeros_like(scores, dtype=torch.bool)
                        if available:
                            keep[torch.topk(scores, min(available, len(scores)), sorted=False).indices] = True
                        gs._densification_info[1][~keep] = 0
                callback(trainer, iteration, dataset)
            # Topology operations replace Parameters. Reapply static-time freezing
            # after clone/split/prune/sort, including newly created children.
            gs._temporal_means.requires_grad_(False)
            gs._temporal_scales.requires_grad_(False)
            trainer.model.train()
            gs.update_learning_rate(iteration+1)
            view = trainer.train_sampler.get(dataset=dataset)['view']
            rgb, ir, info = trainer.renderer.render_pair(view, iteration < trainer.DENSIFICATION_END_ITERATION,
                ir_view=dataset.thermal_views[view.global_frame_idx])
            rgb_loss = .8*(rgb-view.rgb).abs().mean() + .2*fused_dssim(rgb, view.rgb)
            target = dataset.pairs[view.global_frame_idx].image.to(ir)
            ir_loss = .8*(ir-target).abs().mean() + .2*fused_dssim(ir, target)
            loss = rgb_loss + args.thermal_weight*ir_loss
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f'Nonfinite loss at step {iteration+1}')
            loss.backward()
            if iteration < trainer.DENSIFICATION_END_ITERATION:
                gs._densification_info += info
            gs.optimizer.step()
            gs.optimizer.zero_grad(set_to_none=True)
            trainer.decoder_optimizer.step()
            trainer.decoder_optimizer.zero_grad(set_to_none=True)
            trainer.model.num_iterations_trained += 1
            if iteration == 9:
                write_json(out/'gradient_audit.json', gradient_audit(trainer, dataset))
            if args.audit_topology and iteration == 19:
                before = len(gs.spatial_means)
                gs._densification_info.fill_(1.)
                gs._densification_info[1, 16:] = 0.
                gs.adaptive_density_control(.5, 1e-9, False)
                after_growth = len(gs.spatial_means)
                assert after_growth > before
                gs.apply_morton_ordering()
                mask = torch.zeros(len(gs.spatial_means), dtype=torch.bool, device='cuda')
                mask[-3:] = True
                gs.prune(mask)
                assert len(gs.thermal_dc) == len(gs.spatial_means) == after_growth-3
                for group in gs.optimizer.param_groups:
                    assert len(group['params'][0]) == len(gs.spatial_means)
                gs._temporal_means.requires_grad_(False)
                gs._temporal_scales.requires_grad_(False)
                assert torch.isfinite(gs.thermal_dc).all()
                gs.reset_densification_info()
                write_json(out/'topology_audit.json', dict(checks_passed=True, before=before, after_growth=after_growth,
                    after_prune=len(gs.spatial_means), sorted=True, feature_optimizer_transport=True))
            if (iteration+1) % 100 == 0 or iteration+1 == args.steps:
                record = dict(step=iteration+1, elapsed_seconds=time.monotonic()-started, gaussians=len(gs.spatial_means),
                    rgb_loss=float(rgb_loss), ir_loss=float(ir_loss), loss=float(loss),
                    vram_allocated_mb=torch.cuda.memory_allocated()/1024**2)
                with (out/'training.jsonl').open('a') as stream:
                    stream.write(json.dumps(record)+'\n')
                write_json(out/'status.json', dict(status='running', **record))
                print(json.dumps(record), flush=True)
            if (iteration+1) % args.checkpoint_every == 0:
                save_checkpoint()
        if not (out/'gradient_audit.json').exists():
            raise RuntimeError('Run requires at least ten steps for the gradient audit')
        save_checkpoint()
        # Reload and compare a fixed-view forward pass before final evaluation.
        with torch.no_grad():
            reference = trainer.renderer.render_pair(dataset.data['train'][0])[:2]
            reference = [v.cpu() for v in reference]
        reloaded = torch.load(out/'checkpoint.pt', weights_only=False)
        assert all(torch.isfinite(p).all() for p in reloaded['trainer'].model.parameters())
        with torch.no_grad():
            repeated = reloaded['trainer'].renderer.render_pair(dataset.data['train'][0])[:2]
            maximum = max(float((a-b.cpu()).abs().max()) for a, b in zip(reference, repeated))
        # Existing CUDA equal-depth ordering can cause small forward variation.
        write_json(out/'reload_audit.json', dict(finite_parameters=True, step=reloaded['step'], max_absolute_render_delta=maximum))
        del reloaded
        write_json(out/'final_train.json', evaluate(trainer, dataset, train_probe))
        result = evaluate(trainer, dataset, dataset.data['test'], out/'test')
        write_json(out/'test_metrics.json', result)
        trainer.model.save(out/'final.pt')
        summary = dict(status='complete', steps=trainer.model.num_iterations_trained,
            elapsed_seconds=time.monotonic()-started, gaussians=len(gs.spatial_means),
            test_metrics={k: v for k, v in result.items() if k != 'frames'},
            peak_vram_mb=torch.cuda.max_memory_allocated()/1024**2,
            finished_utc=datetime.now(timezone.utc).isoformat())
        write_json(out/'complete.json', summary)
        write_json(out/'status.json', summary)
        print(json.dumps(summary), flush=True)
    except Exception as error:
        write_json(out/'status.json', dict(status='failed', step=trainer.model.num_iterations_trained, error=str(error)))
        raise
    finally:
        Framework.teardown()


if __name__ == '__main__':
    main()
