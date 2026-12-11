"""Shared-feature IR arm with a separately screened frozen spatial observation map."""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import Framework
from Implementations import Methods, Datasets
from Optim.Losses.DSSIM import fused_dssim


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['cpu'].cpu())
    torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


@torch.no_grad()
def evaluate(trainer, views):
    state = rng_state()
    rows = []
    regions = json.loads((ROOT/'reports/thermal_v2/validation_regions.json').read_text())['boxes']
    trainer.model.eval()
    try:
        for view in views:
            pred = trainer.renderer.render_image_inference(view, to_chw=True)['rgb'].mul(255).round()
            gt = view.rgb.mul(255).round()
            error = pred - gt
            dark = (gt * gt.new_tensor([.2126, .7152, .0722])[:, None, None]).sum(0) <= 16
            reference = gt.byte().permute(1,2,0).cpu().numpy()
            edge = cv2.dilate(cv2.Canny(cv2.GaussianBlur(reference,(3,3),0),20,45),np.ones((3,3),np.uint8)) > 0
            edge = torch.from_numpy(edge).to(gt.device)
            dryer = torch.zeros_like(dark)
            if str(view.frame_idx) in regions:
                x0,y0,x1,y1 = regions[str(view.frame_idx)]
                dryer[y0:y1,x0:x1] = True
            row = dict(frame=view.frame_idx, psnr=float(-10 * torch.log10(error.square().mean().clamp_min(1e-12)/255**2)),
                             ssim=float(1-fused_dssim(pred/255, gt/255)),
                             dark_sum=float(error.abs().mean(0)[dark].sum()), dark_count=int(dark.sum()))
            for name,mask in [('edge',edge),('dark_edge',dark & edge),('dryer_roi_edge',dryer & edge)]:
                row[name+'_sum'] = float(error.abs().mean(0)[mask].sum())
                row[name+'_count'] = int(mask.sum())
            rows.append(row)
    finally:
        restore_rng(state)
        trainer.model.train()
    result = dict(psnr=float(np.mean([r['psnr'] for r in rows])), ssim=float(np.mean([r['ssim'] for r in rows])),
                dark_mae=sum(r['dark_sum'] for r in rows)/sum(r['dark_count'] for r in rows), frames=rows)
    for name in ['edge','dark_edge','dryer_roi_edge']:
        count = sum(r[name+'_count'] for r in rows)
        result[name+'_mae'] = sum(r[name+'_sum'] for r in rows)/count if count else None
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/fastergs4d_hairdryer_dark.yaml')
    parser.add_argument('--name', required=True)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--end', type=int, default=30000)
    parser.add_argument('--mode', choices=['feature_ir'], default='feature_ir')
    parser.add_argument('--observation-directory',type=Path,default=Path('reports/thermal_v2/spatial_observation_v1'))
    parser.add_argument('--eval-every', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--thermal-weight', type=float, default=0.03)
    parser.add_argument('--warmup', type=int, default=500)
    parser.add_argument('--max-gaussians', type=int, default=1500000)
    parser.add_argument('--hard-budget', action='store_true')
    parser.add_argument('--replay-sampling', action='store_true')
    parser.add_argument('--ir-crop-x', type=int, default=48)
    parser.add_argument('--ir-crop-y', type=int, default=40)
    parser.set_defaults(hard_budget=True,replay_sampling=True)
    args = parser.parse_args()
    sys.argv = [sys.argv[0]]
    Framework.setup(config_path=args.config, require_custom_config=True)
    Framework.config.GLOBAL.RANDOM_SEED = args.seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    Framework.config.TRAINING.MODEL_NAME = args.name
    Framework.config.TRAINING.BACKUP.INTERVAL = -1
    dataset = Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE, path=Framework.config.DATASET.PATH)
    original_train = list(dataset.data['train'])
    # Eight contiguous held-out times per 64-frame block, fixed before experiments.
    validation = [v for v in original_train if 24 <= round(v.timestamp*735) % 64 < 32]
    dataset.data['train'] = [v for v in original_train if not 24 <= round(v.timestamp*735) % 64 < 32]
    dataset.data['test'] = validation
    out = ROOT / 'reports/thermal_v2' / args.name
    out.mkdir(parents=True, exist_ok=False)
    field_sources=[ROOT/'src/Methods/FasterGS4D/SharedSpectralFeatures.py',
        ROOT/'src/Methods/FasterGS4D/SpatialFeatureObservation.py',
        ROOT/args.observation_directory/'operator.npz',ROOT/args.observation_directory/'protocol.json']
    (out/'protocol.json').write_text(json.dumps(dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        training_indices=[v.frame_idx for v in dataset.data['train']], validation_indices=[v.frame_idx for v in validation],
        official_test_used=False, note='Original provided SfM initialization is shared by all runs.',
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            field_sources+[Path(__file__), ROOT/'src/Methods/FasterGS4D/ResearchV2.py', ROOT/'src/Methods/FasterGS4D/ResearchV3.py', ROOT/'src/Methods/FasterGS4D/ResearchV4.py', ROOT/'src/Methods/FasterGS4D/ResearchV5.py', ROOT/'src/Methods/FasterGS4D/ResearchV6.py', ROOT/'src/Methods/FasterGS4D/ResearchTemporalBasis.py', ROOT/'src/Methods/FasterGS4D/Model.py', ROOT/'src/Methods/FasterGS4D/ResearchSampling.py', ROOT/'reports/thermal_v2/observation_calibration.json', ROOT/'reports/thermal_v2/train_only_thermal_palette.npy', ROOT/'src/Methods/FasterGS4D/Renderer.py', ROOT/args.config, ROOT/'reports/thermal_v2/validation_regions.json']}), indent=2))
    if args.resume:
        if (args.resume/'checkpoint.pt').exists():
            checkpoint=torch.load(args.resume/'checkpoint.pt',weights_only=False)
            trainer=checkpoint['trainer']
            assert checkpoint['step']==trainer.model.num_iterations_trained
            resumed_rng=checkpoint['rng']
        else:
            trainer=torch.load(args.resume/'prefix.train',weights_only=False)
            resumed_rng=torch.load(args.resume/'rng.pt',weights_only=False)
        trainer.output_directory = out
        trainer.model.output_directory = out
        trainer.checkpoint_directory = out
        trainer.NUM_ITERATIONS = args.end
        dataset.train()
        restore_rng(resumed_rng)
    else:
        trainer = Methods.get_training_instance(method='FasterGS4D', checkpoint=None)
        trainer.output_directory = out
        trainer.model.output_directory = out
        trainer.checkpoint_directory = out
        for callback in trainer._gather_callbacks(-1):
            callback(trainer, 0, dataset)
    # Sequential preload also works on resume and avoids altering random state.
    for view in dataset.data['train'] + validation:
        view._rgb.prefetch(to_default_device=True)
    trainer.NUM_ITERATIONS = args.end
    trainer.BACKUP.INTERVAL = -1
    start = trainer.model.num_iterations_trained
    from Methods.FasterGS4D.SpatialFeatureObservation import SpatialFeatureBranch
    module=SpatialFeatureBranch(trainer,dataset,args,start)
    if args.replay_sampling:
        from Methods.FasterGS4D.ResearchSampling import ReplayViewSampler
        trainer.train_sampler = ReplayViewSampler(args.seed,start*trainer.BATCH_SIZE,len(dataset.data['train']))
    callbacks = trainer._gather_callbacks(0)
    initial = evaluate(trainer, validation)
    (out/'initial.json').write_text(json.dumps(initial, indent=2))
    started = time.monotonic()
    for iteration in range(start, args.end):
        for callback in callbacks:
            if callback.start_iteration is not None and iteration < callback.start_iteration:
                continue
            if callback.end_iteration is not None and iteration > callback.end_iteration:
                continue
            if callback.iteration_stride is not None and (iteration-(callback.start_iteration or 0)) % callback.iteration_stride:
                continue
            if callback.__name__ == 'densify' and len(trainer.model.gaussians.spatial_means) >= args.max_gaussians:
                trainer.model.gaussians.adaptive_density_control(float('inf'), 0.005, iteration > trainer.OPACITY_RESET_INTERVAL)
                if iteration < trainer.DENSIFICATION_END_ITERATION:
                    trainer.model.gaussians.reset_densification_info()
                torch.cuda.empty_cache()
            elif module is not None and callback.__name__ == 'training_iteration':
                module.step(iteration)
            else:
                if callback.__name__ == 'densify' and args.hard_budget:
                    gs = trainer.model.gaussians
                    available = args.max_gaussians-len(gs.spatial_means)
                    scores = gs.densification_info[1]/gs.densification_info[0].clamp_min(1.)
                    candidates = (scores >= trainer.DENSIFICATION_GRAD_THRESHOLD).sum().item()
                    if candidates > available:
                        # A duplicate or two-way split adds one net Gaussian.
                        # Mask the score, leaving the optimizer/pruning code intact.
                        selected = torch.topk(scores, available, sorted=False).indices
                        keep = torch.zeros_like(scores, dtype=torch.bool)
                        keep[selected] = True
                        gs._densification_info[1][~keep] = 0.
                callback(trainer, iteration, dataset)
        trainer.model.num_iterations_trained += 1
        if (iteration+1)%5000==0:
            temporary=out/'checkpoint.pt.tmp'
            torch.save(dict(trainer=trainer,rng=rng_state(),step=trainer.model.num_iterations_trained),temporary)
            temporary.replace(out/'checkpoint.pt')
        if (iteration+1) % 200 == 0:
            print(json.dumps(dict(step=iteration+1, elapsed=time.monotonic()-started, gaussians=len(trainer.model.gaussians.spatial_means))), flush=True)
        if (iteration+1) % args.eval_every == 0 or iteration+1 == args.end:
            result = evaluate(trainer, validation)
            result.update(step=iteration+1, elapsed=time.monotonic()-started)
            with (out/'validation.jsonl').open('a') as stream:
                stream.write(json.dumps(result)+'\n')
            print(json.dumps({k:v for k,v in result.items() if k != 'frames'}), flush=True)
    if args.replay_sampling:
        sampler = trainer.train_sampler
        assert sampler.position == args.end*trainer.BATCH_SIZE
        (out/'sampling_audit.json').write_text(json.dumps(dict(draws=len(sampler.trace),start_position=sampler.start_position,end_position=sampler.position,trace_sha256=hashlib.sha256(np.asarray(sampler.trace,dtype='<i4').tobytes()).hexdigest(),first_16=sampler.trace[:16],last_16=sampler.trace[-16:]),indent=2))
    temporary=out/'checkpoint.pt.tmp'
    torch.save(dict(trainer=trainer,rng=rng_state(),step=trainer.model.num_iterations_trained),temporary)
    temporary.replace(out/'checkpoint.pt')
    trainer.save(out/'prefix.train')
    trainer.model.save(out/'final.pt')
    torch.save(rng_state(), out/'rng.pt')
    if module is not None:
        module.save(out)
    (out/'complete.json').write_text(json.dumps(dict(completed_steps=args.end, elapsed=time.monotonic()-started,peak_allocated_vram_mb=torch.cuda.max_memory_allocated()/2**20)))
    Framework.teardown()


if __name__ == '__main__':
    main()
