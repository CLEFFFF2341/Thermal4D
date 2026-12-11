"""CPU audit of completed checkpoints; never opens a live rotating checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'deployment')]
import torch
import thermalgaussian_model  # Pickle class definitions.


def check_tensors(value):
    if isinstance(value, torch.Tensor):
        assert torch.isfinite(value).all(), f'Nonfinite tensor: {tuple(value.shape)}'
        return value.numel()
    if isinstance(value, dict):
        return sum(check_tensors(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(check_tensors(v) for v in value)
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--queue', type=Path, default=ROOT/'reports/thermalgaussian/independent_s0_20261110')
    args = parser.parse_args()
    queue = json.loads((args.queue/'queue.json').read_text(encoding='utf8'))
    rows = []
    for run in queue['runs']:
        folder = Path(run['directory'])
        if run['status'] != 'complete':
            continue
        complete = json.loads((folder/'complete.json').read_text())
        protocol = json.loads((folder/'protocol.json').read_text())
        checkpoint = torch.load(folder/'checkpoint.pt', map_location='cpu', weights_only=False)
        trainer = checkpoint['trainer']
        gs, decoder = trainer.model.gaussians, trainer.model.independent_decoders
        assert checkpoint['step'] == trainer.model.num_iterations_trained == complete['steps'] == queue['planned_steps_per_scene']
        assert trainer.train_sampler.position == checkpoint['step']
        assert not gs._temporal_means.requires_grad and not gs._temporal_scales.requires_grad
        finite_elements = check_tensors(trainer.model.state_dict())
        finite_elements += check_tensors(gs.optimizer.state_dict())
        finite_elements += check_tensors(trainer.decoder_optimizer.state_dict())
        rgb_ids = {p.data_ptr() for p in decoder.rgb.parameters()}
        ir_ids = {p.data_ptr() for p in decoder.ir.parameters()}
        assert not (rgb_ids & ir_ids)
        for parameter in decoder.parameters():
            assert int(trainer.decoder_optimizer.state[parameter]['step']) == checkpoint['step']
        assert len(gs.thermal_dc) == len(gs.spatial_means) == complete['gaussians']
        for group in gs.optimizer.param_groups:
            assert len(group['params'][0]) == len(gs.spatial_means)
        for relative, expected in protocol['source_sha256'].items():
            assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest() == expected
        audit = dict(checks_passed=True, scene=run['scene'], steps=checkpoint['step'],
            gaussian_count=len(gs.spatial_means), finite_elements_checked=finite_elements,
            optimizer_and_model_finite=True, decoder_storage_disjoint=True,
            every_decoder_adam_step=checkpoint['step'], temporal_means_scales_not_optimized=True,
            sampler_draws=trainer.train_sampler.position, topology_feature_lengths_match=True,
            source_hashes_match=True)
        (folder/'final_checkpoint_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf8')
        rows.append(audit)
        print(json.dumps(audit), flush=True)
        del checkpoint, trainer, gs, decoder
    (args.queue/'checkpoint_audit.json').write_text(json.dumps(dict(checks_passed=bool(rows), completed_scenes_checked=len(rows), scenes=rows), indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
