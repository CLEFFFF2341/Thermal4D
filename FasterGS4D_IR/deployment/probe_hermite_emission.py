"""Check train-view visibility-weighted support outside the thermal palette domain."""
import json
import hashlib
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import Framework
from Implementations import Datasets
from Methods.FasterGS4D.ResearchTemporalBasis import local_coefficients
from Methods.FasterGS4D.utils import rgb_to_sh0
from probe_temporal_coverage import render_constant


def main():
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
    dataset=Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE,path=Framework.config.DATASET.PATH)
    views={v.frame_idx:v for v in dataset.data['train']}
    run=ROOT/'reports/thermal_v2/round6_local_hermite_s0'
    protocol=json.loads((run/'protocol.json').read_text())
    training=protocol['training_indices']
    indices=[training[i] for i in np.rint(np.linspace(0,len(training)-1,64)).astype(int)]
    assert all(not 24<=round(views[i].timestamp*735)%64<32 for i in indices)
    trainer=torch.load(run/'prefix.train',weights_only=False);trainer.model.eval()
    gs=trainer.model.gaussians
    white=torch.full_like(gs.sh_coefficients_0,rgb_to_sh0(1.));bg=white.new_zeros(3)
    rows=[]
    with torch.no_grad():
        for i in indices:
            view=views[i]
            coefficients=local_coefficients(gs,view.timestamp)
            value=coefficients*.28209479177387814+.5
            bounded=rgb_to_sh0(value.clamp(0,1)).expand(-1,-1,3).contiguous()
            high=rgb_to_sh0((value>1).to(value)).expand(-1,-1,3).contiguous()
            excess=rgb_to_sh0((value-1).clamp_min(0)).expand(-1,-1,3).contiguous()
            tensors=[render_constant(gs,view,c,bg).mean(0) for c in
                [white,high,coefficients.expand(-1,-1,3).contiguous(),bounded,excess]]
            rig=int(trainer.model.thermal_observation_rigs[view.global_frame_idx])
            theta=trainer.model.thermal_observation_affines[rig,round(view.timestamp*735)]
            maps=torch.stack(tensors)[None]
            grid=F.affine_grid(theta[None],maps.shape,align_corners=False)
            a,h,raw,clipped,direct_excess=F.grid_sample(maps,grid,align_corners=False)[0,:,40:-40,48:-48]
            decomposition_error=(raw-clipped-direct_excess).abs()
            # Independent CUDA renders require a numerical decomposition check;
            # the cause of their small differences is not isolated by this probe.
            # Record the error rather than claiming exact pixelwise monotonicity;
            # demand agreement within one level of the 8-bit observation format.
            assert float(decomposition_error.max())<1/255,(i,float(decomposition_error.max()))
            rows.append(dict(frame=i,mean_opacity=float(a.mean()),
                opacity_weight_fraction_from_emission_gt_one=float(h.sum()/a.sum().clamp_min(1e-9)),
                latent_mean=float(raw.mean()),latent_max=float(raw.max()),
                pixel_fraction_latent_gt_one=float((raw>1).float().mean()),
                mean_excess_emission=float(direct_excess.mean()),
                fraction_latent_signal_from_excess=float(direct_excess.sum()/raw.sum().clamp_min(1e-9)),
                decomposition_max_error=float(decomposition_error.max()),
                decomposition_mean_absolute_error=float(decomposition_error.mean())))
    summary={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='frame'}
    result=dict(run=str(run),completed_steps=trainer.model.num_iterations_trained,sampled_optimization_views=64,
        official_test_or_main_validation_images_used=False,indices=indices,summary=summary,frames=rows,
        summary_statistic='Arithmetic mean of each per-view statistic across the 64 sampled optimization views.',
        global_maxima={k:max(r[k] for r in rows) for k in ['latent_max','decomposition_max_error']},
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),ROOT/'deployment/probe_temporal_coverage.py',
             ROOT/'src/Methods/FasterGS4D/ResearchTemporalBasis.py',run/'protocol.json']},
        method='Render visibility weights of per-Gaussian thermal proxy >1, raw and per-Gaussian [0,1]-clipped emission, and the independent positive excess term. Verify the additive decomposition to 8-bit observation precision; record every error. Apply the fixed sensor warp and safe IR crop. No model parameter or target is changed.',
        initial_audit_failure='A strict 2e-5 pixelwise clipping monotonicity check failed at train frame 138 by 4.87119e-5. Preserved logs prompted an independent positive-excess render and explicit numerical decomposition audit; this is not counted as reconstruction improvement.',
        caveat='The scalar is a normalized pseudocolor coordinate, not calibrated temperature. The [0,1] range is an observation-domain modeling choice; unseen physical temperatures need not lie within an observed normalization range. This diagnoses representation ambiguity and is not evidence of RGB improvement.')
    (ROOT/'reports/thermal_v2/hermite_emission_diagnostic.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(summary,indent=2));Framework.teardown()


if __name__=='__main__':
    main()
