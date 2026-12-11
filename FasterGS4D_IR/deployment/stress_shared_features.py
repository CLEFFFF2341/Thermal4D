"""One full-capacity forward/backward memory probe; no training checkpoint changes."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import Framework
from Implementations import Datasets
from Methods.FasterGS4D.SharedSpectralFeatures import SharedFeatureBranch


def main():
    out=ROOT/'reports/thermal_v2/round10_capacity_probe';out.mkdir(exist_ok=False)
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
    dataset=Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE,path=Framework.config.DATASET.PATH)
    dataset.data['train']=[v for v in dataset.data['train'] if not 24<=round(v.timestamp*735)%64<32]
    view=next(v for v in dataset.data['train'] if v.frame_idx==100);view._rgb.prefetch(to_default_device=True)
    free_before,total=torch.cuda.mem_get_info();torch.cuda.reset_peak_memory_stats()
    source=ROOT/'reports/thermal_v2/round5_rgb_s0/prefix.train'
    trainer=torch.load(source,weights_only=False)
    trainer.output_directory=out;trainer.model.output_directory=out;trainer.checkpoint_directory=out
    args=SimpleNamespace(mode='feature_ir',seed=0,warmup=500,ir_crop_x=48,ir_crop_y=40,thermal_weight=.03)
    branch=SharedFeatureBranch(trainer,dataset,args,trainer.model.num_iterations_trained)
    trainer.model.train();gs=trainer.model.gaussians
    assert len(gs.spatial_means)>1400000,'Probe must exercise the large representation'
    rgb,_=trainer.renderer.render_image_training(view,False,view.camera.background_color)
    rgb_loss=(rgb-view.rgb).square().mean();rgb_loss.backward()
    ir,_=trainer.renderer.render_image_training(view,False,view.camera.background_color,thermal=True)
    target=branch.targets[100].to(ir)/255
    ir_loss=(ir[:,40:-40,48:-48]-target[:,40:-40,48:-48]).square().mean()
    decoder=trainer.model.shared_spectral_decoder
    params=[gs.thermal_dc]+list(decoder.shared.parameters())+list(decoder.prior.parameters())+list(decoder.thermal.parameters())
    gradients=torch.autograd.grad(ir_loss,params)
    assert all(torch.isfinite(g).all() for g in gradients)
    assert torch.isfinite(rgb_loss) and torch.isfinite(ir_loss)
    torch.cuda.synchronize()
    peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved();free_after,_=torch.cuda.mem_get_info()
    # Leave at least 2 GiB beyond this process's measured peak in its launch-time free budget.
    budget_pass=peak+2*2**30<free_before
    result=dict(checks_passed=budget_pass,gaussians=len(gs.spatial_means),feature_shape=list(gs.thermal_dc.shape),
        peak_allocated_gib=peak/2**30,peak_reserved_gib=reserved/2**30,
        free_device_before_load_gib=free_before/2**30,free_device_after_probe_gib=free_after/2**30,total_device_gib=total/2**30,
        all_gradients_finite=True,optimizer_step_performed=False,checkpoint_modified=False,
        memory_gate='Measured process peak plus 2 GiB must fit the free GPU memory observed before loading the frozen full-capacity RGB checkpoint.',
        scope='Single RGB and IR forward/backward on an optimization view with over 1.4M primitives. This checks a substantial capacity case, not every future allocator peak. RGB training uses sequential views, but dataset prefetch and later optimizer states can add memory. Concurrent wall time is not a speed benchmark.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
    assert budget_pass,'Insufficient margin for concurrent full-capacity training'
    Framework.teardown()


if __name__=='__main__':
    main()
