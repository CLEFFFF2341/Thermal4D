"""Small native CUDA forward/backward check of temporal RGB with no dataset image access."""
from pathlib import Path
import sys
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(HERE.parent/"native"))
from reports.dtg_cross_scene.faster import native_framework
from seed_cloud import digest, save_json


def main():
    cfg=ROOT/"configs/dtg_cross_scene/Bacon/faster.yaml"
    with native_framework(cfg) as (torch,framework,datasets,methods):
        data=datasets.get_dataset(framework.config.GLOBAL.DATASET_TYPE,framework.config.DATASET.PATH)
        view=data.data["train"][200]
        base=methods.get_model("FasterGS4D")
        variant=methods.get_model("FasterGS4DTemporalColor")
        rb=methods.get_renderer("FasterGS4D",base)
        rv=methods.get_renderer("FasterGS4DTemporalColor",variant)
        n=120
        y,x=torch.meshgrid(torch.arange(10,device="cuda"),torch.arange(12,device="cuda"),indexing="ij")
        x,y=(x.flatten()-5.5)*14+160,(y.flatten()-4.5)*13+120
        z=torch.linspace(11,14,n,device="cuda")
        eye=torch.eye(4,device="cuda")[0].expand(n,4).contiguous()
        p=torch.stack([(x-160)*z/view.camera.focal_x,(y-120)*z/view.camera.focal_y,z],dim=1)
        c=torch.as_tensor(view.c2w_numpy,device="cuda",dtype=torch.float32)
        world=p@c[:3,:3].T+c[:3,3]
        values=dict(spatial_means=world,temporal_means=torch.linspace(view.timestamp-.04,view.timestamp+.04,n,device="cuda")[:,None],
                    spatial_scales=torch.full((n,3),-2.,device="cuda"),temporal_scales=torch.full((n,1),-2.3,device="cuda"),
                    sh_coefficients_0=torch.linspace(-.5,.5,n*3,device="cuda").reshape(n,1,3),
                    sh_coefficients_rest=torch.zeros(n,15,3,device="cuda"),opacities=torch.ones(n,1,device="cuda"),
                    left_isoclinic_rotations=eye,right_isoclinic_rotations=eye)
        options=SimpleNamespace(OPTIMIZER=framework.config.TRAINING.OPTIMIZER,DENSIFICATION_PERCENT_DENSE=.01,
                                THERMAL_WEIGHT=.1,THERMAL_DYNAMIC=False)
        for g in (base.gaussians,variant.gaussians):
            for k,v in values.items():
                setattr(g,"_"+k,torch.nn.Parameter(v.clone()))
            g.training_setup(options,1.)
            g.reset_densification_info()
        bg=torch.zeros(3,device="cuda")
        rgb0,_=rb.render_image_training(view,False,bg)
        rgb1,_=rv.render_image_training(view,False,bg)
        native_diff=float((rgb0-rgb1).detach().abs().max())
        assert float(rgb0.max())>.1 and native_diff<1e-6
        ir0,_=rb.render_image_training(view,False,bg,thermal=True)
        ir1,_=rv.render_image_training(view,False,bg,thermal=True)
        ir_diff=float((ir0-ir1).detach().abs().max())
        assert ir_diff<1e-6
        g=variant.gaussians
        basis=g._sh_coefficients_0[:,:,6:].detach().clone()
        rgb1.mean().backward()
        grad=g._sh_coefficients_0.grad
        assert torch.isfinite(grad).all() and grad[:,:,3:6].abs().max()>0 and not torch.count_nonzero(grad[:,:,6:])
        g.optimizer.step()
        assert torch.equal(basis,g._sh_coefficients_0[:,:,6:])
        slope_max=float(g._sh_coefficients_0[:,:,3:6].abs().max())
        assert slope_max>0
        image,_=rv.render_image_training(view,False,bg)
        variant.eval()
        inference=rv.render_image_inference(view,to_chw=True)["rgb"]
        train_eval_diff=float((inference-image.detach().clamp(0,1)).abs().max())
        assert train_eval_diff<1e-6
        save_json(HERE/"native_cuda_check.json",dict(points=n,mode="synthetic state, one labeled-training camera pose, zero image reads",
                  native_zero_slope_rgb_max_difference=native_diff,thermal_max_difference=ir_diff,
                  actual_cuda_adam_slope_max_abs=slope_max,actual_cuda_train_inference_max_difference=train_eval_diff,
                  fixed_basis_unchanged_after_native_adam=True,gpu=torch.cuda.get_device_name(),
                  source_sha256={p.name:digest(p) for p in (ROOT/"src/Methods/FasterGS4DTemporalColor").glob("*.py")}))
    print("Native CUDA color checks passed",flush=True)


if __name__=="__main__":
    main()
