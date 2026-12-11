"""Exercise time-dependent RGB through native renderer dispatch, density operations, and checkpoint reload on CPU."""
import importlib
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
os.environ["CUDA_VISIBLE_DEVICES"]=""
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(HERE.parent/"native"))
dll=Path(sys.prefix)/"Library/bin"
handle=os.add_dll_directory(str(dll))
os.environ["PATH"]=str(dll)+os.pathsep+os.environ["PATH"]
import torch
import yaml
import Framework
from Implementations import Methods
from Methods.FasterGS4DTemporalColor.field import at_time
from seed_cloud import digest, save_json


def main():
    tau=.1
    model_name="FasterGS4DTemporalColor"
    cfg=yaml.safe_load((ROOT/"configs/dtg_cross_scene/Bacon/faster.yaml").read_bytes())
    c=Framework.ConfigParameterList
    Framework.config=c(GLOBAL=c(METHOD_TYPE=model_name,DEFAULT_DEVICE="cpu",GPU_INDICES=[]),
                        MODEL=c(cfg["MODEL"]),RENDERER=c(cfg["RENDERER"]))
    model=Methods.get_model(model_name)
    renderer=Methods.get_renderer(model_name,model)
    g=model.gaussians
    n=6
    torch.manual_seed(748)
    xyz=torch.randn(n,3)
    dc=torch.randn(n,1,3)*.15
    rot=torch.zeros(n,4)
    rot[:,0]=1
    values=dict(spatial_means=xyz,temporal_means=torch.linspace(0,1,n)[:,None],
       sh_coefficients_0=dc,sh_coefficients_rest=torch.randn(n,15,3)*.1,
       spatial_scales=torch.full((n,3),-3.),temporal_scales=torch.full((n,1),tau).log(),
       left_isoclinic_rotations=rot.clone(),right_isoclinic_rotations=rot.clone(),opacities=torch.full((n,1),2.))
    values["spatial_scales"][2]=0
    values["opacities"][3]=-20
    for k,v in values.items():
        setattr(g,"_"+k,torch.nn.Parameter(v))
    g.training_setup(SimpleNamespace(OPTIMIZER=c(cfg["TRAINING"]["OPTIMIZER"]),DENSIFICATION_PERCENT_DENSE=.1,
                                     THERMAL_WEIGHT=.1,THERMAL_DYNAMIC=False),1.)
    torch.testing.assert_close(g.sh_coefficients_0,dc,rtol=0,atol=0)
    for t in (0.,.25,.5,1.):
        torch.testing.assert_close(at_time(g._sh_coefficients_0,t,g.sh_coefficients_0),dc,rtol=0,atol=0)
    with torch.no_grad():
        g._sh_coefficients_0[:,:,3:6].normal_(0,.1)
    colors=at_time(g._sh_coefficients_0,.31,g.sh_coefficients_0)
    colors.sum().backward()
    assert torch.count_nonzero(g._sh_coefficients_0.grad[:,:,3:6])
    assert not torch.count_nonzero(g._sh_coefficients_0.grad[:,:,6:])
    gradient=g._sh_coefficients_0.grad.detach().clone()
    g.optimizer.state[g._sh_coefficients_0]=dict(step=3,exp_avg=gradient.clone(),exp_avg_sq=gradient.square())
    packed=g._sh_coefficients_0.detach().clone()
    g._densification_info=torch.tensor([[1.]*n,[0.,1.,1.,0.,0.,0.]])
    real_zeros=torch.zeros
    def cpu_zeros(*args,**kwargs):
        if kwargs.get("device")=="cuda":
            kwargs["device"]="cpu"
        return real_zeros(*args,**kwargs)
    with torch.no_grad(),patch.object(torch,"zeros",cpu_zeros):
        g.adaptive_density_control(.1,.005,False)
        parents=torch.tensor([0,1,4,5,1,2,2])
        torch.testing.assert_close(g._sh_coefficients_0,packed[parents],rtol=0,atol=0)
        moments=g.optimizer.state[g._sh_coefficients_0]["exp_avg"]
        torch.testing.assert_close(moments[:4],gradient[parents[:4]],rtol=0,atol=0)
        assert not torch.count_nonzero(moments[4:])
        perm=torch.tensor([2,6,1,5,0,3,4])
        g.sort(perm)
        parents=parents[perm]
        reject=parents==4
        g.prune(reject)
        parents=parents[~reject]
        torch.testing.assert_close(g._sh_coefficients_0,packed[parents],rtol=0,atol=0)
        for t in (0.,.32,.91):
            torch.testing.assert_close(at_time(g._sh_coefficients_0,t,g.sh_coefficients_0),
                                       at_time(packed,t,packed[:,:,:3])[parents],rtol=0,atol=0)
    module=importlib.import_module("Methods.FasterGS4D.Renderer")
    captured=[]
    def raster(**kwargs):
        captured.append(kwargs["sh_coefficients_0"].detach().clone())
        return torch.zeros(3,4,4)
    view=SimpleNamespace(timestamp=.615,position=torch.tensor([0.,0.,0.]),camera=SimpleNamespace(background_color=torch.zeros(3)))
    with patch.object(module,"diff_rasterize",raster),patch.object(module,"extract_settings",lambda *_:None):
        model.train()
        renderer.render_image_training(view,False,torch.zeros(3))
        renderer.render_image_training(view,False,torch.zeros(3),thermal=True)
        model.eval()
        renderer.render_image_inference(view)
        assert torch.equal(captured[0],captured[2]) and torch.equal(captured[1],g.thermal_dc)
        assert torch.equal(captured[0],at_time(g._sh_coefficients_0,view.timestamp,g.sh_coefficients_0))
    model.num_iterations_trained=13
    with tempfile.TemporaryDirectory(dir=ROOT/".runtime") as tmp:
        file=Path(tmp)/"checking.pt"
        model.save(file)
        recovered=Methods.get_model(model_name,checkpoint=str(file)).eval()
        g2=recovered.gaussians
        assert torch.equal(g2._sh_coefficients_0,g._sh_coefficients_0)
        assert torch.equal(at_time(g2._sh_coefficients_0,.5,g2.sh_coefficients_0),
                           at_time(g._sh_coefficients_0,.5,g.sh_coefficients_0))
        # The native full-trainer save pickles this Gaussian object with its live optimizer.
        file2=Path(tmp)/"optimizer.pt"
        torch.save(g,file2)
        loaded=torch.load(file2,map_location="cpu",weights_only=False)
        dc_group=next(q for q in loaded.optimizer.param_groups if q["name"]=="sh_coefficients_0")
        assert dc_group["params"][0] is loaded._sh_coefficients_0
        loaded_m=loaded.optimizer.state[loaded._sh_coefficients_0]["exp_avg"]
        assert torch.equal(loaded_m,g.optimizer.state[g._sh_coefficients_0]["exp_avg"])
    assert "rgb_time_inverse_sigma" in model.get_ply_dict()["vertex"].dtype.names
    save_json(HERE/"native_cpu_check.json",dict(method=model_name,zero_slope_max_abs=0.,
              exact_clone_split_prune_sort=True, parent_curves_preserved=True, new_child_moments_zero=True,
              same_train_inference_coefficients=True, thermal_coefficients_unchanged=True,
              frozen_basis_gradient_zero=True, model_and_optimizer_state_roundtrip=True,
              ply_metadata_present=True, raster="CPU call interception of the unmodified native renderer entry; no CUDA raster tested here",
              source_sha256={p.name:digest(p) for p in (ROOT/"src/Methods"/model_name).glob("*.py")}))
    print("Native CPU checks passed",flush=True)


if __name__=="__main__":
    main()
