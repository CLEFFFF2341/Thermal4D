"""Exercise native point lineage, optimizer moments, quaternion composition and checkpoint reload on CPU."""
import json
import importlib
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"src"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
dll = Path(sys.prefix)/"Library/bin"
handle = os.add_dll_directory(str(dll))
os.environ["PATH"] = str(dll)+os.pathsep+os.environ["PATH"]
import torch
import yaml
import Framework
from Implementations import Methods
from Methods.FasterGS4D.utils import build_4d_rotation
from Methods.FasterGS4DBasis.basis import conjugate_spatial, hamilton


def main():
    config = yaml.safe_load((ROOT/"configs/pourhotwater_basis_camera_s0.yaml").read_bytes())
    C = Framework.ConfigParameterList
    Framework.config = C(GLOBAL=C(METHOD_TYPE=config["GLOBAL"]["METHOD_TYPE"],DEFAULT_DEVICE="cpu",GPU_INDICES=[]),
                         MODEL=C(config["MODEL"]), RENDERER=C(config["RENDERER"]))
    model=Methods.get_model("FasterGS4DBasis")
    renderer=Methods.get_renderer("FasterGS4DBasis",model)
    assert renderer.model is model
    g=model.gaussians
    torch.manual_seed(123)
    n=6
    values=dict(spatial_means=torch.randn(n,3), temporal_means=torch.arange(n).float()[:,None]/n,
                sh_coefficients_0=torch.zeros(n,1,3),sh_coefficients_rest=torch.zeros(n,15,3),
                opacities=torch.full((n,1),2.),spatial_scales=torch.full((n,3),-3.),
                temporal_scales=torch.zeros(n,1),left_isoclinic_rotations=torch.randn(n,4),
                right_isoclinic_rotations=torch.randn(n,4))
    values["spatial_scales"][2]=0.
    values["opacities"][3]=-20
    for name,v in values.items():
        setattr(g,"_"+name,torch.nn.Parameter(v))
    opt=C(config["TRAINING"]["OPTIMIZER"])
    g.training_setup(SimpleNamespace(DENSIFICATION_PERCENT_DENSE=.1,THERMAL_WEIGHT=0,
                                     BASIS_MIX_LR=.004,OPTIMIZER=opt),1.)
    original=torch.arange(n*g.rank).reshape(n,g.rank).float()
    with torch.no_grad():
        g.motion_mix.copy_(original)
    g.optimizer.state[g.motion_mix]={"step":4,"exp_avg":original.clone(),"exp_avg_sq":original.square()}
    g._densification_info=torch.tensor([[1.]*n,[0.,1.,1.,0.,0.,0.]])
    native_zeros=torch.zeros
    # Parent topology hard-codes the GPU for the temporary boolean appended-child mask.
    def cpu_zeros(*args,**kwargs):
        if kwargs.get("device")=="cuda":
            kwargs["device"]="cpu"
        return native_zeros(*args,**kwargs)
    with torch.no_grad(), patch.object(torch,"zeros",cpu_zeros):
        g.adaptive_density_control(.1,.005,False)
        expected=torch.tensor([0,1,4,5,1,2,2])
        torch.testing.assert_close(g.motion_mix,original[expected])
        torch.testing.assert_close(g.optimizer.state[g.motion_mix]["exp_avg"][:4],original[expected[:4]])
        assert torch.count_nonzero(g.optimizer.state[g.motion_mix]["exp_avg"][4:])==0
        order=torch.tensor([2,6,1,5,0,3,4])
        g.sort(order)
        expected=expected[order]
        torch.testing.assert_close(g.motion_mix,original[expected])
        remove=expected==4
        g.prune(remove)
        torch.testing.assert_close(g.motion_mix,original[expected[~remove]])
    delta=torch.randn(19,4); l=torch.randn_like(delta);r=torch.randn_like(delta)
    expected=build_4d_rotation(delta,conjugate_spatial(delta))@build_4d_rotation(l,r)
    obtained=build_4d_rotation(hamilton(delta,l),hamilton(r,conjugate_spatial(delta)))
    torch.testing.assert_close(obtained,expected,atol=5e-7,rtol=5e-6)
    torch.testing.assert_close(build_4d_rotation(delta,conjugate_spatial(delta))[:,3,3],torch.ones(len(delta)))
    model.time_basis.set_bounds(.1,.9)
    a=model.time_basis(g.motion_mix,.4)
    b=model.time_basis(g.motion_mix,.42)
    assert not torch.allclose(a,b)
    a.sum().backward()
    assert g.motion_mix.grad.abs().sum()>0 and model.time_basis.curves.grad.abs().sum()>0
    module=importlib.import_module("Methods.FasterGS4DBasis.Renderer")
    captured=[]
    def cpu_splat(**kwargs):
        captured.append({k:v.detach().clone() for k,v in kwargs.items() if isinstance(v,torch.Tensor)})
        return kwargs["spatial_means"].sum().sigmoid().expand(3,1,1)
    view=SimpleNamespace(timestamp=.3,camera=SimpleNamespace(background_color=torch.zeros(3)))
    with patch.object(module,"extract_settings",lambda *args:None), patch.object(module,"diff_rasterize",cpu_splat):
        model.train()
        renderer.render_image_training(view,False,view.camera.background_color)
        model.eval()
        renderer.render_image_inference(view)
    for k in captured[0]:
        torch.testing.assert_close(captured[0][k],captured[1][k])
    expected_clock=g.temporal_means*.25+.3*.75
    torch.testing.assert_close(captured[0]["temporal_means"],expected_clock)
    with tempfile.TemporaryDirectory() as tmp:
        model.num_iterations_trained=10
        path=Path(tmp)/"test.pt"
        model.save(path)
        new=Methods.get_model("FasterGS4DBasis",checkpoint=str(path))
        torch.testing.assert_close(new.time_basis(new.gaussians.motion_mix,.4),a)
        assert new.gaussians.thermal_dc is None
    result=dict(device="cpu",rank=g.rank,knots=len(model.time_basis.curves),
                native_clone_parent=1,native_split_parent=2,pruned_low_opacity=3,
                sorted_rows_verified=len(order),additional_prune_verified=True,
                inherited_mixtures_and_adam_moments_verified=True,quaternion_product_max_error=float((obtained-expected).abs().max()),
                clock_interpolation_and_gradients_verified=True,training_and_inference_native_inputs_equal=True,
                standard_checkpoint_round_trip=True)
    print(json.dumps(result))
    (Path(__file__).parent/"unit.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
