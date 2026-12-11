"""Compare signed raster gradients with native backward, analytic cancellation and finite differences."""
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from run_density import HERE, KERNEL, save_locked


def torch_modules():
    # Match the training environment while leaving CPU fixtures independent of CUDA devices.
    dll = Path(sys.prefix)/"Library/bin"
    _handle = os.add_dll_directory(str(dll))
    os.environ["PATH"] = str(dll)+os.pathsep+os.environ["PATH"]
    import torch
    import operator_density
    return torch, operator_density, _handle


def cpu_check():
    torch,op,handle = torch_modules()
    torch.set_num_threads(1)
    g = SimpleNamespace(spatial_means=torch.zeros(3,3), _densification_info=torch.zeros(5,3))
    batch = op.make_batch(g)
    vectors = [torch.tensor([[1.,0.],[.1,0.],[0.,0.]]), torch.tensor([[-1.,0.],[0.,.2],[0.,0.]]),
               torch.tensor([[1.,0.],[0.,0.],[0.,0.]]), torch.tensor([[-1.,0.],[0.,0.],[0.,0.]])]
    for index, v in enumerate(vectors):
        batch[0].add_(v)
        batch[1].add_(torch.tensor([[0.,0.],[0.,0.],[0.,.5]]))
        batch[2].add_(torch.tensor([1,int(index<2),int(index==3)],dtype=torch.uint8))
    op.finish_batch(g,batch,9900)
    assert g.dtg_last_visibility_histogram == [0,1,1,0,1]
    torch.testing.assert_close(g._densification_info[1],torch.tensor([0.,5**.5*.1,2.]))
    assert g._densification_info[2:].eq(0).all()
    g._densification_info.zero_()
    op.finish_batch(g,batch,10000)
    g.densification_info = g._densification_info
    op.select_scores(g,10000)
    torch.testing.assert_close(g._densification_info[1],torch.tensor([0.,5**.5*.1,2.]))
    # The signs cancel for primitive 0 although four separate per-view norms sum to four.
    assert sum(v[0].norm().item() for v in vectors)==4 and g._densification_info[1,0].item()==0
    with op.Mean2DAllocation(3) as capture:
        scratch=torch.zeros((3,2))
        scratch[1,0]=-.75
    assert capture.tensor.data_ptr()==scratch.data_ptr() and capture.tensor[1,0].item()==-.75
    save_locked(HERE/"cpu_check.json",dict(view_magnitude_sum=4.,signed_four_view_norm=0.,
                views_per_point_histogram=g.dtg_last_visibility_histogram,shared_scores=g._densification_info[1].tolist()))


def gpu_check():
    torch,op,handle = torch_modules()
    source = KERNEL/"torch_bindings/rasterization.py"
    spec=importlib.util.spec_from_file_location("density_probe_raster",source)
    raster=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(raster)
    # Two well-separated Gaussians, no temporal displacement, known focal length and covariance.
    device="cuda"
    def param(data):
        return torch.as_tensor(data,dtype=torch.float32,device=device).requires_grad_()
    means=param([[0.,0.,2.],[.9,.55,2.5]])
    args=[means,param([[.5],[.5]]),param([[-2.1,-2.2,-2.5]]*2),param([[0.],[0.]]),
          param([[1.,0.,0.,0.]]*2),param([[1.,0.,0.,0.]]*2),param([[2.],[1.]]),
          param([[[.8,.6,.9]],[[.1,.15,.2]]]),param([[[0.,0.,0.]]*15]*2)]
    w,h=64,48
    cx,cy=(w-1)/2,(h-1)/2
    def render(x=0.,y=0.):
        setting=raster.RasterizerSettings(torch.eye(4,device=device)[:3].contiguous(),torch.zeros(3,device=device),
            torch.zeros(3,device=device),1,w,h,48.,48.,cx+x,cy+y,.2,100.,.5)
        return raster.diff_rasterize(*args,torch.zeros((2,2),device=device),setting)
    image=render()
    assert image.shape==(3,h,w)
    gradient=torch.zeros_like(image)
    yy,xx=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing="ij")
    gradient[0]=((xx-cx)*.7+(yy-cy)*.4)*((xx-cx).abs()<3)*((yy-cy).abs()<3)
    xy,visible,observed_grads=op.native_plane(image,gradient,check=True)
    native_grads=torch.autograd.grad(image,args,grad_outputs=gradient,retain_graph=True)
    deltas=[]
    for before,after in zip(native_grads,observed_grads,strict=True):
        torch.testing.assert_close(before,after,rtol=1e-4,atol=2e-7)
        deltas.append((before-after).abs().max().item())
    duplicate=render()
    torch.testing.assert_close(image,duplicate,rtol=0,atol=0)
    four=[op.native_plane(image,sign*gradient)[0] for sign in (1.,-1.,1.,-1.)]
    cancel=sum(four).norm(dim=1)
    assert xy[0].norm().item()>1 and float(cancel.max()) < 1e-4*float(xy.norm(dim=1).max())
    fd=[]
    with torch.no_grad():
        for axis in (0,1):
            plus=[0.,0.]; minus=[0.,0.]
            plus[axis]=.05; minus[axis]=-.05
            fd.append((((render(*plus)-render(*minus))*gradient).sum()/.1*(w,h)[axis]*.5).item())
    analytic=xy.sum(dim=0)
    torch.testing.assert_close(analytic,torch.tensor(fd,device=device),rtol=.007,atol=.003)
    def two_modalities(overlap):
        # Old and sequential schedules have the same density gradients and same parameter adjoints.
        rgb=render()
        thermal=render(.2,-.1) if overlap else None
        rgb_xy=op.native_plane(rgb, gradient)[0]
        rgb_grad=torch.autograd.grad(rgb,args,grad_outputs=.03*gradient)
        if thermal is None:
            thermal=render(.2,-.1)
        thermal_xy=op.native_plane(thermal,-.11*gradient)[0]
        if overlap:
            thermal=render(.2,-.1)
        thermal_grad=torch.autograd.grad(thermal,args,grad_outputs=.12*gradient)
        return (rgb_xy,thermal_xy,*[a+b for a,b in zip(rgb_grad,thermal_grad)])
    overlap,sequential=two_modalities(True),two_modalities(False)
    scheduling_deltas=[]
    for a,b in zip(overlap,sequential,strict=True):
        torch.testing.assert_close(a,b,rtol=1e-4,atol=2e-7)
        scheduling_deltas.append(float((a-b).abs().max()))
    return dict(native_pixel_max_difference=float((image-duplicate).abs().max()),signed_ndc_xy=xy.tolist(),
                center_shift_finite_difference_ndc=fd,visible=visible.tolist(),nine_parameter_gradient_max_abs=deltas,
                sequential_vs_overlapping_density_and_parameter_max_abs=scheduling_deltas,
                four_signed_view_norm=cancel.tolist(),four_view_sum_of_norms=sum(v.norm(dim=1) for v in four).tolist())


if __name__=="__main__":
    cpu_check()
