"""CPU audit of the unmodified TemporalCapacity method against FP32 CUDA gate arithmetic."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

for variable in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[variable]="1"
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
DLL=os.add_dll_directory(str(Path(sys.prefix)/"Library/bin"))
os.environ["PATH"]=str(Path(sys.prefix)/"Library/bin")+os.pathsep+os.environ["PATH"]
import numpy as np
import torch
sys.path.insert(0,str(ROOT/"deployment"))
from gaussian_cpu_geometry import _read_arrays
from generalization_faster import Run, digest, save, read

METHOD=ROOT/"src/Methods/FasterGS4D"
RANGE=(0.,807/808)


def load_functions(path,names,namespace):
    tree=ast.parse(path.read_bytes())
    funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in funcs} == set(names)
    exec(compile(ast.Module(body=funcs,type_ignores=[]),str(path),"exec"),namespace)


def current_method():
    module=ModuleType("Methods.FasterGS4D.utils")
    module.torch=torch
    load_functions(METHOD/"utils.py",["build_4d_rotation","quaternion_to_left_isoclinic","quaternion_to_right_isoclinic"],vars(module))
    sys.modules[module.__name__]=module
    spec=importlib.util.spec_from_file_location("audited_time_capacity",METHOD/"TemporalCapacity.py")
    exported=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exported)
    return exported


def actual_prune():
    namespace={"torch":torch}
    load_functions(ROOT/"src/Optim/adam_utils.py",["prune_param_groups"],namespace)
    tree=ast.parse((METHOD/"Model.py").read_bytes())
    owner,=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="Gaussians"]
    prune,=[n for n in owner.body if isinstance(n,ast.FunctionDef) and n.name=="prune"]
    exec(compile(ast.Module(body=[prune],type_ignores=[]),str(METHOD/"Model.py"),"exec"),namespace)
    return namespace["prune"]


def pack(mu,log_xyz,log_t,left,right,info):
    return SimpleNamespace(temporal_means=torch.tensor(mu,dtype=torch.float32).reshape(-1,1),
        raw_spatial_scales=torch.tensor(log_xyz,dtype=torch.float32),
        raw_temporal_scales=torch.tensor(log_t,dtype=torch.float32).reshape(-1,1),
        raw_left_isoclinic_rotations=torch.tensor(left,dtype=torch.float32),
        raw_right_isoclinic_rotations=torch.tensor(right,dtype=torch.float32),
        densification_info=torch.tensor(info,dtype=torch.float32))


def native_variance(g):
    # Direct expansion of the fourth row from kernels_forward.cuh; independent of build_4d_rotation.
    l,r=(q.numpy() for q in (g.raw_left_isoclinic_rotations,g.raw_right_isoclinic_rotations))
    l2,r2=(np.sum(q*q,axis=1) for q in (l,r))
    valid=(l2>=np.float32(1e-8)) & (r2>=np.float32(1e-8))
    a,b,c,d=(l/np.sqrt(np.where(l2>0,l2,1))[:,None]).T
    p,q,r,s=(r/np.sqrt(np.where(r2>0,r2,1))[:,None]).T
    row=np.column_stack((a*s+b*r-c*q+d*p,a*r-b*s-c*p-d*q,-a*q+b*p-c*s-d*r,a*p+b*q+c*r-d*s))
    scales=np.column_stack((g.raw_spatial_scales.numpy(),g.raw_temporal_scales.numpy()))
    variance=np.exp(np.float32(2.)*scales)
    return np.sum((row*variance)*row,axis=1),valid


def margins(g):
    var,valid=native_variance(g)
    mu=g.temporal_means.numpy().ravel()
    closest=np.clip(mu,*RANGE)
    delta=closest-mu
    marginal=np.where(valid,np.exp(np.float32(-.5)*delta*delta/np.where(valid,var,np.float32(1.))),0.)
    return var,valid,marginal


def fixture(method):
    k=np.sqrt(2*np.log(20.))
    names=["inside","left_border","right_border","exact_gate","near_gate","safely_out",
           "recent_visible","rotated_wide","rotated_narrow","invalid_quaternion","furthest","candidate","right_out"]
    n=len(names)
    mu=np.array([.5,0,RANGE[1],-.1*k,-.1*k*(1+1e-5),-.1*k*1.01,-4.,-.4,-.4,-.8,-10.,.2,1.5])
    scale=np.full((n,4),.1)
    scale[7]=(.4,.1,.1,.01)
    scale[8]=(.01,.1,.1,.4)
    lr=np.tile([1.,0.,0.,0.],(n,1))
    lr[7:9]=[2**-.5,0.,0.,2**-.5]
    lr[9]=0.
    info=np.zeros((2,n)); info[0,[6,11]]=1;info[1,11]=.002
    g=pack(mu,np.log(scale[:,:3]),np.log(scale[:,3]),lr,lr,info)
    expected=[5,8,10,12]
    got=method.unreachable_indices(g,RANGE,n).tolist()
    assert got==expected and method.unreachable_indices(g,RANGE,1).tolist()==[10]
    assert method.unreachable_indices(g,RANGE,0).numel()==0
    var,valid,marginal=margins(g)
    assert np.all(marginal[got]<.05) and marginal[7]>.05 and marginal[8]<.05
    torch.testing.assert_close(torch.tensor(var[[7,8]]),torch.tensor([.4**2,.01**2]),atol=1e-7,rtol=1e-5)
    class NativeRows:
        prune=actual_prune()
        densification_info=property(lambda self:self._densification_info)
        temporal_means=property(lambda self:self._temporal_means)
        raw_spatial_scales=property(lambda self:self._spatial_scales)
        raw_temporal_scales=property(lambda self:self._temporal_scales)
        raw_left_isoclinic_rotations=property(lambda self:self._left_isoclinic_rotations)
        raw_right_isoclinic_rotations=property(lambda self:self._right_isoclinic_rotations)
    obj=NativeRows()
    supplied={"temporal_means":g.temporal_means,"spatial_scales":g.raw_spatial_scales,
              "temporal_scales":g.raw_temporal_scales,"left_isoclinic_rotations":g.raw_left_isoclinic_rotations,
              "right_isoclinic_rotations":g.raw_right_isoclinic_rotations}
    groups=[]
    for k in ("spatial_means","temporal_means","sh_coefficients_0","sh_coefficients_rest","thermal_dc","spatial_scales",
              "temporal_scales","left_isoclinic_rotations","right_isoclinic_rotations","opacities"):
        vals=supplied.get(k,torch.arange(n,dtype=torch.float32).reshape(-1,1))
        param=torch.nn.Parameter(vals.clone());setattr(obj,k if k=="thermal_dc" else "_"+k,param)
        groups.append(dict(name=k,params=[param]))
    obj.optimizer=torch.optim.Adam(groups)
    for group in groups:
        param=group["params"][0]
        obj.optimizer.state[param]=dict(exp_avg=param.detach().clone()+3,exp_avg_sq=param.detach().square()+5,step=torch.tensor(2.))
    obj._densification_info=g.densification_info.clone(); obj._capacity_scores=torch.arange(n).reshape(-1,1)
    assert method.recycle_for_candidates(obj,n+2,.0002,RANGE)==0
    assert method.recycle_for_candidates(obj,n,.0002,RANGE)==1
    expected_keep=torch.arange(n)!=10
    assert torch.equal(obj._capacity_scores.flatten(),torch.where(expected_keep)[0]) and torch.equal(obj.densification_info,g.densification_info[:,expected_keep])
    for group in obj.optimizer.param_groups:
        param=group["params"][0];state=obj.optimizer.state[param]
        assert param.shape[0]==n-1 and torch.equal(state["exp_avg"],param+3) and torch.equal(state["exp_avg_sq"],param.square()+5)
    many=70001
    multi=pack(-np.arange(1,many+1),np.full((many,3),-2.),np.full(many,-2.),
               np.tile([1.,0.,0.,0.],(many,1)),np.tile([1.,0.,0.,0.],(many,1)),np.zeros((2,many)))
    assert sorted(method.unreachable_indices(multi,RANGE,3).tolist())==[many-3,many-2,many-1]
    return dict(removed=[names[i] for i in got],raw_vs_rotated_case_variances=var[[7,8]].tolist(),
                boundary_native_marginal=marginal[[3,4]].tolist(),known_visible_removed=0,
                only_one_slot_released_when_needed=True,multichunk_top3_ids=[many-3,many-2,many-1],
                adam_and_10_parameter_groups_aligned=True)


def snapshot(method,path,expected_sha,times):
    arrays,_=_read_arrays(path,expected_sha)
    n=len(arrays["means_t"]);rng=np.random.default_rng(20261124)
    n_sample=min(70000,n); indices=np.sort(rng.choice(n,n_sample,replace=False))
    def create(ids):
        return pack(arrays["means_t"][ids],arrays["log_xyz"][ids],arrays["log_t"][ids],arrays["left"][ids],arrays["right"][ids],np.zeros((2,len(ids))))
    g=create(indices)
    ids=method.unreachable_indices(g,RANGE,len(indices)).numpy()
    var,valid,marginal_max=margins(g);alpha=1/(1+np.exp(-arrays["logit"][indices,0].astype(np.float64)))
    assert len(ids)>0 and valid[ids].all() and marginal_max[ids].max()<.05
    active_any=np.zeros(len(indices),bool)
    for t in times:
        delta=np.float32(t)-g.temporal_means.numpy().ravel()
        m=np.exp(np.float32(-.5)*delta*delta/var)
        active_any |= valid & (m>=np.float32(.05)) & (alpha>=1/255) & (alpha*m>=1/255)
    assert not active_any[ids].any()
    # Mark a fixed set of otherwise truly unreachable real IDs as recently seen to exercise the additional guard.
    g.densification_info[0,ids[::3]]=1
    guarded=method.unreachable_indices(g,RANGE,len(indices)).numpy()
    assert np.array_equal(np.sort(guarded),np.setdiff1d(ids,ids[::3]))
    # Evaluate the unmodified code in chunks over the full population. Without an observation history
    # these are eligible-by-geometry counts, not a prediction of actual recycled slots during training.
    full=0
    for start in range(0,n,131072):
        z=create(np.arange(start,min(n,start+131072)))
        full+=method.unreachable_indices(z,RANGE,len(z.temporal_means)).numel()
    return dict(checkpoint=str(path),checkpoint_sha256=expected_sha,gaussians=n,geometric_upper_bound_all_rows_unseen=full,
                sample_size=n_sample,sample_reclaimable=len(ids),sample_native_temporally_active_any=int(active_any.sum()),
                native_all_808_temporal_gate_violations=int(active_any[ids].sum()),maximum_native_marginal_among_removed=float(marginal_max[ids].max()),
                synthetic_history_protected=len(ids[::3]),sample_after_history_guard=len(guarded))


if __name__=="__main__":
    torch.set_num_threads(2)
    method=current_method()
    nominal=Run("PourHotWater");record=nominal.verify_stage("train")
    model=Path(record["source_model"]);times=np.array([f["timestamp"] for f in nominal.split()["train"]],np.float32)
    assert np.allclose(times,np.arange(808)/808)
    files={"10k":model.with_name("0010000.pt"),"20k":model.with_name("0020000.pt"),"30k":nominal.base}
    result=dict(source_sha256=digest(METHOD/"TemporalCapacity.py"),utils_sha256=digest(METHOD/"utils.py"),
                synthetic=fixture(method),snapshots={})
    for tag,p in files.items():
        result["snapshots"][tag]=snapshot(method,p,record["checkpoint_sha256"] if tag=="30k" else digest(p),times)
    save(HERE/"result.json",result)
    print([(tag,j["geometric_upper_bound_all_rows_unseen"],j["sample_reclaimable"],j["native_all_808_temporal_gate_violations"]) for tag,j in result["snapshots"].items()])
