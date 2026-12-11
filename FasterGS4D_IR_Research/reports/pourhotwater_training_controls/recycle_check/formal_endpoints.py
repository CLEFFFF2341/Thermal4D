"""Audit temporal support of the four final, unrefined production checkpoints on CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STUDY = HERE.parent
sys.path.insert(0, str(ROOT / "deployment"))
from gaussian_cpu_geometry import load_model, temporal_gate, MIN_ALPHA, MIN_MARGINAL
from generalization_faster import Run, read, digest, save

ARMS = ("final_seed0", "production_base0", "final_seed1", "production_base1")
OUTPUT = HERE / "formal_endpoints.json"


def sources(arm):
    reg = read(STUDY/arm/"registration.json")
    mapping = reg["sources_sha256"].copy()
    assert mapping.pop(reg["config_path"]) == reg["config_sha256"]
    return reg, mapping


def count(mask):
    return dict(count=int(np.count_nonzero(mask)), fraction=float(np.mean(mask)))


def measure(arm, train_times, indices):
    report = STUDY / arm
    prereg, mapping = sources(arm)
    assert all(mapping == sources(a)[1] for a in ARMS)
    tr, standard = [read(report/f) for f in ("train.json","standard_run.json")]
    cfg = yaml.safe_load((report/"ir.yaml").read_bytes())
    assert (tr["iterations"], tr["train_frames"], tr["test_frames"], tr["thermal_weight"]) == (30000,808,808,.1)
    assert tr["status"]=="complete" and tr["training_entrypoint"]=="deployment/run.py"
    assert tr["registration_sha256"]==digest(report/"registration.json") and tr["standard_run_sha256"]==digest(report/"standard_run.json")
    assert tr["seed"]==prereg["seed"]==int(arm[-1]) and tr["manifest_sha256"]==digest(Run("PourHotWater").manifest)
    assert tr["config_sha256"]==digest(report/"ir.yaml")==prereg["config_sha256"] and standard["config_unchanged"] and not standard["sources_changed_during_run"]
    enabled = cfg["TRAINING"]["DENSIFICATION_RECYCLE_INACTIVE_TIME"]
    assert enabled == arm.startswith("final_seed")
    ex=read(report/"process/train/exit.json")
    assert ex["actual_exit_code"]==0
    path=Path(tr["checkpoint"])
    assert path.resolve()==(ROOT/"artifacts/pourhotwater_training_controls"/arm/"final.pt").resolve()
    assert tr["checkpoint_sha256"]==standard["checkpoint"]["sha256"]
    model=load_model(path,tr["checkpoint_sha256"]); n=len(model["means_t"])
    assert n==tr["point_count"]==standard["gaussians"]
    mu,var,alpha,valid=(model[k] for k in ("means_t","temporal_variance","opacity","valid"))
    # Exact maximum of the marginal over the discrete time set is attained at a nearest timestamp.
    above=np.searchsorted(train_times,mu)
    lower=train_times[np.clip(above-1,0,len(train_times)-1)]
    upper=train_times[np.clip(above,0,len(train_times)-1)]
    nearest=np.where(np.abs(upper-mu)<np.abs(lower-mu),upper,lower)
    inverse=np.reciprocal(var)
    with np.errstate(under="ignore"):
        delta=nearest-mu
        peak=np.exp(-np.float32(.5)*delta*delta*inverse)
    weight=peak>=MIN_MARGINAL
    effective=alpha*peak>=MIN_ALPHA
    full=valid & (alpha>=MIN_ALPHA) & weight & effective
    # Reuse the original scalar-time native gate for all 32 reported counts and for a
    # direct exhaustive union across the 808 timestamps on a fixed random cross-check sample.
    active_counts=[]
    for i in indices:
        active,_=temporal_gate(model,train_times[i])
        assert not np.any(active & ~full)
        active_counts.append(int(np.count_nonzero(active)))
    ids=np.random.default_rng(20261124).choice(n, min(16384,n), replace=False)
    subset={k:model[k][ids] for k in ("means_t","temporal_variance","opacity","valid")}
    ever=np.zeros(len(ids),bool); ever_weight=ever.copy(); ever_effective=ever.copy()
    for t in train_times:
        native,a=temporal_gate(subset,t)
        d=t-subset["means_t"]
        with np.errstate(under="ignore"):
            w=np.exp(-np.float32(.5)*d*d*np.reciprocal(subset["temporal_variance"]))
        ever_weight |= w>=MIN_MARGINAL
        ever_effective |= a>=MIN_ALPHA
        ever |= native
    assert np.array_equal(ever,full[ids]) and np.array_equal(ever_weight,weight[ids]) and np.array_equal(ever_effective,effective[ids])
    return dict(seed=tr["seed"],recycle_enabled=enabled,gaussians=n,checkpoint_sha256=tr["checkpoint_sha256"],
                train_receipt_sha256=digest(report/"train.json"),invalid_quaternions=int((~valid).sum()),
                never_marginal_ge_0p05=count(~weight),never_effective_alpha_ge_1_over_255=count(~effective),
                never_full_native_temporal_gate=count(~full),passes_marginal_but_never_full_gate=count(weight & ~full),
                active_full_native_by_sample=active_counts,mean_active_full_native=float(np.mean(active_counts)),
                sample_808_exhaustive_crosscheck=len(ids),crosscheck_mismatches=0)


def main(arm):
    manifest=Run("PourHotWater").manifest
    split=read(manifest)
    times=np.array([v["timestamp"] for v in split["train"]],np.float32)
    assert np.all(np.diff(times)>0) and np.array_equal(times,np.array([v["timestamp"] for v in split["test"]],np.float32))
    old=ROOT/"reports/pourhotwater_diagnosis/temporal_support.json"
    indices=read(old)["PourHotWater"]["sampled_test_indices"]
    assert indices==np.linspace(1,806,32,dtype=int).tolist()
    mapping=sources(arm)[1]
    header=dict(scene="PourHotWater",train_times=len(times),sample_indices=indices,
                registered_source_map_sha256=hashlib.sha256(json.dumps(mapping,sort_keys=True).encode()).hexdigest(),
                script_sha256=digest(Path(__file__)),gate_sha256=digest(ROOT/"deployment/gaussian_cpu_geometry.py"),
                manifest_sha256=digest(manifest),previous_schedule_sha256=digest(old))
    result=read(OUTPUT) if OUTPUT.exists() else dict(**header,arms={})
    assert all(result[k]==v for k,v in header.items())
    row=measure(arm,times,indices)
    if arm in result["arms"]:
        assert row==result["arms"][arm]
    result["arms"][arm]=row
    save(OUTPUT,result)
    print(arm, [row[k] for k in ("gaussians","never_marginal_ge_0p05","never_effective_alpha_ge_1_over_255",
                                 "never_full_native_temporal_gate","mean_active_full_native")],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",choices=ARMS)
    main(parser.parse_args().arm)
