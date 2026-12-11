"""Replay five-model unit conversions, source identities, aggregates and paired draws without neural inference."""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import sys

for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"

HERE=Path(__file__).resolve().parent
REPORT=HERE.parent
ROOT=REPORT.parents[1]
ALIGNED=ROOT.parent/"FasterGS4D_DTG_Aligned"
DTG=ROOT.parent/"DTG"
sys.path.insert(0,str(ROOT/"deployment"))
import evaluate_temporal_anchor_filter as score
import numpy as np
from PIL import Image

REGION="dark_thermal_structure"
PROTO=ROOT/"reports/NATIVE_RGB_POLISH_PROTOCOL_zh.md"
MAP={"native_rgb":"rgb","native_ir":"ir","dtg":"DTG"}
HIST={"PSNR":"PSNR","SSIM":"SSIM","vgg":"LPIPS_VGG","alex":"LPIPS_ALEX"}


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load(p):
    return json.loads(Path(p).read_bytes())


def save(name,record):
    record.update(audit_code_sha256=sha(__file__),protocol_sha256=sha(PROTO))
    encoded=json.dumps(record,indent=2,allow_nan=False)+"\n"
    p=HERE/name
    if p.exists() and load(p)!=record:
        raise ValueError(f"An audit with different provenance already exists: {p}")
    if not p.exists():
        p.write_text(encoded,encoding="utf8")


def rgb(raw):
    with Image.open(io.BytesIO(raw)) as im:
        assert im.size==(320,240) and im.mode in ("RGB","RGBA")
        return np.asarray(im.convert("RGB"),dtype=np.uint8)


def labels(split):
    return ("matched_ir","pure_rgb","native_ir","native_rgb","dtg" if split=="official" else "val_uniform")


def source(path,mapping):
    raw=Path(path).read_bytes()
    mapping[str(Path(path).resolve())]=hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def references(split,sources):
    data,folders={},{}
    if split=="official":
        old=source(ALIGNED/"deployment/comparison.json",sources)
        for k,role in MAP.items():
            model=Path(old[role]["model_path"])
            folder=model/"test/ours_30000/test_rgb"
            full=source(model/"per_view_rgb.json",sources)["ours_30000"]
            data[k]={m:np.array(list(full[field].values())) for m,field in HIST.items()}
            expected=[f"{i:05d}.png" for i in range(736)]
            assert all(list(v)==expected for v in full.values())
            rname={"native_ir":"ir01","native_rgb":"rgb","dtg":"dtg"}[k]
            roi=source(ROOT/f"reports/diagnosis/{rname}_fixed_regions_per_view.json",sources)
            assert list(roi)==expected
            data[k]["gradient_MAE"]=np.array([v["regions"][REGION]["gradient_MAE"] for v in roi.values()])
            folders[k]=folder/"renders"
    else:
        for g,role in (("native_ir","ir"),("native_rgb","rgb"),("val_uniform","uniform")):
            base=ROOT/"reports"/f"val_{role}_s{split[-1]}"
            rows=source(base/"metrics_per_view.json",sources)
            old=source(base/"metrics.json",sources)
            assert list(rows)==[f"{i:05d}.png" for i in range(92)] and old["frames"]==92
            data[g]={m:np.array([r["full"][field] for r in rows.values()]) for m,field in HIST.items()}
            data[g]["gradient_MAE"]=np.array([r["regions"][REGION]["gradient_MAE"] for r in rows.values()])
            folders[g]=Path(old["inputs"]["renders"])
    return data,folders


def legacy():
    sources={}
    means=source(ALIGNED/"deployment/comparison.json",sources)
    validation=source(ALIGNED/"deployment/data_validation.json",sources)
    pipeline=source(ALIGNED/"deployment/pipeline_status.json",sources)
    assert pipeline["state"]=="complete" and all(st["exit_code"]==0 for st in pipeline["stages"])
    records,folders=references("official",sources)
    direct=source(DTG/"output/hairdryer_dark_30k_s0/per_view_rgb.json",sources)["ours_30000"]
    assert all(np.array_equal(records["dtg"][k],list(direct[v].values())) for k,v in HIST.items())
    manifest=ALIGNED/"data/HairDryerDark/alignment.json"
    raw=source(manifest,sources)
    assert sha(manifest)==validation["manifest_sha256"] and validation["test_gt_equal_rgb"]==validation["test_gt_equal_thermal"]==736
    n=736
    identical=dict.fromkeys(folders,0)
    for i,v in enumerate(raw["test"]):
        gt=(manifest.parent/"rgb"/v["rgb"]).read_bytes()
        for k,folder in folders.items():
            actual=(folder.parent/"gt"/f"{i:05d}.png").read_bytes()
            if actual!=gt:
                assert np.array_equal(rgb(actual),rgb(gt))
            identical[k]+=int(actual==gt)
    results={}
    for k,role in MAP.items():
        official=means[role]["rgb"]
        sums=source(Path(means[role]["model_path"])/"results_rgb.json",sources)["ours_30000"]
        assert sums==official
        results[k]={}
        for m,f in HIST.items():
            estimate=float(records[k][m].mean(dtype=np.float32))
            delta=estimate-official[f]
            assert abs(delta)<1e-5
            results[k][m]=dict(original=official[f],recomputed=estimate,delta=delta)
    for p in (DTG/"metrics.py",DTG/"utils/loss_utils.py",DTG/"utils/image_utils.py",
              ALIGNED/"deployment/compare.py",score.METRIC_SOURCE,ROOT/"deployment/cpu_lpips_opencv.py"):
        sources[str(p)]=sha(p)
    return dict(labels=MAP,n=736,dimensions=[320,240],original_rgb_results=results,source_sha256=sources,
                gt_byte_identical_to_official_manifest=identical,all_736_per_group_have_identical_decoded_gt=True,
                independent_dtg_original_per_view_matches_archived_copy=True)


def process(split,stage,sources):
    directory=REPORT/split/"process"/stage
    ex=source(directory/"exit.json",sources)
    initial=source(directory/"launch.json",sources)
    assert (ex["stage"],ex["split"],ex["actual_exit_code"])==(stage,split,0) and all(ex[k]==v for k,v in initial.items())
    assert ex["command"][-2:]==["--stage",stage] and sha(ex["command"][2])==ex["entrypoint_sha256"]
    assert all(sha(p)==v for p,v in ex["streams_sha256"].items())
    return dict(pid=ex["pid"],actual_exit_code=ex["actual_exit_code"],finished_utc=ex["finished_utc"])


def paired_stats(data,den,record,split):
    # Independent NumPy implementation with the archived Python RNG and linear-percentile definition.
    width=32 if split=="official" else 4
    groups=labels(split)
    denom=np.array(den,np.float64)
    n=len(denom)
    assert n==23*width
    rng=random.Random(20261114)
    draw=np.array([[rng.randrange(23) for j in range(23)] for i in range(2000)])
    block_count=denom.reshape(-1,width).sum(axis=1)[draw].sum(axis=1)
    assert np.all(block_count>0)
    rep,point={},{}
    for g in groups:
        arr=np.asarray(data[g],np.float64)
        rep[g]=arr.reshape(-1,width).sum(axis=1)[draw].sum(axis=1)/block_count
        point[g]=math.fsum(arr)/sum(den)
    pairs={(a+"_minus_"+b):(a,b) for a in groups for b in groups if a!=b}
    tab={}
    archived=record["contrasts"]
    assert len(archived)==11 and record["replicates"]==2000 and record["seed"]==20261114 and record["block_size"]==width
    found=set()
    interaction="matched_ir_minus_native_ir__minus__pure_rgb_minus_native_rgb"
    for k,z in archived.items():
        if k==interaction:
            direct=(point["matched_ir"]-point["native_ir"])-(point["pure_rgb"]-point["native_rgb"])
            samples=(rep["matched_ir"]-rep["native_ir"])-(rep["pure_rgb"]-rep["native_rgb"])
        else:
            a,b=pairs[k]
            found.add(frozenset((a,b)))
            direct=point[a]-point[b]
            samples=rep[a]-rep[b]
        ci=np.quantile(samples,[.025,.975],method="linear").tolist()
        assert z["valid_repetitions"]==2000 and z["blocks"]==23
        np.testing.assert_allclose([direct,*ci],[z["difference"],*z["ci95"]],rtol=0,atol=3e-12)
        tab[k]=dict(difference=direct,ci95=ci)
    assert len(found)==10 and interaction in tab
    return tab


def comparability(now,old):
    delta=np.array(now,np.float64)-np.array(old,np.float64)
    return dict(mean_signed=float(delta.mean()),max_absolute=float(abs(delta).max()),
                p95_absolute=float(np.quantile(abs(delta),.95)),frames=len(delta))


def quality(split):
    sources={}
    execution=process(split,"quality",sources)
    directory=REPORT/split/"quality"
    q=source(directory/"result.json",sources)
    inputs=source(directory/"inputs.json",sources)
    rows=source(directory/"per_view.json",sources)
    assert q["inputs_sha256"]==sha(directory/"inputs.json") and q["per_view_sha256"]==sha(directory/"per_view.json")
    assert q["status"]=="complete" and q["method"]=="native_rgb_polish" and q["split"]==split
    roles=labels(split)
    render_path=REPORT/split/"render/render.json"
    render=source(render_path,sources)
    sources_q=inputs["sources_sha256"]
    assert sources_q[str(render_path)]==sha(render_path) and not render["cpu_native_failed_indices"]
    manifest=Path(render["manifest"])
    alignment=source(manifest,sources)
    assert render["manifest_sha256"]==sha(manifest)==sources_q[str(manifest)] and (alignment["width"],alignment["height"])==(320,240)
    fold_full=load(ALIGNED/"data/HairDryerDark/alignment.json")
    n=736 if split=="official" else 92
    train_n=len(alignment["train"])
    assert (train_n,len(alignment["test"]))==((736,736) if split=="official" else (644,92))
    expected=[f"{i:05d}.png" for i in range(n)]
    assert list(rows)==expected and len(render["frames"])==n and all(set(r)==set(roles) for r in rows.values())
    keys=("PSNR","SSIM","gradient_MAE")
    data={k:{g:[] for g in roles} for k in keys}
    evalues={g:[] for g in roles}
    counts=[]
    historic,oldfolders=references(split,sources)
    folders={k:Path(v) for k,v in inputs["folders"].items()}
    assert all(folders[g].resolve()==v.resolve() for g,v in oldfolders.items())
    for arm in ("matched_ir","pure_rgb"):
        assert folders[arm].resolve()==(Path(render["pred_root"])/arm).resolve()
        fit=source(Path(render["fit_receipt"][arm]),sources)
        assert sha(render["fit_receipt"][arm])==render["fit_receipt_sha256"][arm]
        assert fit["optimization_rgb_order"]==[str((manifest.parent/"rgb"/r["rgb"]).resolve()) for r in alignment["train"]]
        assert fit["optimization_epochs"]==3 and fit["thermal_images_opened"]==0 and fit["rgb_view_visits"]==3*train_n
    observed={k:hashlib.sha256() for k in ("gt","thermal")}
    used_orig={}
    masks=score.reference_functions(score.METRIC_SOURCE.read_bytes())["region_masks"]
    for i,(name,v) in enumerate(zip(expected,alignment["test"],strict=True)):
        # Internal validation is withheld from official train; official test is the opposite camera at each timestamp.
        t=int(round(v["timestamp"]*736))
        basis=fold_full["test" if split=="official" else "train"][t]
        assert all(Path(v[b]).name==Path(basis[b]).name for b in ("rgb","thermal"))
        assert all(v[k]==basis[k] for k in ("timestamp","focal","c2w")) and (split=="official" or t%16 in (6,9))
        f=render["frames"][i]
        assert (f["index"],f["filename"],f["timestamp"],f["manifest_rgb_identity"])==(i,name,v["timestamp"],v["rgb"])
        images={}
        for g,p in folders.items():
            buf=(p/name).read_bytes(); d=hashlib.sha256(buf).hexdigest()
            assert d==inputs["png_sha256"][g][name]
            codes=rgb(buf); images[g]=codes.astype(np.float32)/255
            if g in ("matched_ir","pure_rgb"):
                assert f["png_sha256"][g]==d
            if g in ("native_ir","native_rgb"):
                assert f["native_audit"]["matched_ir" if g=="native_ir" else "pure_rgb"]["native_sha256"]==d
            if g in observed:
                band="rgb" if g=="gt" else "thermal"
                path=(manifest.parent/band/v[band]).resolve()
                raw=path.read_bytes(); used_orig[str(path)]=hashlib.sha256(raw).hexdigest()
                assert raw==buf or np.array_equal(rgb(raw),codes)
                observed[g].update(name.encode()); observed[g].update(images[g].tobytes())
        target=images["gt"]
        mask=masks(target,images["thermal"])[REGION]
        valid=(mask[:,1:]&mask[:,:-1],mask[1:]&mask[:-1])
        count=3*sum(int(m.sum()) for m in valid); counts.append(count)
        for g in roles:
            pred=images[g]; r=rows[name][g]
            residual=pred.astype(np.float64)-target.astype(np.float64)
            errors=float(sum(np.abs(np.diff(residual,axis=ax)[m]).sum() for ax,m in zip((1,0),valid)))
            re=r["regions"][REGION]
            assert (re["pixels"],re["gradient_samples"],re["gradient_abs_error_sum"])==(int(mask.sum()),count,errors)
            mse=np.square(np.ascontiguousarray((pred-target).transpose(2,0,1))).mean(dtype=np.float32)
            p=float(np.float32(20)*np.log10(np.float32(1)/np.sqrt(mse)))
            assert p==r["full"]["PSNR"]
            data["gradient_MAE"][g].append(errors)
            data["PSNR"][g].append(p); data["SSIM"][g].append(r["full"]["SSIM"])
            evalues[g].append(errors/count)
    assert used_orig==inputs["manifest_ground_truth_sha256"]
    assert all(v.hexdigest()==inputs[k+"_sha256"] for k,v in observed.items())
    summary={g:{} for g in roles}
    parity={}
    intervals={}
    for metric in keys:
        den=counts if metric=="gradient_MAE" else [1]*n
        intervals[metric]=paired_stats(data[metric],den,q["paired_time_blocks"][metric],split)
        for g in roles:
            s=q["table"][g]
            primary=metric=="gradient_MAE"
            mean=sum(data[metric][g])/sum(den) if primary else float(np.mean(data[metric][g],dtype=np.float32))
            assert mean==(s["regions"][REGION][metric] if primary else s["full"][metric])
            summary[g][metric]=mean
            if g in historic:
                parity.setdefault(g,{})[metric]=comparability(evalues[g] if primary else data[metric][g],historic[g][metric])
    target="official_local_goal_met"
    local=(summary["matched_ir"]["gradient_MAE"]<min(summary["native_ir"]["gradient_MAE"],summary["dtg"]["gradient_MAE"])) if split=="official" else None
    assert q["benchmark"][target]==local
    return dict(stage="quality",split=split,process=execution,views=n,tested_groups=list(roles),training_views=train_n,
                resolution=[320,240],total_scalar_gradient_samples=sum(counts),audited_prediction_pngs=n*5,
                verified_original_gt_pngs=len(used_orig),source_sha256=sources,decoded_rgb_sha256=inputs["gt_sha256"],
                decoded_thermal_sha256=inputs["thermal_sha256"],table=summary,paired=intervals,legacy_baseline_parity=parity,
                official_local_goal_met=local,selected=inputs["folders"])


def lpips(split):
    sources={}
    execution=process(split,"lpips",sources)
    qdir=REPORT/split/"quality"; pdir=REPORT/split/"lpips"
    q=source(qdir/"inputs.json",sources)
    result=source(pdir/"result.json",sources); spec=source(pdir/"sources.json",sources)
    cal=source(ROOT/"reports/lpips_opencv_single_frame_20261118/result.json",sources)
    assert result["status"]=="complete" and result["split"]==split and spec["method"]==result["method"]=="native_rgb_polish"
    assert spec["inputs_sha256"]==sha(qdir/"inputs.json") and spec["quality_sha256"]==sha(qdir/"result.json")
    assert result["sources_sha256"]==sha(pdir/"sources.json") and spec["weight_sha256"]==cal["expected_weight_sha256"]
    assert spec["backend_sha256"]==cal["script_sha256"]==sha(ROOT/"deployment/cpu_lpips_opencv.py")
    roles=labels(split); n=result["frames"]
    assert set(spec["labels"])==set(roles) and set(spec["nets"])=={"vgg","alex"} and n==(736 if split=="official" else 92)
    data={k:{g:[] for g in roles} for k in ("vgg","alex")}
    step=spec["chunk_size"]
    names=[f"{i:05d}.png" for i in range(n)]
    assert list(result["chunks_sha256"])==[f"frames_{i:03d}.json" for i in range(0,n,step)]
    for i,(filename,h) in enumerate(result["chunks_sha256"].items()):
        p=pdir/filename
        batch=source(p,sources)
        assert sources[str(p)]==h and batch["sources_sha256"]==result["sources_sha256"]
        assert list(batch["rows"])==names[i*step:(i+1)*step]
        for name,row in batch["rows"].items():
            assert row["gt_sha256"]==q["png_sha256"]["gt"][name] and set(row["groups"])==set(roles)
            for g,r in row["groups"].items():
                assert r["render_sha256"]==q["png_sha256"][g][name] and set(r["scores"])==set(data)
                for net in data:
                    assert np.isfinite(r["scores"][net])
                    data[net][g].append(r["scores"][net])
    historical,_=references(split,sources)
    res={g:{} for g in roles}
    parity={}; paired={}
    for net,per in data.items():
        paired[net]=paired_stats(per,[1]*n,result["paired_time_blocks"][net],split)
        for g,vals in per.items():
            res[g][net]=float(np.mean(vals,dtype=np.float32))
            assert res[g][net]==result["table"][g][net]
            if g in historical:
                parity.setdefault(g,{})[net]=comparability(vals,historical[g][net])
    return dict(stage="lpips",split=split,process=execution,views=n,group_network_scores=n*len(roles)*len(data),
                backends="OpenCV-DNN vs archived DTG/PyTorch",table=res,paired=paired,legacy_baseline_parity=parity,
                reused_chunk_files=len(result["chunks_sha256"]),source_sha256=sources)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("legacy","quality","lpips"),required=True)
    parser.add_argument("--split",choices=("seed0","seed1","official"))
    a=parser.parse_args()
    if a.stage=="legacy":
        save("legacy.json",legacy())
    else:
        if a.split is None:
            parser.error("a split is required")
        save(a.split+"_"+a.stage+".json",{"quality":quality,"lpips":lpips}[a.stage](a.split))
