"""Independent re-aggregation and checkpoint/source audit, without model or LPIPS inference."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/"deployment"))
from evaluate_temporal_anchor_filter import METRIC_SOURCE, reference_functions

ARMS=("dtg","faster_refined")
ROI="dark_thermal_structure"


def sha(p):
    with Path(p).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def mean(vals):
    return float(np.mean(vals,dtype=np.float32))


def exit_ok(directory,pid=None):
    e=read(directory/"exit.json")
    assert e["actual_exit_code"]==0 and (pid is None or pid==e["pid"]),directory
    assert all(sha(p)==h for p,h in e["streams_sha256"].items())
    return e["pid"]


def compare_native(new,old,mean_new,mean_old):
    a,b=np.asarray(new),np.asarray(old)
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    # Native PyTorch reduces values on the GPU; different finite reduction orders can differ.
    np.testing.assert_allclose(mean(b),mean_old,rtol=0,atol=1e-5)
    assert mean(a)==mean_new
    return dict(max_per_view_abs=float(np.max(np.abs(a-b))),mean_per_view_abs=float(np.mean(np.abs(a-b))),
                cpu_minus_native_mean=mean_new-mean_old)


def recovery_chain(cfg):
    """Follow each restored prefix back to the actual original run."""
    model = Path(cfg["model"])
    restored = []
    while "recovery" in cfg:
        step = cfg["recovery"]["step"]
        snapshot = model / f"chkpnt{step}.pth"
        sidecar = model / f"chkpnt{step}.rng.pt"
        previous = Path(cfg["recovery"]["source_attempt"])
        source_hashes = cfg["recovery"]["sources_sha256"]
        for path in (snapshot, sidecar, previous / "protocol.json", previous / "process/train/exit.json"):
            assert sha(path) == source_hashes[str(path)]
        observed = read(model / f"recovery_{step}.json")
        assert observed["model_sha256"] == source_hashes[str(snapshot)]
        assert observed["rng_sidecar_sha256"] == source_hashes[str(sidecar)]
        assert observed["native_checkpoint_fields_verified"] == 23 and observed["iteration"] == step
        assert set(observed["rng_states_verified"]) == {"python", "numpy", "torch_cpu", "torch_cuda"}
        assert observed["optimizer_groups"] > 0 and observed["optimizer_states"] > 0
        assert observed["elapsed_seconds"] > 0 and (not restored or step < restored[-1]["step"])
        exit_code = read(previous / "process/train/exit.json")["actual_exit_code"]
        loss_sha = None
        if exit_code == 0:
            loss_path = previous / "artifact_loss.json"
            loss = read(loss_path)
            assert loss["old_training_terminated_successfully"] and loss["original_artifacts_matched_at_training_exit"]
            assert loss["train_receipt_sha256"] == sha(previous / "train.json")
            assert loss["interruption_sha256"] == sha(previous / "interrupted_render_01/interruption.json")
            assert (loss["surviving_checkpoint_step"], loss["surviving_checkpoint_sha256"],
                    loss["surviving_rng_sha256"]) == (step, sha(snapshot), sha(sidecar))
            original = read(previous / "train.json")["model_sha256"]
            assert loss["corrupted_output"]
            for path, damaged in loss["corrupted_output"].items():
                assert original[path] == damaged["expected_sha256"] != damaged["observed_sha256"]
                assert sha(damaged["preserved_path"]) == damaged["observed_sha256"]
            loss_sha = sha(loss_path)
        restored.append(dict(step=step, checkpoint_sha256=source_hashes[str(snapshot)],
                        rng_sidecar_sha256=source_hashes[str(sidecar)],
                        native_reload_sha256=sha(model / f"recovery_{step}.json"),
                        restored_prefix_seconds=observed["elapsed_seconds"]))
        if loss_sha:
            restored[-1].update(source_process_exit=exit_code, source_artifact_loss_sha256=loss_sha)
        cfg = read(previous / "protocol.json")
        assert model == Path(cfg["model"])
    return restored


def native_final_receipt(scene,report):
    f=report/"faster"
    receipt=read(f/"refined_native.json")
    assert receipt["scene"]==scene and receipt["status"]=="complete"
    assert receipt["checkpoint_sha256"]==read(f/"refine.json")["checkpoint_sha256"]
    assert Path(receipt["pred_root"]).resolve()==(ROOT/"output/generalization_20261124"/scene/"faster_native_refined/renders").resolve()
    exit_ok(f/"process/refined_native",receipt["pid"])
    return receipt


def lineage(scene,report,nviews,native_final=False):
    d=report/"dtg"
    f=report/"faster"
    dt,dr,dm=(read(d/(s+".json")) for s in ("train","render","metrics"))
    for s,rec in (("train",dt),("render",dr),("metrics",dm)):
        exit_ok(d/"process"/s,rec["pid"])
        assert rec["protocol_sha256"]==sha(d/"protocol.json")
        assert rec["exit_sha256"]==sha(d/"process"/s/"exit.json")
    for p,h in dt["model_sha256"].items(): assert sha(p)==h
    for p,h in dm["official_score_sha256"].items(): assert sha(p)==h
    cfg=read(d/"protocol.json")
    assert cfg["views"]["val_ids"]==nviews==dr["frames"]
    assert "--iteration" in cfg["native_args"]["render"] and "30000" in cfg["native_args"]["render"]
    base,native,refine,render=(read(f/(s+".json")) for s in ("train","native","refine","render"))
    for s,x in (("train",base),("native",native),("refine",refine)):
        assert x["status"]=="complete" and x["scene"]==scene
        exit_ok(f/"process"/s,x["pid"])
    research_cpu_exit=read(f/"process/render/exit.json")
    assert research_cpu_exit["pid"]==render["pid"]
    assert all(sha(p)==h for p,h in research_cpu_exit["streams_sha256"].items())
    if not native_final:
        exit_ok(f/"process/render",render["pid"])
    assert base["iterations"]==30000 and base["seed"]==0 and base["thermal_weight"]==.1
    orig,final=Path(base["checkpoint"]),Path(refine["export"]["path"])
    assert sha(orig)==sha(base["source_model"])==base["checkpoint_sha256"]==native["checkpoint_sha256"]==refine["source_checkpoint_sha256"]
    assert sha(final)==refine["checkpoint_sha256"]==render["checkpoint_sha256"]
    assert base["initial_points_sha256"]==sha(Path(cfg["model"])/"input.ply")
    delta=final.parent.parent/"delta.npz"
    assert sha(delta)==refine["delta_sha256"] and refine["thermal_images_opened"]==0
    aligned=read(report/"data/alignment.json")
    data=ROOT/"data/generalization_20261124"/scene
    native_hashes=read(report/"data/aligned_png_sha256.json")
    expected={str(data/"rgb"/r["rgb"]):native_hashes["rgb/"+r["rgb"]] for r in aligned["train"]}
    assert refine["training_rgb_sha256"]==expected and len(expected)*3==refine["rgb_view_visits"]
    assert len(refine["epochs"])==refine["optimization_epochs"]==3
    with zipfile.ZipFile(orig) as a,zipfile.ZipFile(final) as b:
        assert a.namelist()==b.namelist()
        changed=[]
        for name in a.namelist():
            with a.open(name) as x,b.open(name) as y:
                if hashlib.file_digest(x,"sha256").digest()!=hashlib.file_digest(y,"sha256").digest():
                    changed.append(name)
        assert len(changed)==1,changed
        key,=changed
        assert key.endswith("/data/0"),key
        old=np.frombuffer(a.read(key),dtype="<f4").reshape(-1,3)
        new=np.frombuffer(b.read(key),dtype="<f4").reshape(-1,3)
        with np.load(delta,allow_pickle=False) as weights:
            assert weights.files==["delta_means"] and np.array_equal(new,np.add(old,weights["delta_means"],dtype=np.float32))
        assert hashlib.sha256(new.tobytes()).hexdigest()==refine["final_centers_sha256"]
    audit=[render["frames"][k]["base_audit"] for k in sorted(render["frames"])]
    assert len(audit)==nviews==len(native["png_sha256"])
    assert all(a["passed"]==(a["mean_code_difference"]<=.25 and a["fraction_over_two"]<=.001) for a in audit)
    assert all(a["native_sha256"]==native["png_sha256"][k] for a,k in zip(audit,sorted(render["frames"])))
    assert all(a["passed"] for a in audit)==render["native_parity_passed"]==(research_cpu_exit["actual_exit_code"]==0)
    archived_cpu=dict(failed_base_calibration_frames=sum(not a["passed"] for a in audit),
                      exit_code=research_cpu_exit["actual_exit_code"])
    formal={}
    if native_final:
        receipt=native_final_receipt(scene,report)
        assert receipt["checkpoint_sha256"]==sha(final) and sorted(receipt["png_sha256"])==sorted(render["frames"])
        formal=dict(native_final_test_frames=len(receipt["png_sha256"]),
                    native_final_render_sha256=sha(f/"refined_native.json"),
                    legacy_cpu_render=archived_cpu)
    return dict(dtg_model_sha256=dt["model_sha256"],dtg_restored_stages=recovery_chain(cfg),
                faster_base=sha(orig),faster_refined=sha(final),
                changed_checkpoint_member=key,moved_points=int(np.sum(np.any(new!=old,axis=1))),native_parity_frames=len(audit),
                native_calibration_worst_mean_code=max(a["mean_code_difference"] for a in audit),
                native_calibration_worst_fraction_above_two=max(a["fraction_over_two"] for a in audit),**formal)


def image(p,h):
    raw=p.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==h
    with Image.open(io.BytesIO(raw)) as im:
        assert im.size==(320,240)
        return np.asarray(im.convert("RGB"),np.float32)/255


def residual_scores(pred, gt, mx, my):
    residual = pred.astype(np.float64) - gt.astype(np.float64)
    dx = np.abs(residual[:, 1:] - residual[:, :-1])[mx].sum()
    dy = np.abs(residual[1:] - residual[:-1])[my].sum()
    mse = np.mean(np.ascontiguousarray((pred - gt).transpose(2, 0, 1)) ** 2, dtype=np.float32)
    psnr = float(np.float32(20) * np.log10(np.float32(1) / np.sqrt(mse)))
    return psnr, float(dx + dy)


def blurred(image):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(image, sigma=1.5, radius=5, axes=(0,1), mode="constant", cval=0.)


def independent_ssim(pred, gt, gt_mean, gt_variance):
    pred = pred.astype(np.float64)
    pred_mean = blurred(pred)
    numerator = ((2 * pred_mean * gt_mean + .01**2) *
                 (2 * (blurred(pred * gt) - pred_mean * gt_mean) + .03**2))
    denominator = ((pred_mean**2 + gt_mean**2 + .01**2) *
                   (blurred(pred**2) - pred_mean**2 + gt_variance + .03**2))
    return float(np.mean(numerator / denominator))


def verify_dtg_only(scene, report):
    dtg = report / "dtg"
    render = read(dtg / "render.json")
    exit_ok(dtg / "process/render", render["pid"])
    specification = read(dtg / "protocol.json")
    source = Path(specification["model"]) / "test/ours_30000"
    expected = read(report / "data/roi_coverage.json")["test_roi"]["all"]
    data = ROOT / "data/generalization_20261124" / scene
    aligned = read(data / "alignment.json")["test"]
    bound = read(report / "data/aligned_png_sha256.json")
    assert len(aligned) == render["frames"] == expected["frames"]
    funcs = reference_functions(METRIC_SOURCE.read_bytes())
    rows = {}
    for i, view in enumerate(aligned):
        name = f"{i:05d}.png"
        modalities = []
        for band in ("rgb", "thermal"):
            png = source / ("test_" + band) / "gt" / name
            gt = image(png, render["png_sha256"][band + "_gt"][name])
            rel = band + "/" + view[band]
            np.testing.assert_array_equal(gt, image(data / rel, bound[rel]))
            modalities.append(gt)
        gt, thermal = modalities
        pred = image(source / "test_rgb/renders" / name, render["png_sha256"]["rgb_renders"][name])
        mask = funcs["region_masks"](gt, thermal)[ROI]
        mx, my = mask[:, 1:] & mask[:, :-1], mask[1:] & mask[:-1]
        samples = 3 * int(mx.sum() + my.sum())
        psnr, error = residual_scores(pred, gt, mx, my)
        rows[name] = dict(psnr=psnr, error_sum=error, gradient_samples=samples, roi_pixels=int(mask.sum()))
    pixels = sum(r["roi_pixels"] for r in rows.values())
    samples = sum(r["gradient_samples"] for r in rows.values())
    assert pixels == expected["roi_pixels"] and samples == expected["gradient_samples"]
    avg_psnr = mean([r["psnr"] for r in rows.values()])
    error = sum(r["error_sum"] for r in rows.values())
    return dict(scene=scene, frames=len(rows), coverage=expected["roi_coverage"], roi_pixels=pixels,
                roi_gradient_samples=samples, official_render_sha256=sha(dtg / "render.json"),
                reaggregated=dict(psnr=avg_psnr, roi_gradient_mae=error / samples),
                per_view=rows)


def verify_faster_only(scene, report, native_final=False):
    from cameras import camera_scores
    directory, data = report / "faster", ROOT / "data/generalization_20261124" / scene
    stage = "refined_native" if native_final else "render"
    render, fit = (read(directory / f"{name}.json") for name in (stage,"refine"))
    if native_final:
        assert native_final_receipt(scene,report)==render
        predictions=render["png_sha256"]
    else:
        exit_ok(directory / "process/render", render["pid"])
        assert render["native_parity_passed"]
        predictions={n:r["sha256"] for n,r in render["frames"].items()}
    assert fit["checkpoint_sha256"] == render["checkpoint_sha256"]
    assert sha(fit["export"]["path"]) == render["checkpoint_sha256"]
    assert render["manifest_sha256"] == sha(data / "alignment.json")
    expected = read(report / "data/roi_coverage.json")["test_roi"]["all"]
    aligned, bound = read(data / "alignment.json")["test"], read(report / "data/aligned_png_sha256.json")
    names = [f"{i:05d}.png" for i in range(len(aligned))]
    assert sorted(predictions) == names and len(names) == expected["frames"]
    funcs = reference_functions(METRIC_SOURCE.read_bytes())
    rows = {}
    for name, row in zip(names,aligned,strict=True):
        gt, thermal = [image(data / band / row[band], bound[band + "/" + row[band]]) for band in ("rgb","thermal")]
        pred = image(Path(render["pred_root"]) / name, predictions[name])
        mask = funcs["region_masks"](gt, thermal)[ROI]
        mx, my = mask[:,1:] & mask[:,:-1], mask[1:] & mask[:-1]
        psnr, error = residual_scores(pred, gt, mx, my)
        rows[name] = dict(psnr=psnr, error_sum=error, gradient_samples=3*int(mx.sum()+my.sum()),
                          roi_pixels=int(mask.sum()))
    samples, pixels = (sum(r[k] for r in rows.values()) for k in ("gradient_samples","roi_pixels"))
    assert samples == expected["gradient_samples"] and pixels == expected["roi_pixels"]
    return dict(scene=scene, frames=len(rows), coverage=expected["roi_coverage"], roi_pixels=pixels,
                roi_gradient_samples=samples, render_sha256=sha(directory / f"{stage}.json"),
                aligned_png_sha256=sha(report / "data/aligned_png_sha256.json"),
                refined_checkpoint_sha256=render["checkpoint_sha256"],
                reaggregated=dict(psnr=mean([r["psnr"] for r in rows.values()]),
                                  roi_gradient_mae=sum(r["error_sum"] for r in rows.values())/samples),
                by_physical_camera_descriptive=camera_scores([r["rgb"] for r in aligned],list(rows.values())),
                per_view=rows)


def verify_quality(scene,report,native_final=False):
    from cameras import camera_scores
    qdir=(report/"native_evaluation" if native_final else report)/"quality"
    q,inp,frames=(read(qdir/p) for p in ("result.json","inputs.json","per_view.json"))
    assert sha(qdir/"inputs.json")==q["inputs_sha256"] and sha(qdir/"per_view.json")==q["per_view_sha256"]
    truth=read(report/"data/roi_coverage.json")
    qty=q["frames"]
    assert truth["test_roi"]["all"]["frames"]==qty
    assert q["scene"]==scene and set(q["table"])==set(ARMS)
    native=read(report/"dtg/per_view_rgb.json")["ours_30000"]
    agg_native=read(report/"dtg/results_rgb.json")["ours_30000"]
    tally=truth["test_roi"]["all"]
    funcs=reference_functions(METRIC_SOURCE.read_bytes())
    assert sha(METRIC_SOURCE)==truth["metric_source_sha256"]
    names=[f"{i:05d}.png" for i in range(qty)]
    assert list(frames)==names
    region_pixels=region_samples=0
    ps={g:[] for g in ARMS}; ss={g:[] for g in ARMS}; errors={g:[] for g in ARMS}
    direct_ssim={g:[] for g in ARMS}
    paths={k:Path(v) for k,v in inp["folders"].items()}
    if native_final:
        exit_ok(qdir.parent/"score_process/quality")
        receipt=native_final_receipt(scene,report)
        assert paths["faster_refined"]==Path(receipt["pred_root"]) and inp["png_sha256"]["faster_refined"]==receipt["png_sha256"]
    for n in names:
        pics={k:image(v/n,inp["png_sha256"][k][n]) for k,v in paths.items()}
        gt=pics["gt"]
        if native_final:
            gt64=gt.astype(np.float64)
            gt_mean=blurred(gt64)
            gt_variance=blurred(gt64**2)-gt_mean**2
        mask=funcs["region_masks"](gt,pics["thermal"])[ROI]
        # Account for the forward edge in each axis if and only if both endpoints lie in the mask.
        mx=mask[:,1:]&mask[:,:-1]; my=mask[1:]&mask[:-1]
        nsamples=3*int(mx.sum()+my.sum()); npixels=int(mask.sum())
        region_pixels+=npixels;region_samples+=nsamples
        for g in ARMS:
            given=frames[n][g]
            part=given["regions"][ROI]
            psnr,err=residual_scores(pics[g],gt,mx,my)
            assert given["full"]["PSNR"]==psnr
            if native_final:
                direct_ssim[g].append(independent_ssim(pics[g],gt64,gt_mean,gt_variance))
            assert nsamples==part["gradient_samples"] and npixels==part["pixels"]
            np.testing.assert_allclose(err,part["gradient_abs_error_sum"],rtol=1e-13,atol=1e-10)
            ps[g].append(psnr);ss[g].append(given["full"]["SSIM"]);errors[g].append(err)
    assert region_pixels==tally["roi_pixels"] and region_samples==tally["gradient_samples"]
    arms={}
    for g in ARMS:
        tab=q["table"][g];region=tab["regions"][ROI]
        assert mean(ps[g])==tab["full"]["PSNR"] and mean(ss[g])==tab["full"]["SSIM"]
        assert region["gradient_samples"]==region_samples and region["pixels"]==region_pixels and region["coverage"]==tally["roi_coverage"]
        grad=sum(errors[g])/region_samples
        np.testing.assert_allclose(grad,region["gradient_MAE"],rtol=1e-13,atol=0)
        arms[g]=dict(psnr=mean(ps[g]),ssim=mean(ss[g]),roi_gradient_mae=float(grad))
    independent_path = HERE / (scene + "_dtg_only.json")
    independent = read(independent_path)
    assert independent["reaggregated"] == {k:arms["dtg"][k] for k in ("psnr","roi_gradient_mae")}
    for i,name in enumerate(names):
        sample=independent["per_view"][name]
        assert sample["psnr"]==ps["dtg"][i] and sample["error_sum"]==errors["dtg"][i]
    single_candidate = {}
    if native_final:
        ssim_audit={}
        for arm in ARMS:
            differences=np.asarray(direct_ssim[arm])-ss[arm]
            # FP32 second-moment cancellation is amplified in regions of nearly constant brightness.
            np.testing.assert_allclose(differences,0.,rtol=0.,atol=2e-4)
            ssim_audit[arm]=dict(mean_ssim=float(np.mean(direct_ssim[arm])),
                                 max_per_view_absolute_difference=float(abs(differences).max()))
        single_candidate["independent_float64_ssim"]=ssim_audit
    if scene == "PourHotWater" or native_final:
        suffix="_native_faster_only.json" if native_final else "_faster_only.json"
        candidate_path = HERE / (scene + suffix)
        standalone = read(candidate_path)
        assert standalone["reaggregated"] == {k:arms["faster_refined"][k] for k in ("psnr","roi_gradient_mae")}
        for i, name in enumerate(names):
            previous = standalone["per_view"][name]
            assert previous["psnr"] == ps["faster_refined"][i] and previous["error_sum"] == errors["faster_refined"][i]
        single_candidate["independent_faster_sha256"] = sha(candidate_path)
    if native_final and scene=="Heatingtable":
        old_path=HERE/"Heatingtable_quality.json"
        old=read(old_path)
        assert old["reaggregated"]["dtg"]==arms["dtg"]
        old_rows=read(report/"quality/per_view.json")
        assert sorted(old_rows)==names
        old_arm=old["reaggregated"]["faster_refined"]
        delta={k:arms["faster_refined"][k]-old_arm[k] for k in old_arm}
        previous=[old_rows[n]["faster_refined"]["full"] for n in names]
        maxima={k:max(abs(old[k]-current) for old,current in zip(previous,new,strict=True))
                for k,new in (("PSNR",ps["faster_refined"]),("SSIM",ss["faster_refined"]))}
        region_deltas=[]
        for i,n in enumerate(names):
            part=old_rows[n]["faster_refined"]["regions"][ROI]
            if part["gradient_samples"]:
                region_deltas.append(abs(errors["faster_refined"][i]-part["gradient_abs_error_sum"])/part["gradient_samples"])
        maxima["roi_gradient_mae"]=max(region_deltas)
        single_candidate["native_minus_cpu_secondary"]=dict(quality_sha256=sha(old_path),metrics=delta,
                                                              max_per_view_abs=maxima)
    deltas={}
    for measure,values in (("PSNR",ps["dtg"]),("SSIM",ss["dtg"])):
        deltas[measure]=compare_native(values,[native[measure][k] for k in names],
                                       arms["dtg"][measure.lower()],agg_native[measure])
    identities=[row["rgb"] for row in read(report/"data/alignment.json")["test"]]
    by_camera={}
    for g in ARMS:
        scores=[dict(psnr=ps[g][i], error_sum=errors[g][i], gradient_samples=frames[name][g]["regions"][ROI]["gradient_samples"])
                for i,name in enumerate(names)]
        by_camera[g]=camera_scores(identities,scores)
        for camera, group in by_camera[g].items():
            assert group["gradient_samples"]==truth["test_roi"][camera]["gradient_samples"]
    return dict(scene=scene,frames=qty,roi_pixels=region_pixels,roi_gradient_samples=region_samples,
                coverage=tally["roi_coverage"],official_quality_sha256=sha(qdir/"result.json"),
                independent_dtg_sha256=sha(independent_path),
                reaggregated=arms,by_physical_camera_descriptive=by_camera,
                dtg_cpu_vs_original=deltas,checkpoint_audit=lineage(scene,report,qty,native_final),**single_candidate)


def verify_lpips(scene,report,native_final=False):
    scored=report/"native_evaluation" if native_final else report
    folder=scored/"lpips"; q=read(scored/"quality/result.json"); lp=read(folder/"result.json")
    assert q["frames"]==lp["frames"] and lp["quality_sha256"]==sha(scored/"quality/result.json")
    if native_final:
        exit_ok(scored/"score_process/lpips")
    native=read(report/"dtg/per_view_rgb.json")["ours_30000"]
    official=read(report/"dtg/results_rgb.json")["ours_30000"]
    rows={}
    for name,digest in lp["chunks_sha256"].items():
        p=folder/name
        assert sha(p)==digest
        part=read(p)
        assert part["quality_sha256"]==lp["quality_sha256"] and not (rows.keys()&part["rows"].keys())
        rows.update(part["rows"])
    names=[f"{i:05d}.png" for i in range(q["frames"])]
    assert list(rows)==names
    delta={}; tables={}
    for arm in ARMS:
        tables[arm]={}
        for net in ("vgg","alex"):
            measured=[rows[name][arm][net] for name in names]
            avg=mean(measured)
            assert avg==lp["table"][arm][net] and np.isfinite(avg)
            tables[arm][net]=avg
            if arm=="dtg":
                metric="LPIPS_"+net.upper()
                delta[net]=compare_native(measured,[native[metric][n] for n in names],avg,official[metric])
    return dict(scene=scene,frames=lp["frames"],reaggregated=tables,dtg_cpu_vs_original=delta,
                official_score_sha256=sha(folder/"result.json"),quality_sha256=lp["quality_sha256"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene",choices=("Heatingtable","PourHotWater"))
    methods={"dtg_only":verify_dtg_only,"faster_only":verify_faster_only,"quality":verify_quality,"lpips":verify_lpips,
             "native_faster_only":verify_faster_only,"native_quality":verify_quality,"native_lpips":verify_lpips}
    parser.add_argument("stage",choices=methods)
    args=parser.parse_args()
    folder=HERE.parent/args.scene
    kwargs={"native_final":True} if args.stage.startswith("native_") else {}
    result=methods[args.stage](args.scene,folder,**kwargs)
    out=HERE/(args.scene+"_"+args.stage+".json")
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(out, result["reaggregated"], flush=True)
