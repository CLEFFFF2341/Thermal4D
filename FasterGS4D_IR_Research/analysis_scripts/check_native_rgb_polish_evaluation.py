"""Measure five synthetic models, including a deliberately worse IR-refined arm, on both real LPIPS networks."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"deployment"))
import evaluate_native_rgb_polish as ev
from check_registered_ir_evaluation import png, rejected, write
from evaluate_native_rgb_polish import np, score, sha


def run(tmp):
    reports = tmp/"reports"
    run_dir = reports/"seed0"
    out = tmp/"predictions"
    n = 4
    labels = ev.groups("seed0")
    folders = {g:(out/g if g in ev.ARMS else tmp/g) for g in ("gt","thermal",*labels)}
    y,x = np.mgrid[:240,:320]
    gray = np.uint8(25+8*((x//9+y//7)%3))
    target = np.repeat(gray[...,None],3,axis=2).astype(np.int16)
    heat = np.uint8(np.repeat((((x//5)%2)*220)[...,None],3,axis=2))
    images = {"gt":target.astype(np.uint8),"thermal":heat}
    amplitudes = {"native_ir":4,"native_rgb":5,"matched_ir":12,"pure_rgb":2,"val_uniform":7}
    for g, amplitude in amplitudes.items():
        images[g] = np.uint8(target+amplitude*np.where((x+y)%2==1,1,-1)[...,None])
    hashes = {g:{} for g in folders}
    views,frames = [],[]
    for i in range(n):
        name = f"{i:05d}.png"
        for g,p in folders.items():
            hashes[g][name] = png(p/name,images[g])
        row = dict(rgb=str(folders["gt"]/name),thermal=str(folders["thermal"]/name),timestamp=i/736)
        views.append(row)
        audit = {a:dict(passed=True,mean_code_difference=0.,fraction_over_two=0.,max_code_difference=0,
                        native_sha256=hashes[ev.BASE[a]][name]) for a in ev.ARMS}
        frames.append(dict(index=i,filename=name,manifest_rgb_identity=row["rgb"],timestamp=row["timestamp"],
            native_audit=audit,png_sha256={a:hashes[a][name] for a in ev.ARMS},
            cpu_base_codes_sha256={a:score.digest(images[ev.BASE[a]].tobytes()) for a in ev.ARMS}))
    opt = []
    for t in (0,368):
        path = tmp/f"synthetic_training_{t}.png"
        png(path,images["gt"])
        opt.append({"rgb":str(path)})
    manifest = tmp/"alignment.json"
    write(manifest,dict(width=320,height=240,train=opt,test=views))
    deps = tmp/"dependency.txt"
    deps.write_text("test native CPU center refinement",encoding="utf8")
    deps_sha = {str(deps):sha(deps)}
    fits,fit_hash,weights,init,export = {},{},{},{},{}
    for arm in ev.ARMS:
        checkpoint = tmp/f"base_{arm}.pt"
        checkpoint.write_bytes(("start "+arm).encode())
        final = tmp/f"refined_{arm}.pt"
        final.write_bytes(("final "+arm).encode())
        init[arm] = dict(path=str(checkpoint),sha256=sha(checkpoint))
        export[arm] = dict(path=str(final),sha256=sha(final),base_sha256=sha(checkpoint))
        w = tmp/(arm+".npz")
        delta = np.zeros((4,3),np.float32)
        np.savez(w,delta_means=delta)
        delta_sha = score.digest(delta.tobytes())
        weights[arm] = sha(w)
        fit = dict(schema=ev.METHOD+".training.v1",status="complete",split="seed0",arm=arm,optimization_epochs=3,
            optimization_views=2,rgb_view_visits=6,thermal_images_opened=0,point_count=len(delta),manifest_path=str(manifest),
            manifest_sha256=sha(manifest),checkpoint_path=str(checkpoint),checkpoint_sha256=sha(checkpoint),
            weights_path=str(w),weights_sha256=sha(w),epochs=[dict(total_sha256=delta_sha)]*3,delta_means_sha256=delta_sha,
            source_sha256=deps_sha,protocol_sha256=sha(ev.PROTOCOL),optimization_rgb_order=[r["rgb"] for r in opt],
            training_rgb_sha256={r["rgb"]:sha(Path(r["rgb"])) for r in opt})
        f = run_dir/arm/"training.json"
        write(f,fit)
        fits[arm] = str(f)
        fit_hash[arm] = sha(f)
    render = dict(schema=ev.METHOD+".render.v1",status="complete",split="seed0",quality_claims_allowed=True,
        cpu_native_failed_indices={a:[] for a in ev.ARMS},manifest=str(manifest),manifest_sha256=sha(manifest),
        fit_receipt=fits,fit_receipt_sha256=fit_hash,weights_sha256=weights,checkpoints=init,candidate_checkpoints=export,
        native_render_roots={a:str(folders[ev.BASE[a]]) for a in ev.ARMS},pred_root=str(out),sources_sha256=deps_sha,frames=frames)
    render_path = run_dir/"render/render.json"
    write(render_path,render)
    refs_old = {"identity":"native_ir","val_rgb":"native_rgb","val_uniform":"val_uniform"}
    fn = score.reference_functions(score.METRIC_SOURCE.read_bytes())
    old_dirs = {g:folders[v] for g,v in refs_old.items()}
    gt_dirs = {k:folders[k] for k in ("gt","thermal")}
    baselines,_,_,_,decoded = ev.shared.evaluate_views(old_dirs,gt_dirs,{},manifest,views,fn)
    refs = {k:dict(**v,gt_sha256=decoded[0],thermal_sha256=decoded[1]) for k,v in baselines.items()}
    old = {k:dict(renders=v,**gt_dirs) for k,v in old_dirs.items()}
    get_init = lambda arm:(init[arm],folders[ev.BASE[arm]],manifest)
    with ExitStack() as stack:
        for p in (patch.object(ev,"ROOT",tmp), patch.object(ev,"REPORTS",reports),
            patch.object(ev.shared,"number_of_views",return_value=(2,n)),patch.object(score,"references",return_value=(refs,old)),
            patch.object(ev,"split_paths",return_value=get_init("matched_ir")),patch.object(ev,"rgb_paths",return_value=get_init("pure_rgb"))):
            stack.enter_context(p)
        render["frames"][0]["index"] = 1
        write(render_path,render)
        rejected(lambda:ev.predictions("seed0",out,{}))
        render["frames"][0]["index"] = 0
        render["checkpoints"] = {k:init["matched_ir"] for k in ev.ARMS}
        write(render_path,render)
        rejected(lambda:ev.predictions("seed0",out,{}))
        render["checkpoints"] = init
        write(render_path,render)
        ev.quality("seed0",out,run_dir/"quality")
        quality = json.loads((run_dir/"quality/result.json").read_bytes())
        assert quality["benchmark"]["comparisons"]["pure_rgb"]["ROI_gradient_MAE_difference"] > 0
        assert len(quality["paired_time_blocks"]["gradient_MAE"]["contrasts"]) == 11
        official = dict(quality["table"])
        official["dtg"] = official.pop("val_uniform")
        assert ev.benchmark("official",official)["official_local_goal_met"] is False
        for label in labels:
            assert set(quality["table"][label]["full"]) >= {"PSNR","SSIM","gradient_MAE"}
        ev.lpips("seed0",run_dir/"quality",run_dir/"lpips")
        lp = json.loads((run_dir/"lpips/result.json").read_bytes())
        assert set(lp["table"]) == set(labels) and len(lp["paired_time_blocks"]["vgg"]["contrasts"]) == 11
        assert all(set(a) == {"vgg","alex"} and np.isfinite(list(a.values())).all() for a in lp["table"].values())
        ev.lpips("seed0",run_dir/"quality",run_dir/"lpips")
        bound = run_dir/"lpips/frames_000.json"
        content = json.loads(bound.read_bytes())
        content["rows"]["00000.png"]["groups"]["matched_ir"]["render_sha256"] = "0"*64
        write(bound,content)
        rejected(lambda:ev.lpips("seed0",run_dir/"quality",run_dir/"lpips"))
    return dict(passed=True,scope="Four generated frames and five synthetic prediction groups; actual calibrated VGG and Alex weights",
        real_scene_pixels_read=False,real_official_inputs_read=False,models=list(labels),frame_count=n,
        worse_IR_refinement_did_not_suppress_perceptual_evaluation=True,matched_budgets_and_checkpoints_checked=True,
        training_delta_fingerprint_verified=True,swapped_starting_checkpoint_rejected=True,reordered_frame_rejected=True,
        all_five_metric_intervals=True,all_ten_pairs_and_interaction=True,checksum_verified_chunk_resume=True,
        synthetic_matched_ir_minus_pure_rgb={m:quality["paired_time_blocks"][m]["contrasts"]["matched_ir_minus_pure_rgb"]["difference"]
            for m in ("gradient_MAE","PSNR","SSIM")},
        SHA256={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),Path(ev.__file__),Path(ev.shared.__file__),
            Path(ev.perception.__file__),Path(ev.compare_results.__file__),ev.PROTOCOL)})


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        result = run(Path(temp))
    write(ROOT/"reports/native_rgb_polish_20261118/evaluation_verification.json",result)
    print(json.dumps(result,indent=2))
