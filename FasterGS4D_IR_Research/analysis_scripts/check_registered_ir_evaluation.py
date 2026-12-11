"""Exercise the ten-arm scoring path on generated PNGs exclusively."""
import json
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"deployment"))
import evaluate_registered_ir_structure as ev
import registered_ir_training_operator as reg
from evaluate_registered_ir_structure import np, score, sha


def write(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,allow_nan=False),encoding="utf8")


def rejected(call):
    try:
        call()
    except (ValueError,FileNotFoundError):
        return True
    raise AssertionError("Accepted a corrupted or ineligible case")


def png(path, codes):
    ok, raw = score.cv2.imencode(".png",codes[...,::-1])
    assert ok
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(raw.tobytes())
    return sha(path)


def check(tmp):
    n = 4
    reports, pred = tmp/"reports",tmp/"pred"
    run = reports/"seed0"
    labels = ev.groups("seed0")
    dirs = {g:(pred/g if g in ev.NEW else tmp/g) for g in ("gt","thermal",*labels)}
    y,x = np.mgrid[:240,:320]
    gray = np.uint8(24+8*((x//9+y//7)%3))
    gt = np.repeat(gray[...,None],3,axis=2)
    hot = np.uint8(np.repeat((((x//5)%2)*220)[...,None],3,axis=2))
    values = {"gt":gt,"thermal":hot}
    for j,g in enumerate(labels):
        values[g] = np.uint8(gt+1 if g == "candidate" else
                             gt.astype(np.int16)+(j+3)*np.where((x+y)%2==1,1,-1)[...,None])
    values["cpu_base"] = values["identity"]
    files = {g:{} for g in dirs}
    views, frames = [], []
    for i in range(n):
        name = f"{i:05d}.png"
        for g in dirs:
            files[g][name] = png(dirs[g]/name,values[g])
        view = dict(rgb=str(dirs["gt"]/name),thermal=str(dirs["thermal"]/name),timestamp=i/736)
        views.append(view)
        audit = dict(passed=True,mean_code_difference=0.,fraction_over_two=0.,max_code_difference=0,
                     native_sha256=files["identity"][name])
        frames.append(dict(index=i,filename=name,timestamp=view["timestamp"],manifest_rgb_identity=view["rgb"],
            native_audit=audit,png_sha256={g:files[g][name] for g in ev.NEW}))
    opt = []
    for t in (0,368):
        row = {}
        for b in ("rgb","thermal"):
            p = tmp/f"training_{t}_{b}.png"
            png(p,values["gt" if b=="rgb" else "thermal"])
            row[b] = str(p)
        opt.append(row)
    pairs = [(r,"left",t,opt[1-i]["thermal"]) for i,(r,t) in enumerate(zip(opt,(0,368)))]
    manifest = tmp/"alignment.json"
    write(manifest,dict(width=320,height=240,train=opt,test=views))
    model = tmp/"native.pt"
    model.write_bytes(b"original")
    candidate = tmp/"candidate.pt"
    candidate.write_bytes(b"reopened candidate")
    checkpoint = dict(path=str(model),sha256=sha(model))
    source = tmp/"forward.cpp"
    source.write_text("synthetic CPU forward",encoding="ascii")
    operator = tmp/"operator.json"
    write(operator,{"rows":[dict(manifest_train_index=i,camera=c,time=t,rgb_sha256=sha(Path(r["rgb"])),
        thermal_sha256=sha(Path(r["thermal"])),wrong_thermal_sha256=sha(Path(w)))
        for i,(r,c,t,w) in enumerate(pairs)]})
    info = dict(split="seed0",manifest_sha256=sha(manifest),checkpoint_sha256=sha(model))
    cal = run/"base_calibration.json"
    write(cal,{"pass":True,**info,"sources":{str(source):sha(source)},
               "frames":[{"index":i,"passed":True,"native_sha256":v["native_audit"]["native_sha256"]}
                         for i,v in enumerate(frames)]})
    weight = tmp/"weights"
    weight.mkdir()
    for arm in ev.ARMS:
        np.savez(weight/(arm+".npz"),delta_sh0=np.zeros((1,1,3),np.float32))
    weights = {a:sha(weight/(a+".npz")) for a in ev.ARMS}
    fit = dict(**info,status="complete",schema=ev.METHOD+".training.v1",optimization_views=2,
        arms=list(ev.ARMS),weights_sha256=weights,weights_dir=str(weight),point_count=1,
        checkpoint_path=str(model),manifest_path=str(manifest),base_calibration=str(cal),base_calibration_sha256=sha(cal),
        source_sha256={str(operator):sha(operator),str(source):sha(source)},training_image_sha256={
            p:sha(Path(p)) for row in opt for p in row.values()},inputs=[
            dict(row=i,camera=c,original_frame=t,wrong_frame=(t+368)%736,rgb=r["rgb"],thermal=r["thermal"],wrong_thermal=w)
            for i,(r,c,t,w) in enumerate(pairs)])
    fp = run/"training.json"
    write(fp,fit)
    render = dict(status="complete",schema=ev.METHOD+".render.v1",split="seed0",frames=frames,
        manifest=str(manifest),manifest_sha256=sha(manifest),checkpoint=checkpoint,weights_sha256=weights,
        fit_receipt=str(fp),fit_receipt_sha256=sha(fp),calibration=str(cal),calibration_sha256=sha(cal),
        quality_claims_allowed=True,cpu_native_failed_indices=[],pred_root=str(pred),native_render_root=str(dirs["identity"]),
        sources_sha256={str(source):sha(source)},candidate_rendered_from_reopened_final=True,
        candidate_checkpoint=dict(path=str(candidate),sha256=sha(candidate),base_sha256=sha(model),load_model_sh0_equal=True),
        weights_root=str(weight),point_count=1)
    rp = run/"render/render.json"
    write(rp,render)
    op = reg.internal.TrainingOperator({(c,t):{"thermal":r["thermal"],"wrong_thermal":w} for r,c,t,w in pairs})
    ref_names = ("identity","val_rgb","val_uniform")
    funcs = score.reference_functions(score.METRIC_SOURCE.read_bytes())
    ref_dirs = {g:dirs[g] for g in ref_names}
    baseline,_,_,_,decoded = ev.shared.evaluate_views(ref_dirs,{k:dirs[k] for k in ("gt","thermal")},{},manifest,views,funcs)
    refs = {k:{**baseline[k],"gt_sha256":decoded[0],"thermal_sha256":decoded[1]} for k in ref_names}
    old = {k:dict(renders=dirs[k],gt=dirs["gt"],thermal=dirs["thermal"]) for k in ref_names}
    with ExitStack() as st:
        for patcher in (patch.object(ev,"REPORTS",reports),patch.object(ev.shared,"number_of_views",return_value=(2,n)),
            patch.object(ev,"train_pairs",return_value=pairs),patch.object(ev,"split_paths",return_value=(checkpoint,dirs["identity"],manifest)),
            patch.object(reg,"load_operator",return_value=op),patch.object(reg,"operator_path",return_value=operator),
            patch.object(score,"references",return_value=(refs,old))):
            st.enter_context(patcher)
        frames[1]["index"] = 0
        write(rp,render)
        rejected(lambda:ev.bound_predictions("seed0",pred,{}))
        frames[1]["index"] = 1
        frames[1]["native_audit"]["max_code_difference"] = 1
        write(rp,render)
        rejected(lambda:ev.bound_predictions("seed0",pred,{}))
        frames[1]["native_audit"]["max_code_difference"] = 0
        write(rp,render)
        op._rows["left",0]["wrong_thermal"] = opt[0]["thermal"]
        rejected(lambda:ev.bound_predictions("seed0",pred,{}))
        op._rows["left",0]["wrong_thermal"] = opt[1]["thermal"]
        ev.quality("seed0",pred,run/"quality")
        inputs,names = ev.verified_quality("seed0",run/"quality")
        q = json.loads((run/"quality/result.json").read_bytes())
        assert len(q["stage_gates"]) == 17 and q["stage_all_pass"]
        assert set(q["paired_time_blocks"]["comparisons"]) == set(labels)-{"candidate"}
        assert all(v["gradient_MAE"]["valid_repetitions"] == 2000 for v in q["paired_time_blocks"]["comparisons"].values())
        for ctrl in set(labels)-{"candidate"}:
            table = json.loads(json.dumps(q["table"]))
            table["candidate"]["regions"][score.ROI]["gradient_MAE"] = table[ctrl]["regions"][score.ROI]["gradient_MAE"]
            assert ev.gates("seed0",table)[f"E<{ctrl}"] is False
        z = {g:{"full":{"PSNR":1.0},"regions":{score.ROI:{"gradient_MAE":int(g!="candidate")}}} for g in labels}
        for ctrl in ev.GUARDS:
            z[ctrl]["full"]["PSNR"] = 1.2
            assert not ev.gates("seed0",z)[f"PSNR-{ctrl}>=-0.1"]
            z[ctrl]["full"]["PSNR"] = 1.0
        p = run/"lpips"
        def synthetic_limited_binding(src,out):
            # Production LPIPS runner, actual calibrated weights, four synthetic ordinals.
            # Its fixed 92/736 PNG layout belongs to the real split; supply the smaller fixture here.
            rec = dict(schema=ev.METHOD+".lpips.sources.v1",split="seed0",groups=list(labels),
                nets=["vgg","alex"],inputs_sha256=sha(src),stage_result_sha256=sha(src.with_name("result.json")),
                protocol_sha256=sha(ev.PROTOCOL),calibration_sha256=sha(ev.perception.CALIBRATION),
                backend_sha256=sha(ev.perception.BACKEND),weight_sha256=ev.perception.cpu.HASHES)
            write(out/"sources.json",rec)
            return dirs,inputs["png_sha256"],names,labels,ev.GUARDS
        with patch.object(ev.perception,"bind",side_effect=synthetic_limited_binding):
            ev.lpips("seed0",run/"quality",p)
        assert ev.completed_split("seed0")
        with patch.object(reg,"official_pairs",side_effect=AssertionError("opened official data before promotion")):
            rejected(reg.fit_official)
        f = p/"result.json"
        invalid = json.loads(f.read_bytes())
        invalid["table"]["candidate"]["vgg"] += .2
        write(f,invalid)
        rejected(lambda:ev.require_previous_pass("seed1"))
    return dict(passed=True,actual_scene_pixels_read=False,actual_official_manifest_read=False,
        synthetic_views=n,labels=list(labels),strict_primary_controls=9,PSNR_controls=8,VGG_controls=8,
        reordered_frame_rejected=True,tampered_native_parity_rejected=True,wrongtime_source_swap_rejected=True,
        recomputed_all_three_archived_reference_controls=True,all_primary_tie_and_psnr_penalty_tests_pass=True,
        actual_lpips_networks=["vgg","alex"],all_lpips_rows_replayed=True,tampered_vgg_summary_rejected=True,
        paired_time_block_comparisons=9,
        missing_previous_seed_blocked_before_official_inputs=True,
        sha256={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),Path(ev.__file__),Path(reg.__file__),
            Path(ev.shared.__file__),Path(score.__file__),Path(ev.perception.__file__),ev.PROTOCOL)})


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        result = check(Path(temp))
    write(ROOT/"reports/registered_ir_structure_20261118/evaluation_verification.json",result)
    print(json.dumps(result,indent=2))
