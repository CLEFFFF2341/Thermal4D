"""Construct synthetic registered RGB/thermal/scene receipts and audit both evaluation stages."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"deployment"))
import evaluate_rgb_thermal_alternation as ev
import gaussian_rgb_base as pure
from PIL import Image
import numpy as np


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,allow_nan=False),encoding="utf8")


def image_bytes(codes):
    buf=ev.io.BytesIO(); Image.fromarray(codes).save(buf,format="PNG")
    return buf.getvalue()


def run(tmp):
    split="seed0"; n=92
    run=tmp/"reports/rgb_thermal_alternation_20261118"/split
    out=tmp/"pred"; native=tmp/"val_rgb"
    manifest=tmp/"data/alignment.json"
    truth={k:tmp/k for k in ("gt","thermal")}
    labels=ev.groups(split); folders={k:(out/k if k in ev.NEW else tmp/k) for k in labels}
    x,y=np.meshgrid(np.arange(320),np.arange(240))
    g=np.repeat((25+(x//8+y//8)%3*5)[:,:,None],3,axis=2).astype(np.uint8)
    th=np.repeat(((x//5)%2*100)[:,:,None],3,axis=2).astype(np.uint8)
    # Candidate has low but nonzero residual; every model has a finite PSNR.
    sign=np.where((x+y)%2==0,-1,1)[:,:,None]
    codes={"gt":g,"thermal":th,**{k:np.uint8(g+(1 if k=="candidate" else j+4)*sign) for j,k in enumerate(labels)}}
    blobs={k:image_bytes(v) for k,v in codes.items()}
    digests={k:hashlib.sha256(v).hexdigest() for k,v in blobs.items()}
    for k,folder in {**folders,**truth}.items():
        folder.mkdir(parents=True,exist_ok=True)
        for i in range(n):
            (folder/f"{i:05d}.png").write_bytes(blobs[k])
    rows=[dict(timestamp=i/736,rgb=str(truth["gt"]/f"{i:05d}.png"),thermal=str(truth["thermal"]/f"{i:05d}.png")) for i in range(n)]
    # The training receipts use separate optimization files, with a closed toy thermal permutation.
    opt=[]
    for i in range(2):
        o={}
        for b in ("rgb","thermal"):
            p=tmp/f"train_{i}_{b}.png"; p.write_bytes(blobs["gt" if b=="rgb" else "thermal"]); o[b]=str(p)
        opt.append(o)
    save(manifest,dict(width=320,height=240,train=opt,test=rows))
    ckpt=tmp/"native.pt"; ckpt.write_bytes(b"synthetic pure RGB checkpoint")
    bound=dict(path=str(ckpt),sha256=ev.sha(ckpt))
    fit_file=run/"training.json"; render_file=run/"render/render.json"
    w=tmp/"weights"; w.mkdir()
    for arm in ev.ARMS:
        np.savez_compressed(w/(arm+".npz"),delta_means=np.zeros((1,3),np.float32))
    head_file=run/"heads.json"
    shared=dict(status="complete",split=split,checkpoint_sha256=ev.sha(ckpt),manifest_sha256=ev.sha(manifest))
    head_dir=tmp/"heads"; head_dir.mkdir()
    for a in ("candidate","wrongtime"):
        np.savez_compressed(head_dir/(a+".npz"),thermal_dc=np.zeros((1,1,3),np.float32))
    head_weights={a:ev.sha(head_dir/(a+".npz")) for a in ("candidate","wrongtime")}
    save(head_file,dict(**shared,optimization_views=len(opt),weights_dir=str(head_dir),weights_sha256=head_weights,
                        inputs_sha256={o["thermal"]:ev.sha(Path(o["thermal"])) for o in opt}))
    weights={arm:ev.sha(w/(arm+".npz")) for arm in ev.ARMS}
    pairs=[(row,"left",t,opt[1-i]["thermal"]) for i,(row,t) in enumerate(zip(opt,(0,368),strict=True))]
    inputs_used=[dict(row=i,camera=c,original_frame=t,wrong_frame=(t+368)%736,rgb=o["rgb"],thermal=o["thermal"],
                      wrong_thermal=wrong) for i,(o,c,t,wrong) in enumerate(pairs)]
    fit=dict(**shared,schema=ev.METHOD+".training.v1",checkpoint_path=str(ckpt),manifest_path=str(manifest),
             weights_dir=str(w),weights_sha256=weights,optimization_views=2,heads_receipt=str(head_file),
             thermal_sidecars_sha256=head_weights,inputs=inputs_used,
             heads_receipt_sha256=ev.sha(head_file),training_image_sha256={p:ev.sha(Path(p)) for row in opt for p in row.values()})
    save(fit_file,fit)
    native_audit=dict(passed=True,mean_code_difference=0.,fraction_over_two=0.,native_sha256=digests["val_rgb"])
    frames=[dict(index=i,filename=f"{i:05d}.png",manifest_rgb_identity=row["rgb"],timestamp=row["timestamp"],
                 png_sha256={k:digests[k] for k in ev.NEW},native_audit=native_audit) for i,row in enumerate(rows)]
    render=dict(schema=ev.METHOD+".render.v1",split=split,status="complete",quality_claims_allowed=True,
                cpu_native_failed_indices=[],checkpoint=bound,weights_sha256=weights,manifest=str(manifest),
                manifest_sha256=ev.sha(manifest),fit_receipt=str(fit_file),fit_receipt_sha256=ev.sha(fit_file),
                pred_root=str(out),native_render_root=str(native),frames=frames)
    save(render_file,render)
    cal=dict(**shared,frames=[dict(index=i,**native_audit) for i in (0,23,46,69)],**{"pass":True})
    cal_root=tmp/"reports/gaussian_rgb_base_20261118"
    save(cal_root/"seed0.json",cal); save(cal_root/"seed0_process.json",{"actual_exit_code":0})
    functions=ev.score.reference_functions(ev.score.METRIC_SOURCE.read_bytes())
    gt=g.astype(np.float32)/255; heat=th.astype(np.float32)/255; roi=functions["region_masks"](gt,heat)
    decoded={}
    for k,v in (("gt",gt),("thermal",heat)):
        d=hashlib.sha256()
        for i in range(n):
            d.update(f"{i:05d}.png".encode()); d.update(v.tobytes())
        decoded[k+"_sha256"]=d.hexdigest()
    mean=ev.score.window_mean(gt); var=ev.score.window_mean(gt*gt)-mean*mean
    refs={}; paths={}
    for k in ("identity","val_rgb","val_uniform"):
        p=codes[k].astype(np.float32)/255
        row=dict(full=dict(PSNR=ev.score.psnr(p,gt),SSIM=ev.score.ssim(p,gt,mean,var)),
                 full_gradient=functions["gradient_error"](p,gt,np.ones(gt.shape[:2],bool)),
                 regions={name:functions["region_error"](p,gt,mask) for name,mask in roi.items()})
        refs[k]={**ev.score.summary_arm([row]*n,n*320*240,n*3*(319*240+239*320)),**decoded}
        paths[k]={"renders":folders[k],**truth}
    with patch.object(ev,"ROOT",tmp),patch.object(ev,"REPORTS",run.parent),patch.object(ev,"number_of_views",return_value=(2,n)), \
         patch.object(ev,"train_pairs",return_value=pairs),patch.object(pure,"rgb_paths",return_value=(bound,native,manifest)), \
         patch.object(pure,"verified_calibration",return_value=cal),patch.object(ev.score,"references",return_value=(refs,paths)):
        render["frames"][1]["index"]=0; save(render_file,render)
        try: ev.bound_new(split,out,{})
        except ValueError: pass
        else: raise AssertionError("Reordered frame receipt accepted")
        render["frames"][1]["index"]=1; save(render_file,render)
        ev.quality(split,out,run/"quality")
    quality=run/"quality/result.json"; inputs=quality.with_name("inputs.json")
    result=json.loads(quality.read_bytes())
    assert len(result["stage_gates"])==11 and result["stage_all_pass"] and set(result["table"])==set(labels)
    assert max(abs(v) for ref in result["reference_parity_differences"].values() for v in ref.values())==0
    tied=json.loads(quality.read_bytes()); tied["table"]["candidate"]=tied["table"]["val_rgb"]
    tied["stage_gates"]=ev.gates(split,tied["table"]); save(quality,tied)
    try: ev.lpips(split,inputs,run/"blocked")
    except ValueError: pass
    else: raise AssertionError("LPIPS accepted a strict-primary tie")
    save(quality,result)
    # Run one genuine eight-frame chunk with the calibrated VGG/Alex CPU backend.
    ev.lpips(split,inputs,run/"lpips",1)
    chunk=json.loads((run/"lpips/frames_000.json").read_bytes())
    assert len(chunk["rows"])==8 and all(set(row["groups"])==set(labels) for row in chunk["rows"].values())
    assert all(set(v["scores"])=={"vgg","alex"} and np.isfinite(list(v["scores"].values())).all()
               for row in chunk["rows"].values() for v in row["groups"].values())
    return dict(passed=True,real_scene_pixels_read=False,synthetic_frames=n,models=list(labels),
                lightweight_conditions=len(result["stage_gates"]),registered_reference_parity=result["reference_parity_differences"],
                reordered_frame_rejected=True,strict_primary_tie_blocks_lpips=True,
                real_calibrated_opencv_lpips_chunk_frames=len(chunk["rows"]),LPIPS_nets=["vgg","alex"],
                source_sha256={str(p.relative_to(ROOT)):ev.sha(p) for p in
                    (Path(__file__),Path(ev.__file__),Path(ev.score.__file__),Path(ev.perception.__file__),ev.score.METRIC_SOURCE)})


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as temp:
        report=run(Path(temp))
    dst=ROOT/"reports/rgb_thermal_alternation_20261118/evaluation_verification.json"
    save(dst,report); print(json.dumps(report),flush=True)
