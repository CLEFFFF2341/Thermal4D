"""Recompute original RGB endpoints from scored PNGs; compare registered IR to all nine controls."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tempfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"deployment"))
import evaluate_registered_ir_structure as experiment
from evaluate_registered_ir_structure import np, score, sha
import compare_results as paired
from paired_rgb_thermal_alternation import wins

LABELS={"raw_ir":"同帧未配准 IR","wrongtime":"错时 IR 独立配准","rgb_orientation":"RGB 自导向",
        "isotropic":"各向同性","rgb_pixel":"仅 RGB 像素损失","identity":"原生旧 IR 0.1",
        "cpu_base":"旧 IR 底座 CPU 复算","val_rgb":"原生纯 RGB","val_uniform":"内部 uniform"}
ARGS=dict(block_size=4,repetitions=2000,seed=20261114)


def comparison(sse,psnr,ref,counts,identical):
    a,b="candidate",ref
    e=paired.paired_block_bootstrap(sse[b],sse[a],counts,**ARGS)
    p=paired.paired_block_bootstrap(psnr[b],psnr[a],[1]*len(counts),**ARGS)
    assert e["valid_repetitions"]==p["valid_repetitions"]==2000 and e["blocks"]==p["blocks"]==23
    return dict(roi=dict(difference=e["difference_run_minus_reference"],ci=e["ci95_difference_run_minus_reference"],
                         reduction_percent=e["improvement_percent"],reduction_percent_ci=e["ci95_improvement_percent"],
                         frame_outcomes=wins(sse[a],sse[b],lower=True,mask=np.array(counts)>0)),
                psnr=dict(reported_difference=float(np.mean(psnr[a],dtype=np.float32))-float(np.mean(psnr[b],dtype=np.float32)),
                          paired_mean_difference=p["difference_run_minus_reference"],ci=p["ci95_difference_run_minus_reference"],
                          frame_outcomes=wins(psnr[a],psnr[b],lower=False)),identical_rgb_pixels_all_frame_count=identical)


def run():
    fold=HERE/"seed0"
    src={}
    # No quality record or held-out prediction is opened until the external measured exit is bound.
    exit_path=fold/"process/quality/exit.json"
    end=score.read_record(exit_path,src)
    assert (end["actual_exit_code"],end["stage"],end["split"])==(0,"quality","seed0") and end["finished_utc"]
    launch=score.read_record(exit_path.with_name("launch.json"),src)
    assert all(end[k]==v for k,v in launch.items())
    assert all(sha(Path(k))==v for k,v in end["streams_sha256"].items())
    assert end["entrypoint_sha256"]==sha(Path(experiment.__file__))
    q=fold/"quality"
    inputs=score.read_record(q/"inputs.json",src)
    rows=score.read_record(q/"per_view.json",src)
    result=score.read_record(q/"result.json",src)
    assert result["pid"]==end["pid"] and all(r["method"]==experiment.METHOD and r["split"]=="seed0" for r in (result,inputs))
    assert result["per_view_sha256"]==src[str(q/"per_view.json")] and result["inputs_sha256"]==src[str(q/"inputs.json")]
    render_path=fold/"render/render.json"
    render=score.read_record(render_path,src)
    fit_path=fold/"training.json"
    fit=score.read_record(fit_path,src)
    manifest=Path(render["manifest"])
    views=score.read_record(manifest,src)["test"]
    bound=inputs["sources_sha256"]
    assert src[str(fit_path)]==bound[str(fit_path)]==render["fit_receipt_sha256"] and set(fit["scales"])==set(experiment.ARMS)
    assert src[str(render_path)]==bound[str(render_path)] and src[str(manifest)]==bound[str(manifest)]==render["manifest_sha256"]
    assert render["split"]=="seed0" and render["quality_claims_allowed"] and not render["cpu_native_failed_indices"]
    assert sha(score.METRIC_SOURCE)==bound[str(score.METRIC_SOURCE)] and sha(Path(score.__file__))==bound[str(Path(score.__file__))]
    refs,old=score.references("seed0",src)
    groups=experiment.groups("seed0")
    names=[f"{i:05d}.png" for i in range(92)]
    assert set(groups)=={"candidate",*LABELS} and list(rows)==names and len(views)==len(render["frames"])==92
    folders={**{k:v["renders"] for k,v in old.items()},**{k:Path(render["pred_root"])/k for k in experiment.NEW},
             **{k:old["identity"][k] for k in ("gt","thermal")}}
    assert folders=={k:Path(v) for k,v in inputs["folders"].items()} and set(folders)==set(inputs["png_sha256"])
    assert all(sorted(k)==names for k in inputs["png_sha256"].values())
    metric=score.reference_functions(score.METRIC_SOURCE.read_bytes())
    errors,psnrs,ssims=[{g:[] for g in groups} for _ in range(3)]
    identical={g:0 for g in LABELS}
    counts,originals=[],{}
    image_hash={k:sha256() for k in ("gt","thermal")}
    for i,(name,f,view) in enumerate(zip(names,render["frames"],views,strict=True)):
        assert (f["index"],f["filename"],f["timestamp"],f["manifest_rgb_identity"])==(i,name,view["timestamp"],view["rgb"])
        assert f["native_audit"]["passed"] and set(rows[name])==set(groups) and set(f["png_sha256"])==set(experiment.NEW)
        images={}
        for arm,folder in folders.items():
            raw=(folder/name).read_bytes()
            digest=score.digest(raw)
            assert digest==inputs["png_sha256"][arm][name]
            if arm in experiment.NEW:
                assert f["png_sha256"][arm]==digest
            if arm=="identity":
                assert digest==f["native_audit"]["native_sha256"]
            im=metric["read_rgb"](io.BytesIO(raw))
            assert im.shape==(240,320,3) and im.dtype==np.float32
            images[arm]=im
            if arm in image_hash:
                band="rgb" if arm=="gt" else "thermal"
                path=(manifest.parent/band/view[band]).resolve()
                native=path.read_bytes()
                originals[str(path)]=score.digest(native)
                assert originals[str(path)]==digest or np.array_equal(im,metric["read_rgb"](io.BytesIO(native)))
                image_hash[arm].update(name.encode())
                image_hash[arm].update(im.tobytes())
        gt=images["gt"]
        mask=metric["region_masks"](gt,images["thermal"])[score.ROI]
        mean=score.window_mean(gt)
        var=score.window_mean(gt*gt)-mean*mean
        for arm in groups:
            pred=images[arm]
            grad=metric["gradient_error"](pred,gt,mask)
            psnr,ssim=score.psnr(pred,gt),score.ssim(pred,gt,mean,var)
            official=rows[name][arm]
            reg=official["regions"][score.ROI]
            assert psnr==official["full"]["PSNR"] and ssim==official["full"]["SSIM"] and int(mask.sum())==reg["pixels"]
            assert all(v==reg[k] for k,v in grad.items()) and reg["gradient_samples"]>0
            errors[arm].append(grad["gradient_abs_error_sum"])
            psnrs[arm].append(psnr)
            ssims[arm].append(ssim)
            if arm!="candidate":
                identical[arm]+=int(np.array_equal(pred,images["candidate"]))
        counts.append(rows[name]["candidate"]["regions"][score.ROI]["gradient_samples"])
    assert originals==inputs["manifest_ground_truth_sha256"]
    gh,th=[h.hexdigest() for h in image_hash.values()]
    assert (gh,th)==(inputs["gt_sha256"],inputs["thermal_sha256"]) and all((gh,th)==(r["gt_sha256"],r["thermal_sha256"]) for r in refs.values())
    table={}
    for arm in groups:
        table[arm]=dict(roi_gradient_mae=sum(errors[arm])/sum(counts),psnr=float(np.mean(psnrs[arm],dtype=np.float32)),
                        ssim=float(np.mean(ssims[arm],dtype=np.float32)))
        val=result["table"][arm]
        assert tuple(table[arm].values())==(val["regions"][score.ROI]["gradient_MAE"],val["full"]["PSNR"],val["full"]["SSIM"])
    checks=experiment.gates("seed0",result["table"])
    assert checks==result["stage_gates"] and sum(checks.values())==result["stage_passed"] and all(checks.values())==result["stage_all_pass"]
    for path in (Path(__file__),Path(paired.__file__),Path(score.__file__),Path(experiment.__file__),score.METRIC_SOURCE):
        src[str(path.resolve())]=sha(path)
    comparisons={arm:comparison(errors,psnrs,arm,counts,identical[arm]) for arm in LABELS}
    return dict(method=experiment.METHOD,split="seed0",frames=92,groups=10,scored_predictions=920,scored_gt=184,
                manifest_gt_files_verified=len(originals),rgb_decoded_sha256=gh,thermal_decoded_sha256=th,
                resolution=[320,240],region=score.ROI,gradient_samples=sum(counts),quality_pid=end["pid"],actual_exit_code=0,
                bootstrap={**ARGS,"blocks":23,"confidence":.95,"order":"contiguous nonoverlapping held-out rows"},
                convention="candidate minus reference; negative ROI and positive PSNR favor candidate",
                stage_gates=checks,training_selected_scales=fit["scales"],table=table,comparisons=comparisons,sources_sha256=src)


def markdown(r):
    c=r["comparisons"]
    low=r["table"]["candidate"]["roi_gradient_mae"]
    lines=["# 配准热方向监督的同帧复核（seed0）","",
           f"在 92 帧内部验证中，候选的暗区热结构 RGB 梯度 MAE 为 **{low:.11f}**，"
           f"全图 PSNR 为 **{r['table']['candidate']['psnr']:.6f} dB**。","",
           "| 参照 | 主误差差值 [95% 区间] | 主误差胜／平／负 | 全图 PSNR 差（dB）[95% 区间] | 整帧 RGB 像素相同 |",
           "| --- | ---: | ---: | ---: | ---: |"]
    def interval(v,ci):
        return f"{v:+.7g} [{ci[0]:+.7g}, {ci[1]:+.7g}]"
    for arm,label in LABELS.items():
        e,p=c[arm]["roi"],c[arm]["psnr"]
        t=e["frame_outcomes"]
        lines+=[f"| {label} | {interval(e['difference'],e['ci'])} | {t['win']}/{t['tie']}/{t['loss']} | "
                f"{interval(p['reported_difference'],p['ci'])} | {c[arm]['identical_rgb_pixels_all_frame_count']}/92 |"]
    lines+=[""]
    for arm in ("raw_ir","wrongtime","rgb_orientation","rgb_pixel"):
        e=c[arm]["roi"]
        effect="低于" if e["difference"]<0 else "高于" if e["difference"]>0 else "等于"
        lo,hi=e["ci"]
        if lo==hi==0:
            text="这 92 帧的配对区间为零"
        elif lo<=0<=hi:
            text="配对区间包含零"
        else:
            text="配对区间均在零以下" if hi<0 else "配对区间均在零以上"
        lines.append(f"正确配准候选的暗部梯度误差{effect}{LABELS[arm]}，{text}。")
    chosen=r["training_selected_scales"]
    scales="、".join(f"{name} {chosen[k]:g}" for k,name in
                   (("candidate","正确配准"),("raw_ir","同帧未配准"),("wrongtime","错时配准"),
                    ("rgb_orientation","RGB 自导向"),("isotropic","各向同性"),("rgb_pixel","仅像素")))
    flags=r["stage_gates"]
    failed=[k for k,v in flags.items() if not v]
    decision=f"登记的 {len(flags)} 项主指标及 PSNR 比较通过 {sum(flags.values())} 项。"
    if failed:
        decision+="未满足的条件为 "+"、".join(f"`{k}`" for k in failed)+"。"
    lines+=["",decision,f"训练目标选择的更新尺度分别为{scales}。",
            "","所有差值均为候选减参照。暗部梯度误差越低越好，全图 PSNR 越高越好。九组比较使用相同的 23 个时间块，"
            "每块连续 4 个评估帧，配对有放回抽样 2,000 次。主指标按各块实际梯度样本数汇总，PSNR 区间来自同帧 dB 均值差。"
            "各区间描述此场景、此训练种子内的时间波动。","",
            f"复核从原始 320×240 的 920 张模型预测和 184 张评分真值重新计算固定 ROI、梯度误差、全图 PSNR 与 SSIM，"
            f"逐项对齐正式评分，并校验清单原始真值。主区域总计 {r['gradient_samples']:,} 个有效通道梯度样本。"
            "配准与未配准、正确与错时的对照共享热监督底座。",""]
    return "\n".join(lines)


def self_check():
    n=92
    counts=[3+i%3 for i in range(n)]
    a={"candidate":counts,"ref":[2*k for k in counts]}; b={"candidate":[31.]*n,"ref":[31.5]*n}
    m=comparison(a,b,"ref",counts,0)
    assert m["roi"]["ci"]==[-1.,-1.] and m["roi"]["reduction_percent_ci"]==[50.,50.] and m["psnr"]["ci"]==[-.5,-.5]
    a["ref"]=a["candidate"]; b["ref"]=b["candidate"]
    z=comparison(a,b,"ref",counts,92)
    assert z["roi"]["ci"]==[0.,0.] and z["psnr"]["ci"]==[0.,0.] and z["roi"]["frame_outcomes"]["tie"]==92
    print("Synthetic 23-block improvements, losses and exact ties passed.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--self-check",action="store_true")
    if p.parse_args().self_check:
        self_check()
    else:
        out=HERE/"seed0/paired_statistics"
        if out.exists():
            raise FileExistsError(out)
        record=run()
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            stage=Path(tmp)/out.name
            stage.mkdir()
            score.write(stage/"statistics.json",record)
            (stage/"RESULTS_zh.md").write_text(markdown(record),encoding="utf8")
            stage.rename(out)
