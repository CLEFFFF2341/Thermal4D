"""Compare the four native prediction archives on each official scene and aggregate completed scenes."""
import argparse
from contextlib import ExitStack
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from reports.dtg_cross_scene.suite import SCENES
from deployment.generalization_faster import digest,read,save
from reports.pourhotwater_rgb_repair.compare import geometry_error
from reports.pourhotwater_training_controls.verification import audit

MODELS=("faster_base","dtg_base","faster_refined","dtg_refined")
CONTRASTS={"faster_minus_dtg_30k":("faster_base","dtg_base"),
           "faster_minus_dtg_refined":("faster_refined","dtg_refined"),
           "gain_faster":("faster_refined","faster_base"),"gain_dtg":("dtg_refined","dtg_base")}
PSNR="psnr_db"
EDGE="dark_thermal_edge_gradient_mae"


def decode(blob):
    with Image.open(BytesIO(blob)) as image:
        assert image.mode=="RGB" and image.size==(320,240)
        return np.asarray(image).copy()


def score_split(data,rows,hashes,archives):
    region=audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]
    names=[f"{idx:05d}.png" for idx in range(len(rows))]
    scored=[]
    with ExitStack() as stack:
        zips={key:stack.enter_context(ZipFile(file)) for key,file in archives.items()}
        assert all(sorted(z.namelist())==names for z in zips.values())
        for idx,(row,name) in enumerate(zip(rows,names,strict=True)):
            images={}
            for band in ("rgb","thermal"):
                key=f"{band}/{row[band]}"
                blob=(data/key).read_bytes()
                assert hashlib.sha256(blob).hexdigest()==hashes[key]
                images[band]=decode(blob)
            rgb,ir=images.values()
            mask=region(rgb.astype(np.float32)/255,ir.astype(np.float32)/255)["dark_thermal_structure"]
            mx,my=mask[:,1:]&mask[:,:-1],mask[1:]&mask[:-1]
            entry=dict(index=idx,rgb=row["rgb"],thermal=row["thermal"],timestamp=row["timestamp"],
                       camera=audit.camera(row["rgb"]),masked_pixels=int(mask.sum()),gradient_samples=3*int(mx.sum()+my.sum()))
            for key,archive in zips.items():
                pred=decode(archive.read(name))
                entry[key]=geometry_error(rgb,pred,mx,my)
            scored.append(entry)
    return scored


def summarize(rows):
    draws=np.random.default_rng(20261114)
    ids=np.array([r["index"]//32 for r in rows])
    nblocks=int(ids.max())+1
    sample=draws.integers(0,nblocks,(2000,nblocks))
    def block_sums(values):
        return np.bincount(ids,weights=values,minlength=nblocks)[sample].sum(axis=1)
    frames=block_sums(np.ones(len(rows)))
    denominator=block_sums([r["gradient_samples"] for r in rows])
    count=sum(r["gradient_samples"] for r in rows)
    models={}
    samples={}
    for model in MODELS:
        psnr=np.array([r[model]["psnr_db"] for r in rows])
        edges=np.array([r[model]["gradient_sum_u8"] for r in rows],dtype=np.int64)
        models[model]={PSNR:float(psnr.mean()),EDGE:float(edges.sum()/(255*count)) if count else None}
        with np.errstate(divide="ignore",invalid="ignore"):
            samples[model]={PSNR:block_sums(psnr)/frames,EDGE:block_sums(edges)/(255*denominator)}
    diffs={}
    for name,(a,b) in CONTRASTS.items():
        part={}
        for metric in (PSNR,EDGE):
            vals=samples[a][metric]-samples[b][metric]
            vals=vals[np.isfinite(vals)]
            part[metric]=dict(difference=None if models[a][metric] is None else models[a][metric]-models[b][metric],
                               ci95=np.quantile(vals,[.025,.975]).tolist() if len(vals) else None,
                               bootstrap_finite_draws=len(vals))
        diffs[name]=part
    return dict(frames=len(rows),gradient_samples=count,mask_fraction=sum(r["masked_pixels"] for r in rows)/(320*240*len(rows)),
                models=models,differences=diffs)


def scene_result(scene):
    ready_path=HERE/"geometry"/scene/"ready.json"
    ready=read(ready_path)
    folder=HERE/scene
    data=Path(ready["faster_dataset"])
    assert digest(data/"alignment.json")==ready["alignment_sha256"] and digest(data/"points3d.ply")==ready["points_sha256"]
    assert digest(ready_path.parent/"aligned_png_sha256.json")==ready["aligned_png_sha256"]
    inputs=read(data/"alignment.json")
    hashes=read(ready_path.parent/"aligned_png_sha256.json")
    times={}
    refs={}
    for family in ("dtg","faster"):
        report=folder/family
        initial=read(report/"train.json")
        polish=read(report/"polish.json")
        assert initial["seed"]==0 and initial["iterations"]==30000
        assert polish["optimization_epochs"]==3 and polish["rgb_view_visits"]==3*len(inputs["train"])
        assert {Path(k).name:v for k,v in polish["training_rgb_sha256"].items()}=={r["rgb"]:hashes["rgb/"+r["rgb"]] for r in inputs["train"]}
        t=initial["seconds_including_preload_and_save"]
        f=polish["seconds_including_export"]
        times[family]=dict(train=t,polish=f,cumulative=t+f,train_all_attempts=initial["all_attempts_seconds"],
                           cumulative_all_attempts=initial["all_attempts_seconds"]+f)
        if initial.get("all_attempts_seconds_estimated"):
            low,high=initial["all_attempts_seconds_bounds"]
            assert low <= initial["all_attempts_seconds"] <= high
            times[family]["train_all_attempts_bounds"]=[low,high]
            times[family]["cumulative_all_attempts_bounds"]=[low+f,high+f]
        for stage,weights in (("base",initial),("refined",polish)):
            assert weights["points_sha256"]==ready["points_sha256"]
            assert weights.get("cameras_sha256",weights.get("alignment_sha256"))==ready["alignment_sha256"]
            render=read(report/(("render_" if family=="faster" else "render-")+stage+".json"))
            root=ROOT/"artifacts/dtg_cross_scene"/scene/family/stage
            if family=="faster":
                assert digest(root/"final.pt")==render["checkpoint_sha256"]==weights["checkpoint_sha256"]
            else:
                assert render["model_files"]==weights["files"]
                assert all(digest(root/rel)==sig for rel,sig in render["model_files"].items())
            for split in ("train","test"):
                path=root/(split+"_rgb.zip")
                h=render["predictions"][split]["sha256"] if family=="faster" else render["archives"][path.name]
                assert digest(path)==h
                refs[(family+"_"+stage,split)]=(path,h)
    splits={}
    all_rows={}
    for split in ("train","test"):
        scored=score_split(data,inputs[split],hashes,{k:refs[k,split][0] for k in MODELS})
        all_rows[split]=scored
        splits[split]={"all":summarize(scored)}
        for side in dict.fromkeys(r["camera"] for r in scored):
            splits[split][side]=summarize([r for r in scored if r["camera"]==side])
    packed=gzip.compress(json.dumps(all_rows,separators=(",",":"),allow_nan=False).encode(),mtime=0)
    dest=folder/"rows.json.gz"
    dest.with_suffix(".tmp").write_bytes(packed)
    dest.with_suffix(".tmp").replace(dest)
    save(folder/"comparison.json",dict(scene=scene,seed=0,geometry=ready,geometry_sha256=digest(ready_path),
        splits=splits,times=times,rows_sha256=digest(dest),metric_source_sha256=digest(audit.METRIC_SOURCE),
        prediction_sha256={str(p.relative_to(ROOT)):h for p,h in refs.values()},script_sha256=digest(__file__)))
    print(scene,splits["test"]["all"]["models"],times,flush=True)


def fmt(x,digits=4):
    return "无有效样本" if x is None else f"{x:.{digits}f}"


def summary(require_complete=True):
    completed={s:read(HERE/s/"comparison.json") for s in SCENES if (HERE/s/"comparison.json").is_file()}
    if require_complete and len(completed)!=len(SCENES):
        raise ValueError(f"Completed {len(completed)} of {len(SCENES)} scenes")
    if not completed:
        raise ValueError("No completed scene")
    def means(rows):
        return {model:{metric:float(np.mean(vals)) if (vals:=[r['models'][model][metric] for r in rows if r['models'][model][metric] is not None]) else None
                       for metric in (PSNR,EDGE)} for model in MODELS}
    groups=[c["splits"]["test"]["all"] for c in completed.values()]
    sensitivity=[s for s,v in completed.items() if "sensitivity" in v["geometry"].get("geometry_quality","").lower()]
    macro=means(groups)
    wins={metric:sum((r['models']['faster_refined'][metric]-r['models']['dtg_refined'][metric])*(1 if metric==PSNR else -1)>0 for r in groups if r['models']['dtg_refined'][metric] is not None) for metric in (PSNR,EDGE)}
    total_time={method:{k:sum(v["times"][method][k] for v in completed.values()) for k in ("train","polish","cumulative","cumulative_all_attempts")} for method in ("dtg","faster")}
    lines=["# DTG 其他场景验证","",f"已完成 {len(completed)}/{len(SCENES)} 个场景，含 {sum(g['frames'] for g in groups):,} 张官方留出图。每场单独从头训练，种子 0。精修前后均在相同留出集评价。","",
           "| 场景 | 留出帧 | DTG 初训 PSNR | Faster＋IR 初训 PSNR | DTG 精修 PSNR | Faster＋IR 精修 PSNR | DTG 初训边缘误差 | Faster＋IR 初训边缘误差 | DTG 精修边缘误差 | Faster＋IR 精修边缘误差 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    order=("dtg_base","faster_base","dtg_refined","faster_refined")
    for scene,comp in completed.items():
        g=comp["splits"]["test"]["all"]
        cells=[f"[{scene}]({scene}/comparison.json)",str(g["frames"])]
        cells += [fmt(g["models"][k][m],4 if m==PSNR else 7) for m in (PSNR,EDGE) for k in order]
        lines.append("| "+" | ".join(cells)+" |")
    lines.append("| 场景等权平均 | — | "+" | ".join(fmt(macro[k][m],4 if m==PSNR else 7) for m in (PSNR,EDGE) for k in order)+" |")
    lines+=["","## 训练与精修耗时","",
            "单位为分钟。前四列计入产出相应模型的训练和精修时间。最后两列另外计入原生训练的启动开销及失败尝试。",
            "",
            "| 场景 | DTG 初训 | Faster＋IR 初训 | DTG 三轮后累计 | Faster＋IR 三轮后累计 | DTG 含全部尝试 | Faster＋IR 含全部尝试 |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    timings = [(scene, comp["times"]) for scene, comp in completed.items()]
    for scene, times in [*timings, ("各场耗时之和", total_time)]:
        cells = [fmt(times[method][stage] / 60, 2)
                 for stage in ("train", "cumulative", "cumulative_all_attempts")
                 for method in ("dtg", "faster")]
        lines.append("| " + " | ".join([scene, *cells]) + " |")
    for method,label in (("dtg","DTG"),("faster","Faster＋IR")):
        bounds=[]
        for scene,times in timings:
            value=times[method]["cumulative_all_attempts"]
            low,high=times[method].get("cumulative_all_attempts_bounds",[value,value])
            bounds.append((low,high))
            if low != high:
                lines+=["",f"{scene} 的 {label} 初训曾因主机中断。按最后一条训练日志和系统重新启动时间核算，含全部尝试的累计耗时在 {low/60:.2f} 至 {high/60:.2f} 分钟之间，表中取中点，停机等待时间另计。"]
        total_time[method]["cumulative_all_attempts_bounds"]=[sum(edge) for edge in zip(*bounds)]
    lines+=["","## 共用稀疏几何","",
            "| 场景 | 训练 RGB 成功定位 / 总数 | 初始点数 | 训练特征重投影误差中位数（像素） |",
            "|---|---:|---:|---:|"]
    for scene,comp in completed.items():
        geo=comp["geometry"]
        reg=read(HERE/"geometry"/scene/"registration.json")
        med=reg["validation_px_p10_p50_p90"][1]
        lines.append(f"| [{scene}](geometry/{scene}/ready.json) | {geo['registered_training_frames']} / {geo['train_frames']} | {geo['points']} | {fmt(med,2)} |")
    if sensitivity:
        lines+=["","以下场景在预设配准标准下存在几何不确定性，同场两种方法仍共享完全相同的输入。场景名单为 "+ "、".join(sensitivity)+"。"]
    lines+=["",f"给两种方法都做三轮精修后，FasterGS4D＋IR 在 {wins[PSNR]} 个场景全图 PSNR 更高，在 {wins[EDGE]} 个场景暗部热边缘误差更低。每场完整收据给出左右机位和配对时间块区间。","",
            "计时包括初训的加载与存盘、三轮几何精修及导出。初训和精修使用独立 GPU 与 CPU 队列，其他场景的数据准备可能并行，因此耗时反映本机实测。两个实现保留各自的模型与背景设置。PourHotWater 的已完成对照单列于[此前报告](../pourhotwater_sfm_dtg/RESULTS_zh.md)。"]
    strict=[c["splits"]["test"]["all"] for s,c in completed.items() if s not in sensitivity]
    save(HERE/"summary.json",dict(expected=list(SCENES),completed=list(completed),macro=macro,wins=wins,
        geometry_sensitivity=sensitivity,macro_standard_geometry=means(strict) if strict else None,
        times_seconds=total_time,scene_comparison_sha256={s:digest(HERE/s/"comparison.json") for s in completed}))
    (HERE/"RESULTS_zh.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene",nargs="?",choices=SCENES)
    cli.add_argument("--summary",action="store_true")
    args=cli.parse_args()
    if args.summary:
        summary()
    elif args.scene:
        scene_result(args.scene)
    else:
        cli.error("Specify a scene or --summary")

