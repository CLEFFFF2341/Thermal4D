"""Independent CPU audit of a selected candidate's 808 archived official test PNGs."""
import argparse
from contextlib import ExitStack
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from reports.pourhotwater_training_controls.verification import audit
from reports.pourhotwater_diagnosis.train_gap.fig_examples import ERROR_MAX, heat

MODELS = ("original_rgb", "repaired_rgb", "dtg")
EXAMPLES = (400, 401)


def geometry_error(rgb, pred, mx, my):
    # Differences of signed gradients; calculate prediction and reference gradients separately.
    p,g = pred.astype(np.int32),rgb.astype(np.int32)
    total = 0
    for axis,mask in ((1,mx),(0,my)):
        total += int(np.abs(np.diff(p,axis=axis)[mask]-np.diff(g,axis=axis)[mask]).sum(dtype=np.int64))
    sse = int(np.square(p-g).sum(dtype=np.int64))
    return dict(sse_u8=sse, psnr_db=10*math.log10(255**2*rgb.size/sse), gradient_sum_u8=total)


def summarize(rows):
    gradient_counts = np.array([r["gradient_samples"] for r in rows],dtype=np.int64)
    block_ids = np.array([r["index"]//32 for r in rows])
    blocks = int(block_ids.max()+1)
    assert set(block_ids)==set(range(blocks))
    draws = np.random.default_rng(20261114).integers(0,blocks,size=(2000,blocks))
    def block_sum(values):
        return np.bincount(block_ids,weights=values,minlength=blocks)[draws].sum(1)
    nframes = block_sum(np.ones(len(rows)))
    ngrad = block_sum(gradient_counts)
    table, replicates = {}, {}
    for model in MODELS:
        psnr = np.array([r[model]["psnr_db"] for r in rows])
        grad = np.array([r[model]["gradient_sum_u8"] for r in rows],dtype=np.int64)
        table[model] = dict(psnr_db=float(psnr.mean()), dark_thermal_edge_mae=float(grad.sum()/(255*gradient_counts.sum())))
        replicates[model] = dict(psnr_db=block_sum(psnr)/nframes, dark_thermal_edge_mae=block_sum(grad)/(255*ngrad))
    paired = {}
    for model in ("original_rgb","dtg"):
        paired["repaired_minus_"+model] = {
            key:dict(difference=table["repaired_rgb"][key]-table[model][key],
                     ci95=np.quantile(replicates["repaired_rgb"][key]-replicates[model][key],[.025,.975]).tolist())
            for key in table[model]}
    return dict(frames=len(rows),gradient_samples=int(gradient_counts.sum()),models=table,paired=paired)


def example(folder, index, camera, scores, rgb, preds):
    native = 320
    col = [21+332*j for j in range(4)]
    canvas = Image.new("RGB",(1358,619),"white")
    draw = ImageDraw.Draw(canvas)
    fonts = Path("C:/Windows/Fonts")
    regular = ImageFont.truetype(str(fonts/"msyh.ttc"),19)
    small = ImageFont.truetype(str(fonts/"msyh.ttc"),15)
    title = ImageFont.truetype(str(fonts/"msyhbd.ttc"),24)
    ink="#1f2937"
    side = "左" if camera=="left" else "右"
    draw.text((21,12),f"PourHotWater · {side}机位 · 官方测试第 {index} 帧（从 0 起算）",font=title,fill=ink)
    draw.text((col[0],56),"真实 RGB",font=regular,fill=ink)
    canvas.paste(Image.fromarray(rgb),(col[0],87))
    for j,(model,label) in enumerate(zip(MODELS,("原纯 RGB FasterGS4D","修复后 FasterGS4D","原版 DTG")),1):
        draw.text((col[j],56),f"{label}   {scores[model]['psnr_db']:.2f} dB",font=small,fill=ink)
        canvas.paste(Image.fromarray(preds[model]),(col[j],87))
        absolute = np.abs(preds[model].astype(np.int16)-rgb).mean(axis=2)
        canvas.paste(heat(absolute),(col[j],354))
    draw.text((col[0],356),"预测对真实 RGB 的绝对误差",font=regular,fill=ink)
    draw.text((col[0],393),"每个像素取 RGB 三个通道的平均值",font=small,fill=ink)
    draw.text((col[0],421),"单位为 8 位码值",font=small,fill=ink)
    length = native - 32
    canvas.paste(heat(np.broadcast_to(np.linspace(0,ERROR_MAX,length),(14,length))),(col[0],471))
    for i,label in enumerate(("0","16","32","48","≥64")):
        x=col[0]+(length-1)*i//4
        draw.text((x,494),label,font=small,fill=ink,anchor="lt" if i==0 else "mt")
    file=folder/f"test_{camera}_{index:05d}.png"
    canvas.save(file)
    return file.name


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate",help="Selected model's configuration stem, rendered using evaluate.py --archive")
    args=parser.parse_args()
    if not args.candidate.isidentifier():
        parser.error("Expected a configuration stem")
    folder=HERE/args.candidate
    receipt=folder/"test_30000.json"
    fresh=audit.read(receipt)
    assert fresh["iterations"]==30000 and fresh["split"]=="test"
    candidate_ckpt=audit.read(ROOT/"reports"/args.candidate/"run.json")["checkpoint"]
    assert candidate_ckpt["sha256"]==fresh["checkpoint_sha256"]
    cand=audit.bound(ROOT/fresh["predictions"]["path"],fresh["predictions"]["sha256"])
    manifest, truth_hashes, provenance=audit.ground_truth()
    assert provenance==fresh["origins"]
    baseline=ROOT/"reports/pourhotwater_diagnosis/rgb_control"
    native=audit.read(baseline/"native.json")
    assert native["manifest_sha256"]==provenance["manifest_sha256"]
    assert native["checkpoints"]["rgb_base"]==audit.read(baseline/"train.json")["checkpoint_sha256"]
    original=audit.bound(ROOT/"artifacts/pourhotwater_diagnosis/rgb_control/predictions.zip",native["archive_sha256"])
    dtg_folder=audit.ORIGINAL/"dtg"
    dtg=audit.read(dtg_folder/"archive_predictions.json")
    dtg_archive=audit.bound(ROOT/dtg["archive"],dtg["archive_sha256"])
    dtg_render=audit.read(audit.bound(dtg_folder/"render.json",dtg["render_receipt_sha256"]))
    assert dtg["iteration"]==30000 and dtg["per_modality_test_views"]==native["frames"]==808
    roi_fn=audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]
    rows, figures = [], {}
    views={f"{i:05d}.png" for i in range(808)}
    with ExitStack() as stack:
        files = {m:stack.enter_context(ZipFile(f)) for m,f in zip(MODELS,(original,cand,dtg_archive))}
        prefixes = dict(original_rgb="rgb_base/",repaired_rgb="",dtg="rgb/")
        for m,z in files.items():
            names=[n.removeprefix(prefixes[m]) for n in z.namelist() if n.startswith(prefixes[m])]
            assert set(names)==views and len(names)==len(views)
        for i,frame in enumerate(manifest["test"]):
            name=f"{i:05d}.png"
            def target(kind):
                key=kind+"/"+frame[kind]
                return audit.png((audit.DATA/key).read_bytes(),truth_hashes[key])
            rgb,thermal=target("rgb"),target("thermal")
            roi=roi_fn(rgb.astype(np.float32)/255,thermal.astype(np.float32)/255)["dark_thermal_structure"]
            mx,my=roi[:,1:]&roi[:,:-1],roi[1:]&roi[:-1]
            row=dict(index=i,rgb=frame["rgb"],camera=audit.camera(frame["rgb"]),gradient_samples=3*int(mx.sum()+my.sum()))
            preds={}
            for m in MODELS:
                raw=files[m].read(prefixes[m]+name)
                if m=="repaired_rgb":
                    with Image.open(BytesIO(raw)) as im:
                        assert im.mode=="RGB" and im.size==(320,240)
                        preds[m]=np.array(im)
                else:
                    expected=(native["png_sha256"]["rgb_base"][name] if m=="original_rgb"
                              else dtg_render["png_sha256"]["rgb_renders"][name])
                    preds[m]=audit.png(raw,expected)
                row[m]=geometry_error(rgb,preds[m],mx,my)
                row[m]["png_sha256"]=hashlib.sha256(raw).hexdigest()
            old=fresh["rows"][i]
            assert all(row[k]==old[k] for k in ("index","rgb","camera","gradient_samples"))
            assert all(row["repaired_rgb"][k]==old[k] for k in ("sse_u8","gradient_sum_u8"))
            rows.append(row)
            if i in EXAMPLES:
                figures[i]=(row,rgb,preds)
    grouped={"all":summarize(rows),**{s:summarize([r for r in rows if r["camera"]==s]) for s in ("left","right")}}
    historic=audit.read(baseline/"scores.json")["all"]["models"]
    for arm,previous in (("dtg","dtg"),("original_rgb","rgb_base")):
        actual=grouped["all"]["models"][arm]
        assert abs(actual["psnr_db"]-historic[previous]["psnr"])<1e-5
        assert abs(actual["dark_thermal_edge_mae"]-historic[previous]["gradient_mae"])<1e-8
    assert {v[0]["camera"] for v in figures.values()}=={"left","right"}
    images=[example(folder,i,r["camera"],r,gt,pred) for i,(r,gt,pred) in figures.items()]
    per_view=folder/"independent_per_view.json"
    per_view.write_text(json.dumps(rows,separators=(",",":"),allow_nan=False)+"\n",encoding="utf8")
    result=dict(candidate=args.candidate,checkpoint_sha256=fresh["checkpoint_sha256"],origins=provenance,
                archive_sha256=dict(original_rgb=native["archive_sha256"],repaired_rgb=fresh["predictions"]["sha256"],
                                    dtg=dtg["archive_sha256"]),audit_script_sha256=audit.sha(Path(__file__)),
                per_view_sha256=audit.sha(per_view),camera_groups=grouped,fixed_example_indices=EXAMPLES,figures=images,
                bootstrap="2,000 paired draws of nonoverlapping chronological blocks of 32 time indices, seed 20261114. "
                          "Each side retains only its frames within those original time blocks. PSNR averages over sampled "
                          "frames. Regional gradient MAE pools valid directions and channels.")
    (folder/"independent_comparison.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(grouped["all"],indent=2))


if __name__=="__main__":
    main()
