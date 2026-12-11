"""Apply the frozen Bacon spatial, GT-motion and example-crop rules to the three-window model."""
from contextlib import ExitStack
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from deployment.generalization_faster import digest, read
from reports.dtg_pair_diagnosis.spatial import bacon_shapes, classify, secant_weight
from reports.dtg_pair_diagnosis.temporal_change import gt_alignment
from reports.dtg_cross_scene.evaluate_suite import decode
from reports.pourhotwater_training_controls.verification import audit
from reports.dynamic_foreground_20261208.windows.windows import STORE, WINDOWS, global_time, local_time, routing

MODELS = ("faster_ir", "dtg", "candidate")
PAIRS = ((1, 0, "dtg_minus_faster"), (2, 0, "window_minus_faster"), (2, 1, "window_minus_dtg"))
NPIX = 320*240


def signed(energies, sse, mask):
    subtotal = energies[:,mask].sum(axis=1,dtype=np.int64)
    parts = [(subtotal[b]-subtotal[a])*secant_weight(sse[b],sse[a]) for a,b,_ in PAIRS]
    return np.array([mask.sum(), *parts])


def groups(frames, keys):
    selected = [frames[i] for i in keys]
    output = {}
    for name in selected[0]["regions"]:
        area, *p = np.mean([x["regions"][name] for x in selected],axis=0)
        output[name] = dict(area_fraction=float(area/NPIX), **{label:float(v) for (_,_,label),v in zip(PAIRS,p)})
    models = {}
    for mi,name in enumerate(MODELS):
        temporal = [v["change_mae"][mi] for v in selected if v["change_mae"] is not None]
        v = np.mean([e["values"][mi,0] for e in selected])
        edge = sum(e["gradient_sum"][mi] for e in selected)/(255*sum(e["gradient_samples"] for e in selected))
        models[name] = dict(full_psnr_db=float(v), dark_thermal_edge_mae=float(edge),
                            temporal_rgb_difference_mae_8bit=float(np.mean(temporal)) if temporal else None)
    win = np.array([e["values"][2,0] > e["values"][1,0] for e in selected])
    return dict(frames=len(selected), first=keys[0], last=keys[-1], models=models,
                window_psnr_beats_dtg_frames=int(win.sum()), regions=output)


def draw(examples):
    # Each pair of rows gives the native field of view followed by precisely the old registered 64px crop.
    font_file = Path("C:/Windows/Fonts/msyh.ttc")
    title = ImageFont.truetype(str(font_file), 28)
    regular = ImageFont.truetype(str(font_file), 21)
    subtitle = ImageFont.truetype(str(font_file), 17)
    cell,left,top,pair_h = 330, 170, 100, 388
    canvas = Image.new("RGB", (left+4*cell+10, top+pair_h*len(examples)+12), "white")
    ctx = ImageDraw.Draw(canvas)
    ink = (31,45,64)
    ctx.text((18,10),"Bacon 初训对照　原诊断固定的三处局部",font=title,fill=ink)
    for j,name in enumerate(("RGB 真值","原版 FasterGS4D＋IR","原版 DTG","三时间窗 Faster＋IR")):
        ctx.text((left+j*cell,64),name,font=regular,fill=ink)
    for k,(i,reason,side,box,imgs,psnr) in enumerate(examples):
        y = top+k*pair_h
        ctx.text((18,y+18),f"第 {i} 帧",font=regular,fill=ink)
        ctx.text((18,y+54),("左" if side=="left" else "右")+"机位",font=regular,fill=ink)
        ctx.text((18,y+91),reason,font=subtitle,fill=ink)
        ctx.text((18,y+244),"64×64 原图局部",font=subtitle,fill=ink)
        ctx.text((18,y+274),"等比放大 2 倍",font=subtitle,fill=ink)
        for j,pixels in enumerate(imgs):
            im = Image.fromarray(pixels)
            x = left+j*cell
            # One consistent resize for overviews, nearest-neighbor for all magnified native pixels.
            overview = im.resize((264,198),Image.Resampling.LANCZOS)
            canvas.paste(overview,(x,y))
            if j == 0:
                ctx.rectangle((x+box[0]*264/320,y+box[1]*198/240,
                               x+box[2]*264/320,y+box[3]*198/240),outline=(68,251,108),width=2)
            else:
                ctx.text((x,y+200),f"全图 {psnr[j-1]:.2f} dB",font=subtitle,fill=ink)
            crop = im.crop(box).resize((128,128),Image.Resampling.NEAREST)
            canvas.paste(crop,(x,y+239))
    path = HERE/"Bacon_registered_examples.png"
    canvas.save(path,optimize=True)
    return path


def check_exposure(train,manifest):
    counts=np.zeros(len(train),dtype=int)
    times=[r["timestamp"] for r in train]
    for i,window in enumerate(manifest["windows"]):
        idx=window["global_train_indices"]
        a,b=WINDOWS[i]
        expected=[j for j,t in enumerate(times) if a<=global_time(t,min(times),max(times))<=b]
        assert idx==expected
        local=STORE/"Bacon"/f"w{i}"/"alignment.json"
        assert digest(local)==window["training_manifest_sha256"]
        split=read(local)
        assert split["test"]==[]
        for j,view in zip(idx,split["train"],strict=True):
            old=train[j]
            assert all(view[k]==old[k] for k in ("rgb","thermal","c2w","focal"))
            t=global_time(old["timestamp"],min(times),max(times))
            assert abs(view["timestamp"]-local_time(t,i))<1e-10
        counts[idx]+=1
    sizes=[len(w["global_train_indices"]) for w in manifest["windows"]]
    assert len(set(sizes))==1 and np.all((counts==1)|(counts==2))
    return dict(window_train_counts=sizes,unique_train_views=len(counts),
                single_expert_members=int((counts==1).sum()),double_expert_members=int((counts==2).sum()),
                expected_rgb_draws_per_view_under_uniform_sampling={
                    "one_original_model":30000*4/len(train),"one_window_membership":10000*4/sizes[0],
                    "two_window_memberships":20000*4/sizes[0]},
                densification_callbacks_per_expert=len(manifest["schedule"]["densify"]),
                total_densification_callbacks=3*len(manifest["schedule"]["densify"]),
                local_time_derivative=1/(WINDOWS[0][1]-WINDOWS[0][0]),
                local_time_derivative_reference="normalized global time maps to [0,1] per window",
                training_manifest_sha256=[w["training_manifest_sha256"] for w in manifest["windows"]])


def run():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    old = ROOT/"reports/dtg_pair_diagnosis"
    fixed = read(old/"example_frames.json")["Bacon"]
    # Include a counterexample from the other camera, the late median and the original worst frame.
    refs = {f["index"]:f for f in fixed if f["index"] in (178,393,593)}
    assert len(refs) == 3
    scene = ROOT/"reports/dtg_cross_scene/Bacon"
    base = ROOT/"artifacts/dtg_cross_scene/Bacon"
    original = read(scene/"comparison.json")
    geo = ROOT/"reports/dtg_cross_scene/geometry/Bacon"
    prep = read(geo/"ready.json")
    data = Path(prep["faster_dataset"])
    hashes = read(geo/"aligned_png_sha256.json")
    assert digest(geo/"aligned_png_sha256.json") == prep["aligned_png_sha256"]
    assert digest(data/"alignment.json") == prep["alignment_sha256"]
    align = read(data/"alignment.json")
    score_dir = HERE.parents[1]/"results/Bacon/time_windows/seed0/base"
    score_path = score_dir/"metrics.json"
    score = read(score_path)
    frames_path, = list(score_dir.glob("frames-*.json.gz"))
    assert digest(frames_path) in frames_path.name and score["source"]["render_receipt_sha256"] == digest(HERE.parent/"Bacon/seed0/render_base.json")
    metrics = json.loads(gzip.decompress(frames_path.read_bytes()))
    rec = read(HERE.parent/"Bacon/seed0/render_base.json")
    viewpath = ROOT/rec["native_test_views"]["path"]
    assert digest(viewpath)==rec["native_test_views"]["sha256"]
    views = read(viewpath)
    paths = [base/"faster/base/test_rgb.zip",base/"dtg/base/test_rgb.zip",ROOT/rec["predictions"]["test"]["path"]]
    for path in paths[:2]:
        assert digest(path)==original["prediction_sha256"][str(path.relative_to(ROOT))]
    assert digest(paths[2])==rec["predictions"]["test"]["sha256"]
    masks = audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]
    @lru_cache(maxsize=12)
    def image(band,name):
        key=f"{band}/{name}"
        raw=(data/key).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==hashes[key]
        return decode(raw)
    frames,examples,example_data, schedule=[],[],[],[]
    train = align["train"]
    times = [r["timestamp"] for r in train]
    prev = {}
    with ExitStack() as stack:
        zips = [stack.enter_context(ZipFile(p)) for p in paths]
        for i,(r,m,view) in enumerate(zip(align["test"],metrics,views,strict=True)):
            gt,ir = image("rgb",r["rgb"]),image("thermal",r["thermal"])
            images = [decode(z.read(f"{i:05d}.png")) for z in zips]
            residual = np.array(images,dtype=np.int32)-gt
            energy = np.square(residual).sum(axis=3,dtype=np.int32)
            sums = energy.sum(axis=(1,2),dtype=np.int64)
            assert np.array_equal(sums,[m["models"][k]["sse_u8"] for k in MODELS])
            side=m["camera"]
            assert m["rgb"]==r["rgb"]==view["rgb"] and r["timestamp"]==m["timestamp"]
            values=np.array([[m["models"][k]["psnr_db"],m["models"][k]["dark_thermal_edge_gradient_mae"]] for k in MODELS])
            normalized=global_time(r["timestamp"],min(times),max(times))
            route=routing(normalized)
            assert len(route)==len(view["experts"])
            for (k,weight),observed in zip(route,view["experts"],strict=True):
                assert k==observed["expert"] and abs(weight-observed["weight"])<1e-7
                assert abs(local_time(normalized,k)-observed["time_local"])<1e-7
            schedule.append(tuple(k for k,_ in route))
            bgr = cv2.cvtColor(gt,cv2.COLOR_RGB2BGR)
            smooth = cv2.GaussianBlur(bgr.astype(np.float32),(5,5),1)
            aligned = [gt_alignment(bgr,cv2.cvtColor(image("rgb",train[j]["rgb"]),cv2.COLOR_RGB2BGR))
                       for j in (i-1,i+1) if 0<=j<len(train)]
            valid=np.logical_and.reduce([a[1] for a in aligned])
            change=np.mean([np.abs(smooth-a[0]).mean(axis=2) for a in aligned],axis=0)
            high=valid & (change>np.quantile(change[valid],.8))
            phys,sensitivity=bacon_shapes(i,side)
            content=classify(gt,ir,masks)
            regions={"full":np.ones_like(valid), "above_table":phys==0, "table_band":phys==1,
                     "below_outside_tray":phys==2,"below_inside_tray":phys==3,"tray_plus8":sensitivity[3],
                     "registered_top20_change":high,"lower_change":valid & ~high,"warp_border":~valid,
                     "above_and_top20_change":(phys==0)&high,"dark_thermal_structure":content>=6,
                     "strong_rgb_edge":content%2==1}
            parts={name:signed(energy,sums,mask) for name,mask in regions.items()}
            span=parts["full"]
            assert np.allclose(span,sum((parts[k] for k in ("above_table","table_band","below_outside_tray","below_inside_tray"))))
            assert np.allclose(span,sum((parts[k] for k in ("registered_top20_change","lower_change","warp_border"))))
            assert np.allclose(span[1:],[values[a,0]-values[b,0] for a,b,_ in PAIRS],atol=1e-10)
            tmae=None
            if side in prev:
                j,old_residual=prev[side]
                assert j==i-2
                tmae=np.abs(residual-old_residual).mean(axis=(1,2,3))
            prev[side]=(i,residual)
            frames.append(dict(values=values,regions=parts,change_mae=tmae,gradient_samples=m["gradient_samples"],
                               gradient_sum=[m["models"][k]["gradient_sum_u8"] for k in MODELS]))
            if i in refs:
                oldref=refs[i]
                box=tuple(oldref["xyxy"])
                x,y,x1,y1=box
                region=np.zeros_like(valid)
                region[y:y1,x:x1]=True
                local=signed(energy,sums,region)
                assert abs(oldref["box_db"]-local[1])<1e-9
                examples.append((i,oldref["selection"],side,box,[gt,*images],values[:,0]))
                example_data.append(dict(index=i,rgb=r["rgb"],xyxy=box,selection=oldref["selection"],models={
                    k:dict(full_psnr_db=float(values[n,0]),crop_psnr_db=float(10*np.log10((255**2)*3*region.sum()/energy[n,region].sum())))
                    for n,k in enumerate(MODELS)},crop_contribution={key:float(db) for (_,_,key),db in zip(PAIRS,local[1:])}))
    n=len(frames)
    assert n==608
    all_ids=list(range(n))
    combined=[i for i,r in enumerate(schedule) if len(r)==2]
    seam=[i for i in all_ids if any(abs(i-j)<=3 for j in all_ids[1:] if schedule[j]!=schedule[j-1])]
    buckets={"all":all_ids,"left":[i for i,r in enumerate(metrics) if r["camera"]=="left"],
             "right":[i for i,r in enumerate(metrics) if r["camera"]=="right"],
             "overlap":combined,"single":[i for i in all_ids if i not in combined],
             "routing_changes_plusminus3":seam}
    for route in sorted(set(schedule)):
        buckets["expert_"+"_".join(map(str,route))]=[i for i in all_ids if schedule[i]==route]
    for part in np.array_split(all_ids,8):
        buckets[f"eighth_{part[0]}_{part[-1]}"]=part.tolist()
    grouped={k:groups(frames,v) for k,v in buckets.items()}
    old_motion=read(old/"temporal_change.json")["Bacon"]["all"]["partitions"]
    original_motion=sum(d["contribution_db"] for k,d in old_motion.items() if k.startswith("upper_change"))
    assert abs(grouped["all"]["regions"]["registered_top20_change"]["dtg_minus_faster"]-original_motion)<1e-7
    for mi,k in enumerate(MODELS):
        for src,dst in (("full_psnr_db","psnr_db"),("dark_thermal_edge_mae","dark_thermal_edge_gradient_mae")):
            assert abs(grouped["all"]["models"][k][src]-score["groups"]["all"]["models"][k][dst])<1e-10
    fig=draw(examples)
    result=dict(scene="Bacon",seed=0,stage="base",tested_frames=n,model_order=MODELS,
                exposure=check_exposure(train,read(HERE.parent/"Bacon/prepare.json")),
                render_sha256=[digest(p) for p in paths], score_sha256=digest(score_path),evaluated_frames_sha256=digest(frames_path),
                old_motion_source_sha256=digest(old/"temporal_change.py"),old_spatial_source_sha256=digest(old/"spatial.py"),
                preselected_crops_sha256=digest(old/"example_frames.json"),example_figure_sha256=digest(fig),
                source_sha256=digest(Path(__file__)), metrics="Each pair's PSNR secant distributes its signed log-SSE ratio exactly among pixels. Different comparisons use different secants; the regional values of the three pairs are not transitively additive. All groups are descriptive. Temporal RGB difference MAE compares the observed screen-space RGB change to GT from the prior same-camera frame i-2, in 8-bit units. It includes motion and appearance errors.",
                examples=example_data, groups=grouped)
    (HERE/"Bacon_regions.json").write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8",newline="\n")


if __name__=="__main__":
    run()
