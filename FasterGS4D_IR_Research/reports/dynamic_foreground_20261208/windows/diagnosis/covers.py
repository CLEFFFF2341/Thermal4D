"""Audit the Covers dark-thermal-edge difference using the archived RGB8 predictions."""
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0,str(ROOT))
from deployment.generalization_faster import digest, read, save
from reports.dtg_cross_scene.evaluate_suite import EDGE, audit
from reports.dynamic_foreground_20261208.evaluation.evaluate import bound, png, require

SCENE = "Covers"
MODELS = ("candidate","dtg","faster_ir")
CELLS = [f"R{y+1}C{x+1}" for y in range(3) for x in range(4)]


def grid(a):
    return a.reshape(3,80,4,80).sum((1,3),dtype=np.int64).reshape(-1)


def gradients(rgb, ir, predictions, masks):
    roi = masks(rgb.astype(np.float32)/255, ir.astype(np.float32)/255)["dark_thermal_structure"]
    mx,my = roi[:,1:] & roi[:,:-1], roi[1:] & roi[:-1]
    support = np.zeros(roi.shape,np.int32)
    support[:,:-1] += 3*mx
    support[:-1] += 3*my
    errors = {}
    for k,pred in predictions.items():
        residual = pred.astype(np.int16)-rgb
        e = np.zeros(roi.shape,np.int32)
        e[:,:-1] += np.abs(np.diff(residual,axis=1)).sum(2,dtype=np.int32)*mx
        e[:-1] += np.abs(np.diff(residual,axis=0)).sum(2,dtype=np.int32)*my
        errors[k] = e
    return support, errors


def totals(rows, full_count, cell=None):
    zs = [row["cells"][cell] if cell else row for row in rows]
    n = sum(r["gradient_samples"] for r in zs)
    nums = {k:sum(r["gradient_sum_u8"][k] for r in zs) for k in MODELS}
    delta = {k:nums["candidate"]-nums[k] for k in MODELS[1:]}
    return dict(frames=len(rows), gradient_samples=n, support_fraction=n/full_count,
                gradient_sum_u8=nums, pooled_mae={k:v/(255*n) if n else None for k,v in nums.items()},
                signed_numerator=delta, signed_mae={k:v/(255*n) if n else None for k,v in delta.items()},
                contribution_to_full_mae={k:v/(255*full_count) for k,v in delta.items()})


def frame_delta(row):
    return row["gradient_sum_u8"]["candidate"]-row["gradient_sum_u8"]["dtg"]


def concentration(rows, full_count):
    d = np.array([frame_delta(r) for r in rows])
    support = np.array([r["gradient_samples"] for r in rows])
    rate = d/(255*support)
    pos = np.flatnonzero(d>0)
    ranking = pos[np.argsort(-d[pos],kind="stable")]
    def drop(indices):
        keep = np.ones(len(d),bool)
        keep[indices] = False
        return float(d[keep].sum()/(255*support[keep].sum()))
    return dict(worse=int((d>0).sum()), better=int((d<0).sum()), tied=int((d==0).sum()),
         positive_excess_sum_u8=int(d[pos].sum()), negative_excess_sum_u8=int(d[d<0].sum()),
         highest_positive_frames=[dict(index=rows[i]["index"],camera=rows[i]["camera"],signed_sum_u8=int(d[i]),
               signed_mae=float(rate[i]), fraction_of_positive_excess=float(d[i]/d[pos].sum())) for i in ranking[:10]],
         top5_share_of_positive_excess=float(d[ranking[:5]].sum()/d[pos].sum()),
         top10pc_of_all_frames_share_of_positive_excess=float(d[ranking[:int(np.ceil(.1*len(rows)))]].sum()/d[pos].sum()),
         pooled_after_removing_5_most_positive=drop(np.argsort(d)[-5:]),
         pooled_after_removing_5_most_negative=drop(np.argsort(d)[:5]),
         equal_frame_mae_difference=float(rate.mean()), pooled_mae_difference=float(d.sum()/(255*support.sum())),
         min_frame_gradient_samples=int(support.min()), max_frame_gradient_samples=int(support.max()),
         pearson_support_vs_frame_rate=float(np.corrcoef(support,rate)[0,1]), support_fraction=support.sum()/full_count)


def figures(examples):
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.is_file():
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    fig,axes = plt.subplots(len(examples),3,figsize=(11.5,8.4))
    fig.subplots_adjust(left=.14,right=.89,bottom=.11,top=.88,wspace=.045,hspace=.12)
    fig.suptitle("Covers　暗部热边缘的 RGB 梯度误差",x=.14,y=.975,ha="left",fontsize=17,fontweight="bold")
    for ax,title in zip(axes[0],("测试 RGB 与有效边","三窗减 DTG","三窗减原 Faster"),strict=True):
        ax.set_title(title,fontsize=12)
    # Same physical scale for every row/contrast; saturation is only for the image.
    norm = TwoSlopeNorm(vmin=-16.,vcenter=0.,vmax=16.)
    cmap = plt.colormaps["RdBu_r"].copy()
    cmap.set_bad((.28,.28,.28,1))
    for axs, (label,row,rgb,support,errors,loss_index) in zip(axes,examples,strict=True):
        valid = support>0
        axs[0].imshow(rgb)
        layer = np.zeros((*valid.shape,4))
        layer[valid] = (.13,.92,.56,.48)
        axs[0].imshow(layer)
        for ax,ref in zip(axs[1:], MODELS[1:],strict=True):
            gap = np.divide(errors["candidate"]-errors[ref],support,out=np.zeros(support.shape,float),where=valid)
            im = ax.imshow(np.ma.array(gap,mask=~valid),cmap=cmap,norm=norm,interpolation="nearest")
        x,y = loss_index%4*80,loss_index//4*80
        for ax in axs:
            ax.add_patch(Rectangle((x-.5,y-.5),80,80,fill=False,edgecolor="#ffc94c",linewidth=1.6))
            ax.set(xlim=(-.5,319.5),ylim=(239.5,-.5),xticks=[],yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
        side = "左" if row["camera"]=="left" else "右"
        axs[0].set_ylabel(f"{label}\n#{row['index']} · {side}机位\n{row['timestamp']:.3f}",
                          rotation=0,ha="right",va="center",labelpad=8,fontsize=10)
    fig.colorbar(im,cax=fig.add_axes([.915,.25,.018,.46]),ticks=[-16,-8,0,8,16])
    fig.text(.14,.056,"绿：有效梯度起点　灰：无有效梯度　红：三窗误差较大　蓝：三窗误差较小",fontsize=10)
    fig.text(.14,.026,"色标为每通道梯度绝对误差差值（8 位码值，显示截断在 ±16）。黄框为该帧对 DTG 差值最大的 80 × 80 网格。",fontsize=9)
    fig.savefig(HERE/"Covers_dark_edge.png",dpi=140)
    plt.close(fig)


def main():
    suite = ROOT/"reports/dtg_cross_scene"
    geo = suite/"geometry/Covers"
    metric_path = HERE.parents[1]/"results/Covers/time_windows/seed0/base/metrics.json"
    metric = read(metric_path)
    refs = metric["references"]
    ready = read(bound(geo/"ready.json",refs["geometry_sha256"]))
    data = Path(ready["faster_dataset"])
    manifest = read(bound(data/"alignment.json",refs["alignment_sha256"]))["test"]
    hashes = read(bound(geo/"aligned_png_sha256.json",refs["aligned_png_sha256"]))
    original = read(bound(suite/"Covers/comparison.json",refs["comparison_sha256"]))
    ref_files = {Path(p):s for p,s in original["prediction_sha256"].items()}
    archives = {}
    for code,method in (("dtg","dtg"),("faster_ir","faster")):
        rel = Path("artifacts/dtg_cross_scene/Covers")/method/"base/test_rgb.zip"
        archives[code] = bound(ROOT/rel,ref_files[rel])
    archives["candidate"] = bound(ROOT/"artifacts/dynamic_foreground_20261208/windows/Covers/seed0/test_rgb.zip",metric["source"]["archive_sha256"])
    old = json.loads(gzip.decompress(bound(metric_path.with_name(metric["per_frame"]["file"]),metric["per_frame"]["sha256"]).read_bytes()))
    masks = audit.reference_functions(bound(audit.METRIC_SOURCE,refs["metric_source_sha256"]).read_bytes())["region_masks"]
    rows=[]
    with ExitStack() as stack:
        zips = {k:stack.enter_context(ZipFile(p)) for k,p in archives.items()}
        def one(i):
            r=manifest[i]
            target = {}
            for band in ("rgb","thermal"):
                key=band+"/"+r[band]
                target[band]=png(bound(data/key,hashes[key]).read_bytes(),key)
            name=f"{i:05d}.png"
            images={k:png(z.read(name),name) for k,z in zips.items()}
            support, errors = gradients(target["rgb"],target["thermal"],images,masks)
            return target["rgb"],support,errors
        for i,(view,ref) in enumerate(zip(manifest,old,strict=True)):
            _,support,errors = one(i)
            n = grid(support)
            nums={k:grid(err) for k,err in errors.items()}
            require((ref["index"],ref["rgb"],ref["thermal"],ref["timestamp"],ref["gradient_samples"]) ==
                    (i,view["rgb"],view["thermal"],view["timestamp"],int(n.sum())),f"support {i}")
            totals_u8={k:int(nums[k].sum()) for k in MODELS}
            require(all(totals_u8[k]==ref["models"][k]["gradient_sum_u8"] for k in MODELS),f"numerators {i}")
            rows.append(dict(index=i,rgb=ref["rgb"],camera=ref["camera"],timestamp=ref["timestamp"],gradient_samples=int(n.sum()),
                             gradient_sum_u8=totals_u8,cells={c:dict(gradient_samples=int(n[j]),gradient_sum_u8={
                                 k:int(nums[k][j]) for k in MODELS}) for j,c in enumerate(CELLS)}))
        count=sum(r["gradient_samples"] for r in rows)
        groups={"all":rows,**{s:[r for r in rows if r["camera"]==s] for s in ("left","right")}}
        summary = {k:totals(rr,count) for k,rr in groups.items()}
        for k,g in summary.items():
            for ref in MODELS[1:]:
                pair = metric["groups"][k]["candidate_minus"][ref][EDGE]
                require(abs(g["signed_mae"][ref]-pair["difference"])<1e-15,k)
                g.setdefault("ci95",{})[ref]=pair["ci95"]
        blockgroups=[rows[i:i+32] for i in range(0,len(rows),32)]
        blocks=[]
        for b, rr in enumerate(blockgroups):
            groups_b={"all":rr,**{s:[r for r in rr if r["camera"]==s] for s in ("left","right")}}
            blocks.append(dict(block=b,first=rr[0]["index"],last=rr[-1]["index"],times=[rr[0]["timestamp"],rr[-1]["timestamp"]],
                 groups={k:totals(v,count) for k,v in groups_b.items()},
                 cell_summary={c:totals(rr,count,c) for c in CELLS},
                 camera_cells={s:{c:totals(v,count,c) for c in CELLS} for s,v in groups_b.items() if s!="all"}))
        cells={k:{c:totals(rr,count,c) for c in CELLS} for k,rr in groups.items()}
        full=summary["all"]
        best = min(blocks,key=lambda b:b["groups"]["all"]["contribution_to_full_mae"]["dtg"])
        worst = max(blocks,key=lambda b:b["groups"]["all"]["contribution_to_full_mae"]["dtg"])
        representative=lambda b:min(blockgroups[b["block"]],key=lambda r:abs(frame_delta(r)/(255*r["gradient_samples"])-b["groups"]["all"]["signed_mae"]["dtg"]))
        choices=[("最大单帧损失",max(rows,key=frame_delta)),("最差时间块代表",representative(worst)),("最佳时间块代表",representative(best))]
        examples=[]
        for label,row in choices:
            rgb,support,errors=one(row["index"])
            j=int(np.argmax(grid(errors["candidate"]-errors["dtg"])))
            examples.append((label,row,rgb,support,errors,j))
        figures(examples)
    parts = {k:concentration(rr,count) for k,rr in groups.items()}
    signed=full["signed_numerator"]["dtg"]
    exclusions = {(str(b["block"])):(signed-b["groups"]["all"]["signed_numerator"]["dtg"])/
                  (255*(count-b["groups"]["all"]["gradient_samples"])) for b in blocks}
    packed=gzip.compress(json.dumps(rows,separators=(",",":"),allow_nan=False).encode(),mtime=0)
    row_file=HERE/"Covers_dark_edge_frames.json.gz"
    row_file.write_bytes(packed)
    segments = {"0_63":rows[:64], "64_159":rows[64:160], "160_end":rows[160:], "64_end":rows[64:]}
    save(HERE/"Covers_dark_edge.json",dict(scene=SCENE,seed=0,stage="base",size=[320,240],frames=len(rows),all_and_cameras=summary,
        blocks_of_32=blocks,normalized_4x3_grid=cells,concentration=parts,leave_one_block_out=exclusions,
        chronological_segments={k:totals(v,count) for k,v in segments.items()},
        segment_cells={k:{c:totals(v,count,c) for c in CELLS} for k,v in segments.items()},
        selected_examples=[dict(rule=label,index=row["index"],camera=row["camera"],highlighted_cell=CELLS[j])
                           for label,row,_,_,_,j in examples], recovered_all_native_frame_numerators=True,
        units="Signed candidate minus reference. Positive = candidate has larger error; contribution divides by the full-scene gradient sample count.",
        grid="R1..R3 top to bottom, C1..C4 left to right. Each H/V pair assigned to its left/top endpoint, incl. cross-cell pairs. Coordinates only, post-hoc.",
        scores_sha256=digest(metric_path),metric_source_sha256=refs["metric_source_sha256"],archive_sha256={k:digest(p) for k,p in archives.items()},
        frame_detail=dict(file=row_file.name,sha256=digest(row_file)),script_sha256=digest(__file__)))


if __name__=="__main__":
    main()
