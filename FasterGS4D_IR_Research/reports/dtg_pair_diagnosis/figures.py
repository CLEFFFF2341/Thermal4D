"""Visualize archived 30k test predictions. All PSNRs use the original PNGs."""
import gzip
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, patches
import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SUITE = ROOT / "reports/dtg_cross_scene"
FONT = Path("C:/Windows/Fonts/msyh.ttc")
if FONT.is_file():
    font_manager.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams.update({"axes.unicode_minus": False, "figure.facecolor":"white", "font.size":10})


def frame_rows(name):
    return json.loads(gzip.decompress((SUITE/name/"rows.json.gz").read_bytes()))["test"]


def gap(row):
    return row["dtg_base"]["psnr_db"] - row["faster_base"]["psnr_db"]


def representative(rows, start, stop):
    sample = rows[start:stop]
    middle = np.median([gap(r) for r in sample])
    return min(sample, key=lambda r:abs(gap(r)-middle))


def strongest_box(delta, size, sign):
    integral = np.pad(delta.cumsum(0).cumsum(1), ((1,0),(1,0)))
    total = integral[size:,size:] + integral[:-size,:-size] - integral[:-size,size:] - integral[size:,:-size]
    y,x = np.unravel_index(np.argmax(sign*total),total.shape)
    return int(x),int(y)


def frame_panel(name):
    rows = frame_rows(name)
    if name == "Bacon":
        examples = [("早段中位", representative(rows,0,152)), ("反向极值", min(rows,key=gap)),
                    ("后段中位", representative(rows,380,456)), ("最大差距", max(rows,key=gap))]
    else:
        examples = [("闭合段中位",representative(rows,78,234)), ("最大差距",max(rows,key=gap)),
                    ("末段中位",representative(rows,546,624))]
    data = Path(json.loads((SUITE/"geometry"/name/"ready.json").read_bytes())["faster_dataset"])
    art = ROOT / "artifacts/dtg_cross_scene" / name
    fig, axes = plt.subplots(len(examples),5,figsize=(13,2.15*len(examples)+.9),
                             gridspec_kw={"width_ratios":[1.6,1.6,1,1,1]})
    fig.subplots_adjust(left=.085,right=.988,top=.91,bottom=.084,wspace=.04,hspace=.12)
    titles = ["RGB 真值与取样框","误差差值（全图）","真值局部","Faster＋IR 局部","DTG 局部"]
    for ax,title in zip(axes[0],titles):
        ax.set_title(title,color="#203043",fontsize=11)
    metadata = []
    with ZipFile(art/"faster/base/test_rgb.zip") as zf, ZipFile(art/"dtg/base/test_rgb.zip") as zd:
        for k,(reason,row) in enumerate(examples):
            idx = row["index"]
            entry = f"{idx:05d}.png"
            gt = np.asarray(Image.open(data/"rgb"/row["rgb"]).convert("RGB"))
            fast = np.asarray(Image.open(BytesIO(zf.read(entry))).convert("RGB"))
            dtg = np.asarray(Image.open(BytesIO(zd.read(entry))).convert("RGB"))
            sf = ((fast.astype(np.int32)-gt)**2).sum(2)
            sd = ((dtg.astype(np.int32)-gt)**2).sum(2)
            assert (sf.sum(),sd.sum()) == (row["faster_base"]["sse_u8"],row["dtg_base"]["sse_u8"])
            size = 64
            x,y = strongest_box(sf-sd, size, np.sign(gap(row)))
            sel = np.s_[y:y+size, x:x+size]
            axes[k,0].imshow(gt)
            im = axes[k,1].imshow(np.sqrt(sf/3)-np.sqrt(sd/3),cmap="RdBu_r",vmin=-24,vmax=24,
                                  interpolation="nearest")
            for ax in axes[k,:2]:
                ax.add_patch(patches.Rectangle((x-.5,y-.5),size,size,fill=False,edgecolor="#53ed64",linewidth=1.4))
            for ax,arr in zip(axes[k,2:],(gt,fast,dtg)):
                ax.imshow(arr[sel],interpolation="nearest")
            for ax in axes[k]:
                ax.set_xticks([]); ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
            camera = "左" if row["camera"]=="left" else "右"
            axes[k,0].set_ylabel(f'{reason}\n#{idx} · {camera}机位\n{gap(row):+.2f} dB',rotation=0,
                                 ha="right",va="center",labelpad=7,color="#233246",fontsize=9)
            db_box = float((sf[sel]-sd[sel]).sum() * gap(row) / (sf.sum()-sd.sum()))
            metadata.append(dict(index=idx,camera=row["camera"],selection=reason,gap_db=gap(row),
                                 xyxy=[x,y,x+size,y+size],box_db=db_box))
    bar = fig.colorbar(im,cax=fig.add_axes((.235,.043,.21,.011)),orientation="horizontal",ticks=(-24,0,24),extend="both")
    bar.ax.tick_params(labelsize=8,length=2)
    fig.text(.475,.039,"蓝：DTG 误差较大     红：Faster＋IR 误差较大（8 位 RGB 像素 RMSE 之差）",
             fontsize=9,color="#233246")
    fig.savefig(HERE/f"{name}_frames.png",dpi=145,bbox_inches="tight",pad_inches=.10)
    plt.close(fig)
    return metadata


def time_plot():
    fig,axes=plt.subplots(2,1,figsize=(10,5.4),layout="constrained")
    for ax,name in zip(axes,("Bacon","HotPressMachine")):
        rows=frame_rows(name)
        ax.axhline(0,color="#687681",lw=.8)
        for side,label,color in (("left","左机位","#2a79a9"),("right","右机位","#cf7730")):
            subset=[r for r in rows if r["camera"]==side]
            ax.plot([r["index"] for r in subset],[gap(r) for r in subset],color=color,alpha=.68,lw=.8,label=label)
        step=len(rows)//8
        values=[np.mean([gap(r) for r in rows[i:i+step]]) for i in range(0,len(rows),step)]
        ax.stairs(values,np.arange(9)*step,color="#182a41",lw=2,label=f"每 {step} 帧均值",baseline=None)
        ax.set_xlim(0,len(rows));ax.set_ylabel("DTG − Faster＋IR (dB)")
        ax.set_title(name,loc="left",fontsize=12,fontweight="bold")
        ax.grid(axis="y",alpha=.16)
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(ncol=3,loc="upper left",fontsize=8,frameon=False)
    axes[-1].set_xlabel("官方留出帧索引（从 0 开始）")
    fig.savefig(HERE/"time_gaps.png",dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    examples = {name:frame_panel(name) for name in ("Bacon","HotPressMachine")}
    (HERE/"example_frames.json").write_text(json.dumps(examples,indent=2,ensure_ascii=False)+"\n",encoding="utf8",newline="\n")
    time_plot()
