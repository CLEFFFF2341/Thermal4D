"""Produce the cross-scene table and figure from confirmed paired evaluations."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

HERE=Path(__file__).resolve().parent
TRANSPORT=HERE/"transport"
SCENES=("Bacon","HotPressMachine","Covers","Heatingtable","HairDryerDark","PourHotWater")


def read(path):
    return json.loads(path.read_bytes())


def primary(path):
    d=read(path)
    m=d["metrics"]
    result={"frames":d["frames"],"models":m,"source":path.relative_to(HERE).as_posix(),"contrasts":{}}
    for comparator, bounds in d["paired_ci95_faster_ir_minus"].items():
        result["contrasts"][comparator]={}
        for k,ci in bounds.items():
            field="dark_thermal_edge_gradient_mae" if k=="gradient_sum_u8" else k
            result["contrasts"][comparator][field]={"difference":m["faster_ir"][field]-m[comparator][field],
                                                   "ci95":ci}
    return result


def overview():
    runs={}
    for name in SCENES:
        folder=TRANSPORT/"variants/pour0" if name=="PourHotWater" else TRANSPORT
        initial=primary(folder/f"{name}_bands.json")
        runs[name]={"0":initial}
        label={"Bacon":"bacon_s1","HotPressMachine":"hotpress_s1"}.get(name)
        if label:
            path=TRANSPORT/"variants"/label/f"{name}_bands.json"
            if path.is_file():
                runs[name]["1"]=primary(path)
    out={"seed0_dtg_comparison":runs,"native_Bacon":{},"quarter_reference_bank":{}}
    for path in sorted((HERE/"results/Bacon").glob("*/*/base/metrics.json")):
        d=read(path)
        out["native_Bacon"][d["method"]+"_s"+str(d["seed"])]={
            "models":d["groups"]["all"]["models"],"comparison":d["groups"]["all"]["candidate_minus"],
            "source":path.relative_to(HERE).as_posix()}
    repeated_dtg = HERE / "Bacon_crossed_seeds.json"
    if repeated_dtg.is_file():
        out["independent_DTG_Bacon"] = read(repeated_dtg)
    native = {}
    for name in SCENES:
        native[name] = {}
        for seed in (0,1):
            path = HERE/"results"/name/"time_windows"/f"seed{seed}"/"base/metrics.json"
            if path.exists():
                score = read(path)["groups"]["all"]
                native[name][str(seed)] = dict(models=score["models"],contrasts={"dtg_base":score["candidate_minus"]["dtg"]})
    out["native_window_comparison"] = native
    for name in ("Bacon","HotPressMachine"):
        d=read(HERE/"spacing"/f"{name}.json")
        out["quarter_reference_bank"][name]={k:d[k] for k in ("retained_reference_frames","full_training_frames","models")}
    (HERE/"OVERVIEW.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    plot(runs,"原生 DTG（种子 0）与参考图辅助的 FasterGS4D＋IR",HERE/"paired_gains.png")
    plot(native,"原生 DTG（种子 0）与三个时间窗的 FasterGS4D＋IR",HERE/"native_gains.png")


def plot(runs, title, path):
    font=Path("C:/Windows/Fonts/msyh.ttc")
    if font.is_file():
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"]=font_manager.FontProperties(fname=font).get_name()
    plt.rcParams["axes.unicode_minus"]=False
    fig,axes=plt.subplots(1,2,figsize=(11.4,4.3),sharey=True,layout="constrained")
    for a,key,scale,panel in zip(axes,("psnr_db","dark_thermal_edge_gradient_mae"),(1,-1000),
            ("全图 PSNR 增益（dB）","暗部热边缘误差降低量（单位 0.001）")):
        a.axvline(0,color="#7c8790",linewidth=.9)
        for i,name in enumerate(SCENES):
            for seed,offset,color,marker in (("0",-.09,"#007b78","o"),("1",.1,"#d27309","s")):
                if seed not in runs[name]:
                    continue
                metric=runs[name][seed]["contrasts"]["dtg_base"][key]
                mean=metric["difference"]*scale
                lo,hi=sorted(np.asarray(metric["ci95"])*scale)
                a.plot([lo,hi],[i+offset]*2,color=color,lw=2)
                a.plot(mean,i+offset,marker=marker,color=color,ms=6,label=("Faster 种子 "+seed if i==0 else None))
        a.set_title(panel,fontsize=12)
        a.set_yticks(range(len(SCENES)),SCENES)
        a.grid(axis="x",alpha=.18)
        a.spines[["top","right","left"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(),frameon=False,loc="outside lower center",ncols=2)
    fig.suptitle(title+" · 正值均为 Faster 更优",fontsize=13)
    fig.savefig(path,dpi=155)
    plt.close(fig)


if __name__=="__main__":
    overview()
