"""Plot the matched-camera, block-averaged native PSNR curves."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

HERE=Path(__file__).resolve().parent
font=FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
plt.rcParams["font.family"]=font.get_name()
plt.rcParams["axes.unicode_minus"]=False


def main():
    path=HERE/"fit/per_view.json"
    binding=json.loads((HERE/"fit/result.json").read_bytes())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==binding["fit_frames_sha256"]
    rows=json.loads(path.read_bytes())
    fig,axes=plt.subplots(2,1,figsize=(10.5,6.2),sharex=True,sharey=True,layout="constrained")
    for ax,(split,title) in zip(axes,(("train","训练相机"),("test","同一时刻的留出相机")),strict=True):
        chosen=sorted((r for r in rows if r["split"]==split),key=lambda r:r["index"])
        assert [r["index"] for r in chosen]==list(range(808))
        for arm,label,color,style in (("dtg","原版 DTG","#174e7a","-"),
                                      ("faster_base","FasterGS4D＋IR 初训","#94853a","--"),
                                      ("faster_refined","FasterGS4D＋IR 精修","#b03c52","-")):
            blocks=[chosen[i:i+32] for i in range(0,len(chosen),32)]
            x=[np.mean([r["index"]+1 for r in b]) for b in blocks]
            y=[np.mean([r["psnr"][arm] for r in b]) for b in blocks]
            ax.plot(x,y,ls=style,linewidth=2.2,color=color,label=label)
        ax.set_title(title,loc="left",fontsize=12)
        ax.set_ylabel("RGB PSNR（dB）")
        ax.grid(axis="y",color="#dfe5e8",linewidth=.85)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].legend(ncol=3,loc="upper right",frameon=False,fontsize=9)
    axes[1].set_xlabel("场景时间序号（每点取连续 32 帧的均值，末组 8 帧）")
    axes[1].set_xlim(1,808)
    fig.suptitle("PourHotWater 的拟合差距在训练相机上已经出现",fontsize=16)
    fig.savefig(HERE/"fit_by_time.png",dpi=160,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
