"""Write Bacon's native-only comparison from check-point-bound full-test receipts."""
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
PSNR = "psnr_db"
EDGE = "dark_thermal_edge_gradient_mae"
LABELS = {"faster_ir_native":"原版 Faster＋IR", "faster_rgb_native":"纯 RGB Faster",
          "faster_ir_virtual":"每批加入一个虚拟训练视图", "faster_ir_foreground":"动态前景损失",
          "stereo_temporal":"带时间的立体点", "stereo_velocity":"带初速度的立体点",
          "time_windows":"三个时间窗专家","time_windows_rgb":"三个时间窗（纯 RGB）", "stereo_temporal_timecolor":"立体点＋逐高斯时变 RGB",
          "stereo_velocity_timecolor":"速度立体点＋逐高斯时变 RGB",
          "faster_ir_relocate":"按训练残差重分配失活高斯",
          "faster_ir_relocate_pre_reset":"透明度重置前测量残差并重分配"}


def read(path):
    return json.loads(path.read_bytes())


def interval(values,digits):
    center,(lo,hi)=values["difference"],values["ci95"]
    return f"{center:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def create():
    records = {}
    for route in ("native","motion","virtual","windows","windows/rgb_controls","appearance"):
        for path in (HERE/route/"Bacon").rglob("train.json"):
            r = read(path)
            sha = r.get("checkpoint_sha256")
            if sha:
                records[sha] = (path,r)
    lines = ["# Bacon 的原生高斯对照", "",
        "所有主预测由高斯权重、查询相机和时间直接生成。每次训练共 30,000 步，608 张留出图全部参与评分。相对差均为当前方法减去原版 DTG 种子 0。全图 PSNR 越高越好，暗部热边缘 MAE 越低越好。方括号给出连续 32 帧分块配对的 95% 区间。", "",
        "| 方法 | 种子 | 全图 PSNR | 暗边 MAE | 对 DTG 的 ΔPSNR [95%] | 对 DTG 的 ΔMAE [95%] | 训练（分钟） |",
        "|---|---:|---:|---:|---|---|---:|"]
    faster = read(HERE.parent/"dtg_cross_scene/Bacon/faster/train.json")
    dtg = read(HERE.parent/"dtg_cross_scene/Bacon/dtg/train.json")
    for label,source,train in (("原版 DTG","dtg_base",dtg),("原版 Faster＋IR","faster_base",faster)):
        m = read(HERE/"transport/Bacon_bands.json")["metrics"][source]
        lines.append(f"| {label} | 0 | {m[PSNR]:.4f} | {m[EDGE]:.7f} | — | — | {train['seconds_including_preload_and_save']/60:.2f} |")
    control=HERE/"dtg/Bacon/seed1"
    if (control/"metrics.json").is_file():
        trained=read(control/"train.json")
        result=read(control/"metrics.json")
        m=result["groups"]["all"]["models"]["candidate"]
        d=result["groups"]["all"]["candidate_minus"]["dtg"]
        lines.append(f"| [原版 DTG](dtg/Bacon/seed1/metrics.json) | 1 | {m[PSNR]:.4f} | {m[EDGE]:.7f} | {interval(d[PSNR],3)} | {interval(d[EDGE],6)} | [{trained['seconds_including_preload_and_save']/60:.2f}](dtg/Bacon/seed1/train.json) |")
    for path in sorted((HERE/"results/Bacon").glob("*/*/base/metrics.json")):
        r = read(path)
        m = r["groups"]["all"]["models"]["candidate"]
        d = r["groups"]["all"]["candidate_minus"]["dtg"]
        tpath, train = records[r["source"]["checkpoint_sha256"]]
        elapsed = train.get("seconds_including_preload_and_save",train.get("seconds_including_setup_and_save"))
        label=LABELS.get(r["method"],r["method"])
        lines.append(f"| [{label}]({path.relative_to(HERE).as_posix()}) | {r['seed']} | {m[PSNR]:.4f} | {m[EDGE]:.7f} | {interval(d[PSNR],3)} | {interval(d[EDGE],6)} | [{elapsed/60:.2f}]({tpath.relative_to(HERE).as_posix()}) |")
    lines.extend(["", "训练栏取运行收据中的加载、优化和保存耗时。独立生成候选点、虚拟视图、掩膜、推理和评分的耗时另记。立体点种子 0 的时间由最终输出与启动时间戳复核。速度立体点训练有 17.78 秒冻结渲染共用 GPU。各次测得时间用于了解开销。"])
    (HERE/"NATIVE_zh.md").write_text("\n".join(lines)+"\n",encoding="utf8",newline="\n")


if __name__=="__main__":
    create()
