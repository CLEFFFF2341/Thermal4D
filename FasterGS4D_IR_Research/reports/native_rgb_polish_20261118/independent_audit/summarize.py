"""Write the Chinese readout for completed measured phases and verify the local LPIPS weight files."""
import argparse
from pathlib import Path
from audit import ALIGNED, DTG, HERE, MAP, REPORT, ROOT, load, sha

LABEL={"matched_ir":"配对 IR 底座＋RGB 精修","pure_rgb":"纯 RGB 底座＋RGB 精修","native_ir":"原生 IR 0.1",
       "native_rgb":"原生纯 RGB","val_uniform":"内部 uniform","dtg":"DTG"}
SPLITS=("seed0","seed1","official")
TITLE={"seed0":"内部 seed0","seed1":"内部 seed1","official":"官方"}
MEAS={"gradient_MAE":"主区域梯度 MAE","PSNR":"全图 PSNR（dB）","SSIM":"全图 SSIM","vgg":"LPIPS-VGG","alex":"LPIPS-Alex"}
CAL=ROOT/"reports/lpips_opencv_single_frame_20261118/result.json"


def check_split_membership():
    official=load(ALIGNED/"data/HairDryerDark/alignment.json")
    inner=load(ROOT/"data/validation/alignment.json")

    def views(rows):
        return [(Path(row["rgb"]).name,Path(row["thermal"]).name,row["timestamp"],row["focal"],row["c2w"])
                for row in rows]

    train,test=views(official["train"]),views(official["test"])
    assert len(train)==len(test)==736 and len({row[0] for row in train+test})==1472
    assert len({row[1] for row in train+test})==1472
    for t,(a,b) in enumerate(zip(train,test,strict=True)):
        assert a[2]==b[2]==t/736
        for filename_a,filename_b in zip(a[:2],b[:2],strict=True):
            assert {filename_a.split("_")[3],filename_b.split("_")[3]}=={"left","right"}
    assert views(inner["train"])==[r for t,r in enumerate(train) if t%16 not in (6,9)]
    assert views(inner["test"])==[r for t,r in enumerate(train) if t%16 in (6,9)]


def guard_backend(split):
    spec=load(REPORT/split/"lpips/sources.json")
    assert spec["calibration_sha256"]==sha(CAL) and spec["script_sha256"]==sha(ROOT/"deployment/evaluate_native_rgb_polish.py")
    assert spec["measured_networks_source_sha256"]==sha(ROOT/"deployment/evaluate_thermal_radiance_lpips.py")
    for key,h in spec["weight_sha256"].items():
        data=("packages/lpips/weights/v0.1" if key in ("vgg.pth","alex.pth") else "torch/hub/checkpoints")
        assert sha(DTG/".runtime"/data/key)==h


def difference(table,metric,a,b):
    key=a+"_minus_"+b
    if key in table[metric]:
        t=table[metric][key]
        return t["difference"],t["ci95"]
    t=table[metric][b+"_minus_"+a]
    return -t["difference"],[-t["ci95"][1],-t["ci95"][0]]


def draw(completed):
    legacy=load(HERE/"legacy.json")
    check_split_membership()
    sources={}
    for name in ["legacy.json",*(f"{s}_{stage}.json" for s in completed for stage in ("quality","lpips"))]:
        proof=load(HERE/name)
        assert proof["audit_code_sha256"]==sha(HERE/"audit.py")
        assert proof["protocol_sha256"]==sha(ROOT/"reports/NATIVE_RGB_POLISH_PROTOCOL_zh.md")
        for path,expected in proof["source_sha256"].items():
            if path not in sources:
                sources[path]=sha(path)
            assert sources[path]==expected
    all_data={}
    for split in completed:
        q,p=[load(HERE/f"{split}_{stage}.json") for stage in ("quality","lpips")]
        assert q["split"]==p["split"]==split and q["views"]==p["views"]
        guard_backend(split)
        all_data[split]=(q,p)
    if "seed1" in all_data:
        assert all(all_data["seed0"][0][k]==all_data["seed1"][0][k] for k in ("decoded_rgb_sha256","decoded_thermal_sha256","training_views","total_scalar_gradient_samples"))
    lines=["# 两阶段 RGB 精修基准的独立数字核查","",
           "每个划分的五组使用完全相同的 RGB 和热图真值、320×240 分辨率及评估代码。"
           "第二阶段两组模型只用训练 RGB 精修，分别导出原生检查点并重新加载渲染。"
           "这里按实际退出记录和逐帧文件重算汇总与配对区间。"]
    if "official" in all_data:
        q,p=all_data["official"]
        a=q["table"]["matched_ir"]; ir=q["table"]["native_ir"]; dtg=q["table"]["dtg"]
        red=lambda d:100*(1-a["gradient_MAE"]/d["gradient_MAE"])
        result="达到" if q["official_local_goal_met"] else "未达到"
        lines+=["",f"**官方 736 帧。** 两阶段 IR 的主区域梯度误差为 **{a['gradient_MAE']:.10f}**，相对旧 IR 的误差降幅为 "
                f"**{red(ir):+.3f}%**，相对 DTG 为 **{red(dtg):+.3f}%**。本轮{result}登记的局部重建目标。"
                f"两阶段 IR 与 DTG 的全图 PSNR 为 {a['PSNR']:.5f} 与 {dtg['PSNR']:.5f} dB，相差 {a['PSNR']-dtg['PSNR']:+.5f} dB。"]
    lines+=["","## 五组统一结果","",
            "| 划分 | 模型 | 主区域梯度 MAE ↓ | PSNR（dB）↑ | SSIM ↑ | VGG ↓ | Alex ↓ |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for split,(q,p) in all_data.items():
        for g,quality in q["table"].items():
            lp=p["table"][g]
            lines.append(f"| {TITLE[split]} | {LABEL[g]} | {quality['gradient_MAE']:.10f} | {quality['PSNR']:.6f} | "
                         f"{quality['SSIM']:.7f} | {lp['vgg']:.7f} | {lp['alex']:.7f} |")
    lines+=["","## 两臂相同预算精修后的差值","",
            "以下差值为「配对 IR 底座＋RGB 精修」减「纯 RGB 底座＋RGB 精修」。每个划分内按时序分成 23 个不重叠块"
            "（内部每块 4 帧、官方每块 32 帧），配对有放回抽样 2,000 次，随机种子 20261114。"
            "区间采用 2.5% 与 97.5% 分位数。主误差按有效边的实际样本数加权，其余指标为帧均值。","",
            "| 指标 | "+" | ".join(TITLE[x]+" 差值 [95% 区间]" for x in completed)+" |",
            "| --- |"+" ---: |"*len(completed)]
    for metric,label in MEAS.items():
        values=[]
        for q,p in all_data.values():
            pt,(lo,hi)=difference({**q["paired"],**p["paired"]},metric,"matched_ir","pure_rgb")
            values.append(f"{pt:+.7g} [{lo:+.7g}, {hi:+.7g}]")
        lines.append(f"| {label} | "+" | ".join(values)+" |")
    lines+=["","## 两个起点各自的精修收益","",
            "| 划分 | 精修臂减其原生底座 | 主误差差值 [95% 区间] | 全图 PSNR 差（dB）[95% 区间] | VGG 差 | Alex 差 |",
            "| --- | --- | ---: | ---: | ---: | ---: |"]
    for split,(q,p) in all_data.items():
        pairs=[("matched_ir","native_ir"),("pure_rgb","native_rgb")]
        if split=="official":
            pairs.append(("matched_ir","dtg"))
        for a,b in pairs:
            v=[]
            for k in ("gradient_MAE","PSNR","vgg","alex"):
                d,(l,h)=difference({**q["paired"],**p["paired"]},k,a,b)
                v.append(f"{d:+.7g} [{l:+.7g}, {h:+.7g}]" if len(v)<2 else f"{d:+.7g}")
            lines.append(f"| {TITLE[split]} | {LABEL[a]} 减 {LABEL[b]} | "+" | ".join(v)+" |")
    lines+=["","把 IR 底座从精修中获得的变化减去纯 RGB 底座的同项变化，可以比较两个起点对精修的响应。负的主误差差值表示 IR 底座的误差下降更多。","",
            "| 划分 | 主误差的精修改变量之差 [95% 区间] | PSNR 的精修改变量之差（dB）[95% 区间] |",
            "| --- | ---: | ---: |"]
    interaction="matched_ir_minus_native_ir__minus__pure_rgb_minus_native_rgb"
    for split,(q,p) in all_data.items():
        def delta(k):
            x=q["paired"][k][interaction]
            return f"{x['difference']:+.7g} [{x['ci95'][0]:+.7g}, {x['ci95'][1]:+.7g}]"
        lines.append(f"| {TITLE[split]} | {delta('gradient_MAE')} | {delta('PSNR')} |")
    lines+=["","## 与 11 月 13 日原三方的口径","",
            "原三方将同一份 DTG 的 metrics.py 用于 736 张官方测试 RGB，"
            "逐帧计算全图 PSNR、SSIM、LPIPS-VGG、LPIPS-Alex，再对帧求均值。"
            "独立读回三组原表与全套帧名，逐组重算这四列。以 NumPy float32 代替 PyTorch 帧均值归约，"
            "与原报告各项的最大差值是 "
            f"{max(abs(s['delta']) for g in legacy['original_rgb_results'].values() for s in g.values()):.3g}。"
            "DTG 独立复现目录与三方归档的 DTG 四项逐帧数字全部相同。"
            "三组各自的 736 张 GT 与官方清单解码后的像素全部相同，PNG 编码字节均有差别。"
            "[原三方逐帧表核验](legacy.json)","",
            "原脚本将 RGB8 转为 [0,1] 的三通道 float32，PSNR 使用每帧全部像素的均方误差。"
            "SSIM 使用逐通道 11×11、σ=1.5 的高斯窗、零填充、未作样本协方差修正，常数为 0.01² 和 0.03²。"
            "新实现用 NumPy 和 OpenCV 复算同一定义。11 月 14 日依据旧输出定位了暗部热结构。"
            "该区域取 GT RGB 亮度低于 0.2 和 GT 热图强边缘膨胀的交集，计入两端均在区域内的水平、垂直 RGB 三通道前向差分。"
            "这一列是在原三方全图指标之外添加的区域指标。","",
            "LPIPS 保留 DTG 的 [0,1] 输入及 v0.1 缩放层。旧表使用 PyTorch，新表五组统一用单线程 OpenCV-DNN。"
            "已核对 VGG16、AlexNet 主干和两个 v0.1 线性读出的本地权重文件哈希。"
            "对每个划分三组已有基线，将新 CPU 分数逐帧与其旧表对齐，保留下列后端间最大绝对差。","",
            "| 划分 | 梯度 MAE | PSNR（dB） | SSIM | VGG | Alex |","| --- | ---: | ---: | ---: | ---: | ---: |"]
    for split,(q,p) in all_data.items():
        values=[]
        for k in MEAS:
            ref=p if k in ("vgg","alex") else q
            values.append(f"{max(o[k]['max_absolute'] for o in ref['legacy_baseline_parity'].values()):.6g}")
        lines.append("| "+TITLE[split]+" | "+" | ".join(values)+" |")
    lines+=["","两个内部训练种子复用同一组 644 个优化视图及同一组 92 个留出视图。正式划分使用 DTG 的 736 个训练视图"
            "和相应时刻另一台相机的 736 个测试视图。时序区间描述固定模型、固定场景内的变化。"
            "第一阶段配对红外改变了训练目标、计算量和最终点云，第二阶段的匹配只固定 RGB 精修预算。"
            "该比较不能单独识别正确热时序的因果贡献，也没有估计跨场景不确定性。","",
            "逐帧复核直接读取预测 PNG 和清单真值，独立复算 PSNR、区域误差与样本数。从归档逐帧 SSIM 和两种 LPIPS "
            "重算总体及配对区间。单个指标的 10 对模型和一个精修差分之差均与评分程序的计算一致。"
            "数值记录保存逐源 SHA、逐组后端差值和对应进程退出。"]
    for split in completed:
        lines.append(f"[{TITLE[split]} 质量]({split}_quality.json) · [{TITLE[split]} LPIPS]({split}_lpips.json)")
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("splits",nargs="+",choices=SPLITS)
    args=cli.parse_args()
    assert tuple(args.splits)==SPLITS[:len(args.splits)]
    (HERE/"AUDIT_zh.md").write_text(draw(args.splits),encoding="utf8")
