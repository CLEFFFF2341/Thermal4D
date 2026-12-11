"""Collect the frozen, independently verified input geometries for the eleven additional DTG scenes."""
from pathlib import Path
import hashlib
import json
from plyfile import PlyData

HERE=Path(__file__).resolve().parent/"geometry"
ROOT=HERE.parents[2]


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def collect():
    args=ROOT.parent/"DTG/arguments"
    names=sorted({p.stem for room in ("MeetingRoom","Lab") for p in (args/room).glob("*.py")
                  if p.stem not in ("PourHotWater","default") and not p.stem.endswith("_smoke")})
    assert len(names)==11
    lines=["# 其余 11 个 DTG 场景的相机和初始点云", "",
           "每行是一套已经冻结的几何，由 DTG 和 FasterGS4D＋IR 共同使用。定位覆盖率只计算由关键帧建图或 PnP 独立定位的训练帧。其余训练帧和所有留出视图使用同一机位的时间轨迹。", "",
           "| 场景 | 已定位 / 训练 | 留出 | 点数 | 特征区域 | 留出的 PnP 候选中位误差（px） | 已发布相机 / 校正相机的跨侧极线中位误差（px） |",
           "|---|---:|---:|---:|---|---:|---:|"]
    for name in names:
        folder=HERE/name
        ready=read(folder/"ready.json")
        reg=read(folder/"registration.json")
        epi=read(folder/"epipolar.json")
        manifest=read(folder/"alignment.json")
        assert epi["alignment_sha256"]==ready["alignment_sha256"]==sha(folder/"alignment.json")
        assert ready["registration_sha256"]==sha(folder/"registration.json")
        assert sha(folder/"points3d.ply")==ready["points_sha256"] and len(PlyData.read(folder/"points3d.ply")["vertex"])==ready["points"]
        assert ready["source_png_sha256"]==sha(folder/"source_png_sha256.json")
        assert ready["aligned_png_sha256"]==sha(folder/"aligned_png_sha256.json")
        assert all(ready[f"{s}_frames"]==len(manifest[s]) for s in ("train","test"))
        # The lag-one summary identifies cross-rig observations only when every adjacent train pair switches side.
        train=manifest["train"]
        assert all(("_right_" in a["rgb"].lower())!=("_right_" in b["rgb"].lower()) for a,b in zip(train[:-1],train[1:]))
        assert ready["native_pixel_agreement_images"]==2*(len(train)+len(manifest["test"]))
        assert ready["geometry_test_pixels_read"]==ready["geometry_thermal_pixels_read"]==0
        sample=epi["train_index_lags"]["1"]
        label="外围背景" if ready["profile"].startswith("border") else "整图"
        lines.append(f"| [{name}]({name}/ready.json) | {reg['localized_train']}/{len(train)} | {ready['test_frames']} | "
                     f"{ready['points']:,} | {label} | {reg['validation_px_p10_p50_p90'][1]:.2f} | "
                     f"{sample['published']['median_px']:.2f} / {sample['recovered']['median_px']:.2f} |")
    lines+=["", "极线误差使用未入关键帧地图的训练 RGB，在两幅图均选取 PnP 拟合留出的空间格，找双向一致的 SIFT 匹配，并计算同一匹配在已发布相机和校正相机下的 Sampson 距离。误差统一在 320×240 的像素坐标上衡量。"
            "原图、缩放图、校正矩阵、点云哈希和每幅训练视图的核验均可从场景目录查阅。[准备方法与选择准则](README_zh.md)"]
    (HERE/"SUMMARY_zh.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    collect()
