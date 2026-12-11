"""Show four preselected scored views on a shared signed RGB gradient-error scale."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "deployment"))
import evaluate_temporal_anchor_filter as score
import numpy as np
from PIL import Image, ImageDraw, ImageFont

INDICES = (0, 23, 46, 69)
ARMS = ("candidate", "rgb_only")
FIELDS = ("gt", "thermal", *ARMS)
WIDTH, HEIGHT = 320, 240
OUTSIDE = (35, 48, 56)
NEUTRAL = (235, 236, 226)
WORSE = (193, 63, 28)
BETTER = (20, 106, 173)
ROI = (117, 219, 190)


def digest(data):
    return sha256(data).hexdigest()


def checked_evaluation():
    # The measured termination is the prerequisite for opening any scored predictions.
    folder = HERE.parent
    exit_file = folder / "process/quality/exit.json"
    raw = exit_file.read_bytes()
    ex = json.loads(raw)
    if (ex["actual_exit_code"] != 0 or ex["stage"] != "quality" or ex["split"] != "seed0" or
            not ex["finished_utc"] or not ex["pid"] or ex["command"][-2:] != ["--stage", "quality"]):
        raise ValueError("Missing measured successful quality exit")
    bindings = {str(exit_file): digest(raw)}

    def read(path, expected=None):
        b = path.read_bytes()
        d = digest(b)
        if expected and expected != d:
            raise ValueError(f"Changed bound input: {path}")
        bindings[str(path)] = d
        return b

    for path, expected in ex["streams_sha256"].items():
        read(Path(path), expected)
    quality = folder / "quality"
    result = json.loads(read(quality / "result.json"))
    if (result["pid"], result["split"], result["method"]) != (ex["pid"], "seed0", "rgb_thermal_alternation"):
        raise ValueError("Score output does not belong to the completed process")
    inputs = json.loads(read(quality / "inputs.json", result["inputs_sha256"]))
    rows = json.loads(read(quality / "per_view.json", result["per_view_sha256"]))
    src = inputs["sources_sha256"]
    entry = ROOT / "deployment/evaluate_rgb_thermal_alternation.py"
    if src[str(entry)] != ex["entrypoint_sha256"]:
        raise ValueError("Quality entrypoint differs from its process receipt")
    for p in (entry, Path(score.__file__)):
        read(p, src[str(p)])
    functions = score.reference_functions(read(score.METRIC_SOURCE, src[str(score.METRIC_SOURCE)]))
    render_path = folder / "render/render.json"
    render = json.loads(read(render_path, src[str(render_path)]))
    data = json.loads(read(Path(render["manifest"]), render["manifest_sha256"]))
    if len(rows) != len(data["test"]) or len(rows) != 92:
        raise ValueError("Unexpected held-out frame count")
    return bindings, read, inputs, rows, functions, render, data


def edge_values(im, gt, roi):
    residual = im.astype(np.float64) - gt.astype(np.float64)
    dx, dy = np.abs(np.diff(residual, axis=1)), np.abs(np.diff(residual, axis=0))
    masks = (roi[:, :-1] & roi[:, 1:], roi[:-1] & roi[1:])
    return (dx, dy), masks


def edge_map(change, mask):
    # Unit is the mean (over three colors) change in absolute gradient error in 8-bit code values.
    # One theoretical code/channel increment gives a 1/3-code change in the edge mean.
    signed = np.clip(change, -1., 1.)
    endpoint = np.where((signed >= 0)[..., None], BETTER, WORSE)
    u = np.abs(signed)[..., None]
    col = np.rint((1-u)*np.array(NEUTRAL) + u*endpoint).astype(np.uint8)
    field = np.full((HEIGHT, WIDTH, 3), OUTSIDE, dtype=np.uint8)
    part = field[:mask.shape[0], :mask.shape[1]]
    part[mask] = col[mask]
    return Image.fromarray(field)


def map_and_verify(images, name, rows, functions):
    roi = functions["region_masks"](images["gt"], images["thermal"])[score.ROI]
    abs_error = {}
    for arm in ARMS:
        errors, masks = edge_values(images[arm], images["gt"], roi)
        abs_error[arm] = errors
        official = rows[name][arm]["regions"][score.ROI]
        n = 3*sum(int(m.sum()) for m in masks)
        total = sum(float(v[m].sum()) for v, m in zip(errors, masks, strict=True))
        assert n > 0 and n == official["gradient_samples"] and int(roi.sum()) == official["pixels"]
        assert total == official["gradient_abs_error_sum"] and total / n == official["gradient_MAE"]
    maps, counts = [], {}
    for axis, rgb, candidate, mask in zip(("horizontal", "vertical"), abs_error["rgb_only"],
                                         abs_error["candidate"], masks, strict=True):
        signed_sum = (rgb-candidate).sum(axis=2)*255
        # Only integer code differences occur on 8-bit originals. Validate before rounding for display.
        np.testing.assert_allclose(signed_sum, np.rint(signed_sum), rtol=0, atol=2.5e-4)
        display = np.rint(signed_sum).astype(np.int32)
        vals = display[mask]
        counts[axis] = dict(edges=int(mask.sum()), improved=int((vals>0).sum()), worsened=int((vals<0).sum()),
                            unchanged=int((vals==0).sum()), beyond_abs_one_code=int((np.abs(vals)>3).sum()))
        maps.append(edge_map(display/3., mask))
    image = lambda arm: Image.fromarray(np.rint(images[arm]*255).astype(np.uint8))
    roi_panel = Image.fromarray(np.where(roi[...,None], ROI, OUTSIDE).astype(np.uint8))
    deltas = {arm: rows[name][arm]["regions"][score.ROI]["gradient_MAE"] for arm in ARMS}
    return ([image("gt"), roi_panel, image("candidate"), image("rgb_only"), *maps],
            dict(roi_pixels=int(roi.sum()), gradient_samples=n, error=deltas,
                 improvement=deltas["rgb_only"]-deltas["candidate"], direction=counts,
                 mask_sha256=digest(roi.astype("uint8").tobytes())))


def figure(frames):
    fontdir = Path("C:/Windows/Fonts")
    fonts = {(n,b): ImageFont.truetype(str(fontdir / ("msyhbd.ttc" if b else "msyh.ttc")), n)
             for n, b in ((43,True),(22,True),(17,False),(19,False),(25,True),(16,False))}
    left, gap, header, step = 202, 12, 164, 269
    size = (left+6*(WIDTH+gap)+21, header+4*step+148)
    canvas = Image.new("RGB",size,(248,247,242))
    d = ImageDraw.Draw(canvas)
    ink, sub = (30,44,52), (73,89,98)

    def label(x,y,text,size=17,b=False,fill=ink):
        d.text((x,y),text,font=fonts[size,b],fill=fill,anchor="lt")

    label(27,24,"红外几何更新如何改变暗部边缘",43,True)
    label(29,82,"HairDryerDark  ·  seed 0  ·  92 个留出视图中的 4 个预定索引  ·  两种方法均从同一纯 RGB 底座出发并更新中心三轮",19,fill=sub)
    heads = ("RGB 真值","正式评估 ROI","正确配对红外候选","仅 RGB 更新","水平边误差变化","垂直边误差变化")
    for j,h in enumerate(heads):
        label(left+(WIDTH+gap)*j,126,h,22,True)
    for i,(idx,cam,original,panels,rec) in enumerate(frames):
        y = header+i*step
        label(28,y+10,f"视图 {idx:02d}",25,True)
        label(29,y+52,("左相机" if cam=="left" else "右相机")+f"  ·  原帧 {original}",17)
        label(29,y+92,f"ROI 像素  {rec['roi_pixels']:,}",16,fill=sub)
        label(29,y+122,f"梯度样本  {rec['gradient_samples']:,}",16,fill=sub)
        label(29,y+164,"平均净改善  ΔE",16,fill=sub)
        label(29,y+193,f"{rec['improvement']:+.7f}",22,True)
        for j,p in enumerate(panels):
            canvas.paste(p,(left+j*(WIDTH+gap),y))
    y = header+4*step+4
    label(28,y,"读图",22,True)
    d.rectangle((110,y+1,127,y+18),fill=ROI)
    label(136,y,"ROI 像素",17)
    d.rectangle((262,y+1,279,y+18),fill=OUTSIDE)
    label(290,y,"无有效边",17)
    d.rectangle((410,y+1,427,y+18),fill=NEUTRAL,outline=sub)
    label(439,y,"有效边净值为零",17)
    start,length=688,272
    for x in range(length):
        t=x/(length-1)*2-1
        end=BETTER if t>=0 else WORSE
        color=tuple(round((1-abs(t))*a+abs(t)*b) for a,b in zip(NEUTRAL,end))
        d.line((start+x,y,start+x,y+17),fill=color)
    label(start,y+27,"−1 恶化",16)
    label(start+130,y+27,"0",16)
    label(start+210,y+27,"+1 改善",16)
    label(1010,y,"色阶单位为 8 位码值，三通道取平均；所有帧共用 ±1，超出量程按端点色显示。",17)
    label(29,y+73,"边的两端均须落入 ROI，每条边贡献三个通道样本；水平边画在左端，垂直边画在上端。ΔE = 仅 RGB 梯度 MAE − 候选梯度 MAE，按原评分 0–1 单位统计。",17)
    label(29,y+105,"真值和两张预测图使用原始 8 位 RGB、相同亮度。差值图为定位细微误差所作的可视化放大，不代表肉眼可见的差异。",17,fill=sub)
    return canvas, {str(fontdir/f):digest((fontdir/f).read_bytes()) for f in ("msyh.ttc","msyhbd.ttc")}


def run():
    bindings, read, inputs, rows, functions, render, manifest = checked_evaluation()
    frames = []
    records = {}
    for i in INDICES:
        name = f"{i:05d}.png"
        view = manifest["test"][i]
        match = re.fullmatch(r"Hair_dryer_dark_(left|right)_rgb_(\d{4})\.png", Path(view["rgb"]).name)
        assert match and render["frames"][i]["manifest_rgb_identity"] == view["rgb"]
        images, source_png = {}, {}
        for k in FIELDS:
            path = Path(inputs["folders"][k]) / name
            b = read(path, inputs["png_sha256"][k][name])
            if k in ARMS:
                assert render["frames"][i]["filename"] == name and digest(b) == render["frames"][i]["png_sha256"][k]
            images[k] = functions["read_rgb"](io.BytesIO(b))
            source_png[k] = str(path)
        panels, rec = map_and_verify(images, name, rows, functions)
        cam, t = match[1], int(match[2])
        records[name] = dict(camera=cam, original_frame=t, png=source_png, **rec)
        frames.append((i,cam,t,panels,rec))
    canvas, fonts = figure(frames)
    target = HERE / "roi_gradient_changes.png"
    canvas.save(target)
    proof = dict(method="rgb_thermal_alternation",split="seed0",quality_process_verified=True,
                 fixed_indices=INDICES,positive_is="smaller candidate RGB gradient MAE",map_scale_codes=[-1,1],
                 display_statistic="RGB-only minus candidate absolute gradient error, three-channel mean of signed differences in 8-bit codes per edge",
                 outside="invalid edge for the shown direction",masks_from="deployment/evaluate.py::region_masks",
                 counts_unit="spatial edges per direction; each contributes three scalar gradient samples",
                 source_sha256={**bindings,str(Path(__file__).resolve()):digest(Path(__file__).read_bytes())},
                 fonts_sha256=fonts,frames=records,output_sha256=digest(target.read_bytes()),pixels=list(canvas.size))
    (HERE/"bindings.json").write_text(json.dumps(proof,indent=2,allow_nan=False)+"\n",encoding="utf8")


def self_check():
    gt = np.zeros((HEIGHT,WIDTH,3),np.float32)
    roi = np.zeros(gt.shape[:2],bool)
    roi[:2,:2] = True
    candidate, rgb = gt.copy(), gt.copy()
    rgb[0,0,0] = 1/255
    candidate[1,1,2] = 3/255
    funcs = score.reference_functions(score.METRIC_SOURCE.read_bytes())
    official = {a:{"regions":{score.ROI:funcs["region_error"](im,gt,roi)}} for a,im in zip(ARMS,(candidate,rgb))}
    funcs["region_masks"] = lambda a,b:{score.ROI:roi}
    panels, rec = map_and_verify(dict(gt=gt,thermal=gt,candidate=candidate,rgb_only=rgb),"toy",{"toy":official},funcs)
    assert rec["gradient_samples"]==12
    for key in ("horizontal","vertical"):
        assert rec["direction"][key]["improved"]==1 and rec["direction"][key]["worsened"]==1
    for panel in panels[-2:]:
        assert panel.getpixel((1,0) if panel is panels[-1] else (0,1))==WORSE
        assert panel.getpixel((2,2))==OUTSIDE
    print("Synthetic ROI and signed horizontal/vertical edge maps match the scorer.")


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--self-check",action="store_true")
    self_check() if args.parse_args().self_check else run()
