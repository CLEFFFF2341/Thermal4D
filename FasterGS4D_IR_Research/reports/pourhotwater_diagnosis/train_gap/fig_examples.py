"""Plot native 30k training views nearest each camera's median DTG–Faster PSNR gap."""
import hashlib
import io
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FIT = HERE.parent / "fit"
TRUTH = HERE.parents[2] / "data/generalization_20261124/PourHotWater/rgb"
WIDTH, HEIGHT = 320, 240
ERROR_MAX = 64  # 8-bit RGB mean absolute error, shared by all four maps
COLORS = np.array([[7, 6, 25], [74, 16, 104], [169, 48, 83], [241, 119, 37], [253, 244, 162]])


def choose(rows, side):
    views = [r for r in rows if r["split"] == "train" and r["side"] == side]
    assert len(views) == 404
    def gap(r):
        return r["psnr"]["dtg"] - r["psnr"]["faster_base"]
    center = median(map(gap, views))
    return min(views, key=lambda r: (abs(gap(r) - center), r["index"]))


def decode(raw, expected):
    assert hashlib.sha256(raw).hexdigest() == expected
    image = Image.open(io.BytesIO(raw))
    assert image.mode == "RGB" and image.size == (WIDTH, HEIGHT)
    return np.array(image)


def heat(values):
    stops = np.linspace(0, ERROR_MAX, len(COLORS))
    rgb = np.stack([np.interp(values, stops, channel) for channel in COLORS.T], axis=-1)
    return Image.fromarray(rgb.round().astype(np.uint8))


def main():
    rows = json.loads((FIT / "per_view.json").read_text(encoding="utf8"))
    positions = [28 + col * (WIDTH + 12) for col in range(5)]
    canvas = Image.new("RGB", (positions[-1] + WIDTH + 28, 730), "white")
    draw = ImageDraw.Draw(canvas)
    fonts = Path("C:/Windows/Fonts")
    face = ImageFont.truetype(str(fonts / "msyh.ttc"), 20)
    small = ImageFont.truetype(str(fonts / "msyh.ttc"), 16)
    bold = ImageFont.truetype(str(fonts / "msyhbd.ttc"), 28)
    ink = "#202735"
    draw.text((28, 15), "PourHotWater 训练视角 · 30k 初训", font=bold, fill=ink)
    labels = ["真实 RGB", "DTG", "FasterGS4D＋IR", "DTG 与真值的误差", "FasterGS4D＋IR 与真值的误差"]
    for x, label in zip(positions, labels):
        draw.text((x, 64), label, font=face, fill=ink)

    with ZipFile(FIT / "native_train_rgb.zip") as archive:
        for side, camera, y in [("left", "左相机", 122), ("right", "右相机", 410)]:
            row = choose(rows, side)
            gt = decode((TRUTH / row["rgb"]).read_bytes(), row["gt_sha256"])
            panels = [Image.fromarray(gt)]
            errors = []
            draw.text((positions[0], y - 27), f"{camera} · 训练索引 {row['index']}", font=small, fill=ink)
            for col, arm in enumerate(("dtg", "faster_base"), 1):
                name = f"{arm}/{row['index']:05d}.png"
                pred = decode(archive.read(name), row["prediction_sha256"][arm])
                diff = pred.astype(np.float32) - gt
                score = row["psnr"][arm]
                assert abs(10 * np.log10(255**2 / np.mean(diff**2)) - score) < 1e-4
                draw.text((positions[col], y - 27), f"PSNR  {score:.2f} dB", font=small, fill=ink)
                panels.append(Image.fromarray(pred))
                errors.append(heat(np.abs(diff).mean(axis=2)))
            for x, panel in zip(positions, panels + errors):
                canvas.paste(panel, (x, y))

    x = positions[3]
    draw.text((x, 660), "逐像素 RGB 三通道平均绝对误差（8 位码值）", font=small, fill=ink)
    ramp = np.broadcast_to(np.linspace(0, ERROR_MAX, 369), (12, 369))
    canvas.paste(heat(ramp), (x, 690))
    for i in range(5):
        draw.text((x + i * 92, 703), ["0", "16", "32", "48", "≥64"][i], font=small, fill=ink, anchor="mt")
    canvas.save(HERE / "examples.png")


if __name__ == "__main__":
    main()
