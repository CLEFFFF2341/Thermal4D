"""Attribute the held-out DTG versus Faster RGB PSNR difference to image content."""
from contextlib import ExitStack
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import sobel

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from deployment.generalization_faster import digest, read
from reports.dtg_cross_scene.evaluate_suite import decode
from reports.pourhotwater_training_controls.verification import audit

H, W, CELL = 240, 320, 40
PIXELS = H * W
MODELS = ("faster", "dtg")
CLASSES = [(dark, thermal, edge) for dark in (False, True)
           for thermal in (False, True) for edge in (False, True)]
CLASS_NAMES = ["_".join(("dark" if dark else "nondark",
                         "IRstructure" if thermal else "otherIR",
                         "RGBedge" if edge else "otherRGB"))
               for dark, thermal, edge in CLASSES]
SCALES = ("full_frame_color_mean", "frame_to_8x8", "8x8_to_2x2", "within_2x2")

# Descriptive annotations read from test GT RGB, with a 20 px reference grid.
# At each frame: y of back tabletop edge at x=0 and x=319, then tray x0,y0,x1,y1.
# Both cameras move. Each uses its own line and visible (occasionally clipped) tray.
BACON_ANCHOR_TIMES = [*range(0, 608, 32), 606]
BACON_MARKS = {
    "right": [
        (180,128,114,153,251,213), (162,115,113,139,230,194),
        (140,104,122,128,239,177), (125,101,119,122,229,168),
        (129,117,130,137,245,181), (124,132,79,139,201,185),
        (110,143,72,134,195,189), (104,156,83,137,212,197),
        (94,166,80,139,214,204), (95,164,83,139,217,203),
        (75,128,131,116,261,172), (74,106,125,106,253,160),
        (86,98,110,104,240,156), (96,92,126,109,250,156),
        (126,101,109,123,234,179), (130,88,111,117,241,183),
        (134,62,123,92,264,160), (142,57,143,94,285,162),
        (163,78,151,113,299,181), (160,80,160,111,293,170),
    ],
    "left": [
        (179,130,158,153,285,212), (159,119,145,140,270,195),
        (140,110,153,130,270,178), (119,104,151,123,265,167),
        (125,121,165,136,282,181), (116,132,115,134,230,183),
        (104,139,106,132,230,188), (93,150,118,133,246,195),
        (84,161,116,137,251,201), (82,154,119,136,250,196),
        (62,122,168,114,294,171), (64,106,160,104,289,156),
        (80,97,150,104,276,155), (96,96,168,109,288,156),
        (124,103,150,125,273,179), (142,96,151,121,280,181),
        (145,64,164,93,303,161), (151,67,181,95,319,164),
        (173,86,193,114,319,184), (164,87,193,111,319,171),
    ]
}


def bacon_shapes(index, camera):
    times = np.array(BACON_ANCHOR_TIMES) + (camera == "left")
    coords = [np.interp(index, times, values) for values in np.array(BACON_MARKS[camera]).T]
    y0, y1, x0, top, x1, bottom = coords
    yy, xx = np.ogrid[:H, :W]
    relative = yy - (y0 + (y1 - y0) * xx / (W - 1))

    def tray(margin):
        return (xx >= x0 - margin) & (xx <= x1 + margin) & (yy >= top - margin) & (yy <= bottom + margin)

    # A modest envelope compensates for sparse interpolation and imprecise tray edges.
    nominal = tray(8)
    labels = np.where(relative < -8, 0, np.where(relative <= 8, 1, 2 + nominal.astype(np.int8)))
    masks = [relative < -16, relative < 0, tray(-4), nominal, tray(16)]
    return labels, masks


def squared_residual_scales(residual):
    """Energies of four orthogonal projections on nested per-channel block constants."""
    def mean_energy(block):
        means = residual.reshape(H // block, block, W // block, block, 3).mean(axis=(1, 3))
        return float(np.square(means).sum() * block**2)

    frame = float(np.square(residual.mean(axis=(0, 1))).sum() * PIXELS)
    sums = [0, frame, mean_energy(8), mean_energy(2), np.square(residual).sum(dtype=np.int64)]
    bands = np.diff(sums)
    assert np.all(bands >= -1e-5)
    return bands


def classify(rgb, infrared, official_masks):
    rgb01 = rgb.astype(np.float32) / 255
    masks = official_masks(rgb01, infrared.astype(np.float32) / 255)
    y = np.einsum("hwc,c->hw", rgb01, np.array([.2126, .7152, .0722], dtype=np.float32))
    magnitude = np.hypot(sobel(y, axis=0, mode="reflect"), sobel(y, axis=1, mode="reflect"))
    selected = np.argsort(magnitude.ravel(), kind="stable")[-math.ceil(.2 * PIXELS):]
    edge = np.zeros(PIXELS, dtype=bool)
    edge[selected] = magnitude.ravel()[selected] > 0
    labels = 4 * masks["dark"].astype(np.uint8) + 2 * masks["thermal_structure"] + edge.reshape(H, W)
    assert np.array_equal(labels >= 6, masks["dark_thermal_structure"])
    return labels


def secant_weight(faster_sse, dtg_sse):
    difference = faster_sse - dtg_sse
    if difference == 0:
        return 10 / (math.log(10) * dtg_sse)
    return (10 / math.log(10)) * math.log1p(difference / dtg_sse) / difference


def tabulate(labels, faster, dtg, bins):
    count = np.bincount(labels.ravel(), minlength=bins)
    fe = np.bincount(labels.ravel(), weights=faster.ravel(), minlength=bins)
    de = np.bincount(labels.ravel(), weights=dtg.ravel(), minlength=bins)
    return np.array([count, fe, de, fe - de])


def frame_analysis(rgb, ir, predictions, row, reference, masks, scene):
    residuals = [prediction.astype(np.int32) - rgb for prediction in predictions]
    energies = [np.square(r).sum(axis=-1, dtype=np.int32) for r in residuals]
    sums = [int(e.sum(dtype=np.int64)) for e in energies]
    assert sums == [reference[key + "_base"]["sse_u8"] for key in MODELS]
    weight = secant_weight(*sums)
    gap = (sums[0] - sums[1]) * weight
    oldgap = reference["dtg_base"]["psnr_db"] - reference["faster_base"]["psnr_db"]
    assert abs(gap - oldgap) < 1e-10
    labels = classify(rgb, ir, masks)
    assert int((labels >= 6).sum()) == reference["masked_pixels"]
    content = tabulate(labels, *energies, bins=8)
    content[3] *= weight
    tiles = np.array([e.reshape(H // CELL, CELL, W // CELL, CELL).sum(axis=(1, 3), dtype=np.int64)
                      for e in energies])
    grid = np.stack((np.full(tiles.shape[1:], CELL**2), *tiles, (tiles[0] - tiles[1]) * weight))
    scale = (squared_residual_scales(residuals[0]) - squared_residual_scales(residuals[1])) * weight
    assert all(abs(value - gap) < 1e-10 for value in (content[3].sum(),grid[3].sum(),scale.sum()))
    result = dict(gap=gap, content=content, grid=grid, scales=scale, camera=reference["camera"],
                  timestamp=row["timestamp"])
    if scene == "Bacon":
        zones, sensitivity = bacon_shapes(reference["index"], reference["camera"])
        sample = tabulate(zones, *energies, bins=4)
        sample[3] *= weight
        assert abs(sample[3].sum() - gap) < 1e-10
        result["bacon_zones"] = sample
        measured = []
        for mask in sensitivity:
            f, d = [int(e[mask].sum(dtype=np.int64)) for e in energies]
            measured.append((int(mask.sum()), f, d, (f - d) * weight))
        result["bacon_sensitivity"] = np.array(measured).T
    return result


def region_values(stats, frames, gap):
    count, fe, de, db_sum = stats
    net = float(db_sum / frames)
    return dict(area_fraction=float(count / (frames * PIXELS)),
                faster_mse_u8sq=None if not count else float(fe / (3 * count)),
                dtg_mse_u8sq=None if not count else float(de / (3 * count)),
                delta_mse_contribution_u8sq=float((fe-de) / (frames * PIXELS * 3)),
                contribution_db=net, net_gap_fraction=None if gap == 0 else net / gap)


def summarize(frames, detailed):
    n = len(frames)
    gap = float(np.mean([r["gap"] for r in frames]))
    content = np.sum([r["content"] for r in frames], axis=0)
    grid = np.sum([r["grid"] for r in frames], axis=0)
    scales = np.mean([r["scales"] for r in frames], axis=0)
    def region(stats):
        return region_values(stats, n, gap)

    ny,nx = grid.shape[1:]
    block_values = [[grid[3, y:y+2, x:x+2].sum() for x in range(nx-1)] for y in range(ny-1)]
    y,x = np.unravel_index(np.argmax(block_values), (ny-1,nx-1))
    box = list(map(int,(CELL*x,CELL*y,CELL*(x+2),CELL*(y+2))))
    result = dict(frames=n, gap_db=gap, full=region(content.sum(axis=1)), peak_80x80=dict(
        bbox_xyxy=box, **region(grid[:,y:y+2,x:x+2].sum(axis=(1,2)))),
        dark_thermal=region(content[:,6:].sum(axis=1)), strong_rgb_edge=region(content[:,1::2].sum(axis=1)))
    if detailed:
        result.update(
            mutually_exclusive_content={name:region(c) for name,c in zip(CLASS_NAMES,content.T,strict=True)},
            dark=region(content[:,4:].sum(axis=1)), thermal_structure=region(content[:,[2,3,6,7]].sum(axis=1)),
            scale_contribution_db={key:float(value) for key,value in zip(SCALES,scales,strict=True)},
            grid_contribution_db=(grid[3]/n).tolist(),
            grid_mse_delta_u8sq=((grid[1]-grid[2])/(n*3*CELL**2)).tolist(),
        )
    if "bacon_zones" in frames[0]:
        zones = np.sum([r["bacon_zones"] for r in frames],axis=0)
        names = ("above_rear_edge","rear_edge_band","below_edge_outside_tray_envelope","below_edge_in_tray_envelope")
        result["bacon_zones"] = {key:region(values) for key,values in zip(names,zones.T,strict=True)}
        if detailed:
            test = np.sum([r["bacon_sensitivity"] for r in frames],axis=0)
            names = ("above_edge_minus16","above_edge_minus0","tray_rect_minus4","tray_rect_plus8","tray_rect_plus16")
            result["bacon_annotation_sensitivity"] = {key:region(values) for key,values in zip(names,test.T,strict=True)}
    return result


def compare_scene(scene):
    suite = ROOT / "reports/dtg_cross_scene"
    folder = suite / scene
    result = read(folder / "comparison.json")
    rows_file = folder / "rows.json.gz"
    assert digest(rows_file) == result["rows_sha256"]
    old_rows = json.loads(gzip.decompress(rows_file.read_bytes()))["test"]
    data = ROOT / ".runtime/dtg_cross_scene" / scene / "faster"
    mask_file = suite / "geometry" / scene / "aligned_png_sha256.json"
    assert digest(mask_file) == result["geometry"]["aligned_png_sha256"]
    assert digest(data/"alignment.json") == result["geometry"]["alignment_sha256"]
    assert digest(audit.METRIC_SOURCE) == result["metric_source_sha256"]
    hashes = read(mask_file)
    rows = read(data / "alignment.json")["test"]
    masks = audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]
    archive_sha = {Path(p).as_posix().replace("\\","/"):s for p,s in result["prediction_sha256"].items()}
    refs,frames = {},[]
    with ExitStack() as stack:
        zips = []
        for model in MODELS:
            rel = Path("artifacts/dtg_cross_scene") / scene / model / "base/test_rgb.zip"
            refs[model] = digest(ROOT / rel)
            assert refs[model] == archive_sha[rel.as_posix()]
            z = stack.enter_context(ZipFile(ROOT / rel))
            assert sorted(z.namelist()) == [f"{i:05d}.png" for i in range(len(rows))]
            zips.append(z)
        for i,(row,ref) in enumerate(zip(rows,old_rows,strict=True)):
            assert ref["index"]==i and all(ref[k]==row[k] for k in ("rgb","thermal","timestamp"))
            assert ref["camera"] == audit.camera(row["rgb"])
            imgs = []
            for band in ("rgb","thermal"):
                path = f"{band}/{row[band]}"
                blob = (data / path).read_bytes()
                assert hashlib.sha256(blob).hexdigest() == hashes[path]
                imgs.append(decode(blob))
            pred = [decode(z.read(f"{i:05d}.png")) for z in zips]
            frames.append(frame_analysis(*imgs,pred,row,ref,masks,scene))
    groups = {"all":frames, **{s:[f for f in frames if f["camera"]==s] for s in ("left","right")}}
    main = {k:summarize(f,True) for k,f in groups.items()}
    for key,entry in main.items():
        target = result["splits"]["test"][key]["models"]
        assert abs(entry["gap_db"]-(target["dtg_base"]["psnr_db"]-target["faster_base"]["psnr_db"])) < 1e-10
    windows = []
    for part in np.array_split(np.arange(len(frames)),8):
        subset = [frames[i] for i in part]
        windows.append(dict(index_first=int(part[0]),index_last=int(part[-1]),
                            start_time=subset[0]["timestamp"],end_time=subset[-1]["timestamp"],
                            **summarize(subset,False)))
    return dict(comparison_sha256=digest(folder/"comparison.json"), source_sse_rows_sha256=digest(rows_file),
                metric_source_sha256=result["metric_source_sha256"], test_zip_sha256=refs,
                groups=main, chronological_eighths=windows)


if __name__ == "__main__":
    results = {s:compare_scene(s) for s in ("Bacon","HotPressMachine")}
    report = dict(
        split="Official held-out RGB, native 8-bit predictions before refinement at 30,000 steps",
        gap_db="DTG PSNR minus Faster+IR PSNR. Positive values denote excess Faster+IR squared RGB error.",
        attribution="For each frame let F and D be unnormalized whole-frame RGB SSE. A region contributes "
                    "(SSE_F_R - SSE_D_R) * 10*log10(F/D)/(F-D); continuous limit 10/(ln(10)*D) at equality. "
                    "Each region contributes signed dB to the arithmetic mean PSNR gap, averaged over frames in its group.",
        mse_units="Squared 8-bit RGB codes per channel. Regional conditional MSE divides by regional support. "
                  "delta_mse_contribution_u8sq divides by whole frames. net_gap_fraction is region dB / signed group dB; "
                  "it may be negative or exceed one if other pixels offset that region.",
        partition="8 mutually exclusive classes from GT only: official luma Y<0.2, official dilated upper-20%-IR-gradient "
                  "mask with zero gradients excluded (thermal palette RGB), and diagnostic strong RGB luminance Sobel "
                  "magnitude (largest ceil(20% of pixels) per frame, stable flattened sort; zero gradients excluded). "
                  "dark_thermal, dark, thermal_structure and strong_rgb_edge are overlapping marginals; do not add them.",
        grid="Image coordinates are x-right/y-down at 320x240. Row-major 6x8 grid of 40x40 cells. "
             "peak_80x80 is the 2x2 adjacent block with largest signed contribution in that group; chosen descriptively "
             "on these held-out errors and local to that group. Bounding boxes are half-open [x0,y0,x1,y1].",
        scales="Separate exact decomposition of squared raw RGB residuals, using nested per-channel least-squares "
               "projections onto frame mean, 8x8 block mean, 2x2 block mean, then full resolution. Orthogonal "
               "incremental energies are differenced between methods and converted to signed dB per frame. "
               "These energy bands describe residual scale and do not identify a particular cause of error.",
        bacon_annotation="Coarse, diagnostic screen regions traced from GT RGB only at 20 time anchors per camera. "
                         "The interpolated overlays were visually checked on GT at anchors and midpoints per camera. "
                         "The signed vertical offset from the linearly interpolated back tabletop edge "
                         "defines above (< -8 px), transition (within 8 px), below (>8 px). The below area is split "
                         "using the visible tray's axis-aligned box + 8 px per side. Occluding hands, flame and "
                         "background within boxes are included. These are geometric envelopes, not object masks. "
                         "Sensitivity summaries apply vertical margins of 0/16 px and tray-box margins of -4/+8/+16 px. "
                         "Pixel-range endpoints of these diagnostic rectangles are inclusive and clipped by the image.",
        time="Eight equal consecutive slices of the ordered test frames; times are normalized manifest timestamps.",
        script_sha256=digest(__file__), scenes=results)
    (HERE / "spatial.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                       encoding="utf8", newline="\n")
