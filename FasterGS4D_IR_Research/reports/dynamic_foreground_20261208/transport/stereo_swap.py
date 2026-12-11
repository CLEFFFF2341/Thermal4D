"""Cross frozen Bacon backbone and calibration coefficients to isolate the stereo initialization effect."""
from bands import Bank, apply
from calibration import geometry_error, region_fn, save_rows
from experiment import ART, Camera, HERE, OUT, decode, read, read_manifest, save, sha
import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np

VARIANT = HERE / "variants/stereo_s0"
WORK = OUT / "variants/stereo_s0/crossed"
CROSSED = ("stock_image_stereo_coeff", "stereo_image_stock_coeff")


def render():
    start = perf_counter()
    scene = "Bacon"
    source = read(VARIANT / "binding.json")
    paths = [HERE / "Bacon_bands_fit.json", VARIANT / "Bacon_bands_fit.json"]
    fits = [read(p) for p in paths]
    assert fits[0]["pseudo_query_records"] == fits[1]["pseudo_query_records"]
    assert fits[0]["source_code_sha256"] == fits[1]["source_code_sha256"] == source["core_sha256"]
    bank = Bank(scene)
    cameras = [Camera.from_row(r) for r in bank.rows["test"]]
    stock = ART / scene / "faster/base/test_rgb.zip"
    stereo = Path(source["files"]["faster_test"]["path"])
    assert sha(stereo) == source["files"]["faster_test"]["sha256"]
    WORK.mkdir(parents=True, exist_ok=True)
    arrays = {k: np.lib.format.open_memmap(WORK / f"{k}.npy", mode="w+", dtype="u1",
                                          shape=(len(cameras), *bank.colors[0].shape)) for k in CROSSED}
    with ZipFile(stock) as a, ZipFile(stereo) as b:
        for i, q in enumerate(cameras):
            common, gates, _, pose_conf = bank.refs(q)
            name = f"{i:05d}.png"
            for output, archive, fit in zip(CROSSED, (a, b), reversed(fits), strict=True):
                image = decode(archive.read(name))
                coeff = {"ir": fit["weights"]["faster"]["ir"]}
                arrays[output][i] = apply(bank.options(common, image), gates, coeff, pose_conf, image)["ir"]
    for arr in arrays.values():
        arr.flush()
    result = {"scene": scene, "target_images_read": 0, "frames": len(cameras),
              "stock_and_stereo_native_archives_sha256": [sha(stock), sha(stereo)],
              "stock_and_stereo_fitted_weights_sha256": [sha(p) for p in paths],
              "predictions_sha256": {k: sha(WORK / (k + ".npy")) for k in CROSSED},
              "seconds_for_both_crossed_arms": perf_counter() - start}
    save(WORK / "render.json", result)
    print("Crossed stereo and stock coefficients, frozen forward only", flush=True)


def score():
    source, manifest, _ = read_manifest("Bacon")
    bases = [json.loads(gzip.decompress((p / "Bacon_bands_rows.json.gz").read_bytes())) for p in (HERE, VARIANT)]
    receipt = read(WORK / "render.json")
    arrays = {}
    for k in CROSSED:
        p = WORK / f"{k}.npy"
        assert sha(p) == receipt["predictions_sha256"][k]
        arrays[k] = np.load(p, mmap_mode="r")
    region = region_fn()
    rows = []
    for i, (a, b, r) in enumerate(zip(*bases, manifest["test"], strict=True)):
        for key in ("i", "train_sources", "gradient_samples", "reference_ir", "dtg_base", "dtg_refined", "dtg_ir"):
            assert a[key] == b[key], (i, key)
        gt = decode((source / "rgb" / r["rgb"]).read_bytes())
        ir = decode((source / "thermal" / r["thermal"]).read_bytes())
        mask = region(gt.astype("f4") / 255, ir.astype("f4") / 255)["dark_thermal_structure"]
        mx, my = mask[:, 1:] & mask[:, :-1], mask[1:] & mask[:-1]
        assert 3 * int(mx.sum() + my.sum()) == a["gradient_samples"]
        row = {"index": i, "gradient_samples": a["gradient_samples"], "stock_native": a["faster_base"],
               "stereo_native": b["faster_base"], "stock_image_stock_coeff": a["faster_ir"],
               "stereo_image_stereo_coeff": b["faster_ir"], "dtg_base": a["dtg_base"], "dtg_wrapped": a["dtg_ir"],
               "reference_only": a["reference_ir"]}
        for k in CROSSED:
            row[k] = geometry_error(gt, arrays[k][i], mx, my)
        rows.append(row)
    idx = np.arange(len(rows)) // 32
    n = idx[-1] + 1
    selection = np.random.default_rng(20261114).integers(0, n, (2000, n))
    def sums(x):
        return np.bincount(idx, weights=x, minlength=n)[selection].sum(axis=1)
    stats, draws = {}, {}
    for k in rows[0]:
        if k in ("index", "gradient_samples"):
            continue
        stats[k], draws[k] = {}, {}
        for out, field, denom in (("psnr_db", "psnr_db", np.ones(len(rows))),
                     ("dark_thermal_edge_gradient_mae", "gradient_sum_u8", 255 * np.array([r["gradient_samples"] for r in rows]))):
            x = np.array([r[k][field] for r in rows])
            stats[k][out] = float(x.sum() / denom.sum())
            draws[k][out] = sums(x) / sums(denom)
    contrasts = {
        "change_backbone_native": ("stereo_native", "stock_native"),
        "change_backbone_at_stock_coeff": ("stereo_image_stock_coeff", "stock_image_stock_coeff"),
        "change_backbone_at_stereo_coeff": ("stereo_image_stereo_coeff", "stock_image_stereo_coeff"),
        "refit_coeff_at_stereo_backbone": ("stereo_image_stereo_coeff", "stereo_image_stock_coeff"),
        "change_backbone_and_refit_coeff": ("stereo_image_stereo_coeff", "stock_image_stock_coeff"),
        "add_fusion_on_stereo": ("stereo_image_stereo_coeff", "stereo_native"),
        "stereo_wrapped_minus_bare_dtg": ("stereo_image_stereo_coeff", "dtg_base"),
        "stereo_wrapped_minus_wrapped_dtg": ("stereo_image_stereo_coeff", "dtg_wrapped"),
        "stereo_stock_coeff_minus_wrapped_dtg": ("stereo_image_stock_coeff", "dtg_wrapped")}
    result = {"frozen_render": receipt, "same_native_dtg_and_no_gs_controls_per_frame": True, "metrics": stats,
              "contrasts": {label: {m: {"difference": stats[a][m] - stats[b][m],
              "paired_ci95": np.quantile(draws[a][m] - draws[b][m], [.025, .975]).tolist()}
              for m in stats[a]} for label, (a, b) in contrasts.items()}}
    save(VARIANT / "Bacon_crossed_coefficients.json", result)
    save_rows(VARIANT / "Bacon_crossed_rows.json.gz", rows)
    print("Stereo crossover", result["metrics"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("render", "score"))
    args = parser.parse_args()
    (render if args.stage == "render" else score)()
