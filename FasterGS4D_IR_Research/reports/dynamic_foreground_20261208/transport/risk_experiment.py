"""Fit reference-only risk on unused training pseudo-queries; evaluate full and sparse banks separately."""
from risk import ALL_SCENES, DATA, FEATURES, RISK, bands, combine, energy, estimate, inputs, physical, reference_frame, subset, train_risk
from bands import apply
from calibration import MODE_NAMES, geometry_error, region_fn, save_rows
from experiment import Camera, HERE, OUT, decode, read, save, sha
import argparse
from contextlib import ExitStack
import gzip
import json
from time import perf_counter
from zipfile import ZipFile
import numpy as np

NAMES = ("reference_v3", "faster_v3", "dtg_v3", "reference_v2", "faster_v2", "dtg_v2")


def code():
    return {p: sha(HERE / p) for p in ("risk.py", "risk_experiment.py", "bands.py", "calibration.py", "transport.py")}


def psnr(a, b):
    return float(10 * np.log10(255**2 / np.square(a.astype("f4") - b.astype("f4")).mean(dtype="f8")))


def fit(scene):
    start = perf_counter()
    RISK.mkdir(parents=True, exist_ok=True)
    with inputs(scene) as (full, directory, art), ExitStack() as stack:
        prior_file = directory / (scene + "_bands_fit.json")
        prior = read(prior_file)
        excluded = {r["train_query"] for r in prior["pseudo_query_records"]}
        unused = [i for i in range(len(full.cameras)) if i not in excluded]
        rng = np.random.default_rng(12082026)
        queries = [int(ids[rng.integers(len(ids))]) for ids in np.array_split(unused, min(48, len(unused)))]
        assert not set(queries) & excluded
        banks = {(s, phase): subset(full, s, phase) for s in (1, 2, 4) for phase in range(s)}
        native = {m: stack.enter_context(ZipFile(art / scene / m / "base/train_rgb.zip")) for m in ("faster", "dtg")}
        records, blocks = [], []
        for number, i in enumerate(queries):
            gt, q = full.colors[i], full.cameras[i]
            target = bands(gt)
            native_scores = {m: psnr(decode(z.read(f"{i:05d}.png")), gt) for m, z in native.items()}
            for stride in (1, 2, 4):
                phase = number % stride
                bank = banks[stride, phase]
                common, gates, rb, x, detail = reference_frame(bank, q, prior["weights"]["reference"]["ir"])
                assert i not in detail["source_indices"]
                yy = rng.integers(0, gt.shape[0], 512)
                xx = rng.integers(0, gt.shape[1], 512)
                blocks.append(([v[yy, xx] for v in x],
                               [energy(r - y, b)[yy, xx] for b, (r, y) in enumerate(zip(rb, target, strict=True))]))
                side = physical(full.rows["train"][i]["rgb"])
                detail["all_sources_same_camera"] = all(side == bank.camera_names[j] for j in detail["source_indices"])
                records.append({"pseudo_train_index": i, "stride": stride, "phase": phase, **detail,
                               "psnr_db": {"geometry_flow": psnr(common[0], gt), "image_plane_flow": psnr(common[1], gt),
                                           "unwarped": psnr(common[2], gt), "reference_v2": psnr(sum(rb), gt),
                                           "faster_native": native_scores["faster"], "dtg_native": native_scores["dtg"]}})
        coeff = train_risk(blocks)
    result = {"scene": scene, "source_code_sha256": code(), "prior_fit_sha256": sha(prior_file), "features": FEATURES,
              "queries": queries, "v2_fit_queries_excluded": len(excluded), "native_images_in_risk_loss": 0,
              "test_frames_in_risk_fit": 0, "model": coeff, "training_pseudo_diagnosis": records,
              "seconds_including_diagnostic_native_train_scores": perf_counter() - start}
    save(RISK / f"{scene}_fit.json", result)
    print("Reference-only risk fitted", scene, flush=True)


def render(scene):
    start = perf_counter()
    fit_path = RISK / f"{scene}_fit.json"
    model = read(fit_path)
    assert model["source_code_sha256"] == code()
    out = DATA / scene
    out.mkdir(parents=True, exist_ok=True)
    with inputs(scene) as (full, directory, art), ExitStack() as stack:
        v2_path = directory / (scene + "_bands_fit.json")
        assert sha(v2_path) == model["prior_fit_sha256"]
        weights = read(v2_path)["weights"]
        old = OUT / "bands" / scene if scene != "PourHotWater" else OUT / "variants/pour0/outputs" / scene
        cached = {m: np.load(old / f"{m}_ir.npy", mmap_mode="r") for m in ("reference", "faster", "dtg")}
        old_receipt = read(old / "render.json")
        for m in cached:
            assert sha(old / f"{m}_ir.npy") == old_receipt["per_prediction_sha256"][m + "_ir"]
        natives = {m: stack.enter_context(ZipFile(art / scene / m / "base/test_rgb.zip")) for m in ("faster", "dtg")}
        qs = [Camera.from_row(row) for row in full.rows["test"]]
        banks = {s: subset(full, s) for s in (1, 4)}
        details = {}
        for stride, bank in banks.items():
            files = {k: np.lib.format.open_memmap(out / f"{stride}_{k}.npy", mode="w+", dtype="u1",
                                                  shape=(len(qs), *bank.colors[0].shape)) for k in NAMES}
            records = []
            tick = perf_counter()
            for i, q in enumerate(qs):
                common, gates, rb, x, info = reference_frame(bank, q, weights["reference"]["ir"])
                v = estimate(x, model["model"])
                ref = np.rint(sum(rb)).clip(0, 255).astype("u1")
                files["reference_v2"][i] = ref
                files["reference_v3"][i] = combine(rb, common[0], v, info["pose_conf"])
                if stride == 1:
                    assert np.array_equal(ref, cached["reference"][i])
                for m, z in natives.items():
                    base = decode(z.read(f"{i:05d}.png"))
                    files[m + "_v3"][i] = combine(rb, base, v, info["pose_conf"])
                    if stride == 1:
                        files[m + "_v2"][i] = cached[m][i]
                    else:
                        files[m + "_v2"][i] = apply(bank.options(common, base), gates, {"ir": weights[m]["ir"]},
                                                    info["pose_conf"], base)["ir"]
                side = physical(full.rows["test"][i]["rgb"])
                info["all_sources_same_camera"] = all(side == bank.camera_names[j] for j in info["source_indices"])
                records.append(info)
            for values in files.values():
                values.flush()
            validate = {n: sha(out / f"{stride}_{n}.npy") for n in NAMES}
            details[str(stride)] = {"inference_rgb_png_bytes": sum((full.data / "rgb" / full.rows["train"][j]["rgb"]).stat().st_size
                        for j in bank.full_ids), "train_reference_indices": bank.full_ids, "selected_query_sources": records,
                        "prediction_sha256": validate, "seconds_all_methods_including_io": perf_counter() - tick}
    save(out / "render.json", {"scene": scene, "n_test": len(qs), "fitted_sha256": sha(fit_path), "bank_strides": details,
                               "target_rgb_and_ir_labels_read": 0, "wall_s": perf_counter() - start})
    print("Rendered full and quarter banks", scene, flush=True)


def score(scene):
    out = DATA / scene
    receipt = read(out / "render.json")
    assert receipt["fitted_sha256"] == sha(RISK / f"{scene}_fit.json")
    region = region_fn()
    with inputs(scene) as (bank, directory, art):
        metadata = bank.rows["test"]
        existing = json.loads(gzip.decompress((directory / f"{scene}_bands_rows.json.gz").read_bytes()))
        scores = [dict(i=i, gradient_samples=r["gradient_samples"], faster_native=r["faster_base"], dtg_native=r["dtg_base"])
                  for i, r in enumerate(existing)]
        for stride in (1, 4):
            maps = {}
            info = receipt["bank_strides"][str(stride)]
            for n in NAMES:
                path = out / f"{stride}_{n}.npy"
                assert sha(path) == info["prediction_sha256"][n]
                maps[n] = np.load(path, mmap_mode="r")
            for i, row in enumerate(metadata):
                gt = decode((bank.data / "rgb" / row["rgb"]).read_bytes())
                ir = decode((bank.data / "thermal" / row["thermal"]).read_bytes())
                mask = region(gt.astype("f4") / 255, ir.astype("f4") / 255)["dark_thermal_structure"]
                mx, my = mask[:, 1:] & mask[:, :-1], mask[1:] & mask[:-1]
                assert 3 * int(mx.sum() + my.sum()) == scores[i]["gradient_samples"]
                scores[i][f"{stride}_sources"] = info["selected_query_sources"][i]
                for n in NAMES:
                    result = geometry_error(gt, maps[n][i], mx, my)
                    scores[i][f"{stride}_{n}"] = result
                    if stride == 1 and n.endswith("_v2"):
                        assert result == existing[i][n.replace("_v2", "_ir")]
    names = ["faster_native", "dtg_native", *[f"{s}_{n}" for s in (1, 4) for n in NAMES]]
    group = np.arange(len(scores)) // 32
    blocks = group[-1] + 1
    rng = np.random.default_rng(20261114)
    ids = rng.integers(0, blocks, size=(2000, blocks))
    def bootstrap(x):
        return np.bincount(group, weights=x, minlength=blocks)[ids].sum(axis=1)
    stats, resamples = {}, {}
    denominator = 255 * np.array([r["gradient_samples"] for r in scores])
    for n in names:
        stats[n], resamples[n] = {}, {}
        for k, field, den in (("psnr_db", "psnr_db", np.ones(len(scores))),
                              ("dark_thermal_edge_gradient_mae", "gradient_sum_u8", denominator)):
            vals = np.array([r[n][field] for r in scores])
            stats[n][k] = float(vals.sum() / den.sum())
            resamples[n][k] = bootstrap(vals) / bootstrap(den)
    contrasts, source_info = {}, {}
    for stride in (1, 4):
        primary = f"{stride}_faster_v3"
        for other in ("faster_v2", "dtg_v3", "reference_v3", "reference_v2", "dtg_v2"):
            compare = f"{stride}_{other}"
            contrasts[primary + "_minus_" + compare] = {k: {"difference": v - stats[compare][k],
                         "ci95": np.quantile(resamples[primary][k] - resamples[compare][k], [.025, .975]).tolist()}
                     for k, v in stats[primary].items()}
        records = receipt["bank_strides"][str(stride)]["selected_query_sources"]
        source_info[str(stride)] = {"queries": len(records), "reference_count": len(receipt["bank_strides"][str(stride)]["train_reference_indices"]),
            "median_steps": float(np.median([v for r in records for v in r["absolute_steps"]])),
            "q90_steps": float(np.quantile([v for r in records for v in r["absolute_steps"]], .90)),
            "all_sources_same_physical_camera_fraction": float(np.mean([r["all_sources_same_camera"] for r in records])),
            "mean_confidence": float(np.mean([r["mean_cycle_view_photo_confidence"] for r in records])),
            "inference_rgb_png_bytes": receipt["bank_strides"][str(stride)]["inference_rgb_png_bytes"]}
    save(RISK / f"{scene}.json", {"scene": scene, "fit_sha256": receipt["fitted_sha256"], "render_sha256": sha(out / "render.json"),
                                  "source_info": source_info, "metrics": stats, "contrasts": contrasts})
    save_rows(RISK / f"{scene}_rows.json.gz", scores)
    print(scene, {k: stats[k] for k in names if "faster_" in k or "reference_v3" in k}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("fit", "render", "score"))
    cli.add_argument("scene", choices=ALL_SCENES)
    args = cli.parse_args()
    {"fit": fit, "render": render, "score": score}[args.step](args.scene)
