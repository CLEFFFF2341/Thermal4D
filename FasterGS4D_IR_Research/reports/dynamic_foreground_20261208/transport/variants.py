"""Bind a new backbone seed or PourHotWater to the frozen V2 estimator and separate outputs."""
import argparse
from contextlib import ExitStack, contextmanager
import gzip
import json
from pathlib import Path
import re
import shutil
from unittest.mock import patch
from zipfile import ZipFile

import bands
import calibration
from experiment import ART, HERE, OUT, ROOT, SCENES, SUITE, decode, read, save, sha
from calibration import MODE_NAMES, geometry_error, region_fn, save_rows
import numpy as np


class DataFiles:
    """PourHotWater's corrected geometry and aligned image grids reside in different directories."""
    def __init__(self, geom, frames):
        self.geometry = geom
        self.frames = frames

    def __truediv__(self, name):
        if name in ("rgb", "thermal"):
            return self.frames / name
        if name in ("alignment.json", "points3d.ply"):
            return self.geometry / name
        raise KeyError(name)


def path_record(p):
    p = p.resolve()
    return {"path": str(p), "sha256": sha(p)}


def materialize(original, destination):
    if destination.exists():
        return
    temporary = destination.with_suffix(".copying")
    shutil.copyfile(original, temporary)
    temporary.replace(destination)


def locations(label):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", label):
        raise ValueError("Invalid variant label")
    return HERE / "variants" / label, OUT / "variants" / label


def prepare(args):
    scene = args.scene
    result_dir, working = locations(args.label)
    result_dir.mkdir(parents=True, exist_ok=True)
    if scene == "PourHotWater":
        geom = ROOT / ".runtime/pourhotwater_rgb_sfm/static_keyframes/ready"
        frames = ROOT / "data/generalization_20261124/PourHotWater"
        hashes = ROOT / "reports/generalization_20261124/PourHotWater/data/aligned_png_sha256.json"
        expected = read(ROOT / "reports/pourhotwater_sfm_ir_refine/inputs.json")
        assert sha(geom / "alignment.json") == expected["camera_sha256"] and sha(geom / "points3d.ply") == expected["initial_cloud_sha256"]
        assert sha(hashes) == expected["aligned_images_manifest_sha256"]
        base = ROOT / "artifacts/pourhotwater_sfm_dtg/base"
        refined = base.parent / "refined/test_rgb.zip"
        recovered = read(HERE / "pour_train_archives.json")
        recovered_dir = OUT / "variants/pour0/train_sources"
        dtg_train = recovered_dir / "dtg_train_rgb.zip"
        faster = ROOT / "artifacts/pourhotwater_sfm_ir_refine/base"
        faster_train, faster_test, checkpoint = recovered_dir / "faster_train_rgb.zip", faster / "test_rgb.zip", faster / "final.pt"
        assert sha(dtg_train) == recovered["dtg_train_zip_sha256"] and sha(faster_train) == recovered["faster_train_zip_sha256"]
        expected_test = read(ROOT / "reports/pourhotwater_sfm_dtg/result_archive_verification.json")["archives"]
        assert sha(faster_test) == expected_test["faster_base"]["sha256"] and sha(refined) == expected_test["dtg_refined"]["sha256"]
        assert sha(base / "test_rgb.zip") == expected_test["dtg_base"]["sha256"]
    else:
        ready = read(SUITE / "geometry" / scene / "ready.json")
        geom = frames = Path(ready["faster_dataset"])
        hashes = SUITE / "geometry" / scene / "aligned_png_sha256.json"
        assert sha(hashes) == ready["aligned_png_sha256"] and sha(geom / "alignment.json") == ready["alignment_sha256"]
        assert sha(geom / "points3d.ply") == ready["points_sha256"]
        base = ART / scene / "dtg/base"
        dtg_train = base / "train_rgb.zip"
        refined = base.parent / "refined/test_rgb.zip"
        faster = ART / scene / "faster/base"
        faster_train, faster_test, checkpoint = faster / "train_rgb.zip", faster / "test_rgb.zip", faster / "final.pt"
    override = [args.faster_train, args.faster_test, args.faster_checkpoint]
    if any(override) and not all(override) or args.faster_seed != 0 and not all(override):
        raise ValueError("Custom backbones require both render archives and their checkpoint")
    if all(override):
        faster_train, faster_test, checkpoint = override
    paths = {"alignment": geom / "alignment.json", "cloud": geom / "points3d.ply", "image_hashes": hashes,
             "faster_train": faster_train, "faster_test": faster_test, "faster_checkpoint": checkpoint,
             "dtg_train": dtg_train, "dtg_test": base / "test_rgb.zip", "dtg_refined": refined,
             "dtg_config": base / "cfg_args", "dtg_ply": base / "point_cloud/iteration_30000/point_cloud.ply",
             "dtg_deformation": base / "point_cloud/iteration_30000/deformation.pth"}
    if args.faster_receipt:
        r = read(args.faster_receipt)
        assert r["checkpoint_sha256"] == sha(checkpoint)
        assert r.get("seed", args.faster_seed) == args.faster_seed
        for split, f in (("train", faster_train), ("test", faster_test)):
            if split in r.get("predictions", {}):
                assert r["predictions"][split]["sha256"] == sha(f)
        paths["faster_render_receipt"] = args.faster_receipt
    manifest = read(geom / "alignment.json")
    for method in ("faster", "dtg"):
        for split in ("train", "test"):
            original = Path(paths[f"{method}_{split}"]).resolve()
            with ZipFile(original) as z:
                assert sorted(z.namelist()) == [f"{i:05d}.png" for i in range(len(manifest[split]))]
    spec = {"scene": scene, "variant": args.label, "faster_seed": args.faster_seed, "dtg_seed": 0,
            "frame_root": str(frames.resolve()), "files": {k: path_record(p) for k, p in paths.items()},
            "core_sha256": calibration.lock(), "adapter_sha256": sha(Path(__file__))}
    dest = result_dir / "binding.json"
    if dest.exists() and read(dest) != spec:
        raise RuntimeError(f"A different experiment already owns {dest}")
    for method in ("faster", "dtg"):
        base_dir = working / "inputs" / scene / method / "base"
        base_dir.mkdir(parents=True, exist_ok=True)
        for split in ("train", "test"):
            link = base_dir / f"{split}_rgb.zip"
            original = paths[f"{method}_{split}"].resolve()
            materialize(original, link)
            assert sha(link) == spec["files"][f"{method}_{split}"]["sha256"]
    hashes_link = working / "metadata/geometry" / scene / "aligned_png_sha256.json"
    hashes_link.parent.mkdir(parents=True, exist_ok=True)
    materialize(hashes, hashes_link)
    assert sha(hashes_link) == spec["files"]["image_hashes"]["sha256"]
    save(dest, spec)
    print("Bound", args.label, "to", scene, "Faster seed", args.faster_seed, flush=True)


@contextmanager
def bound(label):
    result, work = locations(label)
    spec = read(result / "binding.json")
    core = calibration.lock()
    assert spec["core_sha256"] == core and spec["adapter_sha256"] == sha(Path(__file__))
    for item in spec["files"].values():
        assert sha(Path(item["path"])) == item["sha256"]
    geom = Path(spec["files"]["alignment"]["path"]).parent
    data = DataFiles(geom, Path(spec["frame_root"]))
    manifest = read(geom / "alignment.json")
    def read_bound(scene):
        assert scene == spec["scene"]
        return data, manifest, {"points_sha256": spec["files"]["cloud"]["sha256"]}
    with ExitStack() as stack:
        stack.enter_context(patch.multiple(bands, ART=work / "inputs", SUITE=work / "metadata", read_manifest=read_bound))
        stack.enter_context(patch.multiple(calibration, ART=work / "inputs", SUITE=work / "metadata", HERE=result,
                           BANDS_OUT=work / "outputs", read_manifest=read_bound, lock=lambda: core))
        yield spec, result, work, data, manifest


def score(spec, directory, work, data, manifest):
    scene = spec["scene"]
    out = work / "outputs" / scene
    info = read(out / "render.json")
    assert info["source_code_sha256"] == spec["core_sha256"] and info["fit_sha256"] == sha(directory / f"{scene}_bands_fit.json")
    scores = json.loads(gzip.decompress((out / "references.json.gz").read_bytes()))
    arrays = {}
    for name in MODE_NAMES:
        p = out / f"{name}.npy"
        assert sha(p) == info["per_prediction_sha256"][name]
        arrays[name] = np.load(p, mmap_mode="r")
    names = [*MODE_NAMES, "faster_base", "dtg_base", "dtg_refined"]
    region = region_fn()
    with ExitStack() as stack:
        zips = {k: stack.enter_context(ZipFile(spec["files"][file]["path"])) for k, file in
                (("faster_base", "faster_test"), ("dtg_base", "dtg_test"), ("dtg_refined", "dtg_refined"))}
        image_hashes = read(Path(spec["files"]["image_hashes"]["path"]))
        for i, row in enumerate(manifest["test"]):
            truth = {}
            for ch in ("rgb", "thermal"):
                p = data / ch / row[ch]
                assert sha(p) == image_hashes[f"{ch}/{row[ch]}"]
                truth[ch] = decode(p.read_bytes())
            gt = truth["rgb"]
            mask = region(gt.astype("f4") / 255, truth["thermal"].astype("f4") / 255)["dark_thermal_structure"]
            mx, my = mask[:, 1:] & mask[:, :-1], mask[1:] & mask[:-1]
            scores[i]["gradient_samples"] = 3 * int(mx.sum() + my.sum())
            for k in names:
                pred = arrays[k][i] if k in arrays else decode(zips[k].read(f"{i:05d}.png"))
                scores[i][k] = geometry_error(gt, pred, mx, my)
    weights = np.asarray([r["gradient_samples"] for r in scores])
    info["metrics"] = {k: {"psnr_db": float(np.mean([r[k]["psnr_db"] for r in scores])),
                          "dark_thermal_edge_gradient_mae": sum(r[k]["gradient_sum_u8"] for r in scores) / (255 * int(weights.sum()))}
                      for k in names}
    ids = np.arange(len(scores)) // 32
    blocks = ids[-1] + 1
    draws = np.random.default_rng(20261114).integers(0, blocks, (2000, blocks))
    def bootstrap(x):
        return np.bincount(ids, weights=x, minlength=blocks)[draws].sum(axis=1)
    info["paired_ci95_faster_ir_minus"] = {}
    for k in names:
        if k == "faster_ir":
            continue
        d = {}
        for metric, denom in (("psnr_db", np.ones(len(ids))), ("gradient_sum_u8", 255 * weights)):
            diff = bootstrap([r["faster_ir"][metric] - r[k][metric] for r in scores])
            denominator = bootstrap(denom)
            valid = denominator > 0
            d[metric] = np.quantile(diff[valid] / denominator[valid], [.025, .975]).tolist()
        info["paired_ci95_faster_ir_minus"][k] = d
    info["variant_binding_sha256"] = sha(directory / "binding.json")
    save(directory / (scene + "_bands.json"), info)
    save_rows(directory / (scene + "_bands_rows.json.gz"), scores)
    print(spec["variant"], scene, info["metrics"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    setup = sub.add_parser("bind")
    setup.add_argument("label")
    setup.add_argument("scene", choices=(*SCENES, "PourHotWater"))
    setup.add_argument("--faster-seed", type=int, required=True)
    for name in ("faster-train", "faster-test", "faster-checkpoint", "faster-receipt"):
        setup.add_argument("--" + name, type=Path)
    for action in ("fit", "render", "score"):
        sub.add_parser(action).add_argument("label")
    args = p.parse_args()
    if args.action == "bind":
        prepare(args)
    else:
        with bound(args.label) as (spec, result, work, data, manifest):
            if args.action == "score":
                score(spec, result, work, data, manifest)
            else:
                getattr(calibration, args.action)(spec["scene"])
