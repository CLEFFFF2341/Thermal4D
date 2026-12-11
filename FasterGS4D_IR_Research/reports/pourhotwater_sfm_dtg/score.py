"""Render a corrected DTG endpoint with its stock CUDA implementation and score both official splits."""
import argparse
from contextlib import ExitStack
from io import BytesIO
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ART = ROOT / "artifacts" / HERE.name
DTG = ROOT.parent / "DTG"
sys.path.insert(0, str(ROOT))
from deployment.generalization_faster import save
from reports.pourhotwater_rgb_only.evaluate import summarize
from reports.pourhotwater_training_controls.verification import audit

POINTS = "point_cloud/iteration_30000/point_cloud.ply"
DEFORMATION = "point_cloud/iteration_30000/deformation.pth"
NATIVE_FILES = ("cfg_args", POINTS, DEFORMATION)


def model_files(stage):
    train = audit.read(HERE/"train.json")
    base = {name: train["files"][name] for name in NATIVE_FILES}
    if stage == "base":
        return base
    fit = audit.read(HERE/"polish.json")
    assert {name: fit["base_model_sha256"][name] for name in NATIVE_FILES} == base
    files = {name: fit["model_sha256"][name] for name in NATIVE_FILES}
    assert files[POINTS] != base[POINTS]
    assert all(files[name] == base[name] for name in ("cfg_args", DEFORMATION))
    return files


def render_model(stage, model, signed, scene):
    dest = ROOT / "output" / HERE.name / ("render_" + stage)
    for name, signature in signed.items():
        source = audit.bound(model/name, signature)
        target = dest/name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                target.hardlink_to(source)
            except OSError:
                shutil.copyfile(source, target)
        audit.bound(target, signature)
    command = [sys.executable, "-X", "utf8", "-B", str(DTG/"deployment/run.py"), str(HERE/"score_native.py"),
               "-s", str(scene), "--model_path", str(dest), "--configs", str(DTG/"arguments/MeetingRoom/PourHotWater.py"),
               "-r", "2", "--iteration", "30000", "--skip_video"]
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", PYTHONFAULTHANDLER="1")
    print(f"Rendering native DTG {stage} training/test images", flush=True)
    with (dest/"stdout.log").open("wb") as stdout, (dest/"stderr.log").open("wb") as stderr:
        subprocess.run(command, check=True, stdout=stdout, stderr=stderr, env=env, cwd=DTG)
    return dest, command


def decode(blob):
    with Image.open(BytesIO(blob)) as image:
        assert image.size == (320, 240) and image.mode == "RGB"
        return np.array(image)


def score_split(dest, split, manifest, hashes, region, archive):
    rows = []
    prediction_dir = dest / split / "ours_30000"
    frames = manifest[split]
    names = [f"{i:05d}.png" for i in range(len(frames))]
    assert len(names) == 808
    folders = {kind: prediction_dir / f"{split}_{kind}" for kind in ("rgb", "thermal")}
    for folder in folders.values():
        for kind in ("gt", "renders"):
            assert sorted(p.name for p in (folder/kind).glob("*.png")) == names
    for i, (name, row) in enumerate(zip(names, frames, strict=True)):
        truth = {}
        for kind, folder in folders.items():
            key = f"{kind}/{row[kind]}"
            truth[kind] = audit.png((audit.DATA/key).read_bytes(), hashes[key])
            assert np.array_equal(truth[kind], decode((folder/"gt"/name).read_bytes())), (split, key)
        gt = truth["rgb"]
        raw = (folders["rgb"]/"renders"/name).read_bytes()
        pred = decode(raw)
        if archive is not None:
            archive.writestr(ZipInfo(name), raw)
        roi = region(gt.astype(np.float32)/255, truth["thermal"].astype(np.float32)/255)["dark_thermal_structure"]
        mx, my = roi[:,1:] & roi[:,:-1], roi[1:] & roi[:-1]
        psnr, sse, gradient = audit.values(gt, pred, mx, my)
        rows.append(dict(index=i, camera=audit.camera(row["rgb"]), rgb=row["rgb"], psnr_db=psnr,
                         sse_u8=sse, gradient_sum_u8=gradient, gradient_samples=3*int(mx.sum()+my.sum())))
    scores = dict(all=summarize(rows), **{s:summarize([r for r in rows if r["camera"] == s]) for s in ("left", "right")})
    return rows, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("base", "refined"))
    parser.add_argument("--model", type=Path, help="Alternate directory containing identical verified native files")
    args = parser.parse_args()
    model = args.model.resolve() if args.model else ART/args.stage
    signed = model_files(args.stage)
    pack = audit.read(ROOT/"reports/pourhotwater_rgb_repair/dtg_dataset_sparse.json")
    scene = Path(pack["dataset"])
    sparse = audit.read(ROOT/"reports/pourhotwater_rgb_repair/selection.json")["candidates"]["pourhotwater_sfm_rgb_s0"]
    assert pack["source_alignment_sha256"] == sparse["cameras_sha256"]
    assert pack["initial_ply_sha256"] == sparse["initial_points_sha256"] and pack["points"] == 6851
    audit.bound(ROOT/"reports/pourhotwater_rgb_sfm/dataset/alignment.json", sparse["cameras_sha256"])
    manifest, hashes, origins = audit.ground_truth()
    for kind in ("rgb", "thermal"):
        audit.bound(scene/kind/"points3D.ply", sparse["initial_points_sha256"])
        split_data = audit.read(scene/kind/"dataset.json")
        for split, group in (("train", "train_ids"), ("test", "val_ids")):
            allowed = set(split_data[group])
            assert [n+".png" for n in split_data["ids"] if n in allowed] == [f[kind] for f in manifest[split]]
    dest, command = render_model(args.stage, model, signed, scene)
    checks = audit.read(dest/"native_camera_checks.json")
    assert checks["verified_train_and_test_views"] == 1616 and checks["finite_rgb_and_thermal"]
    region = audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]
    archive = ART / args.stage / "test_rgb.zip"
    source_paths = [Path(__file__), HERE/"score_native.py", DTG/"render.py", DTG/"deployment/run.py",
                    DTG/"gaussian_renderer/__init__.py", DTG/"arguments/MeetingRoom/PourHotWater.py",
                    DTG/"arguments/MeetingRoom/default.py"]
    source_hashes = {str(p.relative_to(ROOT.parent)):audit.sha(p) for p in source_paths}
    for split in ("train", "test"):
        with ExitStack() as stack:
            packed = None
            if split == "test":
                packed = stack.enter_context(ZipFile(archive.with_suffix(".tmp"), "w"))
            rows, score = score_split(dest, split, manifest, hashes, region, packed)
        record = dict(stage=args.stage, split=split, rows=rows, score=score, origins=origins, command=command,
                      cameras_sha256=sparse["cameras_sha256"], points_sha256=sparse["initial_points_sha256"],
                      model_sha256=signed, original_ground_truth_pixel_parity=True, camera_checks=checks,
                      source_sha256=source_hashes, weights_receipt_sha256=audit.sha(HERE/("train.json" if
                      args.stage == "base" else "polish.json")))
        if split == "test":
            archive.with_suffix(".tmp").replace(archive)
            record["predictions"] = dict(path=archive.relative_to(ROOT).as_posix(), sha256=audit.sha(archive))
        save(HERE/"scores"/args.stage/(split+".json"), record)
        print(args.stage, split, score, flush=True)


if __name__ == "__main__":
    main()
