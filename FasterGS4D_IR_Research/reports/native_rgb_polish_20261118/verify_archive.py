"""Archive exact benchmark PNGs and verify native model, metric, process and Git LFS identities."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZIP_STORED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "deployment"))
from evaluate_native_rgb_polish import ARMS, groups, verified_quality
from run_native_rgb_polish import completed, read, sha


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verified_bytes(path, digest):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, f"File identity changed: {path}")
    return raw


def pack_images(path, items):
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            new = Path(temp) / path.name
            with ZipFile(new, "x") as archive:
                for key, (original, digest) in items.items():
                    info = ZipInfo(key, (1980, 1, 1, 0, 0, 0))
                    info.compress_type = ZIP_STORED
                    archive.writestr(info, verified_bytes(original, digest))
            new.rename(path)
    with ZipFile(path) as archive:
        require(archive.namelist() == list(items), "Incorrect ZIP inventory")
        for key, (original, digest) in items.items():
            require(archive.read(key) == verified_bytes(original, digest), f"Different archived PNG: {key}")


def verify_split(split):
    completed(split)
    report = HERE / split
    artifacts = ROOT / "artifacts/native_rgb_polish" / split
    status = read(report / "status.json")
    stages = status["stages"]
    for stage, binding in stages.items():
        proc = report / "process" / stage
        launch, stop = (read(proc / f"{name}.json") for name in ("launch", "exit"))
        require(all(stop[k] == v for k, v in launch.items()) and launch["pid"] == binding["pid"]
                and stop["actual_exit_code"] == 0, f"Process mismatch: {stage}")
    inputs, names = verified_quality(split, report / "quality")
    labels = groups(split)
    render = read(report / "render/render.json")
    require(render["status"] == "complete" and render["quality_claims_allowed"] and
            not render["cpu_native_failed_indices"] and len(render["frames"]) == len(names), "Invalid render")
    require(all(sha(p) == d for p,d in inputs["sources_sha256"].items()), "Evaluation dependencies changed")
    require(all(sha(p) == d for p,d in inputs["manifest_ground_truth_sha256"].items()), "Changed source targets")
    for group, digests in inputs["png_sha256"].items():
        for name in names:
            require(sha(Path(inputs["folders"][group]) / name) == digests[name], f"Changed {group}/{name}")
    source = report / "lpips/sources.json"
    measured = read(report / "lpips/result.json")
    provenance = read(source)
    require(measured["sources_sha256"] == sha(source)
            and provenance["quality_sha256"] == sha(report / "quality/result.json")
            and provenance["inputs_sha256"] == sha(report / "quality/inputs.json"), "LPIPS source mismatch")
    lpips_names = []
    for file, digest in measured["chunks_sha256"].items():
        chunk = json.loads(verified_bytes(report / "lpips" / file, digest))
        require(chunk["sources_sha256"] == measured["sources_sha256"], f"LPIPS chain mismatch: {file}")
        for name, frame in chunk["rows"].items():
            lpips_names.append(name)
            require(frame["gt_sha256"] == inputs["png_sha256"]["gt"][name]
                    and set(frame["groups"]) == set(labels), f"LPIPS frame mismatch: {name}")
            for group in labels:
                record = frame["groups"][group]
                require(record["render_sha256"] == inputs["png_sha256"][group][name]
                        and set(record["scores"]) == {"vgg", "alex"}, f"LPIPS render mismatch: {group}/{name}")
    require(lpips_names == names, "LPIPS chunks have missing or misordered frames")
    assets = {}
    pngs = {}
    train_views = 736 if split == "official" else 644
    for arm in ARMS:
        train = read(report / arm / "training.json")
        base, refined = (render[k][arm] for k in ("checkpoints", "candidate_checkpoints"))
        require(train["arm"] == arm and train["optimization_views"] == train_views
                and train["optimization_epochs"] == 3 and train["thermal_images_opened"] == 0
                and train["rgb_view_visits"] == train_views * 3, "Wrong optimization input or budget")
        require(train["checkpoint_sha256"] == refined["base_sha256"] == base["sha256"] == sha(base["path"])
                and refined["rendered_from_reopened_native_checkpoint"] and refined["load_model_means_equal"],
                f"Invalid native checkpoint lineage: {arm}")
        for file, digest in ((artifacts / arm / "delta.npz", train["weights_sha256"]),
                             (artifacts / arm / "candidate/final.pt", refined["sha256"])):
            require(sha(file) == digest, f"Changed model artifact: {file}")
            assets[file.relative_to(ROOT).as_posix()] = {"sha256": digest, "bytes": file.stat().st_size}
        for row, name in zip(render["frames"], names, strict=True):
            h = inputs["png_sha256"][arm][name]
            require(row["filename"] == name and row["native_audit"][arm]["passed"]
                    and row["png_sha256"][arm] == h, "Native render/score identity mismatch")
            pngs[f"{arm}/{name}"] = Path(inputs["folders"][arm]) / name, h
    archive = artifacts / "predictions.zip"
    pack_images(archive, pngs)
    assets[archive.relative_to(ROOT).as_posix()] = {"sha256": sha(archive), "bytes": archive.stat().st_size}
    return dict(split=split, status_sha256=sha(report / "status.json"), stages=stages, training_views_per_arm=train_views,
                validation_views=len(names), archived_prediction_pngs=len(pngs), model_frame_scores=len(names)*len(labels),
                lpips_network_evaluations=len(names)*len(labels)*2,
                checked_metric_png_identities=len(names)*len(inputs["folders"]),
                manifest_target_sources_verified=len(inputs["manifest_ground_truth_sha256"]), assets=assets)


def verify_lfs(split, revision):
    manifest = read(HERE / split / "archive_verification.json")
    env = subprocess.check_output(["git","lfs","env"], cwd=ROOT, text=True).splitlines()
    storage = Path(next(line.split("=", 1)[1] for line in env if line.startswith("LocalMediaDir=")))
    for path, entry in manifest["assets"].items():
        digest = entry["sha256"]
        pointer = subprocess.check_output(["git","show",f"{revision}:{path}"], cwd=ROOT, text=True)
        require(pointer.splitlines() == ["version https://git-lfs.github.com/spec/v1",f"oid sha256:{digest}",
                                         f"size {entry['bytes']}"], f"Incorrect Git LFS pointer: {path}")
        blob = storage / digest[:2] / digest[2:4] / digest
        require(blob.stat().st_size == entry["bytes"] and sha(blob) == digest, f"Incorrect Git LFS object: {path}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=("seed0", "seed1", "official"))
    cli.add_argument("--git-lfs", metavar="REVISION", help="Check committed assets, or use an empty revision for the index")
    args = cli.parse_args()
    if args.git_lfs is not None:
        verify_lfs(args.split, args.git_lfs)
    else:
        inventory = verify_split(args.split)
        (HERE / args.split / "archive_verification.json").write_text(
            json.dumps(inventory, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(f"{args.split}: archive verified")
