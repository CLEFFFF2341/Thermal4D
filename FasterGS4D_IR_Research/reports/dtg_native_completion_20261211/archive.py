"""Archive a complete native DTG endpoint and its paired CPU evaluation in local Git and LFS."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from deployment.generalization_faster import digest, read, save
from reports.dtg_cross_scene.dtg import Experiment, INFERENCE
from reports.dtg_cross_scene.suite import commit


SCENES = ("DeliverIcePacks", "HairDryer", "Hotwind", "IroningClothes", "LightTheCandles", "WhiteFoamCovers")
EXISTING = ("Bacon", "Covers", "HairDryerDark", "Heatingtable", "HotPressMachine")
VERSION = "native-dtg-local-archive-v1"


def require(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def relative(path):
    return path.relative_to(ROOT).as_posix()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def file_item(path, sha=None, *, lfs=False):
    actual = digest(path)
    require(sha is None or sha == actual, f"SHA-256 mismatch: {path}")
    return {"sha256": actual, "bytes": path.stat().st_size, "lfs": lfs}


def native_endpoint(scene):
    import torch
    from deployment.audit_dtg_finite_checkpoint import NAMES
    x = Experiment(scene)
    train_path = x.report / "train.json"
    render_path = x.report / "render-base.json"
    train, render, geo = read(train_path), read(render_path), read(x.geometry)
    require((train["scene"], train["method"], train["seed"], train["iterations"], train["status"])
            == (scene, "DTG", 0, 30000, "complete"), train_path)
    require((render["scene"], render["stage"], render["model_files"]) == (scene, "base", train["files"]), render_path)
    require(set(train["files"]) == set(INFERENCE) and all(geo[k] == train[k] == render[k] == h for k,h in x.hashes.items()), scene)
    require(render["camera_checks"]["finite_rgb_and_thermal"] and
            render["camera_checks"]["verified_views"] == train["train_frames"] + train["test_frames"], "render camera audit")

    geometry = x.geometry.parent
    audit = geometry.parents[1] / "native_inputs" / (scene + ".json")
    aud = read(audit)
    require(aud["status"] == "verified" and aud["geometry_receipt_sha256"] == train["geometry_sha256"], audit)
    existing = {x.geometry: file_item(x.geometry, train["geometry_sha256"]), audit: file_item(audit)}
    for name,key in (("alignment.json","alignment_sha256"), ("points3d.ply","points_sha256"),
                     ("aligned_png_sha256.json","aligned_png_sha256")):
        path = geometry / name
        existing[path] = file_item(path, geo[key])

    files = {path:file_item(path) for path in (train_path,render_path)}
    attempts = sorted((x.report / "attempts").glob("*/launch.json"))
    require(attempts, "Missing DTG training launch")
    for path in attempts:
        require(read(path)["inputs"] == x.hashes, path)
        files[path] = file_item(path)
        exited = path.with_name("exit.json")
        files[exited] = file_item(exited)
    for name in INFERENCE:
        path = x.art / "base" / name
        files[path] = file_item(path, train["files"][name], lfs=name != "cfg_args")

    model = x.art / "state/chkpnt30000.pth"
    rng_file = x.art / "state/chkpnt30000.rng.pt"
    files[model] = file_item(model, train["full_checkpoint_sha256"], lfs=True)
    files[rng_file] = file_item(rng_file, lfs=True)
    for path in (model, rng_file):
        with ZipFile(path) as archive:
            require(archive.testzip() is None, path)
    native,step = torch.load(model,map_location="cpu",weights_only=False)
    fields = dict(zip(NAMES,native,strict=True))
    optimizer = fields["optimizer"]
    states = optimizer["state"]
    require(step == 30000 and len(fields["xyz"]) == train["verified_export"]["points"], model)
    require(optimizer["param_groups"] and states and all({"step","exp_avg","exp_avg_sq"} <= v.keys() for v in states.values()), "Adam state")
    rng = torch.load(rng_file,map_location="cpu",weights_only=False)
    require(rng["iteration"] == step and rng["model_sha256"] == files[model]["sha256"], rng_file)
    require(rng["python"] and rng["numpy"] and rng["torch_cpu"].numel() and
            rng["torch_cuda"] and all(t.numel() for t in rng["torch_cuda"]), "RNG state")
    require(set(render["archives"]) == {"train_rgb.zip","test_rgb.zip"}, render_path)
    for split in ("train","test"):
        path = x.art / "base" / (split + "_rgb.zip")
        files[path] = file_item(path, render["archives"][path.name], lfs=True)
        count = len(x.manifest[split])
        require(count == train[split + "_frames"] == geo[split + "_frames"], split)
        with ZipFile(path) as archive:
            require(archive.namelist() == [f"{i:05d}.png" for i in range(count)] and archive.testzip() is None, path)
    evidence = dict(iterations=step, gaussian_count=train["verified_export"]["points"],
                    checkpoint_fields=len(fields), adam_states=len(states), adam_groups=len(optimizer["param_groups"]),
                    train_frames=train["train_frames"], test_frames=train["test_frames"],
                    rng_states=["python","numpy","torch_cpu","torch_cuda"])
    return x, files, existing, evidence


def include_scores(x, files, *, regression=False):
    folder = HERE/"regression" if regression else HERE
    path = folder / x.scene / "metrics.json"
    score = read(path)
    native = score["sources"]["dtg"]
    expected = read(x.report / "train.json")
    methods = {"dtg","faster_ir","time_windows"}
    require((score["scene"],score["seed"],score["stage"],score["split"],score["size"],score["regression"],score["matched_dtg"]) ==
            (x.scene,0,"base","official test",[320,240],regression,True), path)
    require(set(score["groups"]["all"]["models"]) == methods, path)
    require(native["test_rgb_sha256"] == files[x.art / "base/test_rgb.zip"]["sha256"] and native["weights"] == expected["files"], path)
    for key, source in (("train_receipt_sha256", x.report/"train.json"), ("render_receipt_sha256", x.report/"render-base.json"),
                        ("full_checkpoint_sha256", x.art/"state/chkpnt30000.pth")):
        require(native[key] == files[source]["sha256"], f"{key} mismatch in {path}")
    frame_name = score["per_frame"]["file"]
    require(Path(frame_name).name == frame_name and frame_name.endswith(".json.gz"), frame_name)
    frames = path.with_name(frame_name)
    files[frames] = file_item(frames, score["per_frame"]["sha256"])
    with gzip.open(frames, "rt", encoding="utf-8") as stream:
        rows = json.load(stream)
    require(len(rows) == len(x.manifest["test"]) == score["groups"]["all"]["frames"], frames)
    for i,(row,view) in enumerate(zip(rows,x.manifest["test"],strict=True)):
        require(row["index"] == i and row["rgb"] == view["rgb"] and row["thermal"] == view["thermal"] and
                row["timestamp"] == view["timestamp"] and set(row["models"]) == methods, f"Test-frame identity {i}")
        require(isinstance(row["gradient_samples"],int) and row["gradient_samples"] >= 0 and
                all(isinstance(m[k],int) and m[k] >= 0 for m in row["models"].values()
                    for k in ("gradient_sum_u8","sse_u8")), f"Unbound integer errors for test frame {i}")
    files[path] = file_item(path)


def verify_git(files, revision):
    env = git("lfs","env").decode(errors="replace").splitlines()
    media = Path(next(line.removeprefix("LocalMediaDir=") for line in env if line.startswith("LocalMediaDir=")))
    for path,item in files.items():
        blob = git("cat-file","blob", f"{revision}:{relative(path)}")
        sha = item["sha256"]
        if item["lfs"]:
            pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{sha}\nsize {item['bytes']}\n"
            require(blob.decode("ascii") == pointer, f"Invalid LFS pointer: {path}")
            stored = media / sha[:2] / sha[2:4] / sha
            require(stored.stat().st_size == item["bytes"] and digest(stored) == sha, stored)
        else:
            require(hashlib.sha256(blob).hexdigest() == sha, f"Git blob differs: {path}")


def archive_scene(scene, verify_only):
    x,files,existing,evidence = native_endpoint(scene)
    include_scores(x, files)
    combined = {**existing, **files}
    receipt = HERE / scene / "archive.json"
    entry = dict(schema=VERSION, scene=scene, evidence=evidence,
                 files={relative(k):v for k,v in sorted(combined.items())})
    if receipt.exists():
        previous = read(receipt)
        if all(previous.get(k) == v for k,v in entry.items()):
            verify_git(combined, previous["data_commit"])
            verify_git(combined, "HEAD")
            if not verify_only:
                commit([receipt], f"Seal {scene} verified native DTG archive")
            verify_git({receipt:file_item(receipt)}, "HEAD")
            return previous
    require(not verify_only, f"Archive receipt is missing or outdated: {receipt}")
    verify_git(existing, "HEAD")
    revision = commit(list(files), f"Archive {scene} native DTG 30k and matched three-model evaluation")
    verify_git(combined, revision)
    entry["data_commit"] = revision
    save(receipt, entry)
    commit([receipt], f"Seal {scene} verified native DTG archive")
    verify_git({receipt:file_item(receipt)}, "HEAD")
    return entry


def baseline_check(scene):
    x,files,existing,evidence = native_endpoint(scene)
    verify_git({**files, **existing}, "HEAD")
    count = len(files)
    if scene == "Bacon":
        include_scores(x,files,regression=True)
    return dict(scene=scene, verified_native_files=count, verified_geometry_files=len(existing),
                verified_score_files=len(files)-count, **evidence)


def wait_all():
    for scene in SCENES:
        while not (HERE/scene/"metrics.json").is_file():
            time.sleep(20)
        receipt = archive_scene(scene, False)
        print(scene, receipt["data_commit"], flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("scene", choices=SCENES, nargs="?")
    action.add_argument("--audit-existing", choices=EXISTING, metavar="SCENE")
    action.add_argument("--wait-all", action="store_true")
    parser.add_argument("--verify", action="store_true", help="Verify the published scene receipt and Git objects without modifying Git")
    args=parser.parse_args()
    if args.wait_all:
        wait_all()
    elif args.audit_existing:
        print(json.dumps(baseline_check(args.audit_existing), indent=2))
    else:
        record=archive_scene(args.scene,args.verify)
        print(args.scene, record["data_commit"], relative(HERE/args.scene/"archive.json"))
