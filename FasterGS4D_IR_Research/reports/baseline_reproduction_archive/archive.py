"""Archive the two original, completed local studies without writing into their workspaces."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WORK = REPO.parent
ART = REPO / "artifacts/baseline_reproduction"
DTG = WORK / "DTG"
ALIGNED = WORK / "FasterGS4D_DTG_Aligned"
SITE = WORK / "FasterGS4D_IR/.conda/nerficg/Lib/site-packages"
DTG_MODEL = DTG / "output/hairdryer_dark_30k_s0"
UPSTREAM = "70768baf6e6a3d6e62c5e718f3ea876b5cdbf3ab"
ALIGNED_CKPT = {"rgb": "69bbe42ce005233d346ef106ef941d361a0ef095d4e93551420ebce5819bf013",
                "ir": "ab22577f0bb7a6f1ce2898ab26fa551d4c3ff6f50d6f07fc6854a2e53cca0f0a"}


def read(path):
    return json.loads(path.read_bytes())


def json_bytes(obj):
    return (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode()


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_verified(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing evidence differs: {path}")
        return
    path.write_bytes(data)


def safe_files(path):
    return [p for p in path.rglob("*") if p.is_file() and not
            {"__pycache__", ".git", "build", "dist"}.intersection(p.parts) and p.suffix != ".pyc"]


def archive_zip(path, members):
    # Store fixed metadata so a reconstruction from these original bytes yields the same ZIP.
    def verify():
        with zipfile.ZipFile(path) as zin:
            if zin.namelist() != sorted(members):
                raise ValueError(f"Archive membership differs: {path}")
            for name in zin.namelist():
                with zin.open(name) as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != sources[name]:
                        raise ValueError(f"Archive member differs: {name}")

    sources = {k: sha(v) for k, v in members.items()}
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=path.parent) as td:
            tmp = Path(td) / path.name
            with zipfile.ZipFile(tmp, "w") as zout:
                for name in sorted(members):
                    info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
                    info.compress_type = zipfile.ZIP_DEFLATED
                    info.external_attr = 0o100644 << 16
                    with members[name].open("rb") as src, zout.open(info, "w") as dst:
                        shutil.copyfileobj(src, dst)
            tmp.rename(path)
    verify()
    return {"path": path.relative_to(REPO).as_posix(), "bytes": path.stat().st_size,
            "sha256": sha(path), "members_sha256": dict(sorted(sources.items()))}


def local_map(root, files):
    return {p.relative_to(root).as_posix(): p for p in files}


def png_rows(folder, groups, expected):
    result = {}
    for group in groups:
        directory = folder / group
        names = sorted(directory.glob("*.png"))
        if len(names) != expected:
            raise ValueError(f"Expected {expected} images: {directory}")
        result[group] = {p.name: sha(p) for p in names}
    return result


def render_hashes(root, models):
    out = {}
    for model, modalities in models:
        for modality in modalities:
            for part in ("renders", "gt"):
                role = (model / f"test/ours_30000/test_{modality}/{part}").relative_to(root).as_posix()
                out.update(png_rows(root, [role], 736))
    return out


def dtg(folder, art):
    source = read(DTG / "deployment/source_manifest.json")
    rev = subprocess.check_output(["git", "-C", DTG, "rev-parse", "HEAD"], text=True).strip()
    if rev != UPSTREAM or source["dtg_commit"] != rev:
        raise ValueError("DTG upstream moved")
    tracked = subprocess.check_output(["git", "-C", DTG, "ls-files", "-z"]).decode().rstrip("\0").split("\0")
    files = {DTG / n for n in tracked} | set(safe_files(DTG / "deployment"))
    for item in source["local_source_files"] + source["compatible_rasterizer"]["verified_files"]:
        p = DTG / item["path"]
        if sha(p) != item["sha256"]:
            raise ValueError(f"DTG source changed after the run: {p}")
        files.add(p)
    for name in ("README_REPRODUCTION_zh.md", "requirements-windows.txt",
                 "arguments/MeetingRoom/HairDryerDark_smoke.py"):
        files.add(DTG / name)
    camera = DTG / "data/HairDryerDark"
    for mod in ("rgb", "thermal"):
        files.update(safe_files(camera / mod / "camera"))
        files.update(camera.joinpath(mod).glob("*.json"))
        files.update(camera.joinpath(mod).glob("points3D.*"))
    files.update(p for p in DTG_MODEL.glob("*") if p.is_file() and p.suffix != ".pth")
    members = local_map(DTG, files)
    live = subprocess.check_output(["git", "-C", DTG, "ls-files", "--cached", "--others",
                                    "--exclude-standard", "-z"]).decode().rstrip("\0").split("\0")
    if not set(live).issubset(members):
        raise ValueError("An upstream-tracked file or local working-tree addition is absent")
    patch = subprocess.check_output(["git", "-C", DTG, "diff", "--no-ext-diff", "--binary", "--full-index", "HEAD", "--"])
    write_verified(folder / "working_tree.patch", patch)
    write_verified(folder / "results.json", (DTG / "deployment/results.json").read_bytes())
    bundle = archive_zip(art / "source_and_results.zip", members)
    print("DTG verified source/evidence files", len(members), flush=True)
    weights = [DTG_MODEL / "chkpnt30000.pth", *safe_files(DTG_MODEL / "point_cloud/iteration_30000")]
    if sha(weights[0]) != read(DTG / "deployment/results.json")["checkpoint_sha256"]:
        raise ValueError("DTG optimizer checkpoint changed")
    model_bundle = archive_zip(art / "native_model.zip", local_map(DTG, weights))
    raw = png_rows(DTG, ["data/HairDryerDark/" + mod + "/images/1x" for mod in ("rgb", "thermal")], 1472)
    output = render_hashes(DTG, [(DTG_MODEL, ["rgb", "thermal"])])
    return ({"root": DTG.name, "upstream_url": read(DTG / "deployment/environment.json")["upstream"],
             "upstream_commit": rev, "compatible_rasterizer": {k: source["compatible_rasterizer"][k]
             for k in ("url", "commit", "source_path")}, "compatible_rasterizer_files": len(source["compatible_rasterizer"]["verified_files"]),
             "working_tree_patch_sha256": sha(folder/"working_tree.patch"), "source_and_results": bundle,
             "native_model": model_bundle}, {"dataset_png_sha256": raw, "evaluation_png_sha256": output})


def aligned(folder, art):
    files = set(safe_files(ALIGNED / "src")) | set(safe_files(ALIGNED / "deployment")) | set(safe_files(ALIGNED / "configs"))
    files.update(ALIGNED / n for n in ("README_zh.md", "RESULTS_zh.md", "LICENSE",
                                       "data/HairDryerDark/alignment.json", "data/HairDryerDark/points3d.ply"))
    models, weights = [], {}
    ref = ALIGNED / "output/dtg_reference"
    files.update(ref.glob("*.json"))
    models.append((ref, ["rgb", "thermal"]))
    for arm in ("rgb", "ir"):
        run = read(ALIGNED / f"deployment/{arm}_run.json")
        model = Path(run["model_path"])
        if model.resolve().parent != (ALIGNED / "output/FasterGS4D").resolve() or run["iterations"] != 30000:
            raise ValueError("Unrecognized FasterGS model")
        files.update(p for p in model.glob("*") if p.is_file())
        models.append((model, run["rendered_modalities"]))
        src = model / "checkpoints/final.pt"
        target = art / arm / "final.pt"
        expected = ALIGNED_CKPT[arm]
        if sha(src) != expected:
            raise ValueError(f"Registered checkpoint differs: {arm}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=target.parent) as td:
                tmp = Path(td) / "final.pt"
                shutil.copyfile(src, tmp)
                tmp.rename(target)
        if sha(target) != expected:
            raise ValueError(f"Archived checkpoint differs: {arm}")
        weights[arm] = {"source": src.relative_to(ALIGNED).as_posix(), "sha256": expected,
                        "bytes": target.stat().st_size, "artifact": target.relative_to(REPO).as_posix()}
    members = local_map(ALIGNED, files)
    bundle = archive_zip(art / "source_and_results.zip", members)
    write_verified(folder / "comparison.json", (ALIGNED / "deployment/comparison.json").read_bytes())
    # Keep the installed Windows bindings alongside the experiment's local source wrappers.
    runtime = [*safe_files(SITE/"FasterGS4DCudaBackend"), *safe_files(SITE/"simple_knn"),
               *safe_files(SITE/"MortonEncoding"), *safe_files(SITE/"fused_ssim"), *SITE.glob("fused_ssim_cuda*.pyd")]
    native_runtime = archive_zip(art/"windows_kernels.zip", local_map(SITE, runtime))
    raw = png_rows(ALIGNED, [f"data/HairDryerDark/{mod}" for mod in ("rgb", "thermal")], 1472)
    output = render_hashes(ALIGNED, models)
    return ({"root": ALIGNED.name, "source_and_results": bundle, "native_checkpoints": weights,
             "local_windows_kernels": native_runtime}, {"dataset_png_sha256": raw, "evaluation_png_sha256": output})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", choices=("dtg", "aligned"))
    name = parser.parse_args().baseline
    folder, dest = HERE / name, ART / name
    folder.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    record, png = (dtg if name == "dtg" else aligned)(folder, dest)
    write_verified(folder / "png_sha256.json", json_bytes(png))
    record["png_sha256_manifest"] = sha(folder / "png_sha256.json")
    record["image_counts"] = {k: sum(len(g) for g in groups.values()) for k, groups in png.items()}
    write_verified(folder / "archive.json", json_bytes(record))
    print(name, record["image_counts"], "manifest", sha(folder / "archive.json"))
