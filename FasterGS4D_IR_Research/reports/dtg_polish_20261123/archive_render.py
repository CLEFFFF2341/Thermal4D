"""Archive the original PNG bytes and recheck the native DTG model after rendering."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ART = ROOT / "artifacts/dtg_rgb_polish/official"
NATIVE = ART / "native"
RECEIPT = HERE / "official/render_archive_verification.json"


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def pack_and_verify():
    render_path = HERE / "render.json"
    render = load(render_path)
    proc = HERE / "official/process/render"
    launch = load(proc / "launch.json")
    done = load(proc / "exit.json")
    check(done["actual_exit_code"] == 0 and done["pid"] == render["pid"] == launch["pid"]
          and done["stage"] == "render" and done["split"] == "official", "Missing successful renderer")
    check(done["entrypoint_sha256"] == sha(Path(done["command"][2])), "Renderer source changed")
    for file, expected in done["streams_sha256"].items():
        check(sha(Path(file)) == expected, "Renderer output stream changed")
    fit = HERE / "official/training.json"
    check(render["fit_sha256"] == sha(fit) and render["weights_sha256"] == sha(ART / "delta.npz"),
          "Fit or fitted displacement changed")
    names = [f"{i:05d}.png" for i in range(736)]
    preds = Path(render["pred_root"])
    check(render["status"] == "complete" and render["frames"] == 736 and list(render["png_sha256"]) == names
          and sorted(p.name for p in preds.iterdir()) == names, "Official prediction set changed")
    archive = ART / "predictions.zip"
    if not archive.exists():
        with tempfile.TemporaryDirectory(dir=ART) as tmp:
            candidate = Path(tmp) / archive.name
            with ZipFile(candidate,"x") as bundle:
                for name in names:
                    raw = (preds/name).read_bytes()
                    check(hashlib.sha256(raw).hexdigest() == render["png_sha256"][name], f"Changed PNG: {name}")
                    bundle.writestr(ZipInfo(name, (1980,1,1,0,0,0)), raw)
            candidate.rename(archive)
    with ZipFile(archive) as bundle:
        check(bundle.namelist() == names, "Wrong ZIP inventory")
        for name in names:
            raw = bundle.read(name)
            check(raw == (preds/name).read_bytes() and hashlib.sha256(raw).hexdigest() == render["png_sha256"][name],
                  f"Native prediction hash mismatch: {name}")
    model = {Path(k): v for k,v in render["model_sha256"].items()}
    rel = Path("point_cloud/iteration_30000")
    check(set(model) == {Path("cfg_args"), rel/"point_cloud.ply", rel/"deformation.pth"},
          "Native model inventory changed")
    old = ROOT.parent / "DTG/output/hairdryer_dark_30k_s0"
    for name,digest in model.items():
        check(sha(NATIVE/name) == digest, f"Changed native model member: {name}")
        if name.name != "point_cloud.ply":
            check(sha(old/name) == digest, f"Frozen native member changed: {name}")
    # Re-read both PLY files rather than accepting the exporter's center assertion alone.
    import numpy as np
    from plyfile import PlyData
    original, updated = [PlyData.read(folder/rel/"point_cloud.ply")["vertex"].data for folder in (old,NATIVE)]
    check(original.dtype == updated.dtype and len(updated) == 30606, "Different native vertex layout")
    with np.load(ART/"delta.npz",allow_pickle=False) as delta:
        expected = np.column_stack([original[c] for c in ("x","y","z")]) + delta["delta_means"]
    xyz = np.column_stack([updated[c] for c in ("x","y","z")])
    check(np.array_equal(expected,xyz) and hashlib.sha256(xyz.tobytes()).hexdigest() == render["reloaded_centers_sha256"],
          "Reloaded canonical coordinates differ from the trained model")
    frozen = [k for k in original.dtype.names if k not in ("x","y","z")]
    for name in frozen:
        check(original[name].tobytes() == updated[name].tobytes(), f"Changed frozen PLY attribute: {name}")
    assets = [archive, *(NATIVE/p for p in model)]
    registry = {p.relative_to(ROOT).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in assets}
    RECEIPT.write_text(json.dumps(dict(render_sha256=sha(render_path),render_exit_sha256=sha(proc/"exit.json"),
        fit_sha256=sha(fit), official_native_pngs=len(names), native_point_count=len(updated),
        byte_identical_non_position_properties=frozen, displaced_points=int(np.any(expected!=np.column_stack(
            [original[c] for c in ("x","y","z")]),axis=1).sum()), assets=registry),indent=2)+"\n",encoding="utf8")


def verify_git(revision):
    git = lambda *args: subprocess.check_output(["git",*args],cwd=ROOT)
    storage = Path(next(l.split("=",1)[1] for l in git("lfs","env").decode().splitlines() if l.startswith("LocalMediaDir=")))
    rec = load(RECEIPT)
    for name,entry in rec["assets"].items():
        digest, size = entry["sha256"], entry["bytes"]
        blob = git("show",f"{revision}:{name}")
        if Path(name).name == "cfg_args":
            check(hashlib.sha256(blob).hexdigest() == digest, "Committed native configuration differs")
        else:
            pointer = ["version https://git-lfs.github.com/spec/v1", f"oid sha256:{digest}", f"size {size}"]
            check(blob.decode("ascii").splitlines() == pointer, f"Invalid Git LFS pointer: {name}")
            obj = storage / digest[:2] / digest[2:4] / digest
            check(obj.stat().st_size == size and sha(obj) == digest, f"Invalid LFS media: {name}")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--git",metavar="REVISION")
    args=ap.parse_args()
    if args.git is None:
        pack_and_verify()
    else:
        verify_git(args.git)
