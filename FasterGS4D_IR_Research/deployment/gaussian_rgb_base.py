"""Load the three frozen pure-RGB FasterGS4D baselines and check CPU/native render agreement."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import gaussian_cpu_geometry as geometry
import gaussian_cpu_render as renderer
from build_gaussian_cpu_blend import sha

ROOT = renderer.ROOT
REPORT = ROOT / "reports/gaussian_rgb_base_20261118"
CKPT = {
    "seed0": ("de2221de1a7c765a7778ccdf1148fda3a9a6185b1eb534d53c93904a7a392c59", 1458738),
    "seed1": ("efedea7ede3ca227fffeea78f7a8547cf12a1e164cde56d43c45c72d427a20ee", 1459094),
    "official": ("69bbe42ce005233d346ef106ef941d361a0ef095d4e93551420ebce5819bf013", 1451508),
}
INTERNAL_MANIFEST = "efcd9e60652582b20c9937fca278b347aa9cbd6a58347d011820b7be2a20582b"
OFFICIAL_MANIFEST = "fd2d616d9c9a9e44a834abb6cacbb9cf3eb6cbf922e5e8b8b017f70a0f223f46"


def run_record(split):
    if split not in CKPT:
        raise ValueError(f"Unknown baseline split {split}")
    if split == "official":
        return ROOT.parent / "FasterGS4D_DTG_Aligned/deployment/rgb_run.json"
    return ROOT / f"reports/val_rgb_s{split[-1]}/run.json"


def rgb_paths(split):
    """Return the registered checkpoint {path,sha256}, native render directory and alignment path."""
    run_path = run_record(split)
    run = json.loads(run_path.read_bytes())
    expected, count = CKPT[split]
    model_dir = Path(run["model_path"]).resolve()
    path = model_dir / "checkpoints/final.pt"
    if run["thermal_weight"] != 0 or run["iterations"] != 30000 or run["gaussians"] != count:
        raise ValueError("Unexpected RGB baseline run receipt")
    if split == "official":
        if run["test_views"] != 736 or run["rendered_modalities"] != ["rgb"]:
            raise ValueError("Unexpected official RGB evaluation")
        native = model_dir / "test/ours_30000/test_rgb/renders"
        manifest = run_path.parents[1] / "data/HairDryerDark/alignment.json"
    else:
        if (run["seed"] != int(split[-1]) or run["name"] != f"val_rgb_s{split[-1]}"
                or run["train_views"] != 644 or run["eval_views"] != 92
                or run["guidance_mode"] != "none" or run["resumed_from"] is not None
                or run["checkpoint"]["sha256"] != expected
                or Path(run["checkpoint"]["path"]).resolve() != path
                or Path(run["evaluation_path"]).resolve() != model_dir / "evaluation"):
            raise ValueError("Unexpected internal RGB model or evaluation paths")
        native = model_dir / "evaluation/renders"
        manifest = ROOT / "data/validation/alignment.json"
    if (not path.is_file() or not native.is_dir()
            or sha(manifest) != (OFFICIAL_MANIFEST if split == "official" else INTERNAL_MANIFEST)):
        raise ValueError("Missing RGB checkpoint/reference or changed alignment manifest")
    return dict(path=str(path), sha256=expected), native, manifest


def load_rgb(split):
    checkpoint, _, _ = rgb_paths(split)
    model = geometry.load_model(checkpoint["path"], checkpoint["sha256"], rgb_only=True)
    if (model["means"].shape != (CKPT[split][1], 3) or np.count_nonzero(model["thermal_dc"])
            or model["thermal_dc"].flags.writeable):
        raise ValueError("Unexpected RGB point count or neutral thermal initialization")
    return model


def dependencies(split):
    directory = Path(__file__).resolve().parent
    kernel = ROOT / "src/Methods/FasterGS4D/FasterGS4DCudaBackend/FasterGS4DCudaBackend/rasterization/include"
    paths = [Path(__file__).resolve(), Path(geometry.__file__), Path(renderer.__file__), run_record(split),
             directory/"gaussian_cpu_blend.cpp", directory/"build_gaussian_cpu_blend.py", renderer.DLL, renderer.RECEIPT,
             kernel/"kernels_forward.cuh", kernel/"sh_utils.cuh", kernel/"rasterization_config.h"]
    return {str(p): sha(p) for p in paths}


def indices(split):
    return [0, 184, 368, 552] if split == "official" else [0, 23, 46, 69]


def calibrate(split):
    checkpoint, native, manifest = rgb_paths(split)
    data = json.loads(manifest.read_bytes())
    n_train, n_test = (736, 736) if split == "official" else (644, 92)
    if ((data["width"], data["height"], len(data["train"]), len(data["test"])) != (320, 240, n_train, n_test)
            or sorted(p.name for p in native.glob("*.png")) != [f"{i:05d}.png" for i in range(n_test)]):
        raise ValueError("Invalid baseline manifest or native render file set")
    sources = dependencies(split)
    model = load_rgb(split)
    prior_hashes = None
    if split == "seed0":
        prior_path = ROOT / "reports/ir_detail_filter_20261118/seed0/inputs.json"
        prior = json.loads(prior_path.read_bytes())
        if Path(prior["render_dirs"]["val_rgb"]).resolve() != native:
            raise ValueError("Previous PNG evidence uses a different RGB model")
        prior_hashes = prior["render_png_sha256"]["val_rgb"]
        sources[str(prior_path)] = sha(prior_path)
    frames = []
    for i in indices(split):
        row = data["test"][i]
        ids, splats, camera = renderer.project(model, row)
        colors = renderer._rgb_sh(model, ids, camera)
        rgb, trans = renderer.blend(splats, colors, np.zeros(3, np.float32), renderer.HEIGHT, renderer.WIDTH)
        if not np.isfinite(rgb).all() or not np.isfinite(trans).all():
            raise ArithmeticError("Nonfinite baseline CPU render")
        name = f"{i:05d}.png"
        audit = renderer.compare_native(rgb, native / name)
        if prior_hashes is not None and prior_hashes[name] != audit["native_sha256"]:
            raise ValueError("Native reference PNG differs from prior evaluation binding")
        frames.append(dict(index=i, filename=name, manifest_rgb_identity=row["rgb"], projected=len(ids), **audit))
    return dict(schema="gaussian_rgb_base.calibration.v1", split=split, pid=os.getpid(),
                checkpoint=checkpoint["path"], checkpoint_sha256=checkpoint["sha256"], points=len(model["means"]),
                manifest=str(manifest), manifest_sha256=sha(manifest), native_rgb_root=str(native),
                checkpoint_tensor_count=9, thermal_initialization="read-only zero SH0 [N,1,3] supplied by RGB loader",
                sources=sources, frames=frames, **{"pass": all(r["passed"] for r in frames)},
                threads=1, numpy=np.__version__, torch_imported="torch" in sys.modules)


def save_new(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, allow_nan=False, indent=2)
        stream.write("\n")


def verified_calibration(split):
    """Verify the canonical successful process, held camera IDs, backend and four native reference digests."""
    out = REPORT / f"{split}.json"
    result = json.loads(out.read_bytes())
    process = json.loads(out.with_name(f"{split}_process.json").read_bytes())
    checkpoint, native, manifest = rgb_paths(split)
    sources = dependencies(split)
    if split == "seed0":
        prior_path = ROOT / "reports/ir_detail_filter_20261118/seed0/inputs.json"
        sources[str(prior_path)] = sha(prior_path)
    if (result["schema"] != "gaussian_rgb_base.calibration.v1" or result["split"] != split or result["pass"] is not True
            or result["checkpoint_sha256"] != checkpoint["sha256"] or result["manifest_sha256"] != sha(manifest)
            or result["sources"] != sources or result["torch_imported"] is not False or result["threads"] != 1
            or Path(result["native_rgb_root"]).resolve() != native or result["points"] != CKPT[split][1]
            or process["actual_exit_code"] != 0 or process["result_sha256"] != sha(out) or process["child_pid"] != result["pid"]
            or [f["index"] for f in result["frames"]] != indices(split)):
        raise ValueError("Incomplete or stale RGB calibration or child-process evidence")
    for frame in result["frames"]:
        name = f"{frame['index']:05d}.png"
        if (frame["passed"] is not True or frame["filename"] != name or frame["native_sha256"] != sha(native/name)
                or not 0 <= frame["mean_code_difference"] <= .25 or not 0 <= frame["fraction_over_two"] <= .001):
            raise ValueError(f"RGB baseline camera failed or its native PNG changed: {name}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=CKPT, required=True)
    parser.add_argument("--out", type=Path, help="New calibration JSON (default: canonical split receipt)")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = (args.out or (REPORT / f"{args.split}.json")).resolve()
    if args.worker:
        result = calibrate(args.split)
        save_new(out, result)
        print(json.dumps(result["frames"]), flush=True)
        return 0 if result["pass"] else 1
    process_path = out.with_name(out.stem + "_process.json")
    if out.exists() or process_path.exists():
        raise FileExistsError(f"Existing result or process receipt for {out}")
    cmd = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--worker", "--split", args.split, "--out", str(out)]
    started = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()
    with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as child:
        stdout, stderr = child.communicate()
    receipt = dict(schema="gaussian_rgb_base.process.v1", split=args.split, command=cmd, cwd=str(ROOT),
                   supervisor_pid=os.getpid(), child_pid=child.pid, started_utc=started,
                   finished_utc=datetime.now(timezone.utc).isoformat(), seconds=time.monotonic()-start,
                   actual_exit_code=child.returncode, stdout=stdout.decode(errors="replace"),
                   stderr=stderr.decode(errors="replace"), result_sha256=sha(out) if out.exists() else None)
    save_new(process_path, receipt)
    if stderr:
        print(receipt["stderr"], file=sys.stderr)
    print(f"{args.split} process exit {child.returncode}, {out}", flush=True)
    return child.returncode


if __name__ == "__main__":
    raise SystemExit(main())
