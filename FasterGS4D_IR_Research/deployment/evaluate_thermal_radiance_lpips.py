"""Score all registered model renders after the method's fixed ROI/PSNR stage passes."""
import argparse
from contextlib import contextmanager
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile

from evaluate_bound_lpips_opencv import BACKEND, CALIBRATION, CHUNK_SIZE, NETS, ROOT, read, sha
from evaluate_temporal_anchor_filter import METHOD_ARMS, METHOD_GUARDRAILS
import cpu_lpips_opencv as cpu

# The previous thermal-radiance-only runner used the same scoring and chunk format.
RADIANCE_V1_SHA = "fbd9865de78f58ebf464660f5d783f5932b12e614553e5026f3d15164ac12dbd"


@contextmanager
def exclusive_run(lock_path):
    """A kernel-held lock is released even if the evaluator is interrupted."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as stream:
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another evaluator holds {lock_path}") from exc
        yield


def save_once(path, record):
    if path.exists():
        if read(path) != record:
            raise ValueError(f"Stored evidence differs at {path}")
        return
    # A previously killed worker may leave an unpublished temporary file.
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False,
                                     encoding="utf-8", suffix=".tmp") as f:
        tmp = Path(f.name)
        try:
            json.dump(record, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def bind(src, out):
    stage_path = src.with_name("result.json")
    manifest, stage = read(src), read(stage_path)
    split, method = manifest["split"], manifest["method"]
    if (split not in ("seed0", "seed1", "official") or method not in METHOD_GUARDRAILS
            or stage["split"] != split or stage["method"] != method
            or stage["inputs_sha256"] != sha(src)):
        raise ValueError("ROI/PSNR result and registered method's inputs do not match")
    third = "dtg" if split == "official" else "val_uniform"
    groups = ("identity", "val_rgb", third, *METHOD_ARMS[method])
    guardrails = METHOD_GUARDRAILS[method]
    expected = {f"E<{g}" for g in groups if g != "candidate"}
    expected.update(f"PSNR-{g}>=-0.1" for g in guardrails)
    if (stage["stage_all_pass"] is not True or set(stage["stage_gates"]) != expected
            or any(value is not True for value in stage["stage_gates"].values())):
        raise ValueError("The registered ROI/PSNR gates must all pass before LPIPS")
    folders = {k: Path(v) for k, v in manifest["folders"].items()}
    n = 736 if split == "official" else 92
    names = [f"{i:05d}.png" for i in range(n)]
    hashes = manifest["png_sha256"]
    if (set(folders) != {"gt", "thermal", *groups} or set(hashes) != set(folders)
            or any(sorted(group) != names for group in hashes.values())):
        raise ValueError("Unexpected registered image sets or filenames")
    calibration = read(CALIBRATION)
    if (sha(BACKEND) != calibration["script_sha256"]
            or calibration["expected_weight_sha256"] != cpu.HASHES
            or (calibration["opencv"], calibration["numpy"]) != (cpu.cv2.__version__, cpu.np.__version__)
            or not all(calibration["scores"][net]["within_tolerance"] for net in NETS)
            or cpu.cv2.getNumThreads() != 1 or cpu.cv2.ocl.useOpenCL()):
        raise ValueError("LPIPS backend differs from the calibrated single-thread CPU configuration")
    out.mkdir(parents=True, exist_ok=True)
    protocol = ROOT / f"reports/{method.upper()}_PROTOCOL_zh.md"
    sources = dict(schema=f"{method}.lpips.sources.v1", inputs=str(src),
                   inputs_sha256=sha(src), stage_result_sha256=sha(stage_path), split=split,
                   groups=list(groups), nets=list(NETS), chunk_size=CHUNK_SIZE, frames=n,
                   protocol_sha256=sha(protocol), calibration_sha256=sha(CALIBRATION),
                   backend_sha256=sha(BACKEND), script_sha256=sha(Path(__file__)),
                   weight_sha256=cpu.HASHES, opencv=cpu.cv2.__version__, numpy=cpu.np.__version__)
    source_file = out / "sources.json"
    if (method == "thermal_radiance" and source_file.exists()
            and read(source_file) == {**sources, "script_sha256": RADIANCE_V1_SHA}):
        save_once(out / f"resume_{sources['script_sha256']}.json",
                  dict(original_sources_sha256=sha(source_file), script_sha256=sources["script_sha256"]))
    else:
        save_once(source_file, sources)
    return folders, hashes, names, groups, guardrails


def bound_png(folder, name, expected):
    data = (folder / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"PNG hash differs from ROI/PSNR inputs: {folder / name}")
    return data


def decode(data):
    rgb = cpu.read_image(io.BytesIO(data))
    if rgb.shape != (240, 320, 3):
        raise ValueError("Expected 320x240 RGB")
    return rgb


def valid_row(row, groups, hashes, name):
    if (row["gt_sha256"] != hashes["gt"][name] or set(row["groups"]) != set(groups)):
        return False
    for g in groups:
        item = row["groups"][g]
        if (item["render_sha256"] != hashes[g][name] or set(item["scores"]) != set(NETS)
                or not all(math.isfinite(v) for v in item["scores"].values())):
            return False
    return True


def evaluate(src, out, max_chunks):
    folders, hashes, names, groups, guardrails = bind(src, out)
    sources_sha = sha(out / "sources.json")
    chunks, all_rows, models = {}, {}, {}
    new_chunks = 0
    for start in range(0, len(names), CHUNK_SIZE):
        batch = names[start:start + CHUNK_SIZE]
        chunk = out / f"frames_{start:03d}.json"
        if chunk.exists():
            record = read(chunk)
            if (record["sources_sha256"] != sources_sha or list(record["rows"]) != batch
                    or not all(valid_row(record["rows"][k], groups, hashes, k) for k in batch)):
                raise ValueError(f"Invalid partial record: {chunk}")
            for name in batch:
                for group in ("gt", *groups):
                    bound_png(folders[group], name, hashes[group][name])
        else:
            if max_chunks is not None and new_chunks >= max_chunks:
                print(f"{len(all_rows)}/{len(names)} verified; run the same command to resume.", flush=True)
                return
            if not models:
                models = {net: cpu.OpenCVLPIPS(net) for net in NETS}
            rows = {}
            for name in batch:
                target = decode(bound_png(folders["gt"], name, hashes["gt"][name]))
                target_features = {net: m.features(target) for net, m in models.items()}
                by_group = {}
                for group in groups:
                    pred = decode(bound_png(folders[group], name, hashes[group][name]))
                    scores = {net: m.distance(m.features(pred), target_features[net]) for net, m in models.items()}
                    by_group[group] = dict(scores=scores, render_sha256=hashes[group][name])
                row = dict(gt_sha256=hashes["gt"][name], groups=by_group)
                if not valid_row(row, groups, hashes, name):
                    raise ValueError(f"Nonfinite LPIPS score at {name}")
                rows[name] = row
            record = dict(sources_sha256=sources_sha, rows=rows)
            save_once(chunk, record)
            new_chunks += 1
            print(f"{start + len(batch)}/{len(names)} frames", flush=True)
        chunks[chunk.name] = sha(chunk)
        all_rows.update(record["rows"])
    table = {g: {net: float(cpu.np.mean([r["groups"][g]["scores"][net] for r in all_rows.values()],
                                         dtype=cpu.np.float32)) for net in NETS} for g in groups}
    gates = {f"VGG<={g}": table["candidate"]["vgg"] <= table[g]["vgg"] for g in guardrails}
    save_once(out / "result.json", dict(frames=len(all_rows), sources_sha256=sources_sha,
                                        chunks_sha256=chunks, table=table, stage_gates=gates,
                                        stage_all_pass=all(gates.values()), stage_passed=sum(gates.values())))
    print(f"{sum(gates.values())}/{len(gates)} VGG conditions; {out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="ROI/PSNR inputs.json next to its result.json")
    parser.add_argument("--out", type=Path, required=True, help="New or resumable LPIPS output directory")
    parser.add_argument("--max-chunks", type=int, help="Maximum number of new eight-frame chunks in this invocation")
    args = parser.parse_args()
    if args.max_chunks is not None and args.max_chunks < 1:
        parser.error("--max-chunks must be positive")
    with exclusive_run(ROOT / ".runtime/thermal_radiance_lpips.lock"):
        evaluate(args.inputs.resolve(), args.out.resolve(), args.max_chunks)
