"""Independently replay committed DTG cross-scene results on CPU, then retain their evidence."""
import argparse
import ast
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from decimal import Decimal
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = ROOT.parent / "dataset/dtg"
OUTPUT = ROOT / "output/dtg_cross_scene"
DEST = HERE / "integrity"
STATUS = OUTPUT / "integrity/status.json"
METRIC = ROOT / "deployment/evaluate.py"
MODELS = ("dtg_base", "dtg_refined", "faster_base", "faster_refined")
EDGE = "dark_thermal_edge_gradient_mae"
METRICS = ("psnr_db", EDGE)


def require(condition, detail):
    if not condition:
        raise ValueError(str(detail))


def same(actual, expected, where):
    if isinstance(expected, float):
        require(actual is not None and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12),
                (where, actual, expected))
    else:
        require(actual == expected, where)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.PIPE)


def rel(path):
    return path.relative_to(ROOT).as_posix()


def sha(path):
    with path.open("rb") as stream:
        value = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
        return value.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes((json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
    tmp.replace(path)


def official():
    scenes = set(read(HERE / "downloads/source_matrix.json")) - {"PourHotWater"}
    require(len(scenes) == 11, scenes)
    return sorted(scenes)


def revision_for(path):
    result = git("log", "-1", "--format=%H", "--", rel(path)).decode().strip()
    return result or None


def result_path(scene, faster_only):
    return HERE / scene / ("faster/metrics.json" if faster_only else "comparison.json")


def audit_path(scene, faster_only):
    return DEST / scene / ("faster_audit.json" if faster_only else "audit.json")


def compare_revision(scene, faster_only=False):
    path = result_path(scene, faster_only)
    if not path.is_file():
        return None
    job = ["faster", "score"] if faster_only else ["compare", "compare"]
    receipt = OUTPUT / "queue" / scene / job[0] / job[1] / "archived.json"
    if receipt.exists():
        record = read(receipt)
        same(record["task"], [scene, *job], receipt)
        if record["sha256"] == sha(path):
            return record["commit"]
    rev = revision_for(path)
    if rev and hashlib.sha256(git("cat-file", "blob", f"{rev}:{rel(path)}")).hexdigest() == sha(path):
        return rev
    return None


class Archive:
    def __init__(self, rev):
        self.rev = rev
        self.files = {}
        self.checked_lfs = set()
        line = next(s for s in git("lfs", "env").decode().splitlines() if s.startswith("LocalMediaDir="))
        self.media = Path(line.split("=", 1)[1])

    def bind(self, path, expected=None, lfs=False):
        name = rel(path)
        if name not in self.files:
            ref = f"{self.rev}:{name}"
            oid = git("rev-parse", "--verify", ref).decode().strip()
            size = int(git("cat-file", "-s", oid))
            require(size <= (1024 if lfs else 32 * 1024 * 1024), ("unexpected Git blob size", ref, size))
            raw = git("cat-file", "blob", oid)
            size_actual = path.stat().st_size
            digest = sha(path)
            record = dict(sha256=digest, bytes=size_actual, git_blob=oid)
            if lfs:
                match = re.fullmatch(rb"version https://git-lfs.github.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize (\d+)\n", raw)
                require(match and match[1].decode() == digest and int(match[2]) == size_actual,
                        ("Git LFS pointer differs from working file", ref))
                obj = self.media / digest[:2] / digest[2:4] / digest
                if digest not in self.checked_lfs:
                    same(sha(obj), digest, obj)
                    self.checked_lfs.add(digest)
                record["lfs_oid"] = digest
            else:
                same(hashlib.sha256(raw).hexdigest(), digest, ref)
            self.files[name] = record
        record = self.files[name]
        same(lfs, "lfs_oid" in record, name)
        if expected is not None:
            same(record["sha256"], expected, name)
        return record["sha256"]

    def json(self, path, expected=None):
        self.bind(path, expected)
        return read(path)

    def archived_source(self, path, expected):
        name = rel(path)
        # Score and code can be committed in separate transactions. Accept only the
        # exact content digest saved by the producer and record the source revision.
        def locate(revisions):
            for rev in revisions:
                try:
                    oid = git("rev-parse", "--verify", f"{rev}:{name}").decode().strip()
                except subprocess.CalledProcessError:
                    continue
                data = git("cat-file", "blob", oid)
                if hashlib.sha256(data).hexdigest() == expected:
                    self.files[name] = dict(sha256=expected, bytes=len(data), git_blob=oid, source_revision=rev)
                    return data
            return None
        data = locate([self.rev])
        if data is None:
            data = locate(git("log", "--all", "--format=%H", "--", name).decode().splitlines())
        require(data is not None, ("Committed source matching recorded score hash missing", name, expected))
        return data


def side(name):
    sides = [key for key in ("left", "right") if f"_{key}_" in name]
    require(len(sides) == 1, name)
    return sides[0]


def geometry(scene, archive):
    import numpy as np
    folder = HERE / "geometry" / scene
    ready = archive.json(folder / "ready.json")
    same(scene, ready["scene"], "geometry scene")
    manifest = archive.json(folder / "alignment.json", ready["alignment_sha256"])
    archive.bind(folder / "points3d.ply", ready["points_sha256"])
    hashes = archive.json(folder / "aligned_png_sha256.json", ready["aligned_png_sha256"])
    faster, dtg = (Path(ready[k]) for k in ("faster_dataset", "dtg_dataset"))
    same(sha(faster / "alignment.json"), ready["alignment_sha256"], faster)
    same(sha(faster / "points3d.ply"), ready["points_sha256"], faster)
    splits, meta = {}, {}
    for band in ("rgb", "thermal"):
        same(sha(dtg / band / "points3D.ply"), ready["points_sha256"], (dtg, band))
        for fn in ("dataset.json", "metadata.json"):
            key = f"{band}/{fn}"
            expected = ready["source_split_and_metadata_sha256"][key]
            same(sha(RAW / scene / key), expected, ("official", key))
            same(sha(dtg / key), expected, ("native", key))
        splits[band] = read(RAW / scene / band / "dataset.json")
        meta[band] = read(RAW / scene / band / "metadata.json")
        d = splits[band]
        sets = [set(d[k]) for k in ("train_ids", "val_ids")]
        require(not sets[0] & sets[1] and set(d["ids"]) == sets[0] | sets[1]
                and len(d["ids"]) == len(sets[0]) + len(sets[1]), ("split partition", scene, band))
    clock = {m["warp_id"] for m in meta["rgb"].values()}
    counts, by_time = {}, {}
    for split, official_key in (("train", "train_ids"), ("test", "val_ids")):
        ordered = {}
        for band, d in splits.items():
            ids = set(d[official_key])
            ordered[band] = [n for n in d["ids"] if n in ids]
        by_time[split] = {}
        counts[split] = Counter()
        same(len(manifest[split]), ready[split + "_frames"], (scene, split, "frames"))
        for row, rgb, ir in zip(manifest[split], ordered["rgb"], ordered["thermal"], strict=True):
            same((row["rgb"], row["thermal"]), (rgb + ".png", ir + ".png"), (scene, split, rgb))
            m, t = meta["rgb"][rgb], meta["thermal"][ir]
            idx = m["warp_id"]
            physical = side(rgb)
            same((idx, m["camera_id"], physical), (t["warp_id"], t["camera_id"], side(ir)), rgb)
            same(row["timestamp"], idx / len(clock), rgb)
            require(idx not in by_time[split], (split, idx))
            by_time[split][idx] = physical
            counts[split][physical] += 1
            c2w = np.asarray(row["c2w"])
            for band, name in (("rgb", rgb), ("thermal", ir)):
                rendered = read(dtg / band / "camera" / (name + ".json"))
                same(rendered["image_size"], [640, 480], (name, "source resolution"))
                same(rendered["focal_length"] / 2, row["focal"], (name, "focal"))
                require(np.allclose(np.asarray(rendered["orientation"]).T, c2w[:3, :3], atol=1e-7, rtol=0)
                        and np.allclose(rendered["position"], c2w[:3, 3], atol=1e-7, rtol=0), (name, "camera pose"))
    same(set(by_time["train"]), set(by_time["test"]), "shared timestamps")
    require(all(s != by_time["test"][i] for i, s in by_time["train"].items()), "split physical side at matched timestamps")
    same((manifest["width"], manifest["height"]), (320, 240), "training resolution")
    return ready, manifest, hashes, counts


def mask_function(source=None):
    import numpy as np
    from scipy.ndimage import binary_dilation, sobel
    fn = next(n for n in ast.parse(source if source is not None else METRIC.read_bytes()).body
              if isinstance(n, ast.FunctionDef) and n.name == "region_masks")
    env = dict(np=np, math=math, binary_dilation=binary_dilation, sobel=sobel)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(METRIC), "exec"), env)
    return env["region_masks"]


def decoded(raw):
    import numpy as np
    from PIL import Image
    with Image.open(io.BytesIO(raw)) as image:
        require(image.size == (320, 240) and image.mode == "RGB", ("RGB dimensions", image.size, image.mode))
        return np.asarray(image).copy()


def replay(split, archives, common, scored, dataset, hashes, region, groups, historical=False):
    import numpy as np
    paired = set(archives) == set(MODELS)
    require(paired or set(archives) == {"faster_base", "faster_refined"}, ("expected endpoints", list(archives)))
    names = [f"{i:05d}.png" for i in range(len(common))]
    with ExitStack() as stack:
        zips = {k: stack.enter_context(ZipFile(v)) for k, v in archives.items()}
        for k, z in zips.items():
            same(sorted(z.namelist()), names, (k, split, "ZIP filenames"))
        for i, (row, entry) in enumerate(zip(common, scored, strict=True)):
            location = (split, i, row["rgb"])
            same((entry["index"], entry["rgb"], entry["thermal"], entry["camera"], entry["timestamp"]),
                 (i, row["rgb"], row["thermal"], side(row["rgb"]), row["timestamp"]), location)
            images = []
            for band in ("rgb", "thermal"):
                key = f"{band}/{row[band]}"
                raw = (dataset / key).read_bytes()
                same(hashlib.sha256(raw).hexdigest(), hashes[key], key)
                images.append(decoded(raw))
            rgb, ir = images
            mask = region(rgb.astype(np.float32) / 255, ir.astype(np.float32) / 255)["dark_thermal_structure"]
            horizontal, vertical = mask[:, :-1] & mask[:, 1:], mask[:-1, :] & mask[1:, :]
            if not historical:
                same(entry["masked_pixels"], int(mask.sum()), location)
            same(entry["gradient_samples"], 3 * int(horizontal.sum() + vertical.sum()), location)
            for model, z in zips.items():
                err = decoded(z.read(names[i])).astype(np.int32) - rgb
                sse = int(np.sum(err * err, dtype=np.int64))
                edge = int(np.abs(np.diff(err, axis=1)[horizontal]).sum() + np.abs(np.diff(err, axis=0)[vertical]).sum())
                same(entry[model]["sse_u8"], sse, (model, location))
                same(entry[model]["psnr_db"], 10 * math.log10(rgb.size * 255**2 / sse), (model, location))
                same(entry[model]["gradient_sum_u8"], edge, (model, location))
    same(set(groups), {"all", "left", "right"}, (split, "groups"))
    for group, summary in groups.items():
        rows = [r for r in scored if group == "all" or r["camera"] == group]
        n = sum(r["gradient_samples"] for r in rows)
        same(summary["frames"], len(rows), (split, group, "frames"))
        same(summary["gradient_samples"], n, (split, group, "samples"))
        if not historical:
            same(summary["mask_fraction"], sum(r["masked_pixels"] for r in rows) / (len(rows) * 320 * 240), group)
        same(set(summary["models"]), set(archives), (split, group, "models"))
        for model in archives:
            same(summary["models"][model]["psnr_db"], statistics.mean(r[model]["psnr_db"] for r in rows), model)
            mae = sum(r[model]["gradient_sum_u8"] for r in rows) / (255 * n) if n else None
            same(summary["models"][model][EDGE], mae, model)
        if historical or not paired:
            continue
        for key, a, b in (("gain_faster", "faster_refined", "faster_base"), ("gain_dtg", "dtg_refined", "dtg_base"),
                          ("faster_minus_dtg_30k", "faster_base", "dtg_base"),
                          ("faster_minus_dtg_refined", "faster_refined", "dtg_refined")):
            for metric in METRICS:
                va, vb = [summary["models"][m][metric] for m in (a, b)]
                same(summary["differences"][key][metric]["difference"], va - vb if va is not None else None, key)


def utc_seconds(stamp):
    # Keep the seventh fractional digit written by Windows for the suspend and resume calls.
    match = re.fullmatch(r"(.+T\d\d:\d\d:\d\d)\.(\d{1,7})(Z|[+-]\d\d:\d\d)", stamp)
    require(match, stamp)
    whole = int(datetime.fromisoformat(match[1] + match[3].replace("Z", "+00:00")).timestamp())
    return Decimal(whole) + Decimal("0." + match[2])


def native_pause_bounds(evidence, runtime):
    # Use the released DTG environment's TensorBoard reader and protobuf schema.
    packages = str(ROOT.parent / "DTG/.runtime/packages")
    if packages not in sys.path:
        sys.path.append(packages)
    from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader
    from tensorboard.compat.proto.event_pb2 import Event

    stopped, started = (read(evidence / name) for name in ("suspend.json", "resume.json"))
    require(stopped["paused_by_user"] and not stopped["errors"], evidence)
    worker, = [r for r in started["processes"] if r["role"] == "train"]
    stopped_worker, = [r for r in stopped["suspended_processes"] if r["pid"] == worker["pid"]]
    live = read(runtime / "process.json")
    same(live, read(evidence / "native_process.json"), runtime)
    same(worker["pid"], live["pid"], runtime)
    same((worker["created_utc"], worker["command"], worker["ntstatus"]),
         (stopped_worker["created"], stopped_worker["command"], 0), runtime)
    check, = [r for r in stopped["verification"] if r["pid"] == worker["pid"]]
    require(check["all_threads_suspended"] and check["thread_count"] > 0, evidence)

    prefix = started["pre_resume_native_log"]
    with (runtime / "stderr.log").open("rb") as stream:
        same(hashlib.sha256(stream.read(prefix["bytes"])).hexdigest(), prefix["sha256"], runtime)
    with gzip.open(evidence / "progress_prefix.log.gz", "rb") as stream:
        same(hashlib.file_digest(stream, "sha256").hexdigest(), prefix["sha256"], evidence)
    tf_window = evidence / "tensorboard_window.tfrecord"
    window = read(evidence / "source_window.json")
    tensorboard = runtime.parents[1] / "training/tensorboard"
    source, = tensorboard.glob(f"events.*.{worker['pid']}.0")
    same(rel(source), window["path"], tf_window)
    require(window["offset"] >= 0 and window["length"] > 0, tf_window)
    with source.open("rb") as stream:
        stream.seek(window["offset"])
        raw = stream.read(window["length"])
    same(raw, tf_window.read_bytes(), tf_window)
    same(hashlib.sha256(raw).hexdigest(), window["sha256"], tf_window)
    events = [Event.FromString(bytes(raw)) for raw in RawEventFileLoader(str(tf_window)).Load()]
    same((min(e.step for e in events), max(e.step for e in events)), (window["first_step"], window["last_step"]), tf_window)
    stop = utc_seconds(stopped_worker["paused"])
    restart = utc_seconds(worker["resume_call_started_utc"])
    end = utc_seconds(worker["resumed_utc"])
    last_step = max(e.step for e in events if e.summary.value and Decimal.from_float(e.wall_time) <= stop)
    last = max(Decimal.from_float(e.wall_time) for e in events if e.step == last_step and e.summary.value)
    first = min(Decimal.from_float(e.wall_time) for e in events if e.step == last_step + 1 and e.summary.value)
    require(utc_seconds(prefix["last_write_utc"]) <= last <= stop < restart <= end <= first, evidence)
    tick = Decimal(10_000_000)
    last_ticks = int(last * tick)
    duration_bounds = [restart - stop, end - Decimal(last_ticks) / tick]
    interval = read(evidence / "pause_interval.json")
    same(last_step, interval["last_scalar_step"], evidence)
    near = interval["later_recovery"]
    before, after = near["step_pair"]
    gap = min(e.wall_time for e in events if e.step == after and e.summary.value) - max(
        e.wall_time for e in events if e.step == before and e.summary.value)
    same(gap, near["gap_seconds"], evidence)
    with (evidence / "knn_prefix.jsonl").open(encoding="utf8") as stream:
        knn = [json.loads(line) for line in stream]
    run, = [r for r in knn if r["pid"] == worker["pid"] and r["points"] == near["knn_points"]]
    same(run["runs"][0]["seconds"], near["knn_seconds"], evidence)
    same(near["deducted_seconds"], 0, ("later KNN time retained", evidence))
    return [float(x) for x in duration_bounds], float(sum(duration_bounds)/2), last_ticks


def attempt_duration(scene, archive, canonical, runtime, exitinfo):
    sec = exitinfo["seconds"]
    code = exitinfo.get("return_code", exitinfo.get("exit"))
    require(sec > 0 and math.isfinite(sec), runtime)
    if exitinfo.get("user_pause_excluded"):
        return training_pause_duration(archive, canonical, runtime, exitinfo)
    if not exitinfo.get("interrupted"):
        require(isinstance(code, int), (runtime, "observed native exit"))
        return dict(exit=code, seconds=sec, seconds_bounds=[sec, sec], seconds_estimated=False)
    require(code is None and exitinfo["finished_utc"] is None, ("unobserved process exit", runtime))
    same(exitinfo["status"], "interrupted_by_host_bugcheck", runtime)
    same(exitinfo["seconds_basis"], "midpoint_last_log_write_to_next_boot", runtime)
    path = canonical / "reboot_evidence.json"
    record = archive.json(path, exitinfo["evidence_sha256"])
    same((record["scene"], record["attempt"]), (scene, canonical.name), path)
    process = read(runtime / "process.json")
    same((process["pid"], process["started_utc"]), (record["native_pid"], record["native_started_utc"]), path)
    archive.bind(canonical / "launch.json", record["native_launch_sha256"])
    for file, digest in record["native_file_sha256"].items():
        same(sha(runtime / file), digest, runtime / file)
    stderr = runtime / "stderr.log"
    probe = record["last_independent_poll"]
    same(probe["job"], [scene, canonical.name, process["pid"]], path)
    require(record["last_saved_checkpoint_in_stdout"] <= probe["step"] <= record["last_progress_step"], path)
    require(f'{record["last_progress_step"]}/30000'.encode() in stderr.read_bytes(), (path, "native progress"))
    start = datetime.fromisoformat(process["started_utc"])
    last = datetime.fromisoformat(record["last_durable_stderr_write_utc"])
    boot = datetime.fromisoformat(record["next_boot_utc"])
    require(start <= datetime.fromisoformat(probe["time"]) <= last < boot, (path, "event order"))
    events = record["windows_system_events"]
    kernel, = [e for e in events if e["event_id"] == 12 and e["provider"] == "Microsoft-Windows-Kernel-General"]
    same(datetime.fromisoformat(kernel["data"]["StartTime"]), boot, (path, "kernel boot"))
    require(any(e["event_id"] == 41 and int(e["data"]["BugcheckCode"]) > 0 for e in events),
            (path, "bugcheck event"))
    bounds = [(stamp - start).total_seconds() for stamp in (last, boot)]
    same(exitinfo["seconds_bounds"], bounds, (path, "duration bounds"))
    same(sec, statistics.mean(bounds), (path, "midpoint"))
    return dict(exit=None, seconds=sec, seconds_bounds=bounds, seconds_estimated=True,
                status=exitinfo["status"], seconds_basis=exitinfo["seconds_basis"],
                evidence_sha256=exitinfo["evidence_sha256"])


def training_pause_duration(archive, canonical, runtime, exitinfo):
    folder = canonical.parents[1]
    evidence = folder / "pause_evidence"
    certificate = folder / "pause_timing.json"
    cert = archive.json(certificate)
    for name, digest in cert["evidence_sha256"].items():
        archive.bind(evidence / name, digest)
    pause_bounds, pause, last_ticks = native_pause_bounds(evidence, runtime)
    same(cert["last_scalar_epoch_ticks"], last_ticks, certificate)
    same(cert["pause_seconds"], pause, certificate)
    same(cert["pause_seconds_bounds"], pause_bounds, certificate)
    raw_train = archive.json(evidence / "raw_train.json")
    raw_exit = archive.json(evidence / "raw_exit.json")
    raw_runtime = archive.json(evidence / "raw_runtime.json")
    train = archive.json(folder / "train.json", cert["active_sha256"]["train.json"])
    archive.bind(canonical / "exit.json", cert["active_sha256"]["attempts/"+canonical.name+"/exit.json"])
    same(raw_train["runtime"], raw_runtime, evidence)
    same(raw_runtime, read(runtime.parents[1]/"training/runtime.json"), runtime)
    same(raw_exit["exit"], 0, canonical)
    same(exitinfo["exit"], raw_exit["exit"], canonical)
    for key in ("finished_utc", "stdout_sha256", "stderr_sha256"):
        same(raw_exit[key], exitinfo[key], canonical)
    same(raw_exit["seconds"] - pause, exitinfo["seconds"], canonical)
    same(exitinfo["seconds_basis"], "midpoint_native_suspend_resume_bounds", canonical)
    for key in ("wall_seconds_including_loading", "current_run_seconds"):
        same(train["runtime"][key], raw_runtime[key] - pause, evidence)
    for key in raw_runtime.keys() - {"wall_seconds_including_loading", "current_run_seconds"}:
        same(train["runtime"][key], raw_runtime[key], (evidence, key))
    for key in ("seconds_including_preload_and_save","all_attempts_seconds"):
        same(train[key], raw_train[key] - pause, evidence)
    time_keys = {"seconds_including_preload_and_save", "all_attempts_seconds", "all_attempts_seconds_bounds",
                 "all_attempts_seconds_estimated", "runtime"}
    for key in raw_train.keys() - time_keys:
        same(train[key], raw_train[key], (evidence, key))
    for i in (0, 1):
        correction = pause_bounds[1-i]
        same(raw_exit["seconds"] - correction, exitinfo["seconds_bounds"][i], canonical)
        same(raw_train["seconds_including_preload_and_save"] - correction,
             train["seconds_including_preload_and_save_bounds"][i], evidence)
    return dict(exit=0, seconds=exitinfo["seconds"], seconds_bounds=exitinfo["seconds_bounds"],
                seconds_estimated=True, seconds_basis=exitinfo["seconds_basis"], user_pause_excluded_seconds=pause,
                user_pause_bounds=pause_bounds, certificate_sha256=sha(certificate))


def evidence(scene, archive, family, train):
    folder = HERE / scene / family
    runtime = OUTPUT / scene / family
    result, extras = [], {}
    def retain(path, dest):
        if path.stat().st_size > 8 * 1024 * 1024:
            # Large diagnostics are identified in full, with bounded context alongside small receipts.
            if path == dest:
                dest = DEST / scene / family / path.name
            dest = dest.with_suffix(dest.suffix + ".tail.json")
            with path.open("rb") as f:
                f.seek(-65536, os.SEEK_END)
                tail = f.read().decode("utf-8", errors="replace")
            save(dest, dict(source=rel(path), bytes=path.stat().st_size, sha256=sha(path), last_65536_bytes_utf8=tail))
            extras[rel(dest)] = sha(dest)
            return
        if path != dest:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
        extras[rel(dest)] = sha(path)
    if family == "faster":
        native = archive.json(folder / "run.json", train["native_receipt_sha256"])
        launch = read(folder / "launch.json")
        same(launch["git_commit"], native["git_commit"], "native launch Git revision")
        same(launch["source_hashes"], native["source_hashes_at_launch"], "native launch source hashes")
        same(launch["config_sha256"], native["config_sha256"], "native launch configuration")
        require(native["config_unchanged"] and not native["sources_changed_during_run"], "mutable native training")
        same(native["seconds_including_preload_and_save"], train["seconds_including_preload_and_save"], "native time")
        for p in sorted(folder.glob("*.json")):
            if p.name not in {"train.json", "polish.json", "run.json", "render_base.json", "render_refined.json", "metrics.json"}:
                retain(p, p)
    for p in sorted((runtime / "attempts").glob("[0-9]*")):
        if not p.is_dir():
            continue
        canonical = p if family == "faster" else folder / "attempts" / p.name
        # Ignore directories that never launched a subprocess, but keep failed launched attempts.
        if not (canonical / "launch.json").is_file():
            continue
        launch, exitinfo = (read(canonical / f) for f in ("launch.json", "exit.json"))
        if family == "faster":
            same(launch["geometry_sha256"], train["geometry_sha256"], p)
            same(launch["config_sha256"], train["config_sha256"], p)
        else:
            archive.bind(canonical / "launch.json")
            archive.bind(canonical / "exit.json")
            same(launch["inputs"]["alignment_sha256"], train["alignment_sha256"], p)
            same(launch["inputs"]["points_sha256"], train["points_sha256"], p)
        for f in sorted(x for x in p.iterdir() if x.is_file() and x.suffix in {".json", ".jsonl"}):
            retain(f, DEST / scene / family / "attempts" / p.name / f.name)
        duration = attempt_duration(scene, archive, canonical, p, exitinfo)
        logs = {}
        for stream in ("stdout", "stderr"):
            f = p / (stream + ".log")
            digest = sha(f)
            if family == "dtg":
                same(digest, exitinfo[stream + "_sha256"], f)
            logs[stream] = dict(bytes=f.stat().st_size, sha256=digest)
            if duration["exit"] != 0:
                retain(f, DEST / scene / family / "attempts" / p.name / f.name)
        result.append(dict(number=p.name, **duration, logs=logs,
                           launch_sha256=sha(canonical / "launch.json"), exit_sha256=sha(canonical / "exit.json")))
    require(result and result[-1]["exit"] == 0, (scene, family, "successful attempt"))
    same(sum(r["seconds"] for r in result), train["all_attempts_seconds"], (family, "all attempts"))
    if family == "dtg":
        for f in sorted((runtime / "training").glob("*.json*")):
            if f.suffix in {".json", ".jsonl"} and f.name != "cameras.json":
                retain(f, DEST / scene / family / "training" / f.name)
    return result, extras


def historical_reference():
    folder = ROOT / "reports/pourhotwater_sfm_dtg"
    file = folder / "result_archive_verification.json"
    archive = Archive(revision_for(file))
    reference = archive.json(file)
    comp = archive.json(folder / "comparison.json", reference["comparison_sha256"])
    data = ROOT / "data/generalization_20261124/PourHotWater"
    hashes = archive.json(ROOT / "reports/generalization_20261124/PourHotWater/data/aligned_png_sha256.json")
    common = read(data / "alignment.json")["test"]
    rows = [dict(index=i, camera=side(r["rgb"]), **{k:r[k] for k in ("rgb", "thermal", "timestamp")}) for i,r in enumerate(common)]
    files = {}
    for model, binding in reference["archives"].items():
        prediction = ROOT / binding["path"]
        archive.bind(prediction, binding["sha256"], lfs=True)
        files[model] = prediction
        family, stage = model.split("_")
        scores = folder / "scores" if family == "dtg" else ROOT / "reports/pourhotwater_sfm_ir_refine/scores/pourhotwater_sfm_ir_s0"
        scores = archive.json(scores / stage / "test.json")["rows"]
        for row, old in zip(rows, scores, strict=True):
            same((row["index"], row["camera"], row["rgb"]), (old["index"], old["camera"], old["rgb"]), model)
            same(row.setdefault("gradient_samples", old["gradient_samples"]), old["gradient_samples"], model)
            row[model] = old
    replay("test", files, common, rows, data, hashes, mask_function(), comp["splits"]["test"], historical=True)
    return dict(scope="historical PourHotWater held-out CPU replay", reference_revision=archive.rev,
                frames=len(rows), four_model_rgb_images_recomputed=len(rows) * len(files),
                confirmed_per_frame=["sse_u8", "gradient_sum_u8", "gradient_samples", "psnr_db"],
                score=comp["splits"]["test"]["all"]["models"], native_archive_sha256={k:sha(v) for k,v in files.items()})


def verify_pause(archive, d, polish):
    cert = archive.json(d / "pause_timing.json")
    same((cert["scene"], cert["method"], cert["stage"], cert["affected_epoch"]), ("Covers", "DTG", "polish", 2), d)
    same((cert["raw_receipt"], cert["active_receipt"]), ("polish_raw_with_user_pause.json", "polish.json"), d)
    raw = archive.json(d / cert["raw_receipt"], cert["raw_sha256"])
    archive.bind(d / cert["active_receipt"], cert["active_sha256"])
    hashes = cert["evidence_sha256"]
    stop, start = [archive.json(d / "pause_evidence" / key, hashes[key]) for key in ("paused_by_user.json", "resumed_workers.json")]
    require(stop["paused_by_user"], d)
    task = stop["queue_status"]["active"]["cpu"]
    same(task["task"], ["Covers", "dtg", "polish"], d)
    paused, = [r for r in stop["suspended_processes"] if r["pid"] == task["pid"]]
    parent, = [r for r in stop["suspended_processes"] if r["pid"] == paused["parent"]]
    resumed, = [r for r in start["workers"] if r["pid"] == paused["pid"] and r["created"] == paused["created"]]
    require(paused["command"].endswith("dtg.py Covers polish") and paused["command"] == resumed["command"], d)
    same((paused["pid"], paused["created"], paused["paused"]), (cert["worker_pid"], cert["worker_created_utc"], cert["paused_utc"]), d)
    same((resumed["paused"], resumed["resume_call_started_utc"], resumed["resumed_utc"]),
         (paused["paused"], cert["resume_call_started_utc"], cert["resumed_utc"]), d)
    delta = float(utc_seconds(resumed["resumed_utc"]) - utc_seconds(paused["paused"]))
    limits = [float(utc_seconds(resumed["resume_call_started_utc"]) - utc_seconds(paused["paused"])),
              float(utc_seconds(resumed["resumed_utc"]) - utc_seconds(parent["paused"]))]
    same(limits, cert["pause_call_bounds_seconds"], d)
    same(delta, cert["pause_seconds"], d)
    same(delta, resumed["seconds"], d)
    require(0 < limits[0] <= delta <= limits[1], d)
    raw_epochs = [r["seconds"] for r in raw["epochs"]]
    same(raw_epochs, cert["raw_epoch_seconds"], d)
    same(raw["seconds_including_export"], cert["raw_seconds_including_export"], d)
    raw["epochs"][1]["seconds"] -= delta
    raw["seconds_including_export"] -= delta
    same(raw, polish, ("all fit fields and parameters after exactly two clock corrections", d))
    same([r["seconds"] for r in polish["epochs"]], cert["active_epoch_seconds"], d)
    same(polish["seconds_including_export"], cert["active_seconds_including_export"], d)
    return dict(seconds=delta, excluded_from_epoch=2, pause_call_bounds_seconds=limits,
                raw_seconds_including_export=cert["raw_seconds_including_export"],
                active_seconds_including_export=polish["seconds_including_export"], certificate_sha256=sha(d / "pause_timing.json"))


def verify_scene(scene, revision, faster_only=False):
    import numpy as np
    archive = Archive(revision)
    ready, inputs, hashes, counts = geometry(scene, archive)
    folder, artifacts = HERE / scene, ROOT / "artifacts/dtg_cross_scene" / scene
    score_path = result_path(scene, faster_only)
    comp = archive.json(score_path)
    same((comp["scene"], comp["seed"]), (scene, 0), scene)
    same(comp["geometry_sha256"], sha(HERE / "geometry" / scene / "ready.json"), "geometry receipt")
    mask_source = archive.archived_source(METRIC, comp["metric_source_sha256"])
    if faster_only:
        same((comp["status"], comp["iterations"], comp["optimization_epochs"]), ("complete", 30000, 3), scene)
        for name, sig in comp["source_sha256"].items():
            archive.archived_source(ROOT / name, sig)
        for name in ("train", "polish", "render_base", "render_refined"):
            archive.bind(folder / "faster" / (name + ".json"), comp["receipt_sha256"][name])
    else:
        same(comp["geometry"], ready, scene)
        archive.archived_source(HERE / "evaluate_suite.py", comp["script_sha256"])
    packed = folder / ("faster/metric_rows.json.gz" if faster_only else "rows.json.gz")
    archive.bind(packed, comp["rows_sha256"])
    rows = json.loads(gzip.decompress(packed.read_bytes()))
    region = mask_function(mask_source)
    expected_rgb = {r["rgb"]: hashes["rgb/" + r["rgb"]] for r in inputs["train"]}
    predictions = {"train": {}, "test": {}}
    final_hashes, diagnostics, timing, refinements = {}, {}, {}, {}
    for family in (("faster",) if faster_only else ("dtg", "faster")):
        d, art = folder / family, artifacts / family
        train, polish = (archive.json(d / f) for f in ("train.json", "polish.json"))
        same((train["iterations"], train["seed"], train["status"]), (30000, 0, "complete"), family)
        same((train["train_frames"], train["test_frames"]), (len(inputs["train"]), len(inputs["test"])), family)
        same(train["geometry_sha256"], comp["geometry_sha256"], family)
        require(polish["optimization_epochs"] == len(polish["epochs"]) == 3 and polish["test_images_opened"] == 0, family)
        same(polish["rgb_view_visits"], 3 * len(expected_rgb), family)
        same({Path(k).name: h for k, h in polish["training_rgb_sha256"].items()}, expected_rgb, "polish train-only inputs")
        delta = art / "delta.npz"
        archive.bind(delta, polish["delta_sha256"], lfs=True)
        with np.load(delta, allow_pickle=False) as data:
            value = data["delta_means"]
            same(value.shape, (polish["point_count"], 3), delta)
            require(value.dtype == np.float32 and np.isfinite(value).all(), delta)
            same(hashlib.sha256(value.tobytes()).hexdigest(), polish["epochs"][-1]["total_sha256"], delta)
        bounds = [e["step"]["max_stored_bound_px"] for e in polish["epochs"]]
        require(all(0 <= b <= .25 for b in bounds), bounds)
        refinements[family] = dict(epochs=3, rgb_visits=polish["rgb_view_visits"], unique_train_rgb=len(expected_rgb),
                                  test_images_opened=0, max_stored_bound_pixels_per_pass=bounds,
                                  per_pass_total_delta_sha256=[e["total_sha256"] for e in polish["epochs"]])
        if family == "dtg":
            same(polish["base_files"], train["files"], family)
            archive.bind(d / "train.json", polish["base_receipt_sha256"])
            require(archive.json(d / "polish_forward_check.json")["passed"], "DTG CPU/native forward check")
            archive.bind(art / "state/chkpnt30000.pth", train["full_checkpoint_sha256"], lfs=True)
            archive.bind(art / "state/chkpnt30000.rng.pt", lfs=True)
            same(train["runtime"]["wall_seconds_including_loading"], train["seconds_including_preload_and_save"], family)
        else:
            same(train["thermal_weight"], .1, family)
            same(polish["thermal_images_opened"], 0, family)
            archive.bind(ROOT / "configs/dtg_cross_scene" / (scene + "/faster.yaml"), train["config_sha256"])
            if faster_only:
                same(train["config_sha256"], comp["config_sha256"], family)
            same(polish["changed_parameter"], "gaussians._spatial_means", family)
            same(polish["cumulative_seconds"], train["seconds_including_preload_and_save"] + polish["seconds_including_export"], family)
            archive.bind(d / "train.json", polish["training_receipt_sha256"])
            same(polish["source_checkpoint_sha256"], train["checkpoint_sha256"], family)
        attempts, extra = evidence(scene, archive, family, train)
        diagnostics.update(extra)
        t, p, a = train["seconds_including_preload_and_save"], polish["seconds_including_export"], train["all_attempts_seconds"]
        require(t > 0 and p > 0 and a > 0, (family, "positive time"))
        times = dict(train=t, polish=p, cumulative=t+p, train_all_attempts=a, cumulative_all_attempts=a+p)
        time_source = comp["times"] if faster_only else comp["times"][family]
        for key, v in times.items():
            same(time_source[key], v, (family, key))
        timing[family] = dict(**times, attempts=attempts)
        if scene == "Covers" and family == "dtg":
            timing[family]["user_pause"] = verify_pause(archive, d, polish)
        estimated = any(v["seconds_estimated"] for v in attempts)
        same(train.get("all_attempts_seconds_estimated", False), estimated, (family, "interrupted training"))
        bounds = [sum(v["seconds_bounds"][i] for v in attempts) for i in (0, 1)]
        native_bounds = train.get("all_attempts_seconds_bounds", [a, a])
        cumulative_bounds = [s + p for s in bounds]
        for i in (0, 1):
            same(native_bounds[i], bounds[i], (family, "train receipt duration bounds"))
        if estimated:
            for key, expected in (("train_all_attempts_bounds", bounds),
                                  ("cumulative_all_attempts_bounds", cumulative_bounds)):
                for i in (0, 1):
                    same(time_source[key][i], expected[i], (family, key))
        timing[family].update(train_all_attempts_bounds=bounds, cumulative_all_attempts_bounds=cumulative_bounds,
                              all_attempts_seconds_estimated=estimated)
        if all("seconds" in e for e in polish["epochs"]):
            durations = [e["seconds"] for e in polish["epochs"]]
            require(all(s > 0 for s in durations) and sum(durations) <= p + 1e-3, (family, "pass durations"))
            timing[family]["polish_epoch_seconds"] = durations
        if "seconds" in polish:
            solve = polish["seconds"]
            require(0 < solve <= p, (family, "solver time"))
            timing[family]["polish_before_export_seconds"] = solve
            timing[family]["polish_export_remainder_seconds"] = p - solve
        for stage, weights in (("base", train), ("refined", polish)):
            model = family + "_" + stage
            same(weights["points_sha256"], ready["points_sha256"], model)
            same(weights.get("cameras_sha256", weights.get("alignment_sha256")), ready["alignment_sha256"], model)
            render = archive.json(d / (("render_" if family == "faster" else "render-") + stage + ".json"))
            if family == "faster":
                archive.bind(art / stage / "final.pt", weights["checkpoint_sha256"], lfs=True)
                same(render["checkpoint_sha256"], weights["checkpoint_sha256"], model)
                archive.bind(d / ("train.json" if stage == "base" else "polish.json"), render["weights_receipt_sha256"])
                same(render["geometry_sha256"], comp["geometry_sha256"], model)
            else:
                same(render["model_files"], weights["files"], model)
                same(render["alignment_sha256"], ready["alignment_sha256"], model)
                same(render["points_sha256"], ready["points_sha256"], model)
                checks = render["camera_checks"]
                same(checks["verified_views"], len(inputs["train"]) + len(inputs["test"]), model)
                require(checks["finite_rgb_and_thermal"] and checks["max_pose_error"] < 5e-6, model)
                for name, h in weights["files"].items():
                    archive.bind(art / stage / name, h, lfs=name != "cfg_args")
            for split in predictions:
                f = art / stage / (split + "_rgb.zip")
                h = render["predictions"][split]["sha256"] if family == "faster" else render["archives"][f.name]
                archive.bind(f, h, lfs=True)
                predictions[split][model] = f
                final_hashes[rel(f)] = h
    same({k.replace("\\", "/"): v for k, v in comp["prediction_sha256"].items()}, final_hashes, "native archive bindings")
    for split in predictions:
        replay(split, predictions[split], inputs[split], rows[split], Path(ready["faster_dataset"]), hashes, region, comp["splits"][split])
    report = dict(status="verified", scene=scene, comparison_revision=revision, comparison_sha256=sha(score_path),
                  geometry_sha256=comp["geometry_sha256"], alignment_sha256=ready["alignment_sha256"], points_sha256=ready["points_sha256"],
                  counts_by_split_and_physical_camera=counts, test_models=comp["splits"]["test"]["all"]["models"],
                  zero_mask_groups=[f"{s}/{g}" for s, v in comp["splits"].items() for g, x in v.items() if not x["gradient_samples"]],
                  elapsed_seconds=timing, refinements=refinements, archived_files=archive.files, supplemental_evidence_sha256=diagnostics,
                  audit_source_sha256=sha(Path(__file__)))
    endpoints = len(predictions["test"])
    report[("two_model" if faster_only else "four_model") + "_rgb_images_recomputed"] = endpoints * sum(sum(c.values()) for c in counts.values())
    return report


def publish(paths, message):
    names = [rel(p) for p in paths]
    for attempt in range(12):
        try:
            git("add", "-f", "--", *names)
            if git("diff", "--name-only", "HEAD", "--", *names).strip():
                git("commit", "--only", "-m", message, "--", *names)
            rev = revision_for(paths[0])
            check = Archive(rev)
            for p in paths:
                check.bind(p)
            return rev
        except subprocess.CalledProcessError as exc:
            detail = exc.stderr.decode(errors="replace")
            if attempt == 11 or not any(s in detail for s in ("index.lock", "cannot lock ref", "index file", "HEAD.lock")):
                raise RuntimeError(detail) from exc
            time.sleep(2)


def archive_scene(scene, rev, faster_only=False):
    report = verify_scene(scene, rev, faster_only)
    path = audit_path(scene, faster_only)
    extras = [ROOT / p for p in report["supplemental_evidence_sha256"]]
    save(path, report)
    return publish([path, *extras], f"Verify native {'Faster' if faster_only else 'four-model'} results and retain {scene} launch evidence")


def scope():
    path = HERE / "execution_scope.json"
    rev = revision_for(path)
    require(rev, path)
    declared = Archive(rev).json(path)
    paired = declared["dtg_scenes"]
    scenes = official()
    require(isinstance(paired, list) and paired and len(set(paired)) == len(paired)
            and set(paired).issubset(scenes), ("approved paired scenes", paired))
    same((declared["faster_scenes"], declared["summary"]), ("all", "faster"), "Faster coverage")
    return sorted(paired), scenes


def summary(rev, paired, scenes):
    archive = Archive(rev)
    path = HERE / "faster_summary.json"
    data = archive.json(path)
    archive.bind(HERE / "FASTER_RESULTS_zh.md")
    archive.archived_source(HERE / "faster_summary.py", data["summary_source_sha256"])
    same((data["status"], data["pending"], data["pending_dtg"]), ("complete", [], []), path)
    same(set(data["approved_dtg"]), set(paired), path)
    same(set(data["measured_dtg"]), set(paired), path)
    for k in ("expected", "completed", "results", "receipts"):
        same(set(data[k]), set(scenes), (path,k))
    audited = {}
    groups, clock, sensitivity = {}, {}, []
    for scene in scenes:
        audited[scene] = {}
        for faster_only in ([True, False] if scene in paired else [True]):
            key = "faster" if faster_only else "paired"
            audit_file = audit_path(scene, faster_only)
            audit_rev = revision_for(audit_file)
            verified = Archive(audit_rev).json(audit_file)
            same((verified["status"], verified["scene"]), ("verified", scene), audit_file)
            source = result_path(scene, faster_only)
            actual = archive.json(source, verified["comparison_sha256"])
            ref = "faster_metrics_sha256" if faster_only else "four_model_comparison_sha256"
            same(data["receipts"][scene][ref], verified["comparison_sha256"], ref)
            audited[scene][key] = dict(audit_revision=audit_rev, audit_sha256=sha(audit_file),
                                       result_revision=verified["comparison_revision"], result_sha256=verified["comparison_sha256"])
            test = actual["splits"]["test"]["all"]
            if faster_only:
                groups[scene] = test
                same(data["results"][scene]["test"], test, scene)
                same(data["results"][scene]["times_seconds"], actual["times"], scene)
                same(test["models"], verified["test_models"], scene)
                clock[scene] = verified["elapsed_seconds"]["faster"]
                if "sensitivity" in archive.json(HERE/"geometry"/scene/"ready.json", actual["geometry_sha256"]).get("geometry_quality","").lower():
                    sensitivity.append(scene)
            else:
                measured = data["measured_dtg"][scene]
                same(measured["times"], actual["times"], (scene, "paired time"))
                same(measured["models"], test["models"], (scene, "paired endpoints"))
                for contrast in ("faster_minus_dtg_30k", "faster_minus_dtg_refined"):
                    same(measured["differences"][contrast], test["differences"][contrast], contrast)
                for m in ("faster_base", "faster_refined"):
                    same(test["models"][m], groups[scene]["models"][m], (scene, m, "paired and independent score"))
                if scene == "Covers":
                    same(verified["elapsed_seconds"]["dtg"]["user_pause"]["active_seconds_including_export"],
                         measured["times"]["dtg"]["polish"], "Covers pause-adjusted time in final summary")
    same(set(data["geometry_sensitivity"]), set(sensitivity), path)
    same(data["edge_eligible_scenes"], sum(group["gradient_samples"] > 0 for group in groups.values()), "eligible scenes")
    def mean(items):
        values = [v for v in items if v is not None]
        return statistics.mean(values) if values else None
    for metric in METRICS:
        diffs = []
        for stage in ("base","refined"):
            model = "faster_" + stage
            same(data["scene_equal_weight_macro"][stage][metric], mean(g["models"][model][metric] for g in groups.values()), (stage,metric))
        for g in groups.values():
            base, refined = (g["models"][m][metric] for m in ("faster_base","faster_refined"))
            if base is not None:
                diffs.append(refined - base)
        gain = data["refinement_gains"][metric]
        same(gain["scenes"], len(diffs), metric)
        same(gain["mean_refined_minus_base"], mean(diffs), metric)
        same(gain["improved"], sum((v > 0 if metric == "psnr_db" else v < 0) for v in diffs), metric)
    for key in ("train", "polish", "cumulative", "train_all_attempts", "cumulative_all_attempts"):
        same(data["totals_seconds"][key], sum(row[key] for row in clock.values()), key)
    out = DEST / "summary.json"
    save(out, dict(status="verified", faster_scenes=scenes, paired_scenes=paired, summary_revision=rev,
                   summary_sha256=sha(path), reader_report_sha256=sha(HERE/"FASTER_RESULTS_zh.md"), scene_audits=audited,
                   scene_equal_weight_macro=data["scene_equal_weight_macro"], totals_seconds=data["totals_seconds"],
                   refinement_gains=data["refinement_gains"], scope_sha256=archive.bind(HERE/"execution_scope.json"),
                   audit_source_sha256=sha(Path(__file__))))
    return publish([out], f"Verify {len(scenes)} Faster scenes and {len(paired)} approved DTG comparisons")


def known(scene, revision, faster_only):
    path = audit_path(scene, faster_only)
    if not path.is_file():
        return None
    value = read(path)
    if value.get("status") != "verified" or value.get("comparison_revision") != revision:
        return None
    if scene == "Covers" and not faster_only and "user_pause" not in value["elapsed_seconds"]["dtg"]:
        return None
    rev = revision_for(path)
    if rev:
        archive = Archive(rev)
        archive.bind(path)
        archive.archived_source(HERE/"audit_results.py", value["audit_source_sha256"])
        for name, digest in value["supplemental_evidence_sha256"].items():
            archive.bind(ROOT / name, digest)
        return rev
    return None


def watch(interval):
    paired, scenes = scope()
    jobs = [(scene, False, "verified") for scene in paired] + [(scene, True, "verified_faster") for scene in scenes]
    state = dict(pid=os.getpid(), expected=paired, expected_faster=scenes, verified={}, verified_faster={}, failures={},
                 active=None, status="waiting_for_committed_results", audit_source_sha256=sha(Path(__file__)))
    def update():
        state["updated_utc"] = datetime.now(timezone.utc).isoformat()
        save(STATUS, state)
    update()
    while True:
        if state["audit_source_sha256"] != sha(Path(__file__)):
            state["status"] = "reloading_auditor"
            update()
            os.execv(sys.executable, [sys.executable, "-X", "utf8", "-B", *sys.argv])
        for scene, faster_only, group in jobs:
            job = scene + ("/faster" if faster_only else "/paired")
            try:
                rev = compare_revision(scene, faster_only)
                if not rev or state[group].get(scene, {}).get("comparison_revision") == rev:
                    continue
                state["status"], state["active"] = "verifying", job
                update()
                audit_rev = known(scene, rev, faster_only) or archive_scene(scene, rev, faster_only)
                state[group][scene] = dict(comparison_revision=rev, audit_revision=audit_rev)
                state["failures"].pop(job, None)
            except Exception as exc:
                state["failures"][job] = dict(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
            finally:
                state["active"] = None
        if set(state["verified"]) == set(paired) and set(state["verified_faster"]) == set(scenes):
            try:
                source = HERE / "faster_summary.json"
                if source.is_file() and read(source).get("status") == "complete":
                    rev = revision_for(source)
                    if rev and hashlib.sha256(git("cat-file", "blob", f"{rev}:{rel(source)}")).hexdigest() == sha(source):
                        state["summary_audit_revision"] = summary(rev, paired, scenes)
                        state["status"] = "complete"
                        state["failures"].pop("summary", None)
                        update()
                        return
            except Exception as exc:
                state["failures"]["summary"] = dict(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        state["status"] = "verification_error" if state["failures"] else "waiting_for_committed_results"
        update()
        time.sleep(interval)


def main():
    paired, scenes = scope()
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--scene", choices=paired, help="Recompute the permitted four endpoints for both official splits")
    group.add_argument("--faster", choices=scenes, help="Verify the native Faster pair for both official splits")
    group.add_argument("--geometry", choices=official(), help="Check geometry, published splits, and physical cameras")
    group.add_argument("--watch", action="store_true", help="Verify each committed scene once and exit after the total")
    group.add_argument("--summary", action="store_true", help="Verify the published suite summary against all scene audits")
    group.add_argument("--reference", action="store_true", help="Regression test on the four prior PourHotWater endpoints")
    args = p.parse_args()
    if args.watch:
        # Nonblocking OS lock. The kernel releases it on process exit or crash.
        import msvcrt
        lock = STATUS.with_suffix(".lock")
        lock.parent.mkdir(parents=True, exist_ok=True)
        with lock.open("a+b") as f:
            if f.tell() == 0:
                f.write(b"0")
                f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            watch(45)
    elif args.reference:
        result = historical_reference()
        save(DEST / "reference_pourhotwater.json", result)
        print(json.dumps(result))
    elif args.scene or args.faster:
        scene = args.scene or args.faster
        faster_only = args.faster is not None
        rev = compare_revision(scene, faster_only)
        require(rev, f"No committed result for {scene}")
        print(archive_scene(scene, rev, faster_only))
    elif args.geometry:
        path = HERE / "geometry" / args.geometry / "ready.json"
        rev = revision_for(path)
        require(rev, path)
        ready, _, _, counts = geometry(args.geometry, Archive(rev))
        print(json.dumps(dict(scene=args.geometry, input_commit=rev, counts=counts, points_sha256=ready["points_sha256"])))
    else:
        rev = revision_for(HERE / "faster_summary.json")
        require(rev, "No committed suite summary")
        print(summary(rev, paired, scenes))


if __name__ == "__main__":
    main()
