"""Check the final deployment used the committed source tree, native backend and standard training entry."""
import hashlib
from pathlib import Path
import re
import subprocess
import yaml

from audit import ROOT, bound, read, require, sha


def committed_tree(commit, paths):
    require(re.fullmatch(r"[0-9a-f]{40}", commit) is not None, "Invalid full Git commit")
    data = subprocess.check_output(["git", "ls-tree", "-rz", "--full-tree", commit, "--", *paths], cwd=ROOT)
    result = {}
    for line in data.split(b"\0"):
        if not line:
            continue
        entry, name = line.split(b"\t", 1)
        mode, kind, oid = entry.decode().split()
        require(kind == "blob" and mode in ("100644", "100755"), f"Expected regular blob: {name}")
        result[name.decode()] = oid
    return result


def git_blob(content):
    return hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()


def verify_tree(commit, source_hashes, config, expected_entry):
    config_name = config.resolve().relative_to(ROOT).as_posix()
    require(config_name.startswith("configs/") and config.suffix == ".yaml", "Config outside study tree")
    require(all(n.startswith("src/") for n in source_hashes), "Unversioned training source")
    hashes = dict(source_hashes)
    hashes.update({"deployment/run.py":expected_entry, config_name:sha(config)})
    reference = committed_tree(commit, ["src", "deployment/run.py", config_name])
    require(set(reference) == set(hashes), "Supplied sources differ from complete committed source tree")
    for name, expected_sha256 in hashes.items():
        raw = (ROOT / name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == expected_sha256, f"Execution fingerprint mismatch: {name}")
        matches = git_blob(raw) == reference[name]
        if not matches and b"\0" not in raw:
            matches = git_blob(raw.replace(b"\r\n", b"\n")) == reference[name]
        require(matches, f"Executed content differs from its Git commit: {name} {commit}")
    return len(source_hashes)


def evidence(folder, train, native, registration):
    require(registration["experiment"] == "versioned_training_entrypoint", "Unexpected deployment registration")
    require(train["training_entrypoint"] == "deployment/run.py", "Application entry mismatch")
    standard_launch = bound(folder / "standard_launch.json", train["standard_launch_sha256"])
    standard_run = bound(folder / "standard_run.json", train["standard_run_sha256"])
    launch, run = read(standard_launch), read(standard_run)
    require(registration["seed"] == train["seed"] and registration["checkpoint_replay"] is None and
            registration["config_sha256"] == train["config_sha256"] and
            registration["manifest_sha256"] == train["manifest_sha256"] and
            registration["initial_points_sha256"] == train["initial_points_sha256"], "Training registration mismatch")
    require(launch["pid"] == train["pid"] and launch["git_commit"] == run["git_commit"], "Standard launch mismatch")
    require(launch["resume"] is None and run["resumed_from"] is None and run["resume_iteration"] == 0,
            "Training did not start from initialization")
    require(run["iterations"] == 30000 and run["thermal_weight"] == .1 and run["gaussians"] == train["point_count"]
            and run["seed"] == train["seed"] and run["train_views"] == run["eval_views"] == 808,
            "Standard training outputs mismatch")
    checkpoint = bound(run["checkpoint"]["path"], train["checkpoint_sha256"])
    require(sha(checkpoint) == run["checkpoint"]["sha256"] and checkpoint.stat().st_size == run["checkpoint"]["bytes"],
            "Standard and candidate checkpoints differ")
    cfg = bound(ROOT / registration["config_path"], train["config_sha256"])
    require(cfg.stem == run["name"] and run["seconds_including_preload_and_save"] == train["seconds"],
            "Standard training identity or timing mismatch")
    config = yaml.safe_load(cfg.read_bytes())["TRAINING"]
    require(config["GUIDANCE_MODE"] == "none" and config["RECOVERY_INTERVAL"] == 0, "Standard control settings")
    enabled = config["DENSIFICATION_RECYCLE_INACTIVE_TIME"]
    require(isinstance(enabled, bool), "Missing temporal recycling switch")
    stdout = Path(read(folder / "process/train/exit.json")["stdout"])
    matches = re.findall(r"iteration (\d+): recycled ([\d,]+) time-inactive Gaussians for density proposals",
                         stdout.read_bytes().decode("utf8", errors="replace"))
    events = [(int(step), int(count.replace(",", ""))) for step, count in matches]
    require([s for s, _ in events] == sorted(set(s for s, _ in events)) and all(
        600 <= s <= 14900 and s % 100 == 0 and count > 0 for s, count in events), "Unexpected recycling event")
    require(enabled or not events, "Original control recycled temporal points")
    require(run["config_unchanged"] and run["sources_changed_during_run"] == [] and
            train["config_sha256"] == launch["config_sha256"] == run["config_sha256"] and
            launch["source_hashes"] == run["source_hashes_at_launch"], "Changed sources/config across run")
    src_hashes = {Path(p).resolve().relative_to(ROOT).as_posix(): digest for p, digest in train["source_sha256"].items()}
    require(src_hashes == run["source_hashes_at_launch"], "Source provenance mismatch")
    n = verify_tree(run["git_commit"], src_hashes, cfg, launch["entrypoint_sha256"])
    if run["git_commit"] != registration["git_commit"]:
        verify_tree(registration["git_commit"], src_hashes, cfg, launch["entrypoint_sha256"])
    modules = train["loaded_modules"]
    require(modules == native["loaded_modules"], "Render used a different implementation")
    method = ROOT / "src/Methods/FasterGS4D"
    for label in ("Trainer", "Renderer", "Model"):
        module = modules[f"Methods.FasterGS4D.{label}"]
        expected_path = method / (label+".py")
        require(Path(module["path"]).resolve() == expected_path and module["sha256"] == sha(expected_path),
                f"Unexpected loaded module {label}")
    binary = modules["FasterGS4DCudaBackend._C"]
    dll = bound(binary["path"], binary["sha256"])
    require(dll.resolve() == Path(registration["backend_path"]).resolve(), "Different CUDA backend loaded")
    require(set(modules) == {"FasterGS4DCudaBackend._C", *(f"Methods.FasterGS4D.{label}" for label in
            ("Trainer", "Renderer", "Model"))}, "Unexpected loaded module set")
    return dict(standard_run_sha256=sha(standard_run), standard_launch_sha256=sha(standard_launch),
                git_commit_at_launch=run["git_commit"], registered_git_commit=registration["git_commit"],
                source_tree_files=n, externally_loaded_backend_sha256=sha(dll),
                temporal_recycling_enabled=enabled, actual_recycling_events=len(events),
                total_recycled_points=sum(n for _, n in events), recycling_step_counts=events,
                loaded_method_hashes={k:v["sha256"] for k,v in modules.items()}, config_path=cfg.relative_to(ROOT).as_posix())
