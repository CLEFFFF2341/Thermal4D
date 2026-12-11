"""Four fixed true-host Trainer C arms, each 1200 fresh + 200 from step1000.

Draft until root reviews E/install interfaces and commits the plan/worker.
prepare is CPU-only engineering registration; run needs successful E and an
exact installed-source receipt before importing Torch. No quality evaluation,
callback patches, replacement training loop, automatic retries, or Git writes.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
PLAN = ROOT / "reports/SH_GUARD_TRAINER_C_PLAN.md"
INSTALL = ROOT / "reports/sh_zero_guard_install.json"
E_WORKER = ROOT / "analysis_scripts/check_sh_guard_native_precision.py"
E_PLAN = ROOT / "reports/SH_GUARD_NATIVE_PRECISION_ENGINEERING_PLAN.md"
E_PLAN_SHA = "87b06b5ee4e675d9a98d973bd27cd16a8a231df3d4c09898b9dc780f50125e9c"
STAGING = ROOT / "prototypes/sh_zero_direction_guard/manifest.json"
PYTHON = ROOT.parent / "FasterGS4D_IR/.conda/nerficg/python.exe"
NATIVE = PYTHON.parent / "Lib/site-packages/FasterGS4DCudaBackend/_C.cp311-win_amd64.pyd"
NATIVE_SHA = "a6f3241896769cee804dcdcac7b87c08a7cd75f1e2410fd389e28ef8263ff042"
ARMS = ("raw_bridge_rgb", "raw_bridge_ir", "conditional_rgb", "conditional_ir")
BRANCHES = ("fresh", "resume")
POLICY = "native_culled_exact_zero"
CONTRACT = {"arms": list(ARMS), "branches_per_arm": list(BRANCHES), "seed": 0,
            "fresh_updates": 1200, "resume_from": 1000, "resume_updates": 200,
            "updates_per_arm": 1400, "matrix_update_budget": 5600, "batch_size": 4,
            "host_loop": "Methods.Base.Trainer.BaseTrainer.run", "extra_render_calls": 0,
            "policy": POLICY, "LR_horizon": 30000, "future_cuda_equality_required": False}
E_COUNTS = {"main_forward_attempts": 9, "main_forward_returns": 9,
            "guard_forward_attempts": 7, "guard_forward_returns": 7,
            "total_forward_attempts": 16, "total_forward_returns": 16,
            "backward_attempts": 9, "backward_returns": 9,
            "adam_step_attempts": 3, "adam_step_returns": 3,
            "gpu_color_vjp_attempts": 4, "gpu_color_vjp_returns": 4,
            "cpu_reference_vjp_attempts": 4, "cpu_reference_vjp_returns": 4,
            "gpu_unclamped_color_vjp_attempts": 2, "gpu_unclamped_color_vjp_returns": 2,
            "cpu_unclamped_reference_vjp_attempts": 2, "cpu_unclamped_reference_vjp_returns": 2,
            "gpu_branch_conditioned_color_vjp_attempts": 2, "gpu_branch_conditioned_color_vjp_returns": 2,
            "cpu_branch_conditioned_reference_vjp_attempts": 2, "cpu_branch_conditioned_reference_vjp_returns": 2}
GUARD_KEYS = ("norm_failures", "exact_zero_events", "rejected_nonzero_events", "probe_requests",
              "native_forward_attempts", "native_forward_returns", "native_probe_validations",
              "native_probe_gaussians", "native_probe_instances", "active_zero_rejections",
              "accepted_events", "excluded_row_events", "max_excluded_rows")
INVENTORY_ONLY = {"src/ICGui/resources/FontAwesome6.ttf", "src/ICGui/resources/OpenSans-Bold.ttf",
                  "src/ICGui/resources/OpenSans-Italic.ttf", "src/ICGui/resources/OpenSans-Regular.ttf",
                  "src/ICGui/resources/gui_demonstration.gif", "src/Methods/FasterGS4D/fastergs4d_mutant.yaml"}
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from deployment.sh_entry_checks import (RGB_GROUPS, NATIVE_OPTIONS, check_renderer,
                                        finite_tensor, file_record, require, sha)
from prototypes import prepare_shg_configs as configs


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def utc():
    return datetime.now(timezone.utc).isoformat()


def verify_record(record):
    actual = file_record(record["path"])
    require(actual["sha256"] == record["sha256"] and actual["bytes"] == record["bytes"],
            "Bound artifact changed: " + record["path"])
    return Path(actual["path"])


def installed_sources():
    return {str(path.resolve()): sha(path) for path in sorted((ROOT / "src").rglob("*"))
            if path.is_file() and "__pycache__" not in path.parts and path.suffix not in (".pyc", ".pyo")}


def committed(path):
    relative = Path(path).resolve().relative_to(ROOT).as_posix()
    subprocess.check_call(["git", "ls-files", "--error-unmatch", "--", relative], cwd=ROOT,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    status = subprocess.check_output(["git", "status", "--porcelain", "--", relative], cwd=ROOT, text=True)
    require(not status.strip(), "Uncommitted required input: " + relative)


def committed_source_inventory(inventory):
    tracked = set(subprocess.check_output(["git", "ls-files", "src"], cwd=ROOT, text=True).splitlines())
    actual = {Path(path).relative_to(ROOT).as_posix() for path in inventory}
    require(tracked.issubset(actual) and actual-tracked == INVENTORY_ONLY,
            "Unexpected untracked/missing src; six existing static inventory-only inputs are explicit")
    status = subprocess.check_output(["git", "status", "--porcelain", "--", "src"], cwd=ROOT, text=True)
    require(not status.strip(), "Tracked installed source is not fully committed")


def verify_parent_process(process_path, result_path, command, result):
    process = read(process_path)
    require(type(process.get("actual_exit_code")) is int and process["actual_exit_code"] == 0,
            "Required actual child process did not exit zero")
    actual_command = process.get("command", [])
    path_positions = {0, 3, *(command.index(flag)+1 for flag in ("--metadata", "--out"))}
    require(len(actual_command) == len(command) and all(
        Path(actual).resolve() == Path(expected).resolve() if index in path_positions else actual == expected
        for index, (actual, expected) in enumerate(zip(actual_command, command)))
            and Path(process["cwd"]).resolve() == ROOT
            and type(process.get("pid")) is int and process["pid"] > 0 and process["pid"] == result["pid"],
            "Actual process command/cwd/PID differs")
    require(process.get("started_utc") and process.get("finished_utc")
            and Path(process["result_path"]).resolve() == Path(result_path).resolve()
            and process["result_sha256"] == sha(result_path), "Actual process result/time binding differs")
    for stream in ("stdout", "stderr"):
        require(sha(process[stream+"_path"]) == process[stream+"_sha256"], "Actual process log changed")
    require(not process.get("child_still_running", False) and not process.get("supervisor_error")
            and not process.get("postprocess_error"), "Parent did not finish cleanly")
    return process


def verify_installation(expected_sha):
    """Successful E (with failed B/D retained) -> exact two-file source bridge."""
    require(sha(INSTALL) == expected_sha, "Installation receipt SHA differs")
    value = read(INSTALL)
    require(value["schema"] == "sh_zero_guard.install.v1" and value["installed"] is True and value["complete"] is True,
            "Completed Guard installation receipt required")
    require(value["engineering_identity"] == "sh_guard_native_precision"
            and value["original_D_remains_failed"] is True, "Installation must use E and retain failed D")
    require(verify_record(value["engineering_plan"]) == E_PLAN.resolve()
            and value["engineering_plan"]["sha256"] == sha(E_PLAN) == E_PLAN_SHA,
            "Registered native-precision engineering plan differs")
    stage_path = verify_record(value["staging_manifest"])
    require(stage_path == STAGING.resolve(), "Unexpected staged manifest")
    stage = read(stage_path)
    require(len(value["files"]) == len(stage["files"]) == 2, "Installation delta differs")
    before, after = value["source_sha256_before"], value["source_sha256_after"]
    require(before and after == installed_sources(), "Current full installed source differs")
    expected_after = dict(before)
    targets = set()
    for item in stage["files"]:
        target = str(Path(item["target"]).resolve())
        targets.add(target)
        rows = [row for row in value["files"] if Path(row["target"]).resolve() == Path(target)]
        expected_row = dict(item, source=str(Path(item["source"]).resolve()), target=target,
                            bytes=Path(item["source"]).stat().st_size)
        require(rows == [expected_row], "Installed file record differs from staging plus byte size")
        require(sha(item["source"]) == item["sha256"] and sha(target) == item["sha256"], "Staged/installed bytes differ")
        require((target in before) is item["target_exists"]
                and before.get(target) == item["target_before_sha256"], "Installation old target differs")
        expected_after[target] = item["sha256"]
    expected_targets = {str((ROOT / "src/Methods/FasterGS4D" / filename).resolve())
                        for filename in ("SHVisibilityGuard.py", "Renderer.py")}
    require(targets == expected_targets and after == expected_after
            and {str(Path(path).resolve()) for path in value["changed_paths"]} == targets,
            "Installation changed more or fewer than the two registered files")
    for path, digest in stage["preserved_strict_functions"].items():
        require(before[str(Path(path).resolve())] == after[str(Path(path).resolve())] == sha(path) == digest,
                "Strict SH function changed")
    for key in ("native_before", "native_after"):
        require(verify_record(value[key]) == NATIVE.resolve() and value[key]["sha256"] == NATIVE_SHA,
                "Native installation binding differs")
    require(value["native_before"] == value["native_after"], "Native bytes changed during installation")
    e_paths = {key: verify_record(value["engineering_E_"+key]) for key in ("result", "process", "metadata", "worker")}
    require(e_paths["worker"] == E_WORKER, "E entrypoint differs")
    e, metadata = read(e_paths["result"]), read(e_paths["metadata"])
    require(e["schema"] == "sh_guard_native_precision.result.v1"
            and metadata["schema"] == "sh_guard_native_precision.metadata.v1", "Unknown E receipt schema")
    require(e["complete"] is True and e["all_passed"] is True and e["checks"]
            and all(row["passed"] is True for row in e["checks"])
            and e["actual_counts"] == E_COUNTS and all(type(n) is int for n in e["actual_counts"].values())
            and value["engineering_E_actual_counts"] == e["actual_counts"]
            and e["original_B_remains_failed"] is True and e["original_D_remains_failed"] is True,
            "New E has not passed its fixed gating matrix or changed old failure status")
    require(e["inputs_unchanged"] is True and e["rng_unchanged"] is True
            and metadata["original_D_remains_failed"] is True
            and e["source_sha256_before"] == e["source_sha256_after"] == metadata["source_sha256"],
            "E inputs/RNG/sources changed")
    source = {str(Path(path).resolve()): digest for path, digest in e["source_sha256_before"].items()}
    require(len(source) == len(e["source_sha256_before"]) and source == value["engineering_E_source_sha256"]
            and source.get(str(E_PLAN.resolve())) == E_PLAN_SHA, "Installation E source/plan binding differs")
    require(Path(e["metadata_path"]).resolve() == e_paths["metadata"]
            and e["metadata_sha256"] == sha(e_paths["metadata"])
            and Path(e["python"]).resolve() == PYTHON.resolve() and Path(e["cwd"]).resolve() == ROOT,
            "E runtime/metadata identity differs")
    command = [str(PYTHON), "-B", "-u", str(E_WORKER), "run", "--metadata", str(e_paths["metadata"]),
               "--metadata-sha256", sha(e_paths["metadata"]), "--out", str(e_paths["result"].parent), "--gpu", "0"]
    verify_parent_process(e_paths["process"], e_paths["result"], command, e)
    require(verify_record(e["runtime"]["native"]) == NATIVE.resolve()
            and e["runtime"]["native"]["sha256"] == NATIVE_SHA, "Actually loaded E backend differs")
    for path, digest in source.items():
        resolved = Path(path).resolve()
        # Only the two installation targets may use historical bytes. Every
        # other E-bound input, including old D source/failure evidence, is current.
        actual = before.get(str(resolved)) if str(resolved) in targets else sha(resolved)
        require(actual == digest, "E historical source/input binding differs: " + path)
    for artifact in e["artifacts"]:
        verify_record(artifact)
    for path in (INSTALL, SCRIPT, PLAN, verify_record(value["installer"])):
        committed(path)
    committed_source_inventory(after)
    return value


def engineering_config(arm):
    require(arm in ARMS, "Unknown C arm")
    value = configs.config(0, arm, configs.load_template(0))
    value["TRAINING"].update(MODEL_NAME="eng_sh_guard_c_"+arm+"_s0", NUM_ITERATIONS=1200, RECOVERY_INTERVAL=1000)
    return value


def source_bindings():
    result = installed_sources()
    paths = [SCRIPT, PLAN, INSTALL, STAGING, E_WORKER, E_PLAN, configs.template(0),
             ROOT / "prototypes/prepare_shg_configs.py", ROOT / "prototypes/prepare_sh_configs.py",
             ROOT / "deployment/sh_entry_checks.py", NATIVE]
    result.update({str(path.resolve()): sha(path) for path in paths})
    return result


def command_for(metadata, metadata_sha, arm, branch):
    return [str(PYTHON), "-B", "-u", str(SCRIPT), "run", "--metadata", metadata["metadata_path"],
            "--metadata-sha256", metadata_sha, "--arm", arm, "--branch", branch,
            "--out", str(Path(metadata["report_root"]) / arm / branch), "--gpu", "0"]


def prepare(args):
    import yaml
    out = args.out.resolve()
    require(out.parent == ROOT / "reports" and out.name.startswith("sh_guard_trainer_c_") and not out.exists(),
            "Fresh direct reports/sh_guard_trainer_c_* preparation directory required")
    require(args.installation_sha256 and args.plan_sha256 == sha(PLAN), "Explicit installation and plan SHA required")
    verify_installation(args.installation_sha256)
    source = source_bindings()
    base = configs.load_template(0)
    data_root, thermal_root = Path(base["DATASET"]["PATH"]).resolve(), Path(base["TRAINING"]["THERMAL_ROOT"]).resolve()
    manifest_path = data_root / "alignment.json"
    manifest = read(manifest_path)
    require((len(manifest["train"]), len(manifest["test"]), manifest["width"], manifest["height"]) == (644, 92, 320, 240),
            "C split/resolution differs")
    inputs = {str(path.resolve()): sha(path) for path in (manifest_path, data_root / "points3d.ply")}
    for frame in manifest["train"]:
        for path in (data_root / "rgb" / frame["rgb"], thermal_root / frame["thermal"]):
            inputs[str(path.resolve())] = sha(path)
    require(len(inputs) == 1290, "Training RGB/IR path set differs")
    out.mkdir()
    (out / "configs").mkdir()
    records = {}
    for arm in ARMS:
        value = engineering_config(arm)
        raw = yaml.safe_dump(value, sort_keys=False).encode("utf-8")
        require(configs.same_tree(yaml.safe_load(raw), value), "Engineering YAML roundtrip differs")
        path = out / "configs" / (arm+".yaml")
        path.write_bytes(raw)
        records[arm] = dict(file_record(path), value=value)
    require(source_bindings() == source and "torch" not in sys.modules, "Preparation source changed or Torch imported")
    metadata = {"schema": "sh_guard_trainer.metadata.v1", "contract": CONTRACT,
                "metadata_path": str(out / "metadata.json"), "report_root": str(out / "runs"),
                "runtime_root": str(ROOT / ".runtime/sh_guard_trainer" / out.name),
                "installation_sha256": args.installation_sha256, "plan_sha256": args.plan_sha256,
                "source_sha256": source, "input_sha256": inputs, "configs": records,
                "inventory_only_source_sha256": {str(ROOT / path): source[str(ROOT / path)] for path in sorted(INVENTORY_ONLY)},
                "manifest_path": str(manifest_path), "data_root": str(data_root), "thermal_root": str(thermal_root),
                "scope": "Engineering C only; no formal training metadata or quality eligibility"}
    write(out / "metadata.json", metadata)
    commands = [command_for(metadata, sha(out / "metadata.json"), arm, branch) for arm in ARMS for branch in BRANCHES]
    write(out / "commands.json", {"schema": "sh_guard_trainer.commands.v1", "ordered_commands": commands,
                                  "stop_on_any_failure": True, "parent_must_write_actual_process_receipts": True})
    print(json.dumps({"metadata": str(out / "metadata.json"), "sha256": sha(out / "metadata.json"), "commands": commands}))


def validate_metadata(path, digest):
    import yaml
    require(sha(path) == digest, "C metadata SHA differs")
    metadata = read(path)
    require(metadata["schema"] == "sh_guard_trainer.metadata.v1" and metadata["contract"] == CONTRACT
            and Path(metadata["metadata_path"]).resolve() == Path(path).resolve(), "C metadata identity differs")
    directory = Path(path).resolve().parent
    require(directory.parent == ROOT / "reports" and directory.name.startswith("sh_guard_trainer_c_")
            and Path(metadata["report_root"]).resolve() == directory / "runs"
            and Path(metadata["runtime_root"]).resolve() == ROOT / ".runtime/sh_guard_trainer" / directory.name,
            "C output namespace differs")
    require(metadata["plan_sha256"] == sha(PLAN), "C plan changed")
    verify_installation(metadata["installation_sha256"])
    require(source_bindings() == metadata["source_sha256"], "C source binding changed")
    for filename, expected in metadata["input_sha256"].items():
        require(sha(filename) == expected, "C training input changed: " + filename)
    require(set(metadata["configs"]) == set(ARMS), "C config matrix differs")
    for arm, record in metadata["configs"].items():
        config_path = verify_record(record)
        require(config_path == directory / "configs" / (arm+".yaml")
                and configs.same_tree(record["value"], engineering_config(arm))
                and configs.same_tree(yaml.safe_load(config_path.read_bytes()), record["value"]), "C config changed")
        committed(config_path)
    committed(path)
    return metadata


def verify_c_predecessor(metadata, digest, arm, branch):
    sequence = [(a, b) for a in ARMS for b in BRANCHES]
    position = sequence.index((arm, branch))
    result, records = None, []
    for previous_arm, previous_branch in sequence[:position]:
        directory = Path(metadata["report_root"]) / previous_arm / previous_branch
        result = read(directory / "result.json")
        require(result["schema"] == "sh_guard_trainer.result.v1" and result["all_passed"] is True
                and result["complete"] is True and result["arm"] == previous_arm and result["branch"] == previous_branch
                and result["metadata_sha256"] == digest and result["source_sha256_before"] == result["source_sha256_after"]
                == metadata["source_sha256"] and type(result["actual_completed_updates"]) is int
                and result["actual_completed_updates"] == (1200 if previous_branch == "fresh" else 200),
                "Previous C branch is incomplete or changed")
        verify_parent_process(directory / "process.json", directory / "result.json",
                              command_for(metadata, digest, previous_arm, previous_branch), result)
        verify_record(result["final_checkpoint"])
        verify_record(result["recovery_1200"]["file"])
        if previous_branch == "fresh":
            verify_record(result["recovery_1000"]["file"])
        records.append({"result": file_record(directory / "result.json"), "process": file_record(directory / "process.json"),
                        "completed_updates": result["actual_completed_updates"]})
    return result, records


def guard_statistics(renderer, *, expected_zero=False):
    require("sh_direction_guard_statistics" in vars(renderer), "Missing serialized Guard statistics")
    value = copy.deepcopy(renderer.sh_direction_guard_statistics)
    require(type(value) is dict and set(value) == {"schema", *GUARD_KEYS}
            and value["schema"] == "sh_zero_direction_guard.statistics.v1"
            and all(type(value[key]) is int and value[key] >= 0 for key in GUARD_KEYS), "Invalid Guard dictionary")
    equal = ("norm_failures", "exact_zero_events", "probe_requests", "native_forward_attempts",
             "native_forward_returns", "native_probe_validations", "accepted_events")
    events = value["accepted_events"]
    require(all(value[key] == events for key in equal) and value["rejected_nonzero_events"] == 0
            and value["active_zero_rejections"] == 0, "Incomplete/rejected Guard event in successful state")
    if events == 0:
        require(all(value[key] == 0 for key in GUARD_KEYS), "Zero-event Guard dictionary has work")
    else:
        require(events <= value["excluded_row_events"] <= events*value["max_excluded_rows"]
                and 1 <= value["max_excluded_rows"] <= value["excluded_row_events"]
                and value["native_probe_gaussians"] >= value["excluded_row_events"], "Guard work counters inconsistent")
    if expected_zero:
        require(events == 0, "SH0 recovery already contains Guard events")
    return value


def check_runtime_trainer(trainer, arm, expected_output=None):
    mode, supervision = arm.rsplit("_", 1)
    binding = {"mode": mode}
    check_renderer(trainer.renderer, binding)
    require("RGB_SH_DIRECTION_POLICY" in vars(trainer.renderer)
            and trainer.renderer.RGB_SH_DIRECTION_POLICY == trainer.renderer._rgb_sh_direction_policy() == POLICY,
            "Missing/wrong explicit Guard policy")
    for key, expected in NATIVE_OPTIONS.items():
        require(type(getattr(trainer, key)) is type(expected) and getattr(trainer, key) == expected,
                "Unexpected training intervention: " + key)
    require(type(trainer.NUM_ITERATIONS) is int and trainer.NUM_ITERATIONS == 1200
            and type(trainer.RECOVERY_INTERVAL) is int and trainer.RECOVERY_INTERVAL == 1000
            and trainer.BATCH_SIZE == 4 and trainer.MAX_GAUSSIANS == 1500000
            and trainer.THERMAL_WEIGHT == (0. if supervision == "rgb" else .1)
            and trainer.OPTIMIZER.LEARNING_RATE_MEANS_MAX_STEPS == 30000, "C training budget/config differs")
    require(trainer.model.model_name == "eng_sh_guard_c_"+arm+"_s0" and trainer.model.SH_DEGREE == 3
            and trainer.renderer.model is trainer.model, "C model/renderer identity differs")
    require(getattr(trainer, "shape_topology_audit", None) is None and getattr(trainer, "thermal_batch_audit", None) is None,
            "Unexpected audit intervention")
    output = Path(trainer.output_directory).resolve()
    require(output.is_relative_to(ROOT / ".runtime/sh_guard_trainer")
            and Path(trainer.model.output_directory).resolve() == output
            and Path(trainer.checkpoint_directory).resolve() == output / "checkpoints", "C output aliases differ")
    if expected_output is not None:
        require(output == expected_output.resolve(), "C output differs from branch receipt")
    from Methods.Base.Trainer import BaseTrainer
    require(getattr(trainer.run, "__func__", None) is BaseTrainer.run and "run" not in vars(trainer),
            "C requires the actual unpatched BaseTrainer.run")


def check_optimizer_state(torch, trainer, arm, step):
    """Same group/alias/finite rules as old entry, with the explicit C duration."""
    check_runtime_trainer(trainer, arm)
    require(type(trainer.model.num_iterations_trained) is int and trainer.model.num_iterations_trained == step,
            "Saved completed-iteration counter differs")
    g, optimizer = trainer.model.gaussians, trainer.model.gaussians.optimizer
    require(optimizer is not None and type(optimizer).__name__ == "FusedAdam", "Missing original precleanup Adam")
    expected = set(RGB_GROUPS) | ({"thermal_dc"} if arm.endswith("_ir") else set())
    names = [group["name"] for group in optimizer.param_groups]
    require(len(names) == len(expected) and set(names) == expected and len(optimizer.state) == len(expected),
            "Missing/duplicate/unexpected optimizer groups")
    counts = {}
    for group in optimizer.param_groups:
        require(len(group["params"]) == 1, "Expected one parameter per group")
        parameter, name = group["params"][0], group["name"]
        require(parameter is getattr(g, name if name == "thermal_dc" else "_"+name)
                and parameter.numel() > 0 and parameter.requires_grad and not parameter._backward_hooks,
                "Parameter alias/shape/hooks differ: " + name)
        require(parameter.grad is None and finite_tensor(torch, parameter), "Dirty/nonfinite saved parameter: " + name)
        state = optimizer.state[parameter]
        require(type(state.get("step")) is int and state["step"] == step,
                "Adam clock differs after original recovery normalization: " + name)
        for key in ("exp_avg", "exp_avg_sq"):
            moment = state.get(key)
            require(isinstance(moment, torch.Tensor) and moment.shape == parameter.shape
                    and moment.dtype == parameter.dtype and finite_tensor(torch, moment), "Invalid Adam moment: " + name+"/"+key)
        counts[name] = state["step"]
    require({id(p) for p in trainer.model.parameters()} == {id(group["params"][0]) for group in optimizer.param_groups},
            "Optimizer/model parameter set differs")
    require((g.active_sh_degree, g.active_sh_bases, g.max_sh_degree) == ((0, 1, 3) if step == 1000 else (1, 4, 3)),
            "C saved SH activation differs")
    density = g._densification_info
    require(isinstance(density, torch.Tensor) and tuple(density.shape) == (2, len(g.spatial_means))
            and finite_tensor(torch, density), "Saved density buffer missing/nonfinite")
    require(hasattr(trainer, "thermal_targets") == arm.endswith("_ir"), "RGB/IR thermal state differs")
    return {"group_steps": counts, "aliases_valid": True, "parameters_and_moments_finite": True,
            "gaussians_before_cleanup": len(g.spatial_means), "density_shape": list(density.shape),
            "active_sh_degree": g.active_sh_degree, "active_sh_bases": g.active_sh_bases}


def fingerprint(torch, value):
    import numpy as np
    if isinstance(value, torch.Tensor):
        tensor = value.detach().contiguous().cpu()
        return {"tensor_shape": list(tensor.shape), "dtype": str(tensor.dtype),
                "sha256": hashlib.sha256(tensor.numpy().tobytes()).hexdigest()}
    if isinstance(value, np.ndarray):
        return {"numpy_shape": list(value.shape), "dtype": str(value.dtype), "sha256": hashlib.sha256(value.tobytes()).hexdigest()}
    if isinstance(value, dict):
        return {str(key): fingerprint(torch, child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return {"container": type(value).__name__, "items": [fingerprint(torch, child) for child in value]}
    if isinstance(value, Path):
        return str(value)
    if type(value) in (str, int, float, bool, type(None)):
        return value
    raise ValueError("Unrepresented state type: " + str(type(value)))


def digest(torch, value):
    return hashlib.sha256(json.dumps(fingerprint(torch, value), sort_keys=True, allow_nan=False).encode()).hexdigest()


def state_signature(torch, trainer):
    """Optimization state only; branch paths/launch/timers are separately bound."""
    g, sampler = trainer.model.gaussians, trainer.train_sampler
    require(sampler is not None and sampler.img_samplers is None, "Unexpected saved sampler")
    metric_state = {item.name: {key: getattr(item, key) for key in ("_running_sum", "_num_iters")}
                    for item in trainer.loss.loss_metrics+trainer.loss.quality_metrics}
    payload = {"model": trainer.model.state_dict(), "optimizer": g.optimizer.state_dict(),
               "optimizer_defaults": g.optimizer.defaults,
               "density": g._densification_info,
               "sampler": {"class": type(sampler).__module__+"."+type(sampler).__name__, "mode": sampler.mode,
                           "id_class": type(sampler.id_sampler).__name__, "id_state": vars(sampler.id_sampler)},
               "SH": [g.active_sh_degree, g.active_sh_bases, g.max_sh_degree],
               "identity": [trainer.model.model_name, trainer.model.creation_date, trainer.model.num_iterations_trained],
               "flags": [trainer.training, trainer.model.training, g.training, trainer.loss.training, trainer.loss.activate_logging],
               "thermal_targets": getattr(trainer, "thermal_targets", None),
               "loss_state": trainer.loss.state_dict(), "loss_accumulators": metric_state,
               "loss_weights": {item.name: item.weight for item in trainer.loss.loss_metrics},
               "LR_policy": vars(g.lr_spatial_means_scheduler),
               "training_extent": g.training_cameras_extent, "percent_dense": g.percent_dense,
               "configuration": {key: value for key, value in vars(trainer).items() if key.isupper()},
               "renderer_configuration": {key: value for key, value in vars(trainer.renderer).items() if key.isupper()},
               "guard": guard_statistics(trainer.renderer)}
    return {name: digest(torch, value) for name, value in payload.items()}


def rng_payload(bundle):
    return {key: bundle[key] for key in ("rng_python", "rng_numpy", "rng_torch", "rng_cuda")}


def current_rng(torch):
    import numpy as np
    return {"rng_python": random.getstate(), "rng_numpy": np.random.get_state(),
            "rng_torch": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all()}


def next_four_ids(trainer):
    sampler = copy.deepcopy(trainer.train_sampler.id_sampler)
    # 4000 draws mod 644 = 136; this fixed boundary does not shuffle or draw RNG.
    require(sampler.num_elements == 644 and sampler.current_id == 136,
            "Step1000 sampler counter differs from fixed four-view training")
    return [int(sampler.get(1).item()) for _ in range(4)]


def load_complete(torch, recovery, path, metadata, arm, step, expected_launch, map_location=None):
    before = file_record(path)
    bundle = torch.load(path, map_location=map_location, weights_only=False)
    require(bundle["version"] == 1 and type(bundle["next_iteration"]) is int and bundle["next_iteration"] == step
            and bundle["config_sha256"] == metadata["configs"][arm]["sha256"]
            and bundle["manifest_sha256"] == metadata["input_sha256"][metadata["manifest_path"]], "Recovery identity differs")
    trainer = recovery.prepare_restored_trainer(bundle)
    require(trainer.sh_guard_c_launch == expected_launch, "Recovery launch/source lineage differs")
    validation = check_optimizer_state(torch, trainer, arm, step)
    summary = {"file": before, "next_iteration": step, "optimizer": validation,
               "state_signature": state_signature(torch, trainer),
               "saved_rng_sha256": digest(torch, rng_payload(bundle)),
               "guard": guard_statistics(trainer.renderer, expected_zero=step == 1000)}
    if step == 1000:
        summary["next_four_sample_ids"] = next_four_ids(trainer)
    require(file_record(path) == before, "Recovery bytes changed during actual load")
    return bundle, trainer, summary


def loaded_runtime(torch):
    module = sys.modules.get("FasterGS4DCudaBackend._C")
    require(module is not None and Path(module.__file__).resolve() == NATIVE.resolve()
            and sha(module.__file__) == NATIVE_SHA, "Actually loaded native backend differs")
    return {"python": str(Path(sys.executable).resolve()), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "native": file_record(module.__file__), "gpu": 0, "device_name": torch.cuda.get_device_name(0),
            "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads()}


def run(args):
    require(args.gpu == 0 and args.arm in ARMS and args.branch in BRANCHES, "Fixed C arm/branch/GPU required")
    require(args.metadata is not None and args.metadata_sha256, "Explicit C metadata SHA required")
    metadata = validate_metadata(args.metadata.resolve(), args.metadata_sha256)
    prior, prior_records = verify_c_predecessor(metadata, args.metadata_sha256, args.arm, args.branch)
    expected_out = Path(metadata["report_root"]) / args.arm / args.branch
    runtime_dir = Path(metadata["runtime_root"]) / args.arm / args.branch
    require(args.out.resolve() == expected_out.resolve() and not expected_out.exists() and not runtime_dir.exists(),
            "Fresh registered branch report/runtime paths required; no retry or overwrite")
    expected_out.mkdir(parents=True)
    runtime_dir.mkdir(parents=True)
    command = [str(Path(sys.executable).resolve()), *sys.orig_argv[1:]]
    result = {"schema": "sh_guard_trainer.result.v1", "pid": os.getpid(), "command": command,
              "python": str(Path(sys.executable).resolve()), "cwd": str(ROOT), "started_utc": utc(),
              "metadata_path": str(args.metadata.resolve()), "metadata_sha256": args.metadata_sha256,
              "arm": args.arm, "branch": args.branch, "contract": CONTRACT,
              "prior_branch_receipts": prior_records,
              "source_sha256_before": metadata["source_sha256"], "complete": False, "all_passed": False,
              "quality_evaluated": False, "extra_render_calls": 0, "formal_training_eligible": False,
              "scope": "True-host engineering C; no future CUDA equality or independent per-step audit"}
    trainer, Framework, dll = None, None, None
    started = time.monotonic()
    try:
        dll_dir = PYTHON.parent / "Library/bin"
        if os.name == "nt":
            dll = os.add_dll_directory(str(dll_dir))
            os.environ["PATH"] = str(dll_dir)+os.pathsep+os.environ.get("PATH", "")
        sys.path.insert(0, str(ROOT / "src"))
        import torch
        import Framework
        from Implementations import Datasets, Methods
        torch.set_num_threads(8)
        torch.set_num_interop_threads(4)
        config_path = Path(metadata["configs"][args.arm]["path"])
        Framework.setup(config_path=config_path, require_custom_config=True)
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats(0)
        Framework.Directories.OUTPUT_DIR = runtime_dir / "models"
        dataset = Datasets.get_dataset(Framework.config.GLOBAL.DATASET_TYPE, Framework.config.DATASET.PATH)
        require(len(dataset.data["train"]) == 644 and len(dataset.data["test"]) == 92
                and dataset.point_cloud is not None and dataset.point_cloud.n_points == 14316,
                "Actual C dataset split/initialization differs")
        require((dataset.dataset_path / "alignment.json").resolve() == Path(metadata["manifest_path"])
                and all((view.camera.width, view.camera.height) == (320, 240) for view in dataset.data["train"]),
                "Actual C manifest/camera resolution differs")
        Methods.import_method("FasterGS4D")
        from Methods.FasterGS4D import Recovery as recovery
        result["loaded_runtime"] = loaded_runtime(torch)
        launch = {"schema": "sh_guard_trainer.launch.v1", "pid": os.getpid(), "arm": args.arm, "branch": args.branch,
                  "metadata_sha256": args.metadata_sha256, "config_sha256": sha(config_path),
                  "source_sha256": metadata["source_sha256"], "parent_recovery": None}
        if args.branch == "fresh":
            trainer = Methods.get_training_instance("FasterGS4D")
            require(trainer.model.num_iterations_trained == 0, "Fresh branch is not cold initialization")
            start_iteration = 0
            initial_guard = guard_statistics(trainer.renderer, expected_zero=True)
        else:
            require(prior["arm"] == args.arm and prior["branch"] == "fresh", "Resume must follow its own fresh branch")
            saved = prior["recovery_1000"]
            snapshot_path = verify_record(saved["file"])
            bundle, trainer, loaded = load_complete(torch, recovery, snapshot_path, metadata, args.arm, 1000, prior["launch"])
            require(loaded == saved, "Actual GPU recovery differs from fresh saved-file CPU baseline")
            require(all(parameter.device.type == "cuda" for parameter in trainer.model.parameters()),
                    "Resume did not restore the original GPU parameters")
            # BaseTrainer.run intentionally skips pre-training callbacks on resume.
            # Reuse only its original dataset preloader, then restore saved RNG.
            trainer._prepare_dataset(0, dataset)
            recovery.restore_rng(bundle)
            require(digest(torch, current_rng(torch)) == saved["saved_rng_sha256"]
                    and state_signature(torch, trainer) == saved["state_signature"], "Preload/RNG restoration changed saved state")
            require(next_four_ids(trainer) == saved["next_four_sample_ids"], "Restored next four sample IDs differ")
            require(digest(torch, current_rng(torch)) == saved["saved_rng_sha256"], "Passive sampler check consumed RNG")
            old_output = str(trainer.output_directory)
            new_output = runtime_dir / "models/resumed"
            (new_output / "checkpoints").mkdir(parents=True)
            trainer.output_directory = trainer.model.output_directory = new_output
            trainer.checkpoint_directory = new_output / "checkpoints"
            shutil.copy2(config_path, new_output / "training_config.yaml")
            require(state_signature(torch, trainer) == saved["state_signature"], "Output redirection changed optimization state")
            launch["parent_recovery"] = saved["file"]
            result["restoration"] = {"complete": True, "saved_file_cpu_summary_equals_actual_restored_summary": True,
                "state_signature": loaded["state_signature"], "rng_sha256": saved["saved_rng_sha256"],
                "next_four_sample_ids": saved["next_four_sample_ids"], "guard": saved["guard"],
                "old_output": old_output, "new_output": str(new_output),
                "scope": "Saved snapshot restoration, not directly observed pre-save memory or future trajectory equality"}
            start_iteration = 1000
            initial_guard = guard_statistics(trainer.renderer, expected_zero=True)
            del bundle
            gc.collect()
        trainer.sh_guard_c_launch = launch
        result["launch"] = launch
        check_runtime_trainer(trainer, args.arm)
        result["output_directory"] = str(trainer.output_directory)
        print("RUN_DIRECTORY " + str(trainer.output_directory), flush=True)
        train_started = time.monotonic()
        # The only training operation: original host callback loop, unchanged.
        trainer.run(dataset)
        result["seconds_actual_run"] = time.monotonic()-train_started
        result["peak_allocated_gib_after_run"] = torch.cuda.max_memory_allocated(0)/2**30
        result["peak_reserved_gib_after_run"] = torch.cuda.max_memory_reserved(0)/2**30
        require(type(trainer.model.num_iterations_trained) is int and trainer.model.num_iterations_trained == 1200,
                "Host returned before 1200, including a swallowed KeyboardInterrupt")
        check_runtime_trainer(trainer, args.arm)
        require(trainer.model.gaussians.optimizer is None and trainer.model.gaussians._densification_info is None,
                "Actual final cleanup did not finish")
        final_guard = guard_statistics(trainer.renderer)
        result["actual_completed_updates"] = 1200-start_iteration
        result["guard_at_start"], result["guard_at_end"] = initial_guard, final_guard
        result["guard_additive_delta"] = {key: final_guard[key]-initial_guard[key] for key in GUARD_KEYS if key != "max_excluded_rows"}
        result["guard_max_excluded_rows"] = final_guard["max_excluded_rows"]
        require(all(value >= 0 for value in result["guard_additive_delta"].values()), "Guard counters moved backwards")
        result["derived_observations"] = {"independently_observed": False, "completed_updates": 1200-start_iteration,
            "rgb": (1200-start_iteration)*4, "ir": 0 if args.arm.endswith("_rgb") else 1200-start_iteration}
        verification_started = time.monotonic()
        steps = (1000, 1200) if args.branch == "fresh" else (1200,)
        for step in steps:
            path = trainer.checkpoint_directory / f"recovery_{step:08d}.resume"
            bundle, inspected, summary = load_complete(torch, recovery, path, metadata, args.arm, step, launch, map_location="cpu")
            result["recovery_"+str(step)] = summary
            if step == 1200:
                require(summary["guard"] == final_guard, "1200 saved/loaded Guard dictionary differs from live terminal state")
                result["nonzero_guard_serialization_observed"] = final_guard["accepted_events"] > 0
            del inspected, bundle
            gc.collect()
        checkpoint = trainer.checkpoint_directory / "final.pt"
        before = file_record(checkpoint)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        require(saved["num_iterations_trained"] == 1200 and saved["model_name"] == trainer.model.model_name
                and Path(saved["output_directory"]).resolve() == trainer.output_directory.resolve(), "Final.pt identity differs")
        live_state = trainer.model.state_dict()
        require(set(saved["model_state_dict"]) == set(live_state), "Final.pt model state keys differ")
        for key, tensor in saved["model_state_dict"].items():
            require(finite_tensor(torch, tensor) and tensor.shape == live_state[key].shape
                    and tensor.dtype == live_state[key].dtype and torch.equal(tensor, live_state[key].detach().cpu()),
                    "Final.pt differs from actual cleanup state: " + key)
        require(file_record(checkpoint) == before, "Final.pt changed during actual load")
        result["final_checkpoint"] = before
        result["final_gaussians"] = len(trainer.model.gaussians.spatial_means)
        del saved, live_state
        gc.collect()
        result["completion_verification_seconds"] = time.monotonic()-verification_started
        require(validate_metadata(args.metadata.resolve(), args.metadata_sha256) == metadata, "C binding changed during run")
        result["source_sha256_after"] = source_bindings()
        result["complete"] = result["all_passed"] = True
        if (args.arm, args.branch) == (ARMS[-1], "resume"):
            result["matrix_completed_updates"] = sum(row["completed_updates"] for row in prior_records)+result["actual_completed_updates"]
            require(result["matrix_completed_updates"] == 5600, "Complete C matrix update count differs")
            result["matrix_complete"] = True
    except BaseException as error:
        result["error"] = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
        if trainer is not None:
            result["partial_completed_iteration_counter"] = trainer.model.num_iterations_trained
            result["partial_guard_dictionary"] = copy.deepcopy(getattr(trainer.renderer, "sh_direction_guard_statistics", None))
        raise
    finally:
        result["wall_seconds_including_setup_and_verification"] = time.monotonic()-started
        result["finished_utc"] = utc()
        try:
            result["source_sha256_after"] = source_bindings()
            require(result["source_sha256_after"] == metadata["source_sha256"], "C source changed at final receipt")
        except BaseException as error:
            result["postflight_error"] = {"type": type(error).__name__, "message": str(error)}
            result["complete"] = result["all_passed"] = False
        write(expected_out / "result.json", result)
        if Framework is not None:
            Framework.teardown()
        if dll is not None:
            dll.close()
    require(result["all_passed"], "C final receipt checks failed")
    print(json.dumps({"complete": True, "all_passed": True, "result": str(expected_out / "result.json")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--installation-sha256")
    parser.add_argument("--plan-sha256")
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--metadata-sha256")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--branch", choices=BRANCHES)
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    os.chdir(ROOT)
    require(Path(sys.executable).resolve() == PYTHON.resolve(), "Fixed C Python required")
    if args.action == "prepare":
        prepare(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
