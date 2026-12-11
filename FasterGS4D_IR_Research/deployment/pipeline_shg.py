"""Serial seven-arm SHG queue; actual processes and verified artifacts only.

States: starting -> running -> complete, or failed/supervisor_interrupted.
Every failed exit or integrity check stops this invocation, preserving logs and
partial outputs. Existing failed process/canonical-entry slots are never
overwritten: an operator must explicitly preserve and resolve them first.
A later fresh queue may pass the highest atomic recovery from the arm's unique
output directory to run_shg, which verifies the full state. There is no fallback
recovery, automatic fresh retry, metric reading, or quality decision here.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT.parent / "FasterGS4D_IR/.conda/nerficg/python.exe"
ENTRY = ROOT / "deployment/run_shg.py"
EVALUATOR = ROOT / "deployment/evaluate.py"
ARMS = ("native_ir", "raw_bridge_rgb", "raw_bridge_ir", "raw_bridge_wrongtime",
        "conditional_rgb", "conditional_ir", "conditional_wrongtime")


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def utc():
    return datetime.now(timezone.utc).isoformat()


def choose_resume(name):
    """Select only an atomic checkpoint filename; entry verifies its contents.

    Multiple cold-start trajectories are ambiguous. A partial output directory
    without a completed atomic recovery blocks, rather than triggering a new
    initialization. A rejected selected recovery never falls back to an older one.
    """
    directories = sorted((ROOT / "output/FasterGS4D").glob(name+"_*"))
    require(len(directories) <= 1, "Multiple output trajectories require explicit inspection: "+name)
    if not directories:
        return None
    candidates = []
    for path in (directories[0] / "checkpoints").glob("recovery_*.resume"):
        match = re.fullmatch(r"recovery_(\d{8})\.resume", path.name)
        if match and 0 < int(match[1]) <= 30000 and path.is_file() and path.stat().st_size > 0:
            candidates.append((int(match[1]), path.resolve()))
    require(candidates, "Existing output has no atomic full recovery; fresh retry is forbidden: "+name)
    return max(candidates, key=lambda row: row[0])[1]


def png_bindings(evaluation):
    """Read only bytes/file sets, never pixels or metric values."""
    evaluation = Path(evaluation).resolve()
    require(evaluation.is_relative_to(ROOT), "Evaluation directory lies outside checkout")
    sets, result = [], {}
    for kind in ("renders", "gt", "thermal"):
        folder = evaluation / kind
        files = sorted(folder.glob("*.png"))
        require(len(files) == 92 and all(p.is_file() for p in files), "Expected exactly 92 PNG files: "+str(folder))
        sets.append([p.name for p in files])
        result[kind] = {str(p.resolve()): sha(p) for p in files}
    require(sets[0] == sets[1] == sets[2], "Render/GT/thermal filename sets differ")
    return result


def evaluation_command(name, evaluation):
    return [str(PYTHON), "-B", "-u", "deployment/evaluate.py", "--renders", str(evaluation / "renders"),
            "--gt", str(evaluation / "gt"), "--thermal", str(evaluation / "thermal"),
            "--out", str(ROOT / "reports" / name / "metrics.json"), "--device", "cuda", "--threads", "4"]


class Queue:
    def __init__(self, seed, out, prepare, receipts):
        self.seed, self.out, self.prepare, self.receipts = seed, out, prepare, receipts
        self.names = [f"val_shg_{arm}_s{seed}" for arm in ARMS]
        self.environment = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
                                OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
        self.state = {"schema": "shg_training.pipeline.v1", "pid": os.getpid(), "seed": seed,
                      "names": self.names, "state": "starting", "started_utc": utc(), "child_pid": None,
                      "stages": [], "completed_arms": [], "bindings": {}, "quality_values_read": False,
                      "quality_read_scope": "No metrics from this seed's new matrix are read; seed1 admission delegates verification of the saved seed0 decision to the frozen preparer",
                      "seed1_prior_decision_verified_by_frozen_preparer": seed == 1,
                      "quality_decision_made": False, "all_seven_process_sequences_complete": False}

    def save(self):
        path = self.out / "status.json"
        temporary = self.out / "status.json.tmp"
        temporary.write_text(json.dumps(self.state, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
        os.replace(temporary, path)

    def git(self, *args, check=True):
        process = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        if check and process.returncode:
            raise RuntimeError(f"git {args!r} exited {process.returncode}: {process.stderr}")
        return process

    def commit(self, name, message):
        prefixes = [self.out.relative_to(ROOT).as_posix(), "reports/"+name, "artifacts/"+name]
        staged = self.git("diff", "--cached", "--name-only").stdout.splitlines()
        require(all(any(path == prefix or path.startswith(prefix+"/") for prefix in prefixes) for path in staged),
                "Unrelated staged work cannot enter this experiment commit")
        self.git("add", prefixes[0], prefixes[1])
        self.git("-c", "core.whitespace=cr-at-eol", "diff", "--cached", "--check")
        changed = self.git("diff", "--cached", "--quiet", check=False).returncode
        require(changed in (0, 1), "Cannot inspect staged experiment files")
        if changed:
            process = self.git("commit", "-m", message)
            print(process.stdout.strip(), flush=True)

    def source_snapshot(self, name):
        binding = self.prepare.validate_launch(name)
        require(binding == self.state["bindings"][name], "Frozen launch binding changed: "+name)
        files = [Path(__file__).resolve(), ENTRY, EVALUATOR, ROOT / "deployment/archive_checkpoint.py",
                 ROOT / "deployment/prepare_shg_training.py", ROOT / "deployment/shg_run_receipts.py",
                 ROOT / "deployment/shg_entry_checks.py"]
        return {"sh_launch_binding": binding, "source_sha256": {str(p): sha(p) for p in files}}

    def entry_result(self, name, action, pid):
        report = ROOT / "reports" / name
        canonical = report / (action+"_entry_result.json")
        require(canonical.is_file(), "Child exited without canonical entry evidence")
        data = read(canonical)
        require(data["name"] == name and data["action"] == action and data["pid"] == pid,
                "Canonical entry does not belong to this actual child")
        digest = sha(canonical)
        matches = [p.resolve() for p in (report / "entry_results").glob(action+"_*.json") if sha(p) == digest]
        require(len(matches) == 1, "Entry result does not have one immutable original")
        return {"entry_result_path": str(matches[0]), "entry_result_sha256": digest}

    def run_process(self, name, stage, command, extra=None):
        report = ROOT / "reports" / name
        report.mkdir(exist_ok=True)
        receipt = report / (stage+"_process.json") if stage in ("train", "render", "evaluate") else self.out / (name+"_"+stage+"_process.json")
        require(not receipt.exists(), "Existing process slot cannot be overwritten: "+str(receipt))
        if stage in ("train", "render"):
            require(not (report / (stage+"_entry_result.json")).exists(), "Preserve previous canonical entry before retry")
        before = self.source_snapshot(name)
        raw_dir = ROOT / "logs" / self.out.name
        raw_dir.mkdir(parents=True, exist_ok=True)
        raw_paths = {kind: raw_dir / f"{name}_{stage}.{kind}.log" for kind in ("stdout", "stderr")}
        compressed = {kind: self.out / f"{name}_{stage}.{kind}.log.gz" for kind in raw_paths}
        require(not any(p.exists() for p in [*raw_paths.values(), *compressed.values()]), "Previous stage logs require preservation")
        record = {"schema": "actual_process.v1", "name": name, "action": stage, "command": command,
                  "cwd": str(ROOT), "started_utc": utc(), "finished_utc": None, "pid": None,
                  "actual_exit_code": None, "source_binding_before": before, "source_binding_after": None,
                  "sh_launch_binding": self.state["bindings"][name], **(extra or {})}
        start = time.monotonic()
        process, problem = None, None
        try:
            with raw_paths["stdout"].open("xb") as stdout, raw_paths["stderr"].open("xb") as stderr:
                process = subprocess.Popen(command, cwd=ROOT, env=self.environment, stdout=stdout, stderr=stderr)
                record["pid"] = process.pid
                self.state.update(state="running", experiment=name, stage=stage, child_pid=process.pid)
                self.save()
                print(f"{name} {stage} pid={process.pid}", flush=True)
                record["actual_exit_code"] = process.wait()
                record["finished_utc"] = utc()
        except BaseException as error:
            problem = error
            record["supervisor_error"] = traceback.format_exc()
            if process is not None:
                record["actual_exit_code"] = process.poll()
                if record["actual_exit_code"] is not None:
                    record["finished_utc"] = utc()
        finally:
            record["seconds"] = time.monotonic()-start
            record["child_still_running"] = process is not None and record["actual_exit_code"] is None
            record["log"] = {"encoding": "gzip", "snapshot_incomplete": record["child_still_running"]}
            for kind, source in raw_paths.items():
                if source.exists():
                    with source.open("rb") as stream, gzip.open(compressed[kind], "xb") as target:
                        shutil.copyfileobj(stream, target)
                    record["log"].update({kind+"_path": str(compressed[kind]), kind+"_sha256": sha(compressed[kind]),
                                           kind+"_uncompressed_path": str(source), kind+"_uncompressed_sha256": sha(source)})
            try:
                record["source_binding_after"] = self.source_snapshot(name)
                require(before == record["source_binding_after"], "Source/binding changed during actual stage")
                if stage in ("train", "render"):
                    canonical = report / (stage+"_entry_result.json")
                    if canonical.is_file():
                        # Failed entries also have immutable evidence, when they
                        # reached the entry's finally block. Never infer success.
                        record.update(self.entry_result(name, stage, record["pid"]))
                    elif record["actual_exit_code"] == 0:
                        raise ValueError("Child exited zero without canonical entry evidence")
                    else:
                        record["entry_result_missing"] = True
                if stage == "evaluate" and record["actual_exit_code"] == 0:
                    evaluation = Path(read(report / "run.json")["evaluation_path"])
                    record["evaluation_input_sha256_after"] = png_bindings(evaluation)
                    require(record["evaluation_input_sha256_after"] == record["evaluation_input_sha256"], "Evaluation PNG inputs changed")
                    record["output_sha256"] = {str(p): sha(p) for p in (report / "metrics.json", report / "metrics_per_view.json")}
            except BaseException as error:
                record["postprocess_error"] = traceback.format_exc()
                if problem is None:
                    problem = error
            write_new(receipt, record)
            self.state["stages"].append({"name": name, "stage": stage, "actual_exit_code": record["actual_exit_code"],
                                         "process_path": str(receipt), "process_sha256": sha(receipt)})
            self.state["child_pid"] = record["pid"] if record["child_still_running"] else None
            self.save()
        if problem is not None:
            raise problem
        require(type(record["actual_exit_code"]) is int and record["actual_exit_code"] == 0,
                f"{name}/{stage} actual process failed: {record['actual_exit_code']}")
        return record, receipt

    def archive(self, name, stage):
        self.run_process(name, stage, [str(PYTHON), "-B", "-u", "deployment/archive_checkpoint.py", name])
        report = ROOT / "reports" / name
        info, archive = read(report / "run.json"), read(report / "git_lfs_checkpoint.json")
        destination = ROOT / "artifacts" / name / "final.pt"
        require((ROOT / archive["path"]).resolve() == destination and archive["sha256"] == info["checkpoint"]["sha256"]
                and archive["bytes"] == destination.stat().st_size == info["checkpoint"]["bytes"]
                and sha(destination) == archive["sha256"], "Archived final bytes differ")
        pointer = self.git("show", ":"+destination.relative_to(ROOT).as_posix()).stdout
        expected = "version https://git-lfs.github.com/spec/v1\noid sha256:"+archive["sha256"]+"\nsize "+str(archive["bytes"])+"\n"
        require(pointer.replace("\r\n", "\n") == expected, "Staged final is not the expected Git LFS pointer")
        git_dir = Path(self.git("rev-parse", "--git-common-dir").stdout.strip())
        if not git_dir.is_absolute():
            git_dir = ROOT / git_dir
        oid = archive["sha256"]
        obj = git_dir / "lfs/objects" / oid[:2] / oid[2:4] / oid
        require(obj.is_file() and obj.stat().st_size == archive["bytes"] and sha(obj) == oid, "Actual local Git LFS object missing or corrupt")

    def execute(self):
        require(tuple(self.prepare.ARMS) == ARMS, "Registered arm order differs")
        require(not self.git("diff", "--cached", "--name-only").stdout.strip(), "Commit staged work before queue starts")
        self.state["git_commit_at_start"] = self.git("rev-parse", "HEAD").stdout.strip()
        self.state["bindings"] = {name: self.prepare.validate_launch(name) for name in self.names}
        self.save()
        for name in self.names:
            self.state["experiment"] = name
            report = ROOT / "reports" / name
            report.mkdir(exist_ok=True)
            info_path = report / "run.json"
            if info_path.exists():
                self.receipts.verify_success(report, name, "train", binding=self.state["bindings"][name])
            else:
                require(not (report / "train_process.json").exists() and not (report / "train_entry_result.json").exists(),
                        "Prior failed training evidence must be explicitly preserved/resolved")
                resume = choose_resume(name)
                command = [str(PYTHON), "-B", "-u", "deployment/run_shg.py", "train", name]
                extra = {"resume": None}
                if resume is not None:
                    command += ["--resume", str(resume)]
                    extra["resume"] = {"path": str(resume), "sha256": sha(resume), "bytes": resume.stat().st_size,
                                       "content_validation": "run_shg entry must validate matching SHG name/config/source/policy and full state; filename selection is not proof"}
                self.run_process(name, "train", command, extra)
                self.receipts.verify_success(report, name, "train", binding=self.state["bindings"][name])
            self.archive(name, "archive_train")
            self.commit(name, f"experiment: preserve {name} verified complete training")
            info = read(info_path)
            if "rendered_views" in info:
                require(info["rendered_views"] == 92, "Existing incomplete rendering must be preserved/resolved")
                self.receipts.verify_success(report, name, "render", binding=self.state["bindings"][name])
            else:
                self.run_process(name, "render", [str(PYTHON), "-B", "-u", "deployment/run_shg.py", "render", name])
                self.receipts.verify_success(report, name, "render", binding=self.state["bindings"][name])
            info = read(info_path)
            # This checks render mode, exact 92-frame sets, GT/IR identity and
            # current PNG hashes before launching the original evaluator.
            verified_info, _, _, _ = self.receipts.evaluation_inputs(name, binding=self.state["bindings"][name])
            require(verified_info == info, "Render verification returned a different run report")
            receipt = report / "evaluation_receipt.json"
            if receipt.exists():
                self.receipts.verify_evaluation(name, binding=self.state["bindings"][name])
            else:
                require(not any((report / p).exists() for p in ("metrics.json", "metrics_per_view.json", "evaluate_process.json")),
                        "Existing partial/failed evaluation must be preserved/resolved")
                evaluation = Path(info["evaluation_path"]).resolve()
                render_receipt = report / "render_receipt.json"
                inputs = png_bindings(evaluation)
                extra = {"evaluator_sha256": sha(EVALUATOR), "evaluation_input_sha256": inputs,
                         "render_receipt_sha256": sha(render_receipt)}
                _, process_path = self.run_process(name, "evaluate", evaluation_command(name, evaluation), extra)
                require(sha(render_receipt) == extra["render_receipt_sha256"], "Render receipt changed during evaluation")
                self.receipts.write_evaluation_receipt(name, process_path)
                self.receipts.verify_evaluation(name, binding=self.state["bindings"][name])
            self.archive(name, "archive_evaluate")
            arm_receipts = {str(report / p): sha(report / p) for p in
                            ("train_process.json", "training_run.json", "render_process.json", "render_receipt.json",
                             "evaluate_process.json", "evaluation_receipt.json", "git_lfs_checkpoint.json")}
            self.state["completed_arms"].append({"name": name, "receipts_sha256": arm_receipts})
            self.save()
            self.commit(name, f"experiment: preserve {name} verified rendering and evaluation")
        require(len(self.state["completed_arms"]) == 7, "Seven-arm sequence incomplete")
        self.state.update(state="complete", finished_utc=utc(), child_pid=None, all_seven_process_sequences_complete=True)
        write_new(self.out / "queue_receipt.json", {"schema": "shg_training.queue.v1", "seed": self.seed,
                  "names": self.names, "complete": True, "quality_values_read": False, "quality_decision_made": False,
                  "quality_read_scope": self.state["quality_read_scope"],
                  "seed1_prior_decision_verified_by_frozen_preparer": self.seed == 1,
                  "bindings": self.state["bindings"], "completed_arms": self.state["completed_arms"],
                  "next_step": "Separate fixed result checker decides all 19 gates; this receipt does not grant seed1 eligibility"})
        self.save()
        self.commit(self.names[-1], f"experiment: complete SH seed{self.seed} seven-arm process queue")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=(0, 1))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    require(Path(sys.executable).resolve() == PYTHON.resolve(), "Use the registered Python interpreter")
    os.chdir(ROOT)
    out = args.out.resolve()
    require(out.parent == ROOT / "reports" and not out.exists(), "Fresh direct reports output directory required")
    import prepare_shg_training as prepare
    import shg_run_receipts as receipts
    out.mkdir()
    queue = Queue(args.seed, out, prepare, receipts)
    queue.save()
    try:
        queue.execute()
    except BaseException as error:
        queue.state.update(state="supervisor_interrupted" if queue.state.get("child_pid") else "failed",
                           error={"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()})
        queue.save()
        name = queue.state.get("experiment", queue.names[0])
        (ROOT / "reports" / name).mkdir(exist_ok=True)
        try:
            queue.commit(name, f"experiment: preserve SH seed{args.seed} interrupted or failed process evidence")
        except BaseException:
            queue.state["evidence_commit_error"] = traceback.format_exc()
            queue.save()
        raise


if __name__ == "__main__":
    main()
