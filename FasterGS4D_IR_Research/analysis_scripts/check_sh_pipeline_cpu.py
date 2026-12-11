"""Small CPU-only supervisor simulation; no real run/prepare/receipt imports."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1] / "deployment/pipeline_sh.py"
    bound = (source, Path(__file__).resolve())
    before = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in bound}
    if args.out:
        args.out = args.out.resolve()
        if args.out.exists() or args.out.parent != source.parents[1] / "reports":
            raise ValueError("Fresh direct reports output required")
        args.out.mkdir()
    spec = importlib.util.spec_from_file_location("pipeline_sh_cpu_simulation", source)
    p = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p)
    checks = []
    def check(name, ok):
        checks.append({"name": name, "passed": bool(ok)})
        if not ok:
            raise AssertionError(name)
    def rejects(fn):
        try:
            fn()
        except ValueError:
            return True
        return False
    with tempfile.TemporaryDirectory(prefix="sh_pipeline_cpu_") as directory:
        root = Path(directory).resolve()
        p.ROOT, p.PYTHON = root, Path(sys.executable).resolve()
        (root / "reports").mkdir()
        prepare = types.SimpleNamespace(ARMS=p.ARMS, validate_launch=lambda name: {"name": name, "synthetic": True})
        reports = root / "reports"
        def write(path, value):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value), encoding="utf-8")
        def success(report, name, action, binding=None):
            data = p.read(report / (action+"_process.json"))
            if data["actual_exit_code"] != 0:
                raise ValueError("Simulated failed actual process")
            return data
        def eval_write(name, process):
            value = {"process_sha256": p.sha(process)}
            write(reports / name / "evaluation_receipt.json", value)
            return value
        def eval_verify(name, binding=None):
            return p.read(reports / name / "evaluation_receipt.json")
        def eval_inputs(name, binding=None):
            return p.read(reports / name / "run.json"), {}, {}, binding
        receipts = types.SimpleNamespace(verify_success=success, write_evaluation_receipt=eval_write,
                                        verify_evaluation=eval_verify, evaluation_inputs=eval_inputs)
        class SimulatedQueue(p.Queue):
            def __init__(self, seed, out, fail=None):
                out.mkdir()
                super().__init__(seed, out, prepare, receipts)
                self.events, self.fail = [], fail
            def git(self, *args, **kwargs):
                return types.SimpleNamespace(returncode=0, stdout="synthetic-commit" if args[0] == "rev-parse" else "", stderr="")
            def commit(self, name, message):
                self.events.append((name, "commit"))
            def run_process(self, name, stage, command, extra=None):
                self.events.append((name, stage))
                report = reports / name
                report.mkdir(exist_ok=True)
                process = report / (stage+"_process.json")
                code = 7 if (name, stage) == self.fail else 0
                write(process, {"actual_exit_code": code, "command": command})
                if code:
                    (report / "partial_output.txt").write_text("preserve", encoding="utf-8")
                    raise ValueError("simulated child failure")
                if stage == "train":
                    info = {"name": name, "iterations": 30000}
                    write(report / "run.json", info)
                    write(report / "training_run.json", info)
                elif stage == "render":
                    info = p.read(report / "run.json")
                    evaluation = report / "evaluation"
                    info.update(rendered_views=92, evaluation_path=str(evaluation))
                    for kind in ("renders", "gt", "thermal"):
                        (evaluation / kind).mkdir(parents=True)
                        for index in range(92):
                            (evaluation / kind / f"{index:03d}.png").write_bytes(b"synthetic-byte-fixture")
                    write(report / "run.json", info)
                    write(report / "render_receipt.json", {"complete": True, "views": 92})
                elif stage == "evaluate":
                    check("evaluation_flags_"+name, command[-4:] == ["--device", "cuda", "--threads", "4"])
                    write(report / "metrics.json", {"must_not_read": True})
                    write(report / "metrics_per_view.json", {"must_not_read": True})
                return {}, process
            def archive(self, name, stage):
                self.events.append((name, stage))
                write(reports / name / "git_lfs_checkpoint.json", {"synthetic": True})
        original_read = p.read
        def no_metrics(path):
            if Path(path).name in ("metrics.json", "metrics_per_view.json"):
                raise AssertionError("Queue read quality JSON")
            return original_read(path)
        p.read = no_metrics
        good = SimulatedQueue(0, reports / "success_queue")
        good.execute()
        check("seven_arms_fixed_order_no_quality", [n for n, s in good.events if s == "train"] == good.names
              and good.state["all_seven_process_sequences_complete"] and len(good.state["completed_arms"]) == 7
              and not good.state["quality_values_read"] and not good.state["seed1_prior_decision_verified_by_frozen_preparer"]
              and "this seed's new matrix" in good.state["quality_read_scope"] and (good.out / "queue_receipt.json").is_file())
        check("per_arm_training_and_evaluation_commits", sum(stage == "commit" for _, stage in good.events) == 15)
        bad = SimulatedQueue(1, reports / "failed_queue", fail=("val_sh_raw_bridge_ir_s1", "train"))
        check("failure_stops_before_later_arms", rejects(bad.execute)
              and [n for n, s in bad.events if s == "train"] == bad.names[:3]
              and bad.state["seed1_prior_decision_verified_by_frozen_preparer"]
              and (reports / bad.names[2] / "partial_output.txt").read_text() == "preserve"
              and not (bad.out / "queue_receipt.json").exists())

        # Exercise real CPU subprocess accounting and gzip handling separately.
        actual_out = reports / "actual_cpu_children"
        actual_out.mkdir()
        actual = p.Queue(0, actual_out, prepare, receipts)
        name = "synthetic_process_only"
        actual.state["bindings"][name] = {"name": name}
        actual.source_snapshot = lambda _: {"synthetic_source": "constant"}
        command = [sys.executable, "-B", "-u", "-c", "import sys; print('stdout evidence'); print('stderr evidence',file=sys.stderr)"]
        record, process_path = actual.run_process(name, "cpu_success", command)
        check("actual_exit0_and_both_full_logs", record["actual_exit_code"] == 0
              and gzip.open(record["log"]["stdout_path"], "rt").read().strip() == "stdout evidence"
              and gzip.open(record["log"]["stderr_path"], "rt").read().strip() == "stderr evidence")
        command = [sys.executable, "-B", "-u", "-c", "import sys; print('failure preserved'); sys.exit(7)"]
        check("actual_exit7_preserved", rejects(lambda: actual.run_process(name, "cpu_failure", command)))
        failed_path = actual_out / (name+"_cpu_failure_process.json")
        failed = p.read(failed_path)
        check("failed_receipt_and_no_retry_overwrite", failed["actual_exit_code"] == 7
              and rejects(lambda: actual.run_process(name, "cpu_failure", command)))
        sequence = iter(({"version": 1}, {"version": 2}))
        actual.source_snapshot = lambda _: next(sequence)
        command = [sys.executable, "-B", "-u", "-c", "print('source drift fixture')"]
        check("exit0_source_drift_is_failure", rejects(lambda: actual.run_process(name, "source_drift", command))
              and p.read(actual_out / (name+"_source_drift_process.json"))["actual_exit_code"] == 0)
        output = root / "output/FasterGS4D/resume_fixture_one/checkpoints"
        output.mkdir(parents=True)
        check("partial_output_does_not_cold_retry", rejects(lambda: p.choose_resume("resume_fixture")))
        for step in (5000, 10000):
            (output / f"recovery_{step:08d}.resume").write_bytes(b"atomic-filename-only-not-a-real-recovery")
        (output / "recovery_00015000.resume.tmp").write_bytes(b"incomplete")
        check("highest_atomic_filename_only", p.choose_resume("resume_fixture").name == "recovery_00010000.resume")
        check("no_training_runtime_import", "torch" not in sys.modules and "Framework" not in sys.modules)
    after = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in bound}
    if before != after:
        raise AssertionError("Synthetic check source changed")
    result = {"schema": "sh_pipeline.cpu_simulation.v1", "complete": True,
              "all_passed": all(row["passed"] for row in checks), "checks": checks,
              "real_gpu_or_training_processes": 0, "actual_cpu_child_processes": 3, "pipeline_sha256": p.sha(source),
              "source_sha256_before": before, "source_sha256_after": after}
    if args.out:
        (args.out / "result.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
