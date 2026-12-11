"""Reproduce the attempt 03/04 scalar onset and CPU state audit from archived evidence."""
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
LOCAL = ROOT / "output/pourhotwater_sfm_dtg/failed_attempt_04_state_17622"
sys.path.insert(0, str(ROOT.parent / "DTG/.runtime/packages"))
sys.path.insert(0, str(ROOT / "deployment"))
import torch
from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader
from audit_dtg_finite_checkpoint import NAMES, collect


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def scalar(value):
    return value if math.isfinite(value) else str(value)


def scalar_report(folder, filename):
    pid = read(folder / "launch.json")["pid"]
    assert f".{pid}." in filename
    raw = gzip.decompress((folder / "tensorboard.tfevents.gz").read_bytes())
    tags = defaultdict(list)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / filename
        path.write_bytes(raw)
        for event in LegacyEventFileLoader(str(path)).Load():
            for value in event.summary.value:
                if value.HasField("simple_value"):
                    tags[value.tag].append((event.step, value.simple_value))
    report = {}
    for tag, data in sorted(tags.items()):
        interval = 50 if tag.startswith(("time/", "cuda/")) else 1
        steps = [step for step, _ in data]
        assert steps == list(range(steps[0], steps[-1] + 1, interval))
        bad = [step for step, value in data if not math.isfinite(value)]
        report[tag] = dict(start=steps[0], end=steps[-1], interval=interval, samples=len(data),
                           first_nonfinite=bad[0] if bad else None, nonfinite_count=len(bad))
    onset = min((v["first_nonfinite"] for v in report.values() if v["first_nonfinite"]), default=None)
    focus = [onset-2, onset-1, onset, onset+1] if onset else [report["loss/total"]["end"]]
    window = {step: {tag: scalar(dict(values)[step]) for tag, values in tags.items()
                     if report[tag]["interval"] == 1} for step in focus}
    return dict(pid=pid, event_file=filename, uncompressed_sha256=hashlib.sha256(raw).hexdigest(),
                uncompressed_bytes=len(raw), per_tag=report, first_recorded_nonfinite=onset, window=window)


def audit():
    a3 = HERE.parent / "attempt_03"
    s3 = scalar_report(a3, "events.out.tfevents.1796065713.DESKTOP-RO1T2E4.34560.0")
    s4 = scalar_report(HERE, "events.out.tfevents.1796071748.DESKTOP-RO1T2E4.22844.0")
    detail = read(HERE / "nonfinite_17622_backward.json")
    path = LOCAL / "nonfinite_17622_backward.pth"
    signature = sha(path)
    assert signature == "21ca12a627f6da316bd9e4acf9cd8a3e3066f00ea8c978520a832cb25f1ac521"
    pack = torch.load(path, weights_only=False, map_location="cpu")
    assert pack["detail"] == detail
    rows = {}
    for name, field in zip(NAMES, pack["native"], strict=True):
        collect(field, name, rows)
    invalid = detail["invalid"]
    geometric_rows = {}
    for key in ("xyz/0", "scaling/0", "rotation/0"):
        item = invalid[key]
        flat = item["first_flat_indices"]
        assert len(flat) == item["bad_elements"]
        geometric_rows[key] = sorted({ix // item["shape"][1] for ix in flat})
    assert list(geometric_rows.values()) == [[167478]] * 3
    receipt = read(HERE / "exit.json")
    logs = {}
    for name in ("stdout.log", "stderr.log", "resources.jsonl"):
        raw = gzip.decompress((HERE / (name+".gz")).read_bytes())
        digest = hashlib.sha256(raw).hexdigest()
        if name.endswith(".log"):
            assert receipt[name.split(".")[0]+"_sha256"] == digest
        logs[name] = dict(bytes=len(raw), sha256=digest)
    times = {f"attempt_{n:02d}": read(HERE.parent / f"attempt_{n:02d}/exit.json")["seconds"]
             for n in range(1, 5)}
    probe = read(HERE / "finite_probe_runtime.json")
    assert probe["last_step"] == detail["iteration"] == s4["per_tag"]["loss/total"]["end"]
    evidence = dict(iteration=detail["iteration"], forward_components=detail["components"],
                    backward_nan_elements=sum(v["nan"] for v in invalid.values()),
                    backward_invalid_tensors=len(invalid),
                    backward_infinities=sum(v["negative_infinity"]+v["positive_infinity"] for v in invalid.values()),
                    gaussian_counts=len(pack["native"][1]), zero_based_invalid_rows=geometric_rows,
                    xyz_pre_adam=pack["native"][1][167478].detach().tolist(),
                    cpu_native_state=dict(tensors=len(rows), elements=sum(math.prod(v["shape"]) for v in rows.values()),
                                          nonfinite=sum(v["nonfinite"] for v in rows.values())),
                    local_copy=dict(path=str(path), bytes=path.stat().st_size, sha256=signature),
                    compressed_logs_unpacked=logs, elapsed_seconds_by_attempt=times,
                    elapsed_four_attempts_process_seconds=sum(times.values()), tensorboard=s4)
    save(a3 / "tensorboard_onset.json", s3)
    save(HERE / "evidence.json", evidence)


if __name__ == "__main__":
    audit()
