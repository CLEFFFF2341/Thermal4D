"""Check the archived fifth run on CPU, comparing gradient coverage with the fourth."""
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "attempt_04"
sys.path.insert(0, str(PREVIOUS))
from audit import ROOT, NAMES, collect, read, save, scalar_report, sha, torch


def audit():
    step = 17680
    event = scalar_report(HERE, "events.out.tfevents.1796072292.DESKTOP-RO1T2E4.38264.0")
    launch = read(HERE / "launch.json")
    timing = read(HERE / "exit.json")
    probe = read(HERE / "finite_probe_runtime.json")
    detail = read(HERE / "nonfinite_17680_backward.json")
    previous = read(PREVIOUS / "nonfinite_17622_backward.json")["invalid"]
    path = ROOT / "output/pourhotwater_sfm_dtg/failed_attempt_05_state_17680/nonfinite_17680_backward.pth"
    signature = sha(path)
    assert signature == "92011a4e1e672942971e5cf8ece90f7cacebacd604fd91bc0e2b169c810d6507"
    pack = torch.load(path, weights_only=False, map_location="cpu")
    assert pack["detail"] == detail
    assert detail["stage"] == "backward" and step == detail["iteration"] == probe["last_step"]
    assert event["first_recorded_nonfinite"] is None and event["per_tag"]["loss/total"]["end"] == step
    rows = {}
    for name, field in zip(NAMES, pack["native"], strict=True):
        collect(field, name, rows)
    invalid = detail["invalid"]
    xyz = invalid["xyz/0"]
    assert xyz["bad_elements"] == len(xyz["first_flat_indices"])
    bad_xyz_rows = sorted({ix // xyz["shape"][1] for ix in xyz["first_flat_indices"]})
    assert bad_xyz_rows == [170630]
    logs = {}
    for name in ("stdout.log", "stderr.log", "resources.jsonl", "knn.jsonl"):
        raw = gzip.decompress((HERE / (name+".gz")).read_bytes())
        digest = hashlib.sha256(raw).hexdigest()
        logs[name] = dict(bytes=len(raw), sha256=digest)
        if name.endswith(".log"):
            assert timing[name.split(".")[0]+"_sha256"] == digest
        else:
            logs[name]["records"] = [json.loads(line) for line in raw.splitlines()]
    receipt_times = {f"attempt_{n:02d}": read(HERE.parent / f"attempt_{n:02d}/exit.json")["seconds"]
                     for n in range(1, 6)}
    source = launch["raster_adjoint"]
    evidence = dict(
        iteration=step, routing_stage=detail["routing_stage"], frames=detail["frame_no_list"],
        raster_adjoint=dict(path=source, sha256=launch["sources"][source]), probe=probe,
        forward_components=detail["components"], tensorboard=event,
        backward_invalid_tensors=len(invalid), backward_nan_elements=sum(v["nan"] for v in invalid.values()),
        backward_infinities=sum(v["positive_infinity"]+v["negative_infinity"] for v in invalid.values()),
        affected_tensor_names=sorted(invalid), present_only_in_attempt_04=sorted(previous.keys()-invalid.keys()),
        present_only_in_attempt_05=sorted(invalid.keys()-previous.keys()),
        gaussian_count=len(pack["native"][1]), zero_based_invalid_xyz_rows=bad_xyz_rows,
        xyz_pre_adam=pack["native"][1][bad_xyz_rows[0]].detach().tolist(),
        native_and_optimizer=dict(tensors=len(rows), elements=sum(math.prod(r["shape"]) for r in rows.values()),
                                  nonfinite=sum(r["nonfinite"] for r in rows.values())),
        elapsed_seconds_by_attempt=receipt_times, total_process_seconds_through_05=sum(receipt_times.values()),
        compressed_logs_unpacked=logs, local_dump=dict(path=str(path), bytes=path.stat().st_size, sha256=signature))
    save(HERE / "evidence.json", evidence)


if __name__ == "__main__":
    audit()
