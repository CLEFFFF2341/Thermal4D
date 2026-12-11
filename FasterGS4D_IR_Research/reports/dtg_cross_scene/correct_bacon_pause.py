"""Separate the documented Bacon DTG process suspension from native training wall time."""
import argparse
from decimal import Decimal
import gzip
import json
from pathlib import Path
import struct
import sys

from correct_covers_pause import atomic, encode, sha, ticks

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "output/dtg_cross_scene"
RUN = OUT / "Bacon/dtg"
REPORT = HERE / "Bacon/dtg"
EVIDENCE = REPORT / "pause_evidence"
ATTEMPT = REPORT / "attempts/001"
CERT = REPORT / "pause_timing.json"
TICKS_PER_SECOND = 10_000_000
EXIT_BASIS = "midpoint_native_suspend_resume_bounds"


def require(value, reason):
    if not value:
        raise ValueError(str(reason))


def preserve(path, data):
    if path.exists():
        require(path.read_bytes() == data, f"Changed evidence: {path}")
    else:
        atomic(path, data)
    return data


def snapshot(name, source):
    dest = EVIDENCE / name
    return json.loads(preserve(dest, source.read_bytes() if source.exists() else dest.read_bytes()))


def scalar_window():
    """Extract CRC-checked native TensorBoard records around both observed gaps."""
    sys.path.insert(0, str(ROOT.parent / "DTG/.runtime/packages"))
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.tensorflow_stub.pywrap_tensorflow import masked_crc32c

    window = EVIDENCE / "tensorboard_window.tfrecord"
    index = EVIDENCE / "source_window.json"
    events = list((RUN / "training/tensorboard").glob("events.out.tfevents.*"))
    if events:
        source, = events
        data = source.read_bytes()
    else:
        source = None
        data = window.read_bytes()
    records, scalars = [], {}
    offset = 0
    start = None
    while offset + 16 <= len(data):
        length, header_crc = struct.unpack_from("<QI", data, offset)
        end = offset + 12 + length
        require(end+4 <= len(data), "Incomplete native scalar window")
        payload = data[offset+12:end]
        event = Event.FromString(payload)
        if event.step > 14203:
            break
        if 14135 <= event.step:
            require(header_crc == masked_crc32c(data[offset:offset+8])
                    and struct.unpack_from("<I", data, end)[0] == masked_crc32c(payload), "TFRecord CRC")
            if start is None:
                start = offset
            records.append(data[offset:end+4])
            for value in event.summary.value:
                scalars[(event.step,value.tag)] = event.wall_time
        offset = end+4
    packed = preserve(window, b"".join(records))
    manifest = dict(path=source.relative_to(ROOT).as_posix(), offset=start, length=len(packed),
                    sha256=sha(packed), first_step=14135, last_step=14203) if source else json.loads(index.read_bytes())
    require(manifest["length"] == len(packed) and manifest["sha256"] == sha(packed), manifest)
    preserve(index, encode(manifest))
    return scalars


def capture():
    suspend = snapshot("suspend.json", OUT/"paused_by_user_20261203_130418.json")
    hold = snapshot("hold.json", OUT/"queue/bacon_hold_20261203.json")
    resume = snapshot("resume.json", OUT/"queue/bacon_resume_20261203.json")
    consoles = snapshot("console_resume.json", OUT/"queue/bacon_console_resume_20261203.json")
    native = snapshot("native_process.json", RUN/"attempts/001/process.json")
    proc, = (p for p in resume["processes"] if p["role"] == "train")
    stopped, = (p for p in suspend["suspended_processes"] if p["pid"] == proc["pid"])
    verified, = (p for p in suspend["verification"] if p["pid"] == proc["pid"])
    held, = (p for p in hold["processes"] if p["pid"] == proc["pid"])
    require(suspend["paused_by_user"] and not suspend["errors"] and verified["all_threads_suspended"]
            and verified["thread_count"] == held["suspended_threads"] == 27, verified)
    require(native["pid"] == proc["pid"] == 17036 and stopped["parent"] == proc["parent"]
            and stopped["command"] == proc["command"] and "Bacon" in proc["command"]
            and abs(ticks(stopped["created"])-ticks(proc["created_utc"])) < 10
            and ticks(held["created_utc"]) == ticks(proc["created_utc"]), proc)
    require(proc["ntstatus"] == 0 and proc["qpc_after"] >= proc["qpc_before"], proc)
    require(suspend["queue_status"]["active"]["gpu"]["task"] == ["Bacon","dtg","train"], "active task")
    reference = resume["pre_resume_native_log"]
    log = RUN / "attempts/001/stderr.log"
    gz = EVIDENCE / "progress_prefix.log.gz"
    if log.exists():
        with log.open("rb") as stream:
            prefix = stream.read(reference["bytes"])
    else:
        prefix = gzip.decompress(gz.read_bytes())
    require(len(prefix) == reference["bytes"] and sha(prefix) == reference["sha256"]
            and b"14130/30000" in prefix[-550:], "frozen progress prefix")
    preserve(gz, gzip.compress(prefix, mtime=0))

    scalars = scalar_window()
    last = scalars[14136,"routing/p_thermal"]
    first_after = scalars[14137,"loss/total"]
    last_tick = int(Decimal.from_float(last)*TICKS_PER_SECOND)
    begin = ticks(proc["resume_call_started_utc"])
    finish = ticks(proc["resumed_utc"])
    stop_tick = ticks(stopped["paused"])
    require(ticks(reference["last_write_utc"]) <= last_tick < stop_tick < ticks(hold["acknowledged_utc"])
            < begin <= finish < int(Decimal.from_float(first_after)*TICKS_PER_SECOND), "pause chronology")
    bounds = [(begin-stop_tick)/TICKS_PER_SECOND, (finish-last_tick)/TICKS_PER_SECOND]
    duration = (begin-stop_tick+finish-last_tick)/(2*TICKS_PER_SECOND)

    # This later KNN outlier occurred after the native process resumed.
    trace = RUN / "attempts/001/knn.jsonl"
    knn_evidence = EVIDENCE / "knn_prefix.jsonl"
    lines = (trace if trace.exists() else knn_evidence).read_bytes().splitlines(keepends=True)
    at = next(i for i,line in enumerate(lines) if json.loads(line)["points"] == 156843)
    require(0 < at < len(lines)-1, "missing adjacent KNN timings")
    preserve(knn_evidence, b"".join(lines[:at+2]))
    local = [json.loads(line) for line in lines[at-1:at+2]]
    require(all(p["pid"] == proc["pid"] and len(p["runs"]) == 1
                and p["runs"][0]["returncode"] == 0 for p in local), local)
    gap_start, gap_end = scalars[14201,"routing/p_thermal"], scalars[14202,"loss/total"]
    for c in consoles:
        joined, = (p for p in suspend["suspended_processes"] if p["pid"] == c["pid"])
        require("conhost.exe" in joined["command"] and c["paused"] == joined["paused"] and c["ntstatus"] == 0
                and gap_start < ticks(c["after_utc"])/TICKS_PER_SECOND < gap_end, "console resume chronology")
    record = dict(scene="Bacon", method="DTG", stage="train", attempt="001", native_pid=proc["pid"],
                  process_created_utc=proc["created_utc"], last_scalar_step=14136, last_scalar_tag="routing/p_thermal",
                  last_scalar_epoch_ticks=last_tick, first_post_resume_scalar_epoch_seconds=first_after,
                  native_suspend_call_finished_utc=stopped["paused"], resume_call_started_utc=proc["resume_call_started_utc"],
                  resume_call_finished_utc=proc["resumed_utc"], pause_seconds=duration, pause_seconds_bounds=bounds,
                  seconds_basis=EXIT_BASIS, later_recovery=dict(step_pair=[14201,14202],
                  gap_seconds=gap_end-gap_start, knn_points=local[1]["points"],
                  knn_seconds=local[1]["runs"][0]["seconds"],
                  adjacent_knn_seconds=[local[i]["runs"][0]["seconds"] for i in (0,2)],
                  deducted_seconds=0, reason="The KNN call includes computation and coincides with delayed console resumption. Its full measured time is retained."))
    preserve(EVIDENCE/"pause_interval.json", encode(record))
    return record


def correct():
    facts = capture()
    active_train, active_exit = REPORT/"train.json", ATTEMPT/"exit.json"
    rt = RUN/"training/runtime.json"
    raw_runtime = snapshot("raw_runtime.json", rt)
    raw_train_path, raw_exit_path = EVIDENCE/"raw_train.json", EVIDENCE/"raw_exit.json"
    raw_train = preserve(raw_train_path, (raw_train_path if raw_train_path.exists() else active_train).read_bytes())
    raw_exit = preserve(raw_exit_path, (raw_exit_path if raw_exit_path.exists() else active_exit).read_bytes())
    train, ex = json.loads(raw_train), json.loads(raw_exit)
    attempts = sorted(p.parent.name for p in (REPORT/"attempts").glob("*/launch.json"))
    require(attempts == ["001"] and train["iterations"] == 30000 and train["scene"] == "Bacon" and ex["exit"] == 0, attempts)
    require(train["runtime"] == raw_runtime and raw_runtime["resumed_run_seconds"] == 0
            and train["seconds_including_preload_and_save"] == raw_runtime["wall_seconds_including_loading"]
            == raw_runtime["current_run_seconds"], "native runtime")
    a = ex["seconds"]
    t = train["seconds_including_preload_and_save"]
    require(train["all_attempts_seconds"] == a and train["all_attempts_seconds_bounds"] == [a,a]
            and not train["all_attempts_seconds_estimated"], "attempt runtime")
    low,high = facts["pause_seconds_bounds"]
    delta = facts["pause_seconds"]
    require(0 < low <= delta <= high < min(a,t), facts)
    train["seconds_including_preload_and_save"] = t-delta
    train["seconds_including_preload_and_save_bounds"] = [t-high,t-low]
    train["runtime"]["wall_seconds_including_loading"] -= delta
    train["runtime"]["current_run_seconds"] -= delta
    train["all_attempts_seconds"] = a-delta
    train["all_attempts_seconds_bounds"] = [a-high,a-low]
    train["all_attempts_seconds_estimated"] = True
    ex.update(seconds=a-delta, seconds_bounds=[a-high,a-low], seconds_basis=EXIT_BASIS, user_pause_excluded=True)
    # The checkpoint, RNG elapsed metadata and native runtime file remain the original run evidence.
    for path,raw,corrected in ((active_exit,raw_exit,encode(ex)),(active_train,raw_train,encode(train))):
        existing = path.read_bytes()
        require(existing in (raw,corrected), f"Unexpected change: {path}")
        if existing == raw:
            require(not CERT.exists(), f"Receipt with finalized certificate became raw: {path}")
            atomic(path, corrected)
    cert = dict(**facts, raw_train_seconds=t, active_train_seconds=t-delta, raw_attempt_seconds=a,
                active_attempt_seconds=a-delta, raw_files=["raw_runtime.json","raw_train.json","raw_exit.json"],
                active_sha256={"train.json":sha(active_train.read_bytes()),"attempts/001/exit.json":sha(active_exit.read_bytes())},
                evidence_sha256={p.name:sha(p.read_bytes()) for p in sorted(EVIDENCE.iterdir()) if p.is_file()})
    preserve(CERT, encode(cert))
    return cert


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-only", action="store_true", help="Bind native observations before the final checkpoint")
    args = parser.parse_args()
    result = capture() if args.capture_only else correct()
    print(json.dumps(result, indent=2))
