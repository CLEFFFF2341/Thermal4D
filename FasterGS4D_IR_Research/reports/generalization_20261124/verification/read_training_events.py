"""Locate measured DTG scalar failures in checkable, fixed prefixes of native TensorBoard logs."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT.parent / "DTG/.runtime/packages"))
from tensorboard.compat.proto.event_pb2 import Event


def trace(path, cutoff):
    series = defaultdict(dict)
    prefix = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        full_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        while len(header := stream.read(12)) == 12:
            length = struct.unpack("<Q", header[:8])[0]
            raw, crc = stream.read(length), stream.read(4)
            if len(raw) != length or len(crc) != 4:
                break
            event = Event.FromString(raw)
            if event.step > cutoff:
                break
            for item in event.summary.value:
                if item.HasField("simple_value"):
                    series[item.tag][event.step] = float(item.simple_value)
            prefix.update(header + raw + crc)
            size += len(header) + length + len(crc)
    return series, dict(name=path.name, full_event_sha256=full_sha,
                        read_bytes=size, prefix_sha256=prefix.hexdigest(),
                        first_step=min(series["loss/total"]), last_step=max(series["loss/total"]))


def inspect(paths, cutoff):
    results = []
    for path in paths:
        tags, run = trace(path, cutoff)
        first = {}
        for name, vals in tags.items():
            first[name] = next((step for step, v in vals.items() if not math.isfinite(v)), None)
        run["first_nonfinite_by_tag"] = first
        first_failure = min((n for n in first.values() if n is not None), default=None)
        if first_failure is not None:
            rows = {}
            for step in range(first_failure - 8, first_failure + 5):
                rows[step] = {name:(v if math.isfinite(v) else str(v))
                              for name, entries in tags.items() if (v := entries.get(step)) is not None}
            run["window_by_global_step"] = rows
        results.append(run)
    return dict(scalar_cutoff=cutoff, train_source_sha256=hashlib.sha256(
                (ROOT.parent / "DTG/train.py").read_bytes()).hexdigest(), event_files=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("events", type=Path, nargs="+")
    parser.add_argument("--through", type=int, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(inspect(args.events, args.through), indent=2, allow_nan=False)+"\n",
                           encoding="utf8")
