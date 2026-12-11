"""Run each legacy Open3D KNN query in a fresh CPU process using the original wheel and ordering."""
import argparse
from contextlib import ExitStack
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WHEEL = ROOT.parent / "DTG/.runtime/packages/open3d"
DEPLOY = ROOT / "deployment"


def compute(points, count, wheel):
    # Load the exact CPU extension without importing Open3D's visualization, ML or CUDA packages.
    with ExitStack() as dlls:
        for path in (Path(sys.prefix) / "Library/bin", wheel):
            dlls.enter_context(os.add_dll_directory(str(path)))
        extension, = (wheel / "cpu").glob("pybind*.pyd")
        spec = importlib.util.spec_from_file_location("open3d.cpu.pybind", extension)
        native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)
        sys.path.insert(0, str(DEPLOY))
        from dtg_knn_arrays import query_neighbors as native_query
        return native_query(native, points, count)


def query_neighbors(o3d, points, count):
    """Replacement for dtg_knn_arrays.query_neighbors(o3d, points, count)."""
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all() or count < 1:
        raise ValueError(f"Expected finite 3D KNN input with positive neighbor count, got {points.shape}, k={count}")
    wheel = WHEEL
    if o3d is not None:
        origin = Path(o3d.__file__).resolve()
        wheel = origin.parents[1] if origin.suffix == ".pyd" else origin.parent
    parent = ROOT / ".runtime/pourhotwater_dtg_knn"
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as temp:
        folder = Path(temp)
        source = folder / "points.npy"
        np.save(source, points, allow_pickle=False)
        runs = []
        for attempt in range(1, 4):
            output = folder / f"neighbors_{attempt}.npz"
            start = time.monotonic()
            command = [sys.executable, "-X", "utf8", "-B", "-u", str(Path(__file__).resolve()),
                       "--worker", str(source), str(count), str(output), str(wheel)]
            result = subprocess.run(command, capture_output=True, stdin=subprocess.DEVNULL,
                                    env=dict(os.environ, PYTHONFAULTHANDLER="1", CUDA_VISIBLE_DEVICES=""),
                                    creationflags=subprocess.CREATE_NO_WINDOW)
            runs.append(dict(attempt=attempt, returncode=result.returncode, seconds=time.monotonic()-start))
            if result.returncode == 0:
                break
            print(f"Isolated Open3D attempt {attempt} exited {result.returncode} for {len(points)} points. "
                  f"{result.stderr.decode('utf8', errors='replace')[-1600:]}", file=sys.stderr, flush=True)
        else:
            evidence = parent / f"failed_{folder.name}_points.npy"
            source.replace(evidence)
            raise RuntimeError(f"Three isolated Open3D queries failed on the same input {evidence}: {runs}")

        with np.load(output, allow_pickle=False) as arrays:
            distances, indices = arrays["distances"], arrays["indices"]
        shape = (len(points), min(count, len(points)-1))
        if (indices.shape != shape or distances.shape != shape or indices.dtype != np.int32
                or distances.dtype != np.float64 or not np.isfinite(distances).all()
                or np.any(distances < 0) or np.any(indices < 0) or np.any(indices >= len(points))):
            raise ValueError("Invalid isolated Open3D output")
        if log := os.environ.get("DTG_KNN_ISOLATED_LOG"):
            with Path(log).open("a", encoding="utf8") as stream:
                stream.write(json.dumps(dict(pid=os.getpid(), points=len(points), neighbors=count, runs=runs))+"\n")
        return distances, indices


def verify(checkpoint, report):
    sys.path.insert(0, str(DEPLOY))
    with os.add_dll_directory(str(Path(sys.prefix)/"Library/bin")):
        import torch
        sys.path[:0] = [str(WHEEL.parent), str(ROOT.parent/"DTG")]
        from utils.extra_utils import o3d, o3d_knn

        state, step = torch.load(checkpoint, map_location="cpu", weights_only=False)
        xyz = state[1].detach().numpy()
        ties = np.vstack([np.zeros((3,3)), np.eye(3), -np.eye(3)])
        cases = {}
        for name, points, k in (("checkpoint", xyz, 20), ("ties", ties, 4), ("small", ties[:3], 20)):
            truth = o3d_knn(points, k)
            actual = query_neighbors(o3d, points, k)
            fields = {}
            for key, first, second in zip(("distances", "indices"), truth, actual, strict=True):
                assert first.dtype == second.dtype and first.shape == second.shape and first.tobytes()==second.tobytes()
                fields[key] = dict(shape=first.shape, dtype=str(first.dtype), sha256=hashlib.sha256(first.tobytes()).hexdigest())
            cases[name] = fields
        extension, = (WHEEL/"cpu").glob("pybind*.pyd")
        def file_sha(path):
            with path.open("rb") as stream:
                return hashlib.file_digest(stream,"sha256").hexdigest()
        data = dict(checkpoint=str(checkpoint), iteration=step, checkpoint_sha256=file_sha(checkpoint),
                    open3d_cpu_extension=str(extension), extension_sha256=file_sha(extension),
                    exact=True, cases=cases)
        report.write_text(json.dumps(data, indent=2)+"\n", encoding="utf8")
        print(json.dumps(data), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--worker", nargs=4, metavar=("INPUT", "K", "OUTPUT", "WHEEL"))
    mode.add_argument("--verify", nargs=2, metavar=("CHECKPOINT", "REPORT"))
    args = cli.parse_args()
    if args.worker:
        src, k, dest, wheel = args.worker
        dist, idx = compute(np.load(src, allow_pickle=False), int(k), Path(wheel))
        np.savez(dest, distances=dist, indices=idx)
    else:
        verify(*(Path(p).resolve() for p in args.verify))
