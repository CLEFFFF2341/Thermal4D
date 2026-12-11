"""CPU diagnostic: exact cKDTree candidates with Open3D ordering for ambiguous rows."""
import argparse
from contextlib import ExitStack
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy.spatial import cKDTree

from knn_isolated import WHEEL


def scipy_candidates(points, count):
    xyz = np.ascontiguousarray(points, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all() or count < 1:
        raise ValueError("Expected a nonempty finite N by 3 point cloud and a positive neighbor count")
    width = min(count, len(xyz) - 1)
    # Include the point itself and the first excluded candidate, when available.
    k = min(len(xyz), width + 2)
    tree = cKDTree(xyz)
    indices = np.empty((len(xyz), width), dtype=np.int32)
    squares = np.empty_like(indices, dtype=np.float64)
    scipy_squared = np.empty_like(squares)
    ambiguous = np.empty(len(xyz), dtype=bool)
    exact_tie = np.empty_like(ambiguous)
    boundary_tie = np.zeros_like(ambiguous)
    for start in range(0, len(xyz), 8192):
        batch = slice(start, min(start + 8192, len(xyz)))
        distances, ids = tree.query(xyz[batch], k=list(range(1, k + 1)), p=2, eps=0.0, workers=1)
        delta = xyz[batch, None, :] - xyz[ids]
        squared = delta[:, :, 0] ** 2 + delta[:, :, 1] ** 2 + delta[:, :, 2] ** 2
        left = squared[:, :-1]
        right = squared[:, 1:]
        # A small conservative margin also routes near ties and reversed squared order to Open3D.
        ambiguous[batch] = ((right - left) <= 16 * np.spacing(np.maximum(left, right))).any(axis=1)
        exact_tie[batch] = (distances[:, 1:] == distances[:, :-1]).any(axis=1)
        if k == width + 2:
            boundary_tie[batch] = distances[:, width] == distances[:, width + 1]
        keep = slice(1, width + 1)
        indices[batch] = ids[:, keep]
        squares[batch] = squared[:, keep]
        scipy_squared[batch] = distances[:, keep] ** 2
    return squares, indices, scipy_squared, ambiguous, exact_tie, boundary_tie


def native_rows(points, rows, count, wheel):
    # Keep the full native tree and input ordering even when querying a subset of rows.
    with ExitStack() as dlls:
        for path in (Path(sys.prefix) / "Library/bin", wheel):
            dlls.enter_context(os.add_dll_directory(str(path)))
        extension, = (wheel / "cpu").glob("pybind*.pyd")
        spec = importlib.util.spec_from_file_location("open3d.cpu.pybind", extension)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        xyz = np.ascontiguousarray(points, dtype=np.float64)
        cloud = module.geometry.PointCloud()
        cloud.points = module.utility.Vector3dVector(xyz)
        tree = module.geometry.KDTreeFlann(cloud)
        width = min(count, len(xyz) - 1)
        ids = np.empty((len(rows), width), dtype=np.int32)
        squares = np.empty_like(ids, dtype=np.float64)
        for dest, row in enumerate(rows):
            found, native_ids, native_squares = tree.search_knn_vector_3d(xyz[row], count + 1)
            if found != width + 1:
                raise RuntimeError(f"Open3D found {found} neighbors for row {row}")
            # Scalar reads keep the training crash's IntVector buffer conversion out of this path.
            for col in range(width):
                ids[dest, col] = native_ids[col + 1]
                squares[dest, col] = native_squares[col + 1]
        return squares, ids


def isolated_rows(points, mask, count, wheel):
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        np.save(folder / "points.npy", points, allow_pickle=False)
        np.save(folder / "rows.npy", np.flatnonzero(mask), allow_pickle=False)
        command = [sys.executable, "-X", "utf8", "-B", str(Path(__file__).resolve()),
                   "--worker", str(folder), str(count), str(wheel)]
        env = dict(os.environ, PYTHONFAULTHANDLER="1", CUDA_VISIBLE_DEVICES="")
        subprocess.run(command, check=True, env=env, stdin=subprocess.DEVNULL,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        with np.load(folder / "result.npz", allow_pickle=False) as result:
            return result["distances"], result["indices"]


def resolve_ambiguous(points, count, squares, indices, mask, wheel=WHEEL):
    if mask.any():
        native_squares, native_ids = isolated_rows(points, mask, count, wheel)
        squares[mask] = native_squares
        indices[mask] = native_ids
    return squares, indices


def query_neighbors(o3d, points, count):
    """Experimental drop-in for CPU verification against the full isolated Open3D query."""
    wheel = WHEEL
    if o3d is not None:
        origin = Path(o3d.__file__).resolve()
        wheel = origin.parents[1] if origin.suffix == ".pyd" else origin.parent
    squares, ids, _, mask, _, _ = scipy_candidates(points, count)
    return resolve_ambiguous(points, count, squares, ids, mask, wheel)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--worker", required=True, nargs=3, metavar=("FOLDER", "K", "WHEEL"))
    folder, count, wheel = cli.parse_args().worker
    folder = Path(folder)
    distances, indices = native_rows(np.load(folder / "points.npy", allow_pickle=False),
                                    np.load(folder / "rows.npy", allow_pickle=False),
                                    int(count), Path(wheel))
    np.savez(folder / "result.npz", distances=distances, indices=indices)
