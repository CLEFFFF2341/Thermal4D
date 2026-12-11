"""Compare every KNN row with the native wheel on CPU. Paths are relative to the research repo."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy

from knn_check import resolve_ambiguous, scipy_candidates
from knn_isolated import ROOT, WHEEL, query_neighbors as native_neighbors


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_hash(array):
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def count(mask):
    return int(np.count_nonzero(mask))


def validate(points, k=20):
    start = time.perf_counter()
    native_d, native_i = native_neighbors(None, points, k)
    native_seconds = time.perf_counter() - start
    start = time.perf_counter()
    distances, ids, squared_roots, mask, exact_tie, cutoff = scipy_candidates(points, k)
    scipy_seconds = time.perf_counter() - start
    order_bad = np.any(ids != native_i, axis=1)
    set_bad = np.any(np.sort(ids, axis=1) != np.sort(native_i, axis=1), axis=1)
    adjacent_tie = native_d[:, 1:] == native_d[:, :-1]
    index_delta = np.diff(native_i, axis=1)
    delta = np.abs(distances - native_d)
    sqrt_delta = np.abs(squared_roots - native_d)
    native_weights = np.exp(-2000 * native_d).astype(np.float32)
    root_weights = np.exp(-2000 * squared_roots).astype(np.float32)
    native_self = (native_i == np.arange(len(points))[:, None]).any(axis=1)
    scipy_self = (ids == np.arange(len(points))[:, None]).any(axis=1)
    report = dict(
        points=len(points), returned_neighbors_per_point=native_i.shape[1],
        unique_coordinates=len(np.unique(points, axis=0)), coordinate_dtype=str(points.dtype),
        coordinate_sha256=array_hash(points), open3d_seconds_including_worker_io=native_seconds,
        scipy_seconds_excluding_native_tie_resolution=scipy_seconds,
        scipy_exact_tie_including_query_and_boundary_rows=count(exact_tie),
        scipy_tie_at_last_included_and_first_excluded_rows=count(cutoff),
        ambiguous_rows_including_near_ties=count(mask), native_self_in_kept_neighbors_rows=count(native_self),
        scipy_self_in_kept_neighbors_rows=count(scipy_self),
        scipy_native_self_membership_disagrees_rows=count(native_self != scipy_self),
        raw_scipy=dict(rows_with_different_order_or_membership=count(order_bad),
                       rows_with_different_membership=count(set_bad),
                       rows_with_same_membership_but_different_order=count(order_bad & ~set_bad),
                       different_index_slots=count(ids != native_i),
                       mismatched_rows_outside_ambiguity_mask=count(order_bad & ~mask),
                       differing_distance_slots_direct_xyz_square=count(delta),
                       max_abs_distance_delta_direct_xyz_square=float(delta.max(initial=0.0)),
                       differing_distance_slots_scipy_root_squared=count(sqrt_delta),
                       max_abs_distance_delta_scipy_root_squared=float(sqrt_delta.max(initial=0.0)),
                       differing_float32_weight_slots_scipy_root_squared=count(root_weights != native_weights)),
        open3d_tied_adjacent_pairs=dict(ascending_id=count(adjacent_tie & (index_delta > 0)),
                                       descending_id=count(adjacent_tie & (index_delta < 0))))
    start = time.perf_counter()
    distances, ids = resolve_ambiguous(points, k, distances, ids, mask)
    report["hybrid_scipy_plus_native_ambiguous_rows"] = dict(
        mask_resolution_seconds_including_worker_io=time.perf_counter() - start,
        indices_dtype=str(ids.dtype), squared_distances_dtype=str(distances.dtype),
        index_mismatch_slots=count(ids != native_i), squared_distance_mismatch_slots=count(distances != native_d),
        index_sha256=array_hash(ids), squared_distance_sha256=array_hash(distances),
        native_index_sha256=array_hash(native_i), native_squared_distance_sha256=array_hash(native_d))
    hybrid = report["hybrid_scipy_plus_native_ambiguous_rows"]
    if hybrid["index_sha256"] != hybrid["native_index_sha256"] or hybrid["squared_distance_sha256"] != hybrid["native_squared_distance_sha256"]:
        raise AssertionError(json.dumps(report))
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, action="append", required=True)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    dlls = os.add_dll_directory(str(Path(sys.prefix) / "Library/bin"))
    import torch

    extension, = (WHEEL / "cpu").glob("pybind*.pyd")
    data = dict(environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                                 torch=torch.__version__, threads_per_scipy_query=1,
                                 open3d_cpu_extension_sha256=file_hash(extension)),
                conditions=dict(device="CPU", scipy_query="cKDTree.query(k=min(N,22), p=2, eps=0, workers=1)",
                                native_oracle="knn_isolated.query_neighbors -> deployment/dtg_knn_arrays.query_neighbors, full input",
                                tie_resolution="Build native wheel tree on the complete cloud in a separate CPU process. Query rows with equal or nearly equal distances. Drop returned slot 0 and read native vectors elementwise.",
                                applicability="Bytewise checks apply to the listed inputs and wheel. Production control is the full isolated native tree."),
                checkpoints=[], synthetic={})
    for checkpoint in args.checkpoint:
        path = checkpoint.resolve()
        state, step = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        points = state[1].detach().numpy()
        case = validate(points)
        case.update(checkpoint=str(path.relative_to(ROOT)), step=step, checkpoint_sha256=file_hash(path))
        data["checkpoints"].append(case)
        print(f"{path.name}: {case['raw_scipy']}; hybrid byte-identical", flush=True)
        del points, state
    # More than 21 identical positions, equal distances across distinct points and N < k + 1.
    repeated = np.vstack([np.zeros((27, 3)), np.eye(3), -np.eye(3)]).astype(np.float32)
    for name, sample in (("tied_cutoff", repeated), ("small", repeated[-3:]), ("singleton", repeated[:1])):
        data["synthetic"][name] = validate(sample)
    args.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
