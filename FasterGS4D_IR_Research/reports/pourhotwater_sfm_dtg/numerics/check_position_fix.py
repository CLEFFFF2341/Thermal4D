"""Verify a launch-replayed covariance position fix against the captured-forward CPU adjoint."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from position_reference import reference


def read(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    a, b = read(args.baseline), read(args.candidate)
    assert (a["iteration"], a["point"], a["snapshot_sha256"]) == (b["iteration"], b["point"], b["snapshot_sha256"])
    assert all(b["same_components"].values()) and a["frames"] == b["frames"] and a["route_point"] == b["route_point"]
    # internal_radii is uninitialized scratch when DTG supplies the external radii tensor.
    for left, right in zip(a["forward"], b["forward"], strict=True):
        for record in (left, right):
            record["native_geometry"].pop("internal_radii", None)
        assert left == right
    cases = []
    total_changes = {"native_repeat_delta": {}, "correction_delta": {}}
    for call in b["raster_backward"]:
        assert call["conic_adjoint"]["nonfinite"] == 0
        assert not any(t["nonfinite"] for t in call["gradients"].values() if t)
        for label, field_summary in total_changes.items():
            for field, values in call[label].items():
                if not values:
                    continue
                entry = field_summary.setdefault(field, {"nonfinite_to_finite": 0, "finite_to_nonfinite": 0,
                    "max_abs_delta_including_fault": 0., "max_abs_delta_excluding_fault": 0.})
                for key in ("finite_to_nonfinite", "nonfinite_to_finite"):
                    entry[key] += values[key]
                entry["max_abs_delta_including_fault"] = max(entry["max_abs_delta_including_fault"], values["max_absolute_difference"])
                entry["max_abs_delta_excluding_fault"] = max(entry["max_abs_delta_excluding_fault"],
                    values.get("max_finite_abs_difference_excluding_fault_row", 0.))
        split = call.get("isolated_position_paths")
        if split is None:
            continue
        view = b["forward"][call["call"]]
        expected = reference(view, call)
        calculated = np.asarray(split["covariance_only"]["mean3D"])
        expected_xyz = np.asarray(expected["world_position_covariance_adjoint"])
        calculated_cov = np.asarray(split["covariance_only"]["cov3D"])
        expected_cov = np.asarray(expected["packed_covariance3_adjoint"])
        xyz_diff = float(np.max(np.abs(calculated - expected_xyz)))
        cov_diff = float(np.max(np.abs(calculated_cov - expected_cov)))
        assert np.allclose(calculated, expected_xyz, atol=1e-10, rtol=1e-3)
        assert np.allclose(calculated_cov, expected_cov, atol=1e-10, rtol=1e-3)
        cases.append(dict(phase=call["phase"], frame=view["frame"], modality=view["modality"],
                          cuda_covariance_only_xyz=calculated.tolist(), expected_xyz=expected_xyz.tolist(),
                          max_abs_xyz_delta=xyz_diff, cuda_covariance3_adjoint=calculated_cov.tolist(),
                          expected_covariance3_adjoint=expected_cov.tolist(), max_abs_covariance3_delta=cov_diff))
    bad_original = sum(v["nonfinite"] for v in a["final_parameter_gradients"].values())
    bad_corrected = sum(v["nonfinite"] for v in b["final_parameter_gradients"].values())
    assert bad_original > 0 and bad_corrected == 0 and len(cases) == 2
    result = dict(iteration=b["iteration"], source_snapshot_sha256=b["snapshot_sha256"],
                  original_binary_sha256=b["baseline_binary_sha256"], corrected_binary_sha256=b["backward_binary_sha256"],
                  original_evidence_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
                  corrected_evidence_sha256=hashlib.sha256(args.candidate.read_bytes()).hexdigest(),
                  original_model_gradient_nonfinite=bad_original, corrected_model_gradient_nonfinite=bad_corrected,
                  same_forward_and_captured_loss=True, corrected_nonfinite_raster_gradients=0,
                  covariance_validation=cases, repeated_kernel_comparison=total_changes)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
