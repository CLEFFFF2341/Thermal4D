"""Verify the two measured GPU replay receipts and extract their comparison."""
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    payload = (HERE / name).read_bytes()
    return json.loads(gzip.decompress(payload)), hashlib.sha256(payload).hexdigest()


def counts(gradient_map):
    return dict(nonfinite_elements=sum(v["nonfinite"] for v in gradient_map.values() if v),
                tensors_with_nonfinite=sum(bool(v["nonfinite"]) for v in gradient_map.values() if v))


def main():
    a, ha = load("native_replay.json.gz")
    b, hb = load("stable_replay.json.gz")
    assert a["iteration"] == b["iteration"] and a["snapshot_sha256"] == b["snapshot_sha256"]
    assert a["forward"] == b["forward"] and all(a["same_components"].values()) and all(b["same_components"].values())
    assert a["frames"] == b["frames"] and a["route_point"] == b["route_point"] == [1, 0, 0]
    assert len(a["forward"]) == len(b["forward"]) == 8 and len(a["raster_backward"]) == len(b["raster_backward"]) == 16
    views = []
    for item in a["forward"]:
        assert item["pixel_test"]["measured_pixels_changed"] == 0
        views.append(dict(frame=item["frame"], modality=item["modality"], point_screen_xy=item["native_geometry"]["means2D"],
                          point_radius_pixels=item["point_radius"], tiles_touched=item["native_geometry"]["tiles_touched"][0],
                          point_opacity=item["inputs"]["opacity"]["point_value"][0], point_xyz=item["inputs"]["means3D"]["point_value"],
                          point_scales=item["inputs"]["scales"]["point_value"], point_rotation=item["inputs"]["rotation"]["point_value"],
                          point_opacity_ablation=item["pixel_test"]))
    location = []
    comparisons = []
    for original, corrected in zip(a["raster_backward"], b["raster_backward"], strict=True):
        assert (original["call"], original["phase"]) == (corrected["call"], corrected["phase"])
        assert original["image_gradient"]["nonfinite"] == 0
        for item in (original, corrected):
            assert item["conic_adjoint"]["point"] == [[0, 0], [0, 0]] and item["conic_adjoint"]["nonzero_other_entries"] > 0
        names = [name for name, gradient in original["gradients"].items() if gradient and gradient["nonfinite"]]
        if names:
            assert all(index[0] == a["point"] for name in names for index in original["gradients"][name]["first_bad_indices"])
            location.append(dict(call=original["call"], frame=a["forward"][original["call"]]["frame"],
                                 phase=original["phase"], failed_fields=names))
        assert not any(gradient["nonfinite"] for gradient in corrected["gradients"].values() if gradient)
        comparisons.append(corrected)
    scenarios = {}
    for label in ("native_repeat_delta", "correction_delta"):
        fields = {}
        for row in comparisons:
            for name, v in row[label].items():
                if v:
                    group = fields.setdefault(name, dict(nonfinite_to_finite=0, finite_to_nonfinite=0, max_finite_abs_delta=0.0))
                    group["nonfinite_to_finite"] += v["nonfinite_to_finite"]
                    group["finite_to_nonfinite"] += v["finite_to_nonfinite"]
                    group["max_finite_abs_delta"] = max(group["max_finite_abs_delta"], v["max_absolute_difference"])
        scenarios[label] = fields
    report = dict(iteration=a["iteration"], snapshot_sha256=a["snapshot_sha256"], gaussian_index_zero_based=a["point"],
                  snapshot_kind="Saved after backward before densification or Adam. The snapshot's pre-camera RNG and pre-update model drive the isolated replay.",
                  native_gzip_sha256=ha, correction_gzip_sha256=hb, corrected_backward_binary_sha256=b["backward_binary_sha256"],
                  canonical=a["canonical"], components_equal_capture=a["components"], one_hot_route=a["route_point"],
                  views=views, raster_nonfinite_native=location, upstream_zero_conic_adjoint_count=len(comparisons),
                  correction_nonfinite_raster_grad_elements=0, raw_model_parameter_gradients={
                      "native": counts(a["final_parameter_gradients"]), "corrected": counts(b["final_parameter_gradients"])},
                  same_forward_buffer_and_image_gradient_comparisons=scenarios,
                  limits="The one-step replay does not take an optimizer update. Native raster CUDA atomics vary between backward repeats, especially for severely ill-conditioned shapes. Per-field deltas are observations from this batch.")
    out = HERE / "replay_summary.json"
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
