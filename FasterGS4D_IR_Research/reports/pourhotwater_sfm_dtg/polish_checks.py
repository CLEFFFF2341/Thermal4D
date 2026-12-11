"""Regression checks on archived native DTG outputs for 74/370 and 81/405 temporal grids."""
import hashlib
import os

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from polish import HERE, LEVELS, PLY, NETWORK, ROOT, SAMPLE, compare_native, digest, export_ply, forward, read, save


def check_jacobian(scene, row):
    ids, splats, _, jacobian = forward.project_scene(scene, row)
    central = np.flatnonzero((np.abs(splats[:, :2] - [160, 120]) < [64, 48]).all(axis=1))
    index = central[len(central) // 2]
    point = ids[index]
    i = int(np.searchsorted(scene["ids"], point))
    assert scene["ids"][i] == point
    mini = dict(scene, means=scene["means"][point:point+1].copy(), ids=np.array([0]),
                head_inputs={key: value[i:i+1] for key, value in scene["head_inputs"].items()})
    for key in ("scale", "rotation", "opacity", "sh"):
        mini[key] = scene[key][i:i+1]
    step = np.float32(.005)
    perturbations = np.eye(3, dtype=np.float32)*step
    numeric = []
    for step_xyz in perturbations:
        screens = []
        for sign in (-1, 1):
            shifted = dict(mini, means=mini["means"] + sign*step_xyz)
            live, params, _, _ = forward.project_scene(shifted, row)
            assert live.tolist() == [0]
            screens.append(params[0, :2].astype(np.float64))
        numeric.append((screens[1] - screens[0]) / (2*step))
    expected = jacobian[index]
    numeric = np.stack(numeric, axis=1)
    np.testing.assert_allclose(numeric, expected, atol=.01, rtol=.002)
    return dict(native_point=int(point), analytic=expected.tolist(), finite_difference=numeric.tolist())


def main():
    historic = forward.load_scene()
    manifest = read(forward.MANIFEST)
    baseline = read(forward.OUT/"sample_calibration.json")
    for frame in baseline["frames"]:
        index = frame["index"]
        image = forward.render_scene(historic, manifest["test"][index])
        measured = compare_native(image, forward.DTG/"test/ours_30000/test_rgb/renders"/f"{index:05d}.png")
        assert dict(index=index, **measured) == frame
    hair = ROOT/"artifacts/dtg_rgb_polish/official"
    with np.load(hair/"delta.npz", allow_pickle=False) as weights:
        raw, _ = export_ply((forward.MODEL/"point_cloud.ply").read_bytes(), weights["delta_means"])
    regenerated_sha = hashlib.sha256(raw).hexdigest()
    assert regenerated_sha == digest(hair/"native"/PLY)

    model = ROOT/"output/generalization_20261124/PourHotWater/dtg"
    receipt = read(ROOT/"reports/generalization_20261124/PourHotWater/dtg/train.json")
    hashes = receipt["model_sha256"]
    assert digest(model/PLY) == hashes[str(model/PLY)]
    scene = forward.load_scene(model/PLY, deformation_sha=hashes[str(model/NETWORK)],
                               expected_routes=None, temporal_levels=LEVELS)
    hot_manifest = read(ROOT/"data/generalization_20261124/PourHotWater/alignment.json")
    results = []
    for i in SAMPLE:
        image = forward.render_scene(scene, hot_manifest["test"][i])
        measured = compare_native(image, model/"test/ours_30000/test_rgb/renders"/f"{i:05d}.png")
        assert measured["passed"]
        results.append(dict(index=i, **measured))
    source = (model/PLY).read_bytes()
    exported, means = export_ply(source, np.zeros_like(scene["means"]), expected_points=len(scene["means"]))
    assert source == exported and np.array_equal(means, scene["means"])
    jacobian = check_jacobian(scene, hot_manifest["train"][400])
    save(HERE/"polish_checks.json", dict(
        historical_hairdryer_reproduced_native_comparison_count=len(baseline["frames"]),
        historical_hairdryer_refined_native_ply_reproduced_sha256=regenerated_sha,
        historical_pourhotwater_published_geometry=dict(point_count=len(means), native_frames=results,
            zero_update_identical_ply=True, train_frame_400_center_jacobian=jacobian),
        checked_sources={p.name: digest(p) for p in (HERE/"polish_checks.py", HERE/"polish.py",
            ROOT/"deployment/fit_dtg_rgb_polish.py", ROOT/"deployment/dtg_polish_forward.py",
            ROOT/"deployment/render_dtg_rgb_polish.py")}))
    print("Archived HairDryerDark and PourHotWater forward, export and canonical-center Jacobian checks passed.")


if __name__ == "__main__":
    main()
