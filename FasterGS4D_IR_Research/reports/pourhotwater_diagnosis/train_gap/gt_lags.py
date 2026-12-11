"""Compare the real same-camera RGB neighbors of the 50 preselected PourHotWater training views."""
from functools import lru_cache
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from reports.pourhotwater_training_controls.verification import audit as verify
from reports.pourhotwater_diagnosis.fit import probe
import numpy as np

RGB_VALUES = 320 * 240 * 3


def rigid_rotation(matrix):
    u, _, vh = np.linalg.svd(matrix)
    rotation = u @ vh
    verify.require(np.linalg.det(rotation) > 0 and np.max(np.abs(rotation-matrix)) < 1e-5,
                   "Expected proper camera orientation")
    return rotation


def pose_difference(a, b):
    a, b = (np.asarray(r["c2w"], dtype=np.float64) for r in (a, b))
    distance = float(np.linalg.norm(a[:3, 3]-b[:3, 3]))
    rotation = rigid_rotation(a[:3, :3]).T @ rigid_rotation(b[:3, :3])
    angle = math.degrees(math.acos(np.clip((np.trace(rotation)-1)/2, -1, 1)))
    return distance, angle


def summarize(rows):
    return dict(pairs=len(rows), targets=len({r["target_index"] for r in rows}),
                psnr_mean_db=float(np.mean([r["psnr_db"] for r in rows])),
                rgb_mae_codes=sum(r["sum_absolute_rgb_codes"] for r in rows)/(RGB_VALUES*len(rows)),
                mean_camera_center_distance_scene_units=float(np.mean([r["center_distance_scene_units"] for r in rows])),
                mean_rotation_degrees=float(np.mean([r["rotation_degrees"] for r in rows])),
                positive_pose_delta_pairs=sum(r["center_distance_scene_units"] > 1e-6 or r["rotation_degrees"] > 1e-5
                                              for r in rows))


def main():
    manifest, hashes, inputs = verify.ground_truth()
    targets = list(probe.TARGETS[:50])
    sides = [verify.camera(manifest["train"][i]["rgb"]) for i in targets]
    verify.require(len(set(targets)) == 50 and sides.count("left") == sides.count("right") == 25,
                   "Balanced preselected training views required")

    @lru_cache(maxsize=32)
    def truth(split, i):
        name = manifest[split][i]["rgb"]
        verify.require(name.endswith(f"_rgb_{i:04d}.png"), f"Unexpected camera timestamp identity: {name}")
        return verify.png((verify.DATA/"rgb"/name).read_bytes(), hashes["rgb/"+name])

    rows = []
    for i in targets:
        target = manifest["train"][i]
        target_rgb = truth("train", i)
        camera = verify.camera(target["rgb"])
        for lag in range(1, 5):
            split = "test" if lag % 2 else "train"
            for delta in (-lag, lag):
                j = i+delta
                neighbor = manifest[split][j]
                verify.require(verify.camera(neighbor["rgb"]) == camera and
                               np.isclose(neighbor["timestamp"]-target["timestamp"], delta/808, atol=1e-15, rtol=0),
                               "Changed physical camera or incorrect time lag")
                residual = truth(split, j).astype(np.int16)-target_rgb
                sse = int(np.square(residual, dtype=np.int32).sum(dtype=np.int64))
                verify.require(sse > 0, "Unexpected identical neighbor image")
                sae = int(np.abs(residual).sum(dtype=np.int64))
                distance, angle = pose_difference(target, neighbor)
                rows.append(dict(target_index=i, target=target["rgb"], camera=camera, offset=delta,
                                 neighbor_index=j, neighbor=neighbor["rgb"], neighbor_split=split,
                                 sum_squared_rgb_codes=sse, sum_absolute_rgb_codes=sae,
                                 psnr_db=10*math.log10(255**2 * RGB_VALUES / sse), rgb_mae_codes=sae/RGB_VALUES,
                                 center_distance_scene_units=distance, rotation_degrees=angle,
                                 focal_difference_pixels=neighbor["focal"]-target["focal"]))
    summary = {}
    for lag in range(1, 5):
        selected = [r for r in rows if abs(r["offset"]) == lag]
        verify.require(len(selected) == 100 and len({(r["target"],r["neighbor"]) for r in selected}) == 100,
                       "Incomplete symmetric clock lag sweep")
        summary[str(lag)] = {}
        for side in ("all", "left", "right"):
            group = [r for r in selected if side == "all" or r["camera"] == side]
            summary[str(lag)][side] = summarize(group)
    output = dict(scene="PourHotWater", target_split="train", target_indices=targets,
        unique_training_targets=50, target_camera_counts={"left":25, "right":25}, ordered_pairs=len(rows),
        provenance=dict(**inputs, target_selector_sha256=verify.sha(Path(probe.__file__)),
                        gt_lags_sha256=verify.sha(Path(__file__))),
        measurement="RGB ground truth versus ground truth at the same physical filename camera. Both lag signs equally weighted. "
                    "PSNR is averaged in dB per image pair. RGB MAE uses uint8 codes. Odd absolute offsets use "
                    "held-out ground truth and even offsets use training ground truth.",
        pose_interpretation="Real image pairs may differ in both time and camera pose. Translation is in dataset coordinates. "
                            "Rotation is the relative angle after polar orthogonalization of the camera-to-world rotations.",
        lag_summary=summary, per_pair=rows)
    verify.save(HERE / "gt_lags.json", output)
    for lag, groups in summary.items():
        print(lag, groups["all"])


if __name__ == "__main__":
    main()
