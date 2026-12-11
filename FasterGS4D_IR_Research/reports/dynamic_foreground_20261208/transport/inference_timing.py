"""Time the primary V2 forward alone with a warmed, RAM-resident training reference bank."""
from bands import Bank, apply
from experiment import ART, Camera, HERE, SCENES, decode, read, save
import argparse
from time import perf_counter
from zipfile import ZipFile

import numpy as np


def profile(scene, directory=HERE, archives=ART):
    calibration = read(directory / f"{scene}_bands_fit.json")
    calibrated = {"ir": calibration["weights"]["faster"]["ir"]}
    start = perf_counter()
    bank = Bank(scene)
    load_s = perf_counter() - start
    queries = [Camera.from_row(row) for row in bank.rows["test"]]
    selected = [int(x[len(x) // 2]) for x in np.array_split(np.arange(len(queries)), 32)]
    measurements = []
    with ZipFile(archives / scene / "faster/base/test_rgb.zip") as z:
        for i in [selected[0], *selected]:
            native = decode(z.read(f"{i:05d}.png"))
            start = perf_counter()
            common, gates, _, pose_conf = bank.refs(queries[i])
            apply(bank.options(common, native), gates, calibrated, pose_conf, native)
            measurements.append(perf_counter() - start)
    measured = np.asarray(measurements[1:]) * 1000
    primary = calibration["weights"]["faster"]["ir"]
    train_png_bytes = sum((bank.data / "rgb" / row["rgb"]).stat().st_size for row in bank.rows["train"])
    result = {"scene": scene, "frames": selected, "timed_frames": len(measured), "warmup": 1,
              "baseline_render_and_disk_io_in_frame_timing": False, "primary_only": True, "cpu_threads": 1,
              "startup_seconds_loading_validating_reference_bank_and_geometry": load_s,
              "milliseconds_per_frame_mean": float(measured.mean()), "milliseconds_per_frame_p50": float(np.median(measured)),
              "milliseconds_per_frame_p95": float(np.quantile(measured, .95)),
              "train_rgb_compressed_bytes": train_png_bytes, "train_rgb_ram_raw_bytes": sum(x.nbytes for x in bank.colors),
              "camera_data_train_float32_bytes": (16 + 2) * 4 * len(bank.cameras),
              "sparse_geometry_ply_bytes": (bank.data / "points3d.ply").stat().st_size,
              "primary_calibrated_coefficients": sum(np.asarray(x).size for x in primary),
              "persisted_native_source_images_needed_at_inference": 0, "training_ir_images_needed_at_inference": 0}
    save(directory / (scene + "_bands_profile.json"), result)
    print(scene, "ms/frame", result["milliseconds_per_frame_mean"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scenes", nargs="*")
    cli.add_argument("--variant")
    args = cli.parse_args()
    if args.variant:
        if args.scenes:
            cli.error("Use the name bound to the variant")
        from variants import bound
        with bound(args.variant) as (spec, directory, work, data, manifest):
            profile(spec["scene"], directory, work / "inputs")
    else:
        if not args.scenes or not set(args.scenes) <= set(SCENES):
            cli.error("Supply one or more scenes from the original five-scene panel")
        for name in args.scenes:
            profile(name)
