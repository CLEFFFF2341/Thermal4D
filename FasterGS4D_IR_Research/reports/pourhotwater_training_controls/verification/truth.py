"""Check aligned RGB and IR against the native DTG dataloader exports on both splits."""
import hashlib

from audit import DATA, DIAG, HERE, ORIGINAL, ROOT, SPLITS, VIEWS, ground_truth, png, read, require, save, sha, terminal
import numpy as np


def main():
    manifest, registered, record = ground_truth()
    roots = {"train": ROOT / "output/pourhotwater_diagnosis/fit/dtg/train/ours_30000",
             "test": ROOT / "output/generalization_20261124/PourHotWater/dtg/test/ours_30000"}
    receipts = {"train": terminal(DIAG / "fit", "dtg"), "test": terminal(ORIGINAL / "dtg", "render")}
    official = read(ORIGINAL / "dtg/render.json")
    require(official["exit_sha256"] == receipts["test"]["exit_sha256"], "Test export receipt mismatch")
    record.update(processes=receipts, dtg_render_sha256=sha(ORIGINAL / "dtg/render.json"), decoded_pixels={})
    for split in SPLITS:
        record["decoded_pixels"][split] = {}
        for band in ("rgb", "thermal"):
            folder = roots[split] / f"{split}_{band}/gt"
            require(sorted(p.name for p in folder.glob("*.png")) == VIEWS, "Native truth frame count mismatch")
            digest = hashlib.sha256()
            for name, row in zip(VIEWS, manifest[split], strict=True):
                raw = (folder / name).read_bytes()
                native_sha = official["png_sha256"][band+"_gt"][name] if split == "test" else hashlib.sha256(raw).hexdigest()
                native = png(raw, native_sha)
                aligned = png((DATA / band / row[band]).read_bytes(), registered[band+"/"+row[band]])
                require(np.array_equal(native, aligned), f"DTG/aligned pixel mismatch: {split} {band} {name}")
                digest.update(aligned.tobytes())
            record["decoded_pixels"][split][band] = dict(frames=len(VIEWS), width=320, height=240,
                                                        channels=3, concatenated_rgb_uint8_sha256=digest.hexdigest())
    save(HERE / "truth.json", record)
    print("All 3232 native/aligned RGB and thermal images match pixel for pixel.")


if __name__ == "__main__":
    main()
