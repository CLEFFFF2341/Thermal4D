"""Download official scene spans, keeping per-member source integrity receipts."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
sys.path.insert(0, str(RESEARCH / "deployment"))
import download_generalization_dtg as source

MISSING = {
    "MeetingRoom": ("Covers", "HairDryer", "Bacon", "DeliverIcePacks", "IroningClothes",
                    "LightTheCandles", "WhiteFoamCovers"),
    "Lab": ("HotPressMachine", "Hotwind"),
}
RECORDS = HERE / "downloads"


def save_receipt(scene):
    folder = source.ROOT / "dataset" / "dtg" / scene
    data = (folder / "download_manifest.json").read_bytes()
    manifest = json.loads(data)
    room, archive_id = source.SCENES[scene]
    assert manifest["source_file_id"] == archive_id and manifest["scene"] == scene
    files = {entry["file"]: entry for entry in manifest["files"]}
    assert len(files) == len(manifest["files"])
    bands = {}
    for name in ("rgb", "thermal"):
        split = json.loads((folder / name / "dataset.json").read_bytes())
        train, test = split["train_ids"], split["val_ids"]
        assert not (set(train) & set(test)) and set(train + test) == set(split["ids"])
        assert all(f"{name}/camera/{idx}.json" in files and f"{name}/images/1x/{idx}.png" in files
                   for idx in split["ids"])
        bands[name] = dict(train=len(train), held_out=len(test),
                           raw_camera_count=len(split["ids"]),
                           split_sha256=files[f"{name}/dataset.json"]["sha256"])
    assert bands["rgb"]["train"] == bands["thermal"]["train"] and bands["rgb"]["held_out"] == bands["thermal"]["held_out"]
    directory = RECORDS / scene
    directory.mkdir(exist_ok=True, parents=True)
    packed = gzip.compress(data, mtime=0)
    member_receipt = directory / "members.json.gz"
    member_receipt.write_bytes(packed)
    summary = dict(scene=scene, room=room, archive=manifest["source_archive"], source_file_id=archive_id,
                   archive_bytes=manifest["remote_archive_bytes"], members=len(files),
                   extracted_bytes=sum(entry["size"] for entry in files.values()), modalities=bands,
                   rgb_points3d_bin_sha256=files["rgb/points3D.bin"]["sha256"],
                   all_zip_members_crc32_verified=True, original_manifest_sha256=hashlib.sha256(data).hexdigest(),
                   compressed_manifest_sha256=hashlib.sha256(packed).hexdigest())
    destination = directory / "ready.json"
    pending = destination.with_suffix(".part")
    pending.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    pending.replace(destination)
    print("READY", scene, summary["members"], bands["rgb"]["train"], bands["rgb"]["held_out"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("room", choices=MISSING)
    args = parser.parse_args()
    failed = []
    for scene in MISSING[args.room]:
        raw = source.ROOT / "dataset" / "dtg" / scene / "download_manifest.json"
        for attempt in range(3):
            try:
                if not raw.is_file():
                    source.get(scene)
                save_receipt(scene)
                break
            except Exception as exc:
                print(f"{scene} attempt {attempt+1}: {type(exc).__name__}: {exc}", flush=True)
                if attempt == 2:
                    failed.append(scene)
                else:
                    time.sleep(6)
    if failed:
        raise RuntimeError(f"Unfinished scene receipts: {failed}")


if __name__ == "__main__":
    main()
