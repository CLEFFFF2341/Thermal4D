"""Summarize the complete official release using source manifests, splits and camera metadata."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
sys.path.insert(0, str(RESEARCH / "deployment"))
from download_generalization_dtg import ROOMS


def load(path):
    return json.loads(path.read_bytes())


def shot(name):
    value = re.search(r"_(left|right)_(?:rgb|thermal)_(\d+)$", name, re.IGNORECASE)
    if value is None:
        raise ValueError(f"Unrecognized DTG camera name {name}")
    return value[1].lower(), int(value[2])


def inspect(root, scene, archive_id):
    folder = root / scene
    raw = (folder / "download_manifest.json").read_bytes()
    original = json.loads(raw)
    assert original["source_file_id"] == archive_id
    members = {entry["file"].replace("\\", "/") for entry in original["files"]}
    assert len(members) == len(original["files"])
    bands = {}
    ordered = {}
    for band in ("rgb", "thermal"):
        meta = load(folder / band / "metadata.json")
        split = load(folder / band / "dataset.json")
        by_split = {}
        for key in ("train_ids", "val_ids"):
            ids = split[key]
            pairs = [shot(name) for name in ids]
            times = [meta[name]["time_id"] for name in ids]
            assert len(set(pairs)) == len(pairs) and len(times) == len(set(times))
            assert all(t == number for t, (_, number) in zip(times, pairs))
            by_split[key] = pairs
        ordered[band] = by_split
        assert set(split["ids"]) == set(split["train_ids"]) | set(split["val_ids"])
        assert not set(split["train_ids"]) & set(split["val_ids"])
        intrinsics = set()
        for name in split["ids"]:
            for rel in (f"{band}/camera/{name}.json", f"{band}/images/1x/{name}.png"):
                assert rel in members and (folder / rel).is_file(), rel
            cam = load(folder / band / "camera" / (name + ".json"))
            intrinsics.add((tuple(cam["image_size"]), cam["focal_length"], tuple(cam["principal_point"])))
        with (folder / band / "points3D.bin").open("rb") as stream:
            points = int.from_bytes(stream.read(8), "little")
        bands[band] = dict(frames=len(split["ids"]), train=len(split["train_ids"]), held_out=len(split["val_ids"]),
                           held_out_by_side=dict(Counter(side for side, _ in by_split["val_ids"])),
                           raw_colmap_points=points, distinct_intrinsics=sorted(intrinsics))
    assert ordered["rgb"] == ordered["thermal"]
    train = dict((time, side) for side, time in ordered["rgb"]["train_ids"])
    held = dict((time, side) for side, time in ordered["rgb"]["val_ids"])
    assert train.keys() == held.keys() and all(train[k] != held[k] for k in train)
    return dict(official_split_and_modality_order_verified=True,
                official_archive_members=len(members),
                official_manifest_sha256=hashlib.sha256(raw).hexdigest(), bands=bands)


def main():
    root = RESEARCH.parent / "dataset" / "dtg"
    result = {}
    for room, (archive_id, names) in ROOMS.items():
        for scene in names:
            record = inspect(root, scene, archive_id)
            result[scene] = dict(room=room, source_archive_id=archive_id, **record)
    destination = HERE / "downloads" / "source_matrix.json"
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(f"Verified {len(result)} scenes in {destination}")


if __name__ == "__main__":
    main()
