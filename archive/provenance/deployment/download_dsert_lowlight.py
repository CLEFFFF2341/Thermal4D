"""Inventory and selectively download DSERT-RoLL low-light RGB/thermal sequences."""
import argparse
import concurrent.futures
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import quote

import requests

REPO = "jeongyh98/DSERT-RoLL"
BASE = f"https://huggingface.co/api/datasets/{REPO}/tree/main"
RESOLVE = f"https://huggingface.co/datasets/{REPO}/resolve/main"
WEATHER = ("Clear", "Fog", "Heavy_Rain", "Heavy_Snow", "Light_Rain", "Light_Snow")
MODALITIES = ("rectified_crop_RGB_L", "rectified_crop_RGB_R", "rectified_THERMAL_L", "rectified_THERMAL_R")


def get(url):
    for attempt in range(4):
        try:
            result = requests.get(url, timeout=90)
            result.raise_for_status()
            return result
        except requests.RequestException:
            if attempt == 3:
                raise


def tree(path):
    return get(f"{BASE}/{quote(path, safe='/')}?recursive=false").json()


def remote(path):
    return f"{RESOLVE}/{quote(path, safe='/')}"


def label_info(sequence):
    response = requests.get(remote(f"{sequence}/label.pkl"), timeout=90)
    if response.status_code == 404:
        return sequence, "Missing_Label", 0
    response.raise_for_status()
    raw = response.content
    # Read only the first pickle string fields; never execute an untrusted pickle.
    match = re.search(rb"\x8c\x05light\x94\x8c(.{1})([^\x94]{1,80})\x94", raw[:256], re.S)
    if not match:
        raise ValueError(f"Cannot safely parse light label: {sequence}")
    n = match.group(1)[0]
    return sequence, match.group(2)[:n].decode("utf-8"), len(raw)


def download_one(entry, root):
    path = entry["path"]
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    expected = entry.get("lfs", {}).get("oid")
    size = entry.get("size")
    if target.exists() and target.stat().st_size == size:
        if not expected or hashlib.sha256(target.read_bytes()).hexdigest() == expected:
            return "existing", path
    part = target.with_name(target.name + ".part")
    for attempt in range(4):
        try:
            with requests.get(remote(path), stream=True, timeout=120) as response:
                response.raise_for_status()
                with part.open("wb") as out:
                    for chunk in response.iter_content(1024 * 1024):
                        out.write(chunk)
            if part.stat().st_size != size:
                raise ValueError(f"Size mismatch for {path}")
            if expected and hashlib.sha256(part.read_bytes()).hexdigest() != expected:
                raise ValueError(f"SHA256 mismatch for {path}")
            part.replace(target)
            return "downloaded", path
        except (requests.RequestException, ValueError):
            part.unlink(missing_ok=True)
            if attempt == 3:
                raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--resume-manifest", action="store_true")
    parser.add_argument("--root", type=Path, default=Path("dataset/dsert_roll_lowlight"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.resume_manifest:
        manifest = json.loads((args.root / "manifest.json").read_text(encoding="utf-8"))
        entries = manifest["files"]
        print("Resuming selected files:", len(entries), flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(download_one, entry, args.root) for entry in entries]
            for n, future in enumerate(concurrent.futures.as_completed(futures), 1):
                status, path = future.result()
                if n % 100 == 0 or n == len(entries):
                    print(f"{n}/{len(entries)}: {status} {path}", flush=True)
        return
    sequences = []
    for weather in WEATHER:
        sequences.extend(item["path"] for item in tree(weather) if item["type"] == "directory")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        labels = list(pool.map(label_info, sequences))
    counts = {}
    for _, light, _ in labels:
        counts[light] = counts.get(light, 0) + 1
    selected = [seq for seq, light, _ in labels if light == "Low_Light"]
    print("Light label counts:", counts, flush=True)
    print("Low_Light sequences:", len(selected), selected, flush=True)
    paths = [sequence for sequence in selected]
    paths.extend(f"{sequence}/{modality}" for sequence in selected for modality in MODALITIES)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        listings = list(pool.map(tree, paths))
    entries = []
    for listing in listings:
        entries.extend(item for item in listing if item["type"] == "file" and
                       (item["path"].endswith("label.pkl") or
                        any(f"/{modality}/" in item["path"] for modality in MODALITIES)))
    total = sum(item.get("size", 0) for item in entries)
    print("Selected files:", len(entries), "bytes:", total, flush=True)
    args.root.mkdir(parents=True, exist_ok=True)
    manifest = {"repository": REPO, "selection": "meta.light == Low_Light", "modalities": MODALITIES,
                "sequences": selected, "files": entries, "total_bytes": total}
    (args.root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if args.download:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(download_one, entry, args.root) for entry in entries]
            for n, future in enumerate(concurrent.futures.as_completed(futures), 1):
                status, path = future.result()
                if n % 100 == 0 or n == len(entries):
                    print(f"{n}/{len(entries)}: {status} {path}", flush=True)


if __name__ == "__main__":
    main()
