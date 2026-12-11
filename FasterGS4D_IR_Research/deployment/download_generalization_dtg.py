"""Fetch an official DTG scene by HTTP range and verify extracted assets against the public ZIP."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys
import time
import zipfile

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "FasterGS4D_IR/deployment"))
import download_dtg_dark as original

ROOMS = {
    "MeetingRoom": ("1gt_vZwBX3rS2PEFIkuqgsrTjNWiT-U23", (
        "Bacon", "Covers", "DeliverIcePacks", "HairDryer", "HairDryerDark",
        "IroningClothes", "LightTheCandles", "PourHotWater", "WhiteFoamCovers")),
    "Lab": ("1Ke4GbTKTHDptttmUwji30WRssQ8h8ILl", (
        "Heatingtable", "HotPressMachine", "Hotwind")),
}
SCENES = {scene: (room, archive_id) for room, (archive_id, names) in ROOMS.items() for scene in names}


def normalize(name):
    return re.sub(r'[^a-z0-9]', '', name.lower())


class OfficialZip(original.RangeFile):
    def block(self, start, stop):
        for attempt in range(6):
            try:
                r = self.session.get(self.url, headers={"Range": f"bytes={start}-{stop-1}"},
                                     timeout=(25, 180), stream=True)
                with r:
                    r.raise_for_status()
                    if r.headers.get("Content-Range") != f"bytes {start}-{stop-1}/{self.size}":
                        raise ValueError("Unexpected Content-Range: " + str(r.headers.get("Content-Range")))
                    data = r.content
                if len(data) != stop-start:
                    raise ValueError("Truncated range")
                return data
            except (requests.RequestException, ValueError):
                if attempt == 5:
                    raise
                time.sleep(2**attempt)

    def cache_span(self, start, stop, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = path.stat().st_size if path.exists() else 0
        if existing > stop-start:
            raise ValueError("Previous partial file longer than expected")
        with path.open("ab") as f:
            while start+existing < stop:
                last = min(start+existing+16*1024**2, stop)
                data = self.block(start+existing, last)
                f.write(data)
                f.flush()
                existing += len(data)
                print(f"Downloaded {existing:,} / {stop-start:,} bytes", flush=True)
        self.cache = path.open("rb")
        self.cache_start, self.cache_end = start, stop


def get(scene):
    archive_name, file_id = SCENES[scene]
    original.FILE_ID = file_id
    source = OfficialZip()
    output = ROOT / "dataset/dtg" / scene
    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source) as z:
        selected = []
        for e in z.infolist():
            parts = PurePosixPath(e.filename.replace(chr(92), "/")).parts
            match = next((i for i,s in enumerate(parts) if normalize(s) == normalize(scene)), None)
            if e.is_dir() or match is None:
                continue
            rel = PurePosixPath(*parts[match+1:])
            if not rel.parts or rel.is_absolute() or any(p in ('.','..') or ':' in p for p in rel.parts):
                raise ValueError("Unexpected ZIP member")
            selected.append((e, rel))
        if not selected:
            raise ValueError(f"{scene} absent: " + repr(sorted({x.filename.split('/')[0] for x in z.infolist()})[:30]))
        if len(selected) != len({p.as_posix().casefold() for _,p in selected}):
            raise ValueError("Duplicate paths in archive")
        lo = min(e.header_offset for e,_ in selected)
        last = max(e.header_offset for e,_ in selected)
        hi = min((e.header_offset for e in z.infolist() if e.header_offset > last), default=z.start_dir)
        print(f"{scene}: {len(selected)} source files, ZIP span {lo}..{hi}", flush=True)
        part = ROOT/"dataset"/"dtg"/".range_cache"/f"{scene}_{lo}_{hi}.part"
        source.cache_span(lo,hi,part)
        manifest = []
        for e,rel in selected:
            target = output/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            data = z.read(e)
            if len(data)!=e.file_size or zipfile.crc32(data)!=e.CRC:
                raise ValueError(e.filename)
            if not target.exists() or target.read_bytes()!=data:
                temp = target.with_name(target.name+".part")
                temp.write_bytes(data)
                temp.replace(target)
            manifest.append({"file":rel.as_posix(),"size":e.file_size,"crc32":e.CRC,
                             "sha256":hashlib.sha256(data).hexdigest()})
    record = dict(scene=scene, source_archive=archive_name+".zip", source_file_id=file_id,
                  remote_archive_bytes=source.size, files=manifest)
    temp = output/"download_manifest.json.part"
    temp.write_text(json.dumps(record,indent=2),encoding="utf-8")
    temp.replace(output/"download_manifest.json")
    print(f"{scene}: verified {len(manifest)} original assets",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=SCENES)
    get(parser.parse_args().scene)
