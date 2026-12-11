"""Extract DTG HairDryerDark directly from the official Google Drive ZIP using HTTP ranges."""
import io
import json
import re
import zipfile
from pathlib import Path

import requests

FILE_ID = "1gt_vZwBX3rS2PEFIkuqgsrTjNWiT-U23"
OUTPUT = Path("dataset/dtg/HairDryerDark")


class RangeFile(io.RawIOBase):
    def __init__(self):
        self.session = requests.Session()
        warning = self.session.get(f"https://drive.google.com/uc?export=download&id={FILE_ID}", timeout=30)
        warning.raise_for_status()
        uuid = re.search(r'name="uuid" value="([^"]+)', warning.text)
        if not uuid:
            raise RuntimeError("Google Drive did not provide the download confirmation")
        self.url = f"https://drive.usercontent.google.com/download?id={FILE_ID}&export=download&confirm=t&uuid={uuid.group(1)}"
        response = self.session.get(self.url, headers={"Range": "bytes=0-0"}, timeout=30)
        response.raise_for_status()
        if response.status_code != 206:
            raise RuntimeError("Google Drive did not honor the range request")
        self.size = int(response.headers["Content-Range"].split("/")[-1])
        self.pos = 0
        self.cache = None
        self.cache_start = 0
        self.cache_end = 0

    def cache_span(self, start, end, path):
        """Fetch one contiguous scene span once, with a resumable local part file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = path.stat().st_size if path.exists() else 0
        if existing > end - start:
            path.unlink()
            existing = 0
        while start + existing < end:
            last = min(start + existing + 16 * 1024 * 1024, end) - 1
            response = self.session.get(self.url, headers={"Range": f"bytes={start + existing}-{last}"}, timeout=120)
            response.raise_for_status()
            if response.status_code != 206 or len(response.content) != last - start - existing + 1:
                raise RuntimeError("Incomplete cached range")
            with path.open("ab") as output:
                output.write(response.content)
            existing += len(response.content)
            if existing % (256 * 1024 * 1024) < 16 * 1024 * 1024:
                print("Cached scene bytes:", existing, "/", end - start, flush=True)
        self.cache = path.open("rb")
        self.cache_start, self.cache_end = start, end

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (self.size + offset if whence == 2 else self.pos + offset if whence == 1 else offset)
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        if self.cache and self.cache_start <= self.pos and self.pos + n <= self.cache_end:
            self.cache.seek(self.pos - self.cache_start)
            data = self.cache.read(n)
            self.pos += len(data)
            return data
        end = min(self.pos + n, self.size) - 1
        for attempt in range(5):
            try:
                response = self.session.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=120)
                response.raise_for_status()
                if response.status_code != 206:
                    raise RuntimeError("Range response missing")
                data = response.content
                if len(data) != end - self.pos + 1:
                    raise RuntimeError("Incomplete range response")
                self.pos += len(data)
                return data
            except (requests.RequestException, RuntimeError):
                if attempt == 4:
                    raise


def main():
    source = RangeFile()
    with zipfile.ZipFile(source) as archive:
        candidates = [entry for entry in archive.infolist() if "hairdryer_dark" in entry.filename.lower()]
        if not candidates:
            raise RuntimeError("HairDryerDark not found in MeetingRoom.zip")
        print("Archive bytes:", source.size, flush=True)
        print("Selected files:", len(candidates), "uncompressed bytes:", sum(e.file_size for e in candidates), flush=True)
        ordered = sorted(archive.infolist(), key=lambda e: e.header_offset)
        first = min(e.header_offset for e in candidates)
        last = max(e.header_offset for e in candidates)
        next_offsets = [e.header_offset for e in ordered if e.header_offset > last]
        end = min(next_offsets) if next_offsets else archive.start_dir
        print("Compressed scene span:", end - first, flush=True)
        source.cache_span(first, end, OUTPUT.parent / "HairDryerDark.zipspan.part")
        OUTPUT.mkdir(parents=True, exist_ok=True)
        manifest = []
        for i, entry in enumerate(candidates, 1):
            parts = Path(entry.filename.replace("\\", "/")).parts
            index = next(j for j, part in enumerate(parts) if part.lower() == "hairdryer_dark")
            relative = Path(*parts[index + 1:])
            if not relative.parts or entry.is_dir():
                continue
            if any(part == ".." for part in relative.parts):
                raise RuntimeError("Unsafe archive path")
            target = OUTPUT / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            manifest.append({"file": str(relative), "size": entry.file_size, "crc32": entry.CRC})
            if target.exists() and target.stat().st_size == entry.file_size:
                with target.open("rb") as existing:
                    if zipfile.crc32(existing.read()) == entry.CRC:
                        continue
            temp = target.with_name(target.name + ".part")
            with archive.open(entry) as src, temp.open("wb") as dst:
                while chunk := src.read(1024 * 1024):
                    dst.write(chunk)
            temp.replace(target)
            if i % 100 == 0:
                print(f"{i}/{len(candidates)} {entry.filename}", flush=True)
        (OUTPUT / "download_manifest.json").write_text(json.dumps({"source_file_id": FILE_ID, "files": manifest}, indent=2))
        print("Complete:", OUTPUT, flush=True)


if __name__ == "__main__":
    main()
