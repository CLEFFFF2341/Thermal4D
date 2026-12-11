"""Create a native DTGAligned dataset with the trained camera corrections and original RGB files."""
import json
from pathlib import Path
import os

from prepare import HERE, SOURCE, WORK, file_hash


def link(source, destination):
    if destination.exists():
        if not os.path.samefile(source,destination):
            raise FileExistsError(destination)
    else:
        os.link(source,destination)


def main():
    root=WORK/"dataset"
    (root/"rgb").mkdir(exist_ok=True,parents=True)
    correction_file=HERE/"corrected_cameras.json"
    rules=json.loads((HERE/"quality.json").read_bytes())
    assert file_hash(correction_file)==rules["corrected_cameras_sha256"]
    assert file_hash(SOURCE/"alignment.json")==rules["split_sha256"]
    assert file_hash(SOURCE/"points3d.ply")==rules["ply_sha256"]
    correction=json.loads(correction_file.read_bytes())
    manifest=json.loads((SOURCE/"alignment.json").read_bytes())
    for split in ("train","test"):
        for frame,camera in zip(manifest[split],correction[split],strict=True):
            assert frame["rgb"]==camera["rgb"]
            frame["c2w"]=camera["c2w"]
            link(SOURCE/"rgb"/frame["rgb"],root/"rgb"/frame["rgb"])
    link(SOURCE/"points3d.ply", root/"points3d.ply")
    out=root/"alignment.json"
    tmp=out.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(out)
    print(str(root),file_hash(out),flush=True)


if __name__=="__main__":
    main()
