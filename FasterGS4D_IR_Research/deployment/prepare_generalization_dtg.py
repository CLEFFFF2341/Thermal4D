"""Materialize the official dual-modality index order and native half-resolution RGB/thermal pixels."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement

ROOT=Path(__file__).resolve().parents[1]
DTG=ROOT.parent/"DTG"
sys.path.insert(0,str(DTG/"scene"))
from colmap_loader import read_points3D_binary

SCENES={"PourHotWater":("MeetingRoom",808),"Heatingtable":("Lab",345)}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def write(path, data):
    path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")


def copy_initial_cloud(src, dest):
    native=src/"points3D.ply"
    if native.exists():
        shutil.copy2(native,dest)
    else:
        # Execute the upstream implementation that DTG calls at first load; no Torch/CUDA initialization.
        source=DTG/"scene/dataset_readers.py"
        tree=ast.parse(source.read_text(encoding="utf8"))
        function,=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name=="storePly"]
        env={"np":np,"PlyData":PlyData,"PlyElement":PlyElement}
        exec(compile(ast.Module(body=[function],type_ignores=[]),str(source),"exec"),env)
        xyz,rgb,_=read_points3D_binary(src/"points3D.bin")
        env["storePly"](dest,xyz,rgb)
    return PlyData.read(dest)["vertex"].count


def prepare(scene):
    room,duration=SCENES[scene]
    raw=ROOT.parent/"dataset/dtg"/scene
    target=ROOT/"data/generalization_20261124"/scene
    report=ROOT/"reports/generalization_20261124"/scene/"data"
    native_download=read(raw/"download_manifest.json")
    expected={r["file"]:r["sha256"] for r in native_download["files"]}
    def source(path):
        assert sha(path)==expected[path.relative_to(raw).as_posix()],path
        return path
    splits={k:read(source(raw/k/"dataset.json")) for k in ("rgb","thermal")}
    metadata={k:read(source(raw/k/"metadata.json")) for k in splits}
    order={k:d["ids"] for k,d in splits.items()}
    for k,d in splits.items():
        if (len(d["ids"])!=2*duration or len(d["ids"])!=len(set(d["ids"])) or
            set(d["train_ids"])&set(d["val_ids"]) or set(d["train_ids"])|set(d["val_ids"])!=set(d["ids"])):
            raise ValueError(f"Unexpected {k} official split")
    manifest=dict(width=320,height=240,train=[],test=[])
    bound={}
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage=Path(tmp)/scene
        for k in splits: (stage/k).mkdir(parents=True)
        for subset,key in (("train","train_ids"),("test","val_ids")):
            rgb_set=set(splits["rgb"][key])
            th_set=set(splits["thermal"][key])
            for rgb,th in zip(order["rgb"],order["thermal"],strict=True):
                if (rgb in rgb_set)!=(th in th_set): raise ValueError("Modality membership mismatch")
                if rgb not in rgb_set: continue
                mr,mt=metadata["rgb"][rgb],metadata["thermal"][th]
                if mr["warp_id"]!=mt["warp_id"] or mr["camera_id"]!=mt["camera_id"]:
                    raise ValueError(f"RGB/thermal pair differs: {rgb},{th}")
                cam=read(source(raw/"rgb/camera"/(rgb+".json")))
                if cam["image_size"]!=[640,480] or cam["principal_point"]!=[320,240]:
                    raise ValueError("Inspect native dimensions/principal point before aligning")
                c2w=np.eye(4)
                c2w[:3,:3]=np.asarray(cam["orientation"]).T
                c2w[:3,3]=np.asarray(cam["position"])
                row=dict(rgb=rgb+".png",thermal=th+".png",timestamp=mr["warp_id"]/duration,
                         focal=cam["focal_length"]/2,c2w=c2w.tolist())
                for k in splits:
                    pic=source(raw/k/"images/1x"/row[k])
                    dest=stage/k/row[k]
                    with Image.open(pic) as im:
                        if im.size!=(640,480): raise ValueError(f"Original dimensions {im.size}")
                        im.resize((320,240)).convert("RGB").save(dest)
                    bound[dest.relative_to(stage).as_posix()]=sha(dest)
                manifest[subset].append(row)
        for sub in ("train","test"):
            if len(manifest[sub])!=duration: raise ValueError("Unexpected official count")
        count=copy_initial_cloud(raw/"rgb",stage/"points3d.ply")
        write(stage/"alignment.json",manifest)
        report.mkdir(parents=True,exist_ok=True)
        # Raw inputs are immutable and source SHA/CRC maps cover both splits as well as source cameras.
        shutil.copy2(raw/"download_manifest.json",report/"download_manifest.json")
        shutil.copy2(stage/"alignment.json",report/"alignment.json")
        write(report/"aligned_png_sha256.json",bound)
        record=dict(scene=scene,room=room,source_file_id=native_download["source_file_id"],
                    source_files=len(expected),train_frames=len(manifest["train"]),test_frames=len(manifest["test"]),
                    size=[320,240],config_sha256=sha(DTG/"arguments"/room/(scene+".py")),
                    original_files_manifest_sha256=sha(report/"download_manifest.json"),aligned_png_sha256=sha(report/"aligned_png_sha256.json"),
                    alignment_sha256=sha(stage/"alignment.json"),initial_points=count,initial_ply_sha256=sha(stage/"points3d.ply"),
                    source_initial_bin_sha256=sha(source(raw/"rgb/points3D.bin")),time_denominator=duration)
        if target.exists():
            raise FileExistsError(target)
        stage.rename(target)
        write(report/"validation.json",record)
        print(json.dumps(record))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene",choices=SCENES)
    prepare(parser.parse_args().scene)
