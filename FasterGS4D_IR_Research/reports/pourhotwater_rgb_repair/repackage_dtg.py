"""Stage the recovered pinhole cameras for stock DTG without reading any RGB or IR pixels."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
from plyfile import PlyData

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RAW=ROOT.parent/"dataset/dtg/PourHotWater"
SFM=ROOT/"reports/pourhotwater_rgb_sfm"
ARCHIVE=ROOT/"reports/generalization_20261124/PourHotWater/dtg"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def immutable_bytes(path,raw):
    if path.exists():
        if path.read_bytes()!=raw:
            raise ValueError(f"Conflicting existing camera or metadata: {path}")
    else:
        path.write_bytes(raw)


def junction(dst,src):
    if not dst.exists():
        subprocess.run(["powershell","-NoProfile","-Command",
                        "New-Item -ItemType Junction -Path $env:RGB_SFM_IMAGE_LINK -Target $env:RGB_SFM_IMAGE_SOURCE -ErrorAction Stop | Out-Null"],
                       check=True,env=dict(os.environ,RGB_SFM_IMAGE_LINK=str(dst),RGB_SFM_IMAGE_SOURCE=str(src)))
    assert dst.resolve()==src.resolve()


def stage(dense):
    # Load only the native Camera class. Importing DTG.scene would also initialize the GPU dependencies.
    spec=importlib.util.spec_from_file_location("dtg_camera",ROOT.parent/"DTG/scene/utils.py")
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    manifest_path=SFM/"dataset/alignment.json"
    manifest=json.loads(manifest_path.read_bytes())
    shape=(manifest["width"],manifest["height"])
    assert shape==(320,240)
    reg=json.loads((SFM/"registration.json").read_bytes())
    assert digest(manifest_path)==reg["alignment_sha256"]
    cloud=(ROOT/"reports/pourhotwater_sfm_anchors/points3d.ply" if dense else SFM/"dataset/points3d.ply")
    if not dense:
        assert digest(cloud)==reg["points_sha256"]
    initial=PlyData.read(cloud)["vertex"].data
    xyz=np.column_stack([initial[k] for k in "xyz"])
    variant="dense" if dense else "sparse"
    dst=ROOT/".runtime/pourhotwater_rgb_sfm/dtg_dataset"/variant/"PourHotWater"
    dst.mkdir(parents=True,exist_ok=True)
    geo=np.vstack([xyz,np.array([v["c2w"] for v in manifest["train"]])[:,:3,3]])
    bounds=np.quantile(geo,[0,1],axis=0)
    scene=dict(scale=1/np.linalg.norm(bounds[1]-bounds[0]),center=bounds.mean(axis=0).tolist(),
               bbox=bounds.tolist(),near=.01,far=100.)
    checks=[]
    full_sha=hashlib.sha256()
    for band in ("rgb","thermal"):
        folder=dst/band
        cams=folder/"camera"
        cams.mkdir(parents=True,exist_ok=True)
        for item in ("dataset.json","metadata.json"):
            immutable_bytes(folder/item,(RAW/band/item).read_bytes())
        immutable_bytes(folder/"scene.json",(json.dumps(scene,indent=2)+"\n").encode())
        junction(folder/"images",RAW/band/"images")
        split=json.loads((folder/"dataset.json").read_bytes())
        meta=json.loads((folder/"metadata.json").read_bytes())
        for part,key in (("train","train_ids"),("test","val_ids")):
            allowed=set(split[key])
            native_ids=[k for k in split["ids"] if k in allowed]
            assert native_ids==[Path(v[band]).stem for v in manifest[part]]
            for i,(stem,row) in enumerate(zip(native_ids,manifest[part],strict=True)):
                supplied=np.array(row["c2w"])
                assert meta[stem]["warp_id"]==i and row["timestamp"]==i/808
                # RGB and thermal have a common pose in native format_hyper_dual_data.
                params=dict(orientation=supplied[:3,:3].T.tolist(),position=supplied[:3,3].tolist(),
                            focal_length=row["focal"]*2,principal_point=[320.,240.],skew=0.,pixel_aspect_ratio=1.,
                            radial_distortion=[0.,0.,0.],tangential_distortion=[0.,0.],image_size=[640,480])
                raw=(json.dumps(params,separators=(",",":"))+"\n").encode()
                full_sha.update((band+"/"+stem+"\n").encode()+raw)
                path=cams/(stem+".json")
                immutable_bytes(path,raw)
                cam=mod.Camera.from_json(str(path))
                assert tuple(cam.image_size)==(640,480) and cam.focal_length/2==row["focal"]
                assert list(cam.principal_point)==[320,240]
                assert (folder/"images/1x"/(stem+".png")).is_file()
                c2w=np.eye(4)
                c2w[:3,:3]=cam.orientation.T
                c2w[:3,3]=cam.position
                checks.append(np.abs(c2w-supplied).max())
        dest=folder/"points3D.ply"
        if not dest.exists():
            shutil.copyfile(cloud,dest)
        assert digest(dest)==digest(cloud)
    assert len(checks)==3232 and np.max(checks)<1e-6
    proto=json.loads((ARCHIVE/"protocol.json").read_bytes())["native_args"]["train"]
    args=proto[:proto.index("--start_checkpoint")] if "--start_checkpoint" in proto else proto.copy()
    args[args.index("-s")+1]=str(dst)
    args[args.index("--model_path")+1]=str(ROOT/"output/pourhotwater_rgb_repair"/("dtg_"+variant+"_30k_s0"))
    args[args.index("--expname")+1]="PourHotWater_sfm_"+variant+"_dtg_30k_s0"
    command=[str(ROOT.parent/"FasterGS4D_IR/.conda/nerficg/python.exe"),"-X","utf8","-B",str(ROOT.parent/"DTG/deployment/run.py"),*args]
    info=dict(variant=variant, dataset=str(dst),stage="metadata only; no training or evaluation launched",source_alignment_sha256=digest(manifest_path),
              initial_ply_sha256=digest(cloud),points=len(initial),cameras_reloaded_using_DTG_Camera=len(checks),
              max_abs_c2w_roundtrip=float(max(checks)),camera_file_set_sha256=full_sha.hexdigest(),rgb_or_thermal_pngs_decoded=0,
              original_dtg_options_with_new_paths_fresh_start=command)
    (HERE/("dtg_dataset_"+variant+".json")).write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")
    print({k:v for k,v in info.items() if k!="original_dtg_options_with_new_paths_fresh_start"})


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--dense",action="store_true")
    stage(cli.parse_args().dense)
