"""Export only the canonical centers and render the explicitly reopened official DTG model."""
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import time

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

import numpy as np
from PIL import Image
from build_gaussian_cpu_blend import ROOT, sha
from gaussian_rgb_base import OFFICIAL_MANIFEST

DIR=ROOT/"reports/dtg_polish_20261123"
ART=ROOT/"artifacts/dtg_rgb_polish/official"
OLD=ROOT.parent/"DTG/output/hairdryer_dark_30k_s0"
NATIVE=ART/"native"
REL=Path("point_cloud/iteration_30000")
PRED=ROOT/"output/dtg_polish_20261123/official/renders"
MANIFEST=ROOT.parent/"FasterGS4D_DTG_Aligned/data/HairDryerDark/alignment.json"


def export_ply(src,delta, *, expected_points=30606):
    stream=io.BytesIO(src)
    lines=[]
    while True:
        line=stream.readline()
        if not line or stream.tell()>100000: raise ValueError("Unexpected DTG PLY header")
        lines.append(line.decode("ascii").strip())
        if lines[-1]=="end_header": break
    props=[s.split() for s in lines if s.startswith("property ")]
    if ("format binary_little_endian 1.0" not in lines or f"element vertex {expected_points}" not in lines
            or any(p[1]!="float" for p in props) or [p[2] for p in props[:3]]!=["x","y","z"]):
        raise ValueError("Unsupported native point layout")
    offset=stream.tell()
    raw=bytearray(src)
    before=np.frombuffer(src,dtype="<f4",offset=offset).reshape(expected_points,len(props))
    after=np.frombuffer(raw,dtype="<f4",offset=offset).reshape(before.shape)
    if delta.shape!=(expected_points,3) or delta.dtype!=np.float32 or not np.isfinite(delta).all():
        raise ValueError("Invalid center displacements")
    centers=np.add(before[:,:3],delta,dtype=np.float32)
    after[:,:3]=centers
    if not np.array_equal(after[:,3:].view(np.uint32),before[:,3:].view(np.uint32)):
        raise ValueError("Frozen parameters changed")
    return raw,centers


def run():
    from dtg_polish_forward import load_scene, render_scene
    from gaussian_cpu_render import to_png_codes
    started=time.monotonic()
    tr=DIR/"official/training.json"
    fit=json.loads(tr.read_bytes())
    delta_path=ART/"delta.npz"
    if sha(MANIFEST)!=OFFICIAL_MANIFEST or fit["weights_sha256"]!=sha(delta_path):
        raise ValueError("Changed official inputs")
    src=OLD/REL/"point_cloud.ply"
    if sha(src)!="1d546f040c6c8681a887191a2e25d5521c7351f5427ab96ead5889bae038b925":
        raise ValueError("Unexpected source PLY")
    with np.load(delta_path,allow_pickle=False) as weights:
        raw,expected=export_ply(src.read_bytes(),weights["delta_means"])
    native_files={REL/"point_cloud.ply":raw,REL/"deformation.pth":(OLD/REL/"deformation.pth").read_bytes(),
                  Path("cfg_args"):(OLD/"cfg_args").read_bytes()}
    # Existing files can be reused only when they exactly match the trained model.
    for rel,data in native_files.items():
        dst=NATIVE/rel
        dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.exists():
            if dst.read_bytes()!=data: raise ValueError(f"Changed exported file {dst}")
        else: dst.write_bytes(data)
    ply=NATIVE/REL/"point_cloud.ply"
    scene=load_scene(ply_path=ply)
    if not np.array_equal(scene["means"],expected):
        raise ValueError("Reopened native model did not preserve canonical centers")
    manifest=json.loads(MANIFEST.read_bytes())
    rows=manifest["test"]
    if len(rows)!=736 or PRED.exists() or (DIR/"render.json").exists():
        raise ValueError("Unexpected test count or existing outputs")
    PRED.parent.mkdir(parents=True,exist_ok=True)
    hashes={}
    with tempfile.TemporaryDirectory(dir=PRED.parent,prefix="render-") as tmp:
        images=Path(tmp)/"frames"
        images.mkdir()
        for i,row in enumerate(rows):
            image=render_scene(scene,{k:row[k] for k in ("c2w","focal","timestamp")})
            if image.shape!=(240,320,3) or not np.isfinite(image).all(): raise ValueError("Invalid DTG prediction")
            name=f"{i:05d}.png"
            Image.fromarray(to_png_codes(image)).save(images/name)
            hashes[name]=sha(images/name)
            if (i+1)%64==0 or i+1==len(rows): print(f"DTG refined render {i+1}/736",flush=True)
        result=dict(status="complete",pid=os.getpid(),pred_root=str(PRED),png_sha256=hashes,
                    manifest_sha256=sha(MANIFEST),checkpoint_path=str(ply),checkpoint_sha256=sha(ply),
                    model_sha256={str(p):sha(NATIVE/p) for p in native_files},original_ply_sha256=sha(src),
                    fit_sha256=sha(tr),weights_sha256=sha(delta_path),frames=len(rows),
                    reloaded_centers_sha256=hashlib.sha256(expected.tobytes()).hexdigest(),seconds=time.monotonic()-started)
        images.rename(PRED)
    (DIR/"render.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    run()
