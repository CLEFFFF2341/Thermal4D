"""Archive the final uint8 primary predictions as native-sized PNGs, verifying every decoded image."""
import argparse
from io import BytesIO
from pathlib import Path
import os
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image

from virtual.prepare import HERE as VIRTUAL, ROOT, read, save, sha

HERE=VIRTUAL.parent


def archive(scene, label=None):
    if label:
        src=HERE/"transport/variants"/label
        binding=read(src/"binding.json")
        if binding["scene"]!=scene:
            raise ValueError(f"Scene mismatch for {label}")
        seed=binding["faster_seed"]
        work=ROOT/".runtime/dynamic_foreground_20261208/transport/variants"/label/"outputs"/scene
    else:
        seed=0
        src=HERE/"transport"
        work=ROOT/".runtime/dynamic_foreground_20261208/transport/bands"/scene
    dest=ROOT/"artifacts/dynamic_foreground_20261208/multiband"/scene/f"seed{seed}"/"test_rgb.zip"
    out=HERE/"archives"/scene/f"seed{seed}.json"
    signature=read(src/(scene+"_bands.json"))["per_prediction_sha256"]["faster_ir"]
    raw=work/"faster_ir.npy"
    if sha(raw)!=signature:
        raise ValueError(f"Candidate prediction hash mismatch: {raw}")
    frames=np.load(raw,mmap_mode="r")
    assert frames.shape[1:]==(240,320,3) and frames.dtype==np.uint8
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and out.exists() and read(out)["archive_sha256"]==sha(dest) and read(out)["uint8_npy_sha256"]==signature:
        return
    if dest.exists():
        raise ValueError(f"Unmatched existing archive: {dest}")
    pending=dest.with_suffix(".pending")
    with ZipFile(pending,"w") as z:
        for i,frame in enumerate(frames):
            f=BytesIO()
            Image.fromarray(frame).save(f,format="PNG",compress_level=1)
            z.writestr(ZipInfo(f"{i:05d}.png"),f.getvalue())
    with ZipFile(pending) as z:
        assert len(z.infolist())==len(frames)
        for i,frame in enumerate(frames):
            with Image.open(BytesIO(z.read(f"{i:05d}.png"))) as png:
                assert np.array_equal(frame,np.asarray(png))
    os.replace(pending,dest)
    save(out,dict(scene=scene,seed=seed,frames=len(frames),size=[320,240],dtype="uint8 RGB",
         byte_exact_decode=True,archive=dest.relative_to(ROOT).as_posix(),archive_sha256=sha(dest),
         uint8_npy_sha256=signature,score_sha256=sha(src/(scene+"_bands.json"))))
    print(scene,seed,len(frames),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scenes",nargs="+")
    p.add_argument("--label")
    args=p.parse_args()
    for name in args.scenes:
        archive(name,args.label or ("pour0" if name=="PourHotWater" else None))
