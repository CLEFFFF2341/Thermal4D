"""Export a native nine-tensor RGB checkpoint and render all registered center-update arms."""
import argparse
import binascii
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
import time
import zipfile

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

import numpy as np
from PIL import Image
from fit_rgb_thermal_centers import ARMS, HEADS, METHOD, read_npz, roots
from gaussian_cpu_geometry import _read_arrays, load_model
from gaussian_cpu_render import ROOT, HEIGHT, WIDTH, _rgb_sh, blend, compare_native, project, to_png_codes
from gaussian_rgb_base import rgb_paths, verified_calibration
from render_gaussian_center_update import means_entry
from render_gaussian_ir_consensus import _locate_patch
from train_ir_detail_filter import sha


def export_rgb(source,source_hash,expected,destination):
    """Patch only the original, aligned spatial means storage and its CRC fields."""
    if expected.dtype!=np.float32 or expected.ndim!=2 or expected.shape[1]!=3 or not np.isfinite(expected).all():
        raise ValueError("Expected finite [N,3] float32 final means")
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    payload=memoryview(np.ascontiguousarray(expected,dtype="<f4")).cast("B")
    crc=struct.pack("<I",binascii.crc32(payload))
    with tempfile.TemporaryDirectory(dir=destination.parent,prefix="export-") as tmp:
        stage=Path(tmp)/"final.pt"
        shutil.copyfile(source,stage)
        if sha(stage)!=source_hash:
            raise ValueError("Base checkpoint contents changed")
        with stage.open("r+b") as f:
            with zipfile.ZipFile(f) as z:
                entry=means_entry(z,expected.shape)
                offset,crc_offsets=_locate_patch(f,z,entry)
            f.seek(offset)
            f.write(payload)
            for pos in crc_offsets:
                f.seek(pos)
                f.write(crc)
        members={}
        with zipfile.ZipFile(source) as orig,zipfile.ZipFile(stage) as new:
            if orig.namelist()!=new.namelist():
                raise ValueError("Native archive member list changed")
            for name in orig.namelist():
                with new.open(name) as r:
                    digest=hashlib.file_digest(r,"sha256").hexdigest()
                if name==entry.filename:
                    want=hashlib.sha256(payload).hexdigest()
                else:
                    with orig.open(name) as r:
                        want=hashlib.file_digest(r,"sha256").hexdigest()
                if digest!=want:
                    raise ValueError(f"Incorrect native member {name}")
                members[name]=digest
        digest=sha(stage)
        arrays,_=_read_arrays(stage,digest,rgb_only=True)
        if not np.array_equal(arrays["means"],expected):
            raise ValueError("Pure-RGB native means did not round-trip")
        del arrays
        stage.rename(destination)
    return dict(path=str(destination.resolve()),base_sha256=source_hash,sha256=digest,bytes=destination.stat().st_size,
                means_entry=entry.filename,member_sha256=members,load_model_means_equal=True,
                tensors_in_archive=9,torch_runtime_tested=False)


def rgb_frame(model,row):
    ids,splat,position=project(model,row)
    colors=_rgb_sh(model,ids,position)
    image,t=blend(splat,colors,np.zeros(3,np.float32),HEIGHT,WIDTH)
    if not np.isfinite(image).all() or not np.isfinite(t).all():
        raise ArithmeticError("Nonfinite RGB render")
    return np.clip(image,0,1),len(ids)


def render(split):
    begin=time.monotonic()
    utc=datetime.now(timezone.utc).isoformat()
    root,art=roots(split)
    pred=ROOT/f"output/{METHOD}_20261118"/split
    dest=art/"candidate/final.pt"
    out=root/"render/render.json"
    groups=("rgb_base",*ARMS)
    if out.exists() or dest.exists() or any((pred/g).exists() for g in groups):
        raise FileExistsError("Existing native export, rendered images or receipt")
    ckpt,native,manifest=rgb_paths(split)
    baseline=verified_calibration(split)
    fitfile=root/"training.json"
    fit=json.loads(fitfile.read_bytes())
    if (fit["schema"]!=METHOD+".training.v1" or fit["status"]!="complete" or fit["split"]!=split
            or fit["checkpoint_sha256"]!=ckpt["sha256"] or fit["manifest_sha256"]!=sha(manifest)
            or fit["optimization_views"]!=(736 if split=="official" else 644) or fit["optimization_epochs"]!=3
            or set(fit["weights_sha256"])!=set(ARMS) or Path(fit["weights_dir"]).resolve()!=(art/"centers").resolve()
            or Path(fit["checkpoint_path"]).resolve()!=Path(ckpt["path"]).resolve()
            or Path(fit["manifest_path"]).resolve()!=manifest.resolve()
            or Path(fit["heads_receipt"]).resolve()!=(root/"heads.json").resolve() or sha(fit["heads_receipt"])!=fit["heads_receipt_sha256"]):
        raise ValueError("Center fit identity differs from the selected pure RGB checkpoint and fold")
    if any(sha(p)!=d for p,d in fit["source_sha256"].items()):
        raise ValueError("Fit source binding changed")
    head=json.loads(Path(fit["heads_receipt"]).read_bytes())
    if fit["thermal_sidecars_sha256"]!=head["weights_sha256"] or set(head["weights_sha256"])!=set(HEADS):
        raise ValueError("Sidecar heat head identity mismatch")
    sidecars={g:dict(path=str(art/"heads"/f"{g}.npz"),sha256=head["weights_sha256"][g]) for g in HEADS}
    if any(sha(v["path"])!=v["sha256"] for v in sidecars.values()):
        raise ValueError("Stored heat-head sidecar changed")
    base=load_model(ckpt["path"],ckpt["sha256"],rgb_only=True)
    if fit["point_count"]!=len(base["means"]):
        raise ValueError("Wrong point count")
    scenes={"rgb_base":base}
    for arm in ARMS:
        delta=read_npz(art/"centers"/f"{arm}.npz","delta_means",fit["weights_sha256"][arm],base["means"].shape)
        scenes[arm]=dict(base,means=np.add(base["means"],delta,dtype=np.float32))
    exported=export_rgb(Path(ckpt["path"]),ckpt["sha256"],scenes["candidate"]["means"],dest)
    scenes["candidate"]=load_model(dest,exported["sha256"],rgb_only=True)
    calibration_path=ROOT/f"reports/gaussian_rgb_base_20261118/{split}.json"
    deps=[Path(__file__).resolve(),*(Path(__file__).with_name(p) for p in ("fit_rgb_thermal_centers.py",
          "gaussian_rgb_base.py","gaussian_cpu_geometry.py","gaussian_cpu_render.py","render_gaussian_center_update.py",
          "render_gaussian_ir_consensus.py")),fitfile,root/"heads.json",calibration_path]
    sources={str(p):sha(p) for p in deps}
    sources.update(baseline["sources"])
    rows=json.loads(manifest.read_bytes())["test"]
    if len(rows)!=(736 if split=="official" else 92):
        raise ValueError("Unexpected held-out view count")
    for g in groups:
        (pred/g).mkdir(parents=True,exist_ok=False)
    frames=[]
    for i,row in enumerate(rows):
        name=f"{i:05d}.png"
        hashes,counts={},{}
        for g in groups:
            image,counts[g]=rgb_frame(scenes[g],row)
            if g=="rgb_base":
                audit=compare_native(image,native/name)
            path=pred/g/name
            Image.fromarray(to_png_codes(image)).save(path)
            hashes[g]=sha(path)
        frames.append(dict(index=i,filename=name,timestamp=row["timestamp"],manifest_rgb_identity=row["rgb"],
                           native_audit=audit,png_sha256=hashes,projected=counts))
        if (i+1)%32==0 or i+1==len(rows):
            print(f"{split}: rendered {i+1}/{len(rows)} RGB views",flush=True)
    failed=[f["index"] for f in frames if not f["native_audit"]["passed"]]
    if any(sha(p)!=d for p,d in sources.items()):
        raise ValueError("A bound model/rendering input changed")
    result=dict(schema=METHOD+".render.v1",split=split,status="cpu_native_gate_failed" if failed else "complete",
                checkpoint=ckpt,manifest=str(manifest),manifest_sha256=sha(manifest),point_count=len(base["means"]),
                fit_receipt=str(fitfile),fit_receipt_sha256=sha(fitfile),weights_root=fit["weights_dir"],weights_sha256=fit["weights_sha256"],
                heads_receipt=fit["heads_receipt"],heads_receipt_sha256=fit["heads_receipt_sha256"],
                pred_root=str(pred),native_render_root=str(native),calibration=str(calibration_path),calibration_sha256=sha(calibration_path),
                quality_claims_allowed=not failed,cpu_native_failed_indices=failed,frames=frames,thermal_sidecars=sidecars,
                candidate_checkpoint=exported,candidate_rendered_from_reloaded_native_checkpoint=True,
                sources_sha256=sources,started_utc=utc,finished_utc=datetime.now(timezone.utc).isoformat(),
                elapsed_seconds=time.monotonic()-begin,pid=os.getpid())
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    return int(bool(failed))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--split",choices=("seed0","seed1","official"),default="seed0")
    args=cli.parse_args()
    raise SystemExit(render(args.split))
