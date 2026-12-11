"""Export and reopen two native RGB-polished scenes, with per-view native base parity."""
import argparse
from datetime import datetime, timezone
import gc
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
from build_gaussian_cpu_blend import sha
from fit_native_rgb_polish import array_sha, training_rows
from fit_rgb_thermal_centers import read_npz
from gaussian_cpu_geometry import load_model
from gaussian_cpu_render import HEIGHT, ROOT, WIDTH, split_paths, to_png_codes
from gaussian_rgb_base import rgb_paths
from render_gaussian_center_update import export_candidate
from render_rgb_thermal_centers import export_rgb, rgb_frame

METHOD="native_rgb_polish"
ARMS=("matched_ir","pure_rgb")
PROTOCOL=ROOT/"reports/NATIVE_RGB_POLISH_PROTOCOL_zh.md"


def binding(split,report,art):
    n_train,n_test=(736,736) if split=="official" else (644,92)
    arms={}
    manifest_path=None
    file_hashes={}
    rgb_digests=None
    names=("render_rgb_thermal_centers.py","render_gaussian_center_update.py","render_gaussian_ir_consensus.py",
           "fit_native_rgb_polish.py","fit_rgb_thermal_centers.py","gaussian_cpu_render.py","gaussian_cpu_geometry.py",
           "gaussian_rgb_base.py","build_gaussian_cpu_blend.py")
    deps=[Path(__file__).resolve(),PROTOCOL,*(Path(__file__).with_name(p) for p in names)]
    source={str(p):sha(p) for p in deps}
    for arm,provider in zip(ARMS,(split_paths,rgb_paths),strict=True):
        base,native,manifest=provider(split)
        manifest=Path(manifest).resolve()
        if manifest_path is None:
            manifest_path=manifest
            manifest_hash=sha(manifest)
            data=json.loads(manifest.read_bytes())
            if (data["width"],data["height"],len(data["train"]),len(data["test"]))!=(WIDTH,HEIGHT,n_train,n_test):
                raise ValueError("Manifest dimensions or fold sizes differ")
            opt_rows,registered_hash=training_rows(manifest,split)
            if registered_hash!=manifest_hash:
                raise ValueError("Training manifest differs from its registered digest")
            optimization=[row["rgb"] for row in opt_rows]
            rows=data["test"]
            source[str(manifest)]=manifest_hash
        elif manifest_path!=manifest:
            raise ValueError("The starting models used different manifests")
        train_path=report/arm/"training.json"
        raw=train_path.read_bytes()
        fit=json.loads(raw)
        got=hashlib.sha256(raw).hexdigest()
        weights=art/arm/"delta.npz"
        if (fit["schema"]!=METHOD+".training.v1" or fit["status"]!="complete" or fit["split"]!=split or fit["arm"]!=arm
                or fit["checkpoint_sha256"]!=base["sha256"] or Path(fit["checkpoint_path"]).resolve()!=Path(base["path"]).resolve()
                or fit["manifest_sha256"]!=manifest_hash or Path(fit["manifest_path"]).resolve()!=manifest_path
                or fit["protocol_sha256"]!=source[str(PROTOCOL)] or fit["optimization_rgb_order"]!=optimization
                or set(fit["training_rgb_sha256"])!=set(optimization) or fit["thermal_images_opened"]!=0
                or (fit["optimization_views"],fit["optimization_epochs"],len(fit["epochs"]),fit["rgb_view_visits"])!=(n_train,3,3,n_train*3)
                or fit["epochs"][-1]["total_sha256"]!=fit["delta_means_sha256"]
                or weights.resolve()!=Path(fit["weights_path"]).resolve()):
            raise ValueError(f"Invalid fit identity for {arm}")
        if rgb_digests is None:
            rgb_digests=fit["training_rgb_sha256"]
            if any(sha(Path(p))!=h for p,h in rgb_digests.items()):
                raise ValueError("Optimization RGB files differ from their training receipt")
        elif fit["training_rgb_sha256"]!=rgb_digests:
            raise ValueError("The two fits did not see identical training RGB bytes")
        current=fit["source_sha256"]
        if any(p in source and source[p]!=v for p,v in current.items()):
            raise ValueError("Fit source bindings conflict with each other or with the renderer")
        source.update(current)
        source[str(train_path)]=got
        file_hashes[arm]=got
        arms[arm]=dict(fit=fit,checkpoint=base,native=Path(native).resolve(),weights=weights,fit_receipt=train_path)
    if any(sha(Path(p))!=d for p,d in source.items()):
        raise ValueError("Bound registration, source or training evidence changed")
    return arms,rows,dict(manifest=str(manifest_path),manifest_sha256=manifest_hash,sources_sha256=source,
                          fit_receipt_sha256=file_hashes)


def audit_codes(codes,native):
    raw=native.read_bytes()
    with Image.open(io.BytesIO(raw)) as image:
        if image.size!=(WIDTH,HEIGHT) or image.mode not in ("RGB","RGBA"):
            raise ValueError(f"Invalid native RGB PNG: {native}")
        reference=np.asarray(image.convert("RGB"))
    delta=np.abs(codes.astype(np.int16)-reference)
    mean,over=float(delta.mean()),float(np.mean(delta>2))
    return dict(mean_code_difference=mean,fraction_over_two=over,max_code_difference=int(delta.max()),
                native_sha256=hashlib.sha256(raw).hexdigest(),passed=mean<=.25 and over<=.001)


def render_arm(arm,info,rows,frames,stage):
    pure=arm=="pure_rgb"
    fit=info["fit"]
    ckpt=info["checkpoint"]
    base=load_model(ckpt["path"],ckpt["sha256"],rgb_only=pure)
    if base["means"].shape!=(fit["point_count"],3) or array_sha(base["means"])!=fit["initial_means_sha256"]:
        raise ValueError(f"The fitted {arm} point cloud does not match its native base")
    delta=read_npz(info["weights"],"delta_means",fit["weights_sha256"],base["means"].shape)
    final=np.add(base["means"],delta,dtype=np.float32)
    if array_sha(delta)!=fit["delta_means_sha256"] or array_sha(final)!=fit["final_means_sha256"]:
        raise ValueError(f"Delta or reconstructed native means differ for {arm}")
    dest=stage/"models"/arm/"candidate/final.pt"
    exporter=export_rgb if pure else export_candidate
    exported=exporter(Path(ckpt["path"]),ckpt["sha256"],final,dest)
    polished=load_model(dest,exported["sha256"],rgb_only=pure)
    if not np.array_equal(polished["means"],final):
        raise ValueError("Reopened native checkpoint did not preserve the fitted centers")
    exported.update(tensors_in_archive=9 if pure else 10,rendered_from_reopened_native_checkpoint=True)
    del delta,final
    folder=stage/"frames"/arm
    folder.mkdir(parents=True)
    for i,(row,f) in enumerate(zip(rows,frames,strict=True)):
        # Rendering receives camera, time and focal only; references are used after the base RGB has been produced.
        view={k:row[k] for k in ("c2w","timestamp","focal")}
        base_image,_=rgb_frame(base,view)
        base_codes=to_png_codes(base_image)
        f["native_audit"][arm]=audit_codes(base_codes,info["native"]/f["filename"])
        f["cpu_base_codes_sha256"][arm]=hashlib.sha256(base_codes.tobytes(order="C")).hexdigest()
        polished_image,_=rgb_frame(polished,view)
        path=folder/f["filename"]
        Image.fromarray(to_png_codes(polished_image)).save(path)
        f["png_sha256"][arm]=sha(path)
        if (i+1)%64==0 or i+1==len(rows):
            print(f"{arm}: rendered and audited {i+1}/{len(rows)}",flush=True)
    del polished,base
    gc.collect()
    return exported


def write_outputs(split,report,art,pred,arms,rows,bound):
    begin=time.monotonic()
    started=datetime.now(timezone.utc).isoformat()
    dest=report/"render"
    models={arm:art/arm/"candidate" for arm in ARMS}
    if any(p.exists() for p in (dest,pred,*models.values())):
        raise FileExistsError("An export, prediction folder or render receipt is already present")
    frames=[dict(index=i,filename=f"{i:05d}.png",timestamp=row["timestamp"],manifest_rgb_identity=row["rgb"],
                 manifest_thermal_identity=row["thermal"],native_audit={},cpu_base_codes_sha256={},png_sha256={})
            for i,row in enumerate(rows)]
    pred.parent.mkdir(parents=True,exist_ok=True)
    report.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=report,prefix="polish-render-") as tmp:
        stage=Path(tmp)
        candidates={}
        for arm in ARMS:
            candidates[arm]=render_arm(arm,arms[arm],rows,frames,stage)
            candidates[arm]["path"]=str(models[arm]/"final.pt")
        failed=[f["index"] for f in frames if any(not a["passed"] for a in f["native_audit"].values())]
        if any(sha(Path(p))!=h for p,h in bound["sources_sha256"].items()):
            raise ValueError("A bound training/render source changed during prediction")
        rec=dict(schema=METHOD+".render.v1",status="cpu_native_gate_failed" if failed else "complete",split=split,
                 pid=os.getpid(),started_utc=started,finished_utc=datetime.now(timezone.utc).isoformat(),seconds=time.monotonic()-begin,
                 **bound,fit_receipt={a:str(arms[a]["fit_receipt"]) for a in ARMS},
                 weights_sha256={a:arms[a]["fit"]["weights_sha256"] for a in ARMS},
                 checkpoints={a:arms[a]["checkpoint"] for a in ARMS},candidate_checkpoints=candidates,
                 native_render_roots={a:str(arms[a]["native"]) for a in ARMS},pred_root=str(pred),
                 frames=frames,cpu_native_failed_indices=failed,quality_claims_allowed=not failed)
        receipt=stage/"render"
        receipt.mkdir()
        (receipt/"render.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n",encoding="utf8")
        transfers=[(stage/"models"/arm/"candidate",models[arm]) for arm in ARMS]+[(stage/"frames",pred),(receipt,dest)]
        published=[]
        try:
            for source,target in transfers:
                target.parent.mkdir(parents=True,exist_ok=True)
                source.rename(target)
                published.append((target,source))
        except OSError:
            for target,source in reversed(published):
                target.rename(source)
            raise
    return int(bool(failed))


def run(split):
    report=ROOT/f"reports/{METHOD}_20261118"/split
    art=ROOT/"artifacts"/METHOD/split
    pred=ROOT/f"output/{METHOD}_20261118"/split
    arms,rows,bound=binding(split,report,art)
    return write_outputs(split,report,art,pred,arms,rows,bound)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--split",choices=("seed0","seed1","official"),default="seed0")
    raise SystemExit(run(cli.parse_args().split))
