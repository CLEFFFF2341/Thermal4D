"""Check saved training, native models, exact PNGs, scores and measured stage exits."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import zipfile

for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ART=ROOT/"artifacts/rgb_thermal_alternation/seed0"
sys.path.insert(0,str(ROOT/"deployment"))
import evaluate_temporal_anchor_filter as score
from evaluate_rgb_thermal_alternation import gates

ARMS=("candidate","rgb_only","wrongtime")
RENDERS=(*ARMS,"rgb_base")
FILES={"heads":"heads.json","centers":"training.json","render":"render/render.json","quality":"quality/result.json"}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def processes(status):
    results={}
    for key,path in FILES.items():
        stage=HERE/"process"/key
        start,end=read(stage/"launch.json"),read(stage/"exit.json")
        receipt=read(HERE/path)
        proof=status["stages"][key]
        assert all(end[k]==v for k,v in start.items())
        assert end["actual_exit_code"]==0 and end["pid"]==receipt["pid"]==proof["pid"]
        assert proof["exit_sha256"]==sha(stage/"exit.json") and proof["result_sha256"]==sha(HERE/path)
        a,b=[datetime.fromisoformat(end[k].replace("Z","+00:00")) for k in ("started_utc","finished_utc")]
        assert a<=b
        for k in ("stdout","stderr"):
            p=stage/(k+".log")
            expected=end[k+"_sha256"] if key=="heads" else end["streams_sha256"][str(p)]
            assert Path(end[k])==p and sha(p)==expected
        if key!="heads":
            assert (end["stage"],end["split"],end["controller_pid"])==(key,"seed0",status["controller_pid"])
            assert sha(end["command"][2])==end["entrypoint_sha256"] and sha(end["command"][0])==end["executable_sha256"]
        results[key]=dict(pid=end["pid"],actual_exit_code=0,elapsed_seconds=(b-a).total_seconds(),
                          stdout_bytes=(stage/"stdout.log").stat().st_size,stderr_bytes=(stage/"stderr.log").stat().st_size,
                          exit_sha256=proof["exit_sha256"],result_sha256=proof["result_sha256"])
    return results


def model_assets(fit,render):
    n=fit["point_count"]
    assert fit["optimization_epochs"]==3 and fit["optimization_views"]==644
    assert [r["gradient_calls"] for r in fit["rounds"]]==[644,1932,1932]
    assert all(Path(p).is_file() and sha(p)==s for p,s in fit["training_image_sha256"].items())
    assert len(fit["training_image_sha256"])==1288
    assert fit["heads_receipt_sha256"]==sha(fit["heads_receipt"])
    assert render["fit_receipt_sha256"]==sha(HERE/"training.json") and render["weights_sha256"]==fit["weights_sha256"]
    assets={}
    for folder,key,epoch in (("first_step","first_step_sha256",0),("centers","weights_sha256",2)):
        for arm in ARMS:
            p=ART/folder/f"{arm}.npz"
            h=sha(p)
            assert h==fit[key][arm]
            with np.load(p,allow_pickle=False) as npz:
                assert npz.files==["delta_means"]
                delta=npz["delta_means"]
            assert delta.shape==(n,3) and delta.dtype==np.float32 and np.isfinite(delta).all()
            raw=hashlib.sha256(delta.tobytes()).hexdigest()
            s=fit["rounds"][epoch]["arms"][arm]
            assert raw==s["total_delta_sha256"] and np.any(delta,axis=1).sum()==s["nonzero_total_points"]
            if epoch==0:
                assert raw==s["step_sha256"]
            assets[p.relative_to(ART).as_posix()]=dict(bytes=p.stat().st_size,sha256=h)
    rec=render["candidate_checkpoint"]
    orig,p=Path(fit["checkpoint_path"]),Path(rec["path"])
    assert p==ART/"candidate/final.pt" and sha(p)==rec["sha256"] and p.stat().st_size==rec["bytes"]
    assert rec["base_sha256"]==fit["checkpoint_sha256"]==sha(orig)
    assert render["candidate_rendered_from_reloaded_native_checkpoint"] and rec["tensors_in_archive"]==9
    with np.load(ART/"centers/candidate.npz",allow_pickle=False) as npz:
        delta=npz["delta_means"]
    with zipfile.ZipFile(orig) as base,zipfile.ZipFile(p) as out:
        assert base.namelist()==out.namelist()==list(rec["member_sha256"])
        for k in out.namelist():
            with out.open(k) as f:
                assert hashlib.file_digest(f,"sha256").hexdigest()==rec["member_sha256"][k]
            if k==rec["means_entry"]:
                base_xyz=np.frombuffer(base.read(k),dtype="<f4").reshape(n,3)
                out_xyz=np.frombuffer(out.read(k),dtype="<f4").reshape(n,3)
                assert np.array_equal(np.add(base_xyz,delta,dtype=np.float32),out_xyz)
            else:
                with base.open(k) as f:
                    assert hashlib.file_digest(f,"sha256").hexdigest()==rec["member_sha256"][k]
    assets["candidate/final.pt"]=dict(bytes=rec["bytes"],sha256=rec["sha256"])
    return assets


def zip_renders(paths, expected, build):
    dest=ART/"renders.zip"
    if build and not dest.is_file():
        with tempfile.TemporaryDirectory(dir=ART) as tmp:
            stage=Path(tmp)/dest.name
            with zipfile.ZipFile(stage,"x") as archive:
                for name,path in paths.items():
                    buf=path.read_bytes()
                    assert hashlib.sha256(buf).hexdigest()==expected[name]
                    info=zipfile.ZipInfo(name,(1980,1,1,0,0,0))
                    info.create_system=0
                    archive.writestr(info,buf)
            stage.rename(dest)
    with zipfile.ZipFile(dest) as z:
        assert z.namelist()==list(paths)
        for name in z.namelist():
            assert hashlib.sha256(z.read(name)).hexdigest()==expected[name]
    return dict(bytes=dest.stat().st_size,sha256=sha(dest),original_pngs=len(paths))


def evaluate_saved(fit,render,quality,build):
    qp=HERE/"quality"
    assert sha(qp/"inputs.json")==quality["inputs_sha256"] and sha(qp/"per_view.json")==quality["per_view_sha256"]
    inputs,rows=read(qp/"inputs.json"),read(qp/"per_view.json")
    names=[f"{i:05d}.png" for i in range(92)]
    assert names==list(rows) and len(render["frames"])==92
    assert render["quality_claims_allowed"] and not render["cpu_native_failed_indices"]
    assert all(sha(path)==h for path,h in inputs["manifest_ground_truth_sha256"].items())
    for folder,items in inputs["png_sha256"].items():
        assert names==list(items)
        assert all(sha(Path(inputs["folders"][folder])/name)==h for name,h in items.items())
    for arm,obj in quality["table"].items():
        restored=score.summary_arm([r[arm] for r in rows.values()],len(rows)*320*240,len(rows)*3*(319*240+239*320))
        assert obj==restored,arm
    check=gates("seed0",quality["table"])
    assert check==quality["stage_gates"] and not quality["stage_all_pass"]
    assert sum(check.values())==10==quality["stage_passed"] and [k for k,v in check.items() if not v]==["E<wrongtime"]
    files,identities={},{}
    for arm in RENDERS:
        for i,name in enumerate(names):
            f=render["frames"][i]
            assert f["index"]==i and f["filename"]==name and f["native_audit"]["passed"]
            h=f["png_sha256"][arm]
            assert h==inputs["png_sha256"][arm][name]
            assert f["native_audit"]["native_sha256"]==inputs["png_sha256"]["val_rgb"][name]
            key=f"{arm}/{name}"
            files[key]=Path(render["pred_root"])/arm/name
            identities[key]=h
    archive=zip_renders(files,identities,build)
    return dict(png_identities_checked=sum(map(len,inputs["png_sha256"].values())),
                manifest_ground_truth_files_checked=len(inputs["manifest_ground_truth_sha256"]),
                model_frame_scores=len(rows)*len(quality["table"]),native_rgb_frames_verified=92,
                failed_conditions=[k for k,v in check.items() if not v]),archive


def verify(build):
    status=read(HERE/"status.json")
    assert status["status"]=="scientific_stop" and status["stage"]=="quality" and list(status["stages"])==list(FILES)
    assert status["protocol_sha256"]==sha(ROOT/"reports/RGB_THERMAL_ALTERNATION_PROTOCOL_zh.md")
    assert not (HERE/"lpips").exists() and not (HERE/"process/lpips").exists()
    fit,render,q=map(lambda f:read(HERE/f),["training.json","render/render.json","quality/result.json"])
    stages=processes(status)
    assets=model_assets(fit,render)
    counts,assets["renders.zip"]=evaluate_saved(fit,render,q,build)
    return dict(status="verified",terminal=status["status"],status_sha256=sha(HERE/"status.json"),
                split="seed0",controller_pid=status["controller_pid"],stages=stages,points=fit["point_count"],
                native_checkpoint_changed_storage=render["candidate_checkpoint"]["means_entry"],
                checked_training_image_files=len(fit["training_image_sha256"]),artifacts=assets,quality=counts)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build",action="store_true",help="Create the PNG archive if missing")
    cli.add_argument("--save",action="store_true",help="Write the verified archive inventory")
    args=cli.parse_args()
    result=verify(args.build)
    if args.save:
        (HERE/"archive_verification.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(result,indent=2,allow_nan=False))
