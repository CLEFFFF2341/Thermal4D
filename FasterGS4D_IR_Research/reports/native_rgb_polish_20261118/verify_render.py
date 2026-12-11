"""Exercise both native archive formats, full public render entry and pixel provenance on toy scenes."""
from hashlib import sha256
import gc
import io
import json
from pathlib import Path
import pickle
import runpy
import sys
import tempfile
from unittest.mock import patch
import zipfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"deployment"))
import render_native_rgb_polish as job
from PIL import Image
import numpy as np


def matched_fixture(pure,destination):
    """Add a genuine 10th TensorLayout and distinct native RGB data to the 9-tensor fixture."""
    def frag(o):
        return pickle.dumps(o,protocol=2)[2:-1]
    heat=np.arange(9,dtype=np.float32).reshape(3,1,3)/9
    tensor=(frag("gaussians.thermal_dc")+b"ctorch._utils\n_rebuild_tensor_v2\n(("+frag("storage")+
            b"ctorch\nFloatStorage\n"+frag("9")+frag("cpu")+frag(9)+b"tQ"+frag(0)+frag((3,1,3))+
            frag((3,3,1))+b"\x89NtR")
    with zipfile.ZipFile(pure) as z,zipfile.ZipFile(destination,"x") as new:
        for name in z.namelist():
            content=z.read(name)
            if name.endswith("/data.pkl"):
                assert content.endswith(b"uu.")
                content=content[:-3]+tensor+b"uu."
            elif name=="final/data/2":
                content=(np.frombuffer(content,dtype="<f4")+np.float32(.21)).tobytes()
            new.writestr(name,content)
        new.writestr("final/data/9",heat.tobytes())


def create_arms(root,manifest,train,views):
    fold=root/"reports/native_rgb_polish_20261118/seed0"
    art=root/"artifacts/native_rgb_polish/seed0"
    specs={}
    pure=root/"pure_rgb.pt"
    make=runpy.run_path(str(ROOT/"reports/rgb_thermal_alternation_20261118/verify_centers.py"))["toy_native"]
    make(pure)
    matched_fixture(pure,root/"matched_ir.pt")
    for arm in job.ARMS:
        raw=root/(arm+".pt")
        ck=dict(path=str(raw),sha256=job.sha(raw))
        base=job.load_model(raw,ck["sha256"],rgb_only=arm=="pure_rgb")
        delta=np.zeros_like(base["means"],subok=False)
        delta[:,0]=.009 if arm=="pure_rgb" else -.006
        wpath=art/arm/"delta.npz"
        wpath.parent.mkdir(parents=True)
        np.savez_compressed(wpath,delta_means=delta)
        h=job.array_sha(delta)
        native=root/("native_"+arm)
        native.mkdir()
        pngs=[]
        for row in views[:2]:
            image,_=job.rgb_frame(base,row)
            b=io.BytesIO()
            Image.fromarray(job.to_png_codes(image)).save(b,format="PNG")
            pngs.append(b.getvalue())
        for i in range(92):
            (native/f"{i:05d}.png").write_bytes(pngs[i%2])
        fit=dict(schema=job.METHOD+".training.v1",split="seed0",arm=arm,status="complete",checkpoint_path=str(raw),
                 checkpoint_sha256=ck["sha256"],manifest_path=str(manifest),manifest_sha256=job.sha(manifest),
                 optimization_views=644,optimization_epochs=3,rgb_view_visits=1932,thermal_images_opened=0,
                 optimization_rgb_order=[r["rgb"] for r in train],training_rgb_sha256={r["rgb"]:job.sha(Path(r["rgb"])) for r in train},
                 protocol_sha256=job.sha(job.PROTOCOL),epochs=[{"total_sha256":h} for _ in range(3)],
                 source_sha256={},point_count=3,weights_path=str(wpath),weights_sha256=job.sha(wpath),
                 initial_means_sha256=job.array_sha(base["means"]),final_means_sha256=job.array_sha(base["means"]+delta),
                 delta_means_sha256=h)
        target=fold/arm/"training.json"
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps(fit),encoding="utf8")
        specs[arm]=(ck,native,manifest)
        del base
    return specs


def verify():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp).resolve()
        manifest=root/"alignment.json"
        tiny=io.BytesIO()
        Image.new("RGB",(1,1)).save(tiny,format="PNG")
        train=[]
        for i in range(644):
            p=root/f"train{i}.png";p.write_bytes(tiny.getvalue());train.append({"rgb":str(p)})
        views=[]
        for i in range(92):
            c2w=np.eye(4);c2w[0,-1]=(i%2)*.019
            views.append(dict(timestamp=(i%2)*.02,focal=430,c2w=c2w.tolist(),
                              rgb=f"not_read_{i:05d}.png",thermal=f"thermal_not_read_{i:05d}.png"))
        manifest.write_text(json.dumps(dict(width=320,height=240,train=train,test=views)),encoding="utf8")
        specs=create_arms(root,manifest,train,views)
        with (patch.object(job,"ROOT",root),patch.object(job,"training_rows",return_value=(train,job.sha(manifest))),
              patch.object(job,"split_paths",return_value=specs["matched_ir"]),patch.object(job,"rgb_paths",return_value=specs["pure_rgb"])):
            assert job.run("seed0")==0
        rec=root/"reports/native_rgb_polish_20261118/seed0/render/render.json"
        report=json.loads(rec.read_bytes())
        assert report["quality_claims_allowed"] and not report["cpu_native_failed_indices"] and report["status"]=="complete"
        assert len(report["frames"])==92 and set(report["candidate_checkpoints"])==set(job.ARMS)
        for arm in job.ARMS:
            exp=report["candidate_checkpoints"][arm]
            ck,native,_=specs[arm]
            assert Path(exp["path"])==root/"artifacts/native_rgb_polish/seed0"/arm/"candidate/final.pt"
            assert exp["tensors_in_archive"]==(9 if arm=="pure_rgb" else 10) and exp["base_sha256"]==ck["sha256"]
            final=job.load_model(exp["path"],exp["sha256"],rgb_only=arm=="pure_rgb")
            for i,f in enumerate(report["frames"]):
                name=f["filename"]; out=Path(report["pred_root"])/arm/name
                reference=np.array(Image.open(native/name))
                audit=f["native_audit"][arm]
                assert audit["native_sha256"]==job.sha(native/name) and audit["max_code_difference"]==0
                assert f["cpu_base_codes_sha256"][arm]==sha256(reference.tobytes()).hexdigest()
                assert f["png_sha256"][arm]==job.sha(out)
                if i<2:
                    pred=np.asarray(Image.open(out))
                    expected,_=job.rgb_frame(final,views[i])
                    assert np.array_equal(pred,job.to_png_codes(expected)) and np.any(pred!=reference)
            assert job.audit_codes(255-reference,native/name)["passed"] is False
            del final
        assert not (root/"output/native_rgb_polish_20261118/seed0/cpu_base").exists()
        assert "torch" not in sys.modules
        del specs
        gc.collect()
    return dict(passed=True,synthetic_views=92,synthetic_prediction_pngs=184,synthetic_native_comparisons=184,
                tensors_in_checkpoints={"matched_ir":10,"pure_rgb":9},native_reopens_verified=True,
                all_base_hashes_and_output_pngs_verified=True,corrupted_baseline_rejected=True,
                actual_sensor_images_opened=0,torch_imported=False,source_sha256=job.sha(Path(job.__file__)),test_sha256=job.sha(Path(__file__)))


if __name__=="__main__":
    record=verify()
    if len(sys.argv)==3 and sys.argv[1]=="--out":
        Path(sys.argv[2]).write_text(json.dumps(record,indent=2)+"\n",encoding="utf8")
    print(json.dumps(record,indent=2))
