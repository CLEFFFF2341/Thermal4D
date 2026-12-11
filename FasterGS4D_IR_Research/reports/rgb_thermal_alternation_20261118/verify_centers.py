"""Synthetic 3-round trial, native pure-RGB export and standalone RGB re-render."""
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch
import zipfile

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"deployment"))
import fit_rgb_thermal_centers as train
import render_rgb_thermal_centers as render
import numpy as np
from PIL import Image


def toy_native(path):
    # Minimal stored Tensor/FloatStorage layouts as in the original 30k SH3 ZIP.
    xyz=np.array([[.03,-.01,1.9],[-.02,.01,1.95],[.12,-.03,1.99]],np.float32)
    def filled(shape,x=0.):
        return np.full((len(xyz),*shape),x,np.float32)
    q=filled((4,)); q[:,0]=1
    tensors={"_spatial_means":xyz,"_temporal_means":filled((1,)),"_sh_coefficients_0":filled((1,3),-1.32),
             "_sh_coefficients_rest":filled((15,3)),"_spatial_scales":filled((3,),-3.3),"_temporal_scales":filled((1,)),
             "_left_isoclinic_rotations":q,"_right_isoclinic_rotations":q,"_opacities":filled((1,),1.5)}
    def fragment(obj):
        return pickle.dumps(obj,protocol=2)[2:-1]
    header=bytearray(b"\x80\x02}("+fragment("num_iterations_trained")+fragment(30000)+fragment("SH_DEGREE")+
                     fragment(3)+fragment("model_state_dict")+b"}(")
    with zipfile.ZipFile(path,"w") as z:
        for i,(k,a) in enumerate(tensors.items()):
            header+=fragment("gaussians."+k)+b"ctorch._utils\n_rebuild_tensor_v2\n(("+fragment("storage")+b"ctorch\nFloatStorage\n"
            header+=fragment(str(i))+fragment("cpu")+fragment(a.size)+b"tQ"+fragment(0)+fragment(a.shape)
            header+=fragment(tuple(s//4 for s in a.strides))+b"\x89NtR"
            z.writestr(f"final/data/{i}",a.tobytes())
        z.writestr("final/data.pkl",header+b"uu.")
        z.writestr("final/byteorder",b"little")
        z.writestr("final/version",b"3\n")


def trial():
    train.self_check()
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); art=root/"artifacts"; art.mkdir()
        src=root/"base.pt"; toy_native(src)
        base=render.load_model(src,render.sha(src),rgb_only=True)
        want=dict(base,means=base["means"].copy())
        want["means"][:,0]+=.006
        heads={"candidate":np.array([[[-.9,1.5,1.]],[[1.1,.2,-.1]],[[1.5,.9,.4]]],np.float32),
               "wrongtime":np.array([[[1.6,.2,-.1]],[[-.8,-.3,.3]],[[.2,1.3,-.4]]],np.float32)}
        rows=[]
        for i,t in enumerate((0,368)):
            pose=np.eye(4);pose[0,3]=i*.02
            row=dict(c2w=pose.tolist(),focal=430,timestamp=t/736,rgb=str(root/f"{i}_rgb.png"),thermal=str(root/f"{i}_thermal.png"))
            rgb,_=render.rgb_frame(want,row)
            ids,splats,_=train.project(want,row)
            heat,_=train.blend(splats,np.maximum(0,.5+train.C0*heads["candidate"][ids,0]),np.zeros(3),train.HEIGHT,train.WIDTH)
            Image.fromarray(render.to_png_codes(rgb)).save(row["rgb"])
            Image.fromarray(render.to_png_codes(heat)).save(row["thermal"])
            rows.append(row)
        pairs=[(r,"left",i*368,rows[1-i]["thermal"]) for i,r in enumerate(rows)]
        manifest=root/"manifest.json";manifest.write_text(json.dumps(rows))
        head=dict(inputs_sha256={r["thermal"]:train.sha(r["thermal"]) for r in rows},weights_sha256={g:"synthetic" for g in heads})
        headfile=root/"heads.json";headfile.write_text(json.dumps(head))
        ckpt=dict(path=str(src),sha256=train.sha(src))
        packed=(base,heads,pairs,ckpt,manifest,headfile,head,{str(src):train.sha(src)})
        with patch.object(train,"roots",return_value=(root,art)),patch.object(train,"bind",return_value=packed):
            train.fit("synthetic")
        rec=json.loads((root/"training.json").read_bytes())
        assert len(rec["rounds"])==3 and [x["gradient_calls"] for x in rec["rounds"]]==[2,6,6]
        assert set(rec["training_image_sha256"])=={r[k] for r in rows for k in ("rgb","thermal")}
        first={g:train.read_npz(art/"first_step"/f"{g}.npz","delta_means",rec["first_step_sha256"][g],(3,3)) for g in train.ARMS}
        final={g:train.read_npz(art/"centers"/f"{g}.npz","delta_means",rec["weights_sha256"][g],(3,3)) for g in train.ARMS}
        assert all(not np.array_equal(first[a],first[b]) for a,b in (("candidate","wrongtime"),("candidate","rgb_only")))
        assert all(not np.array_equal(first[g],final[g]) for g in train.ARMS)
        means=base["means"]+final["candidate"]
        dest=root/"candidate/final.pt";export=render.export_rgb(src,train.sha(src),means,dest)
        standalone=render.load_model(dest,export["sha256"],rgb_only=True)
        assert np.array_equal(standalone["means"],means) and not standalone["thermal_dc"].any()
        image,_=render.rgb_frame(standalone,rows[0])
        expected,_=render.rgb_frame(dict(base,means=means),rows[0])
        original,_=render.rgb_frame(base,rows[0])
        assert np.array_equal(image,expected) and np.any(render.to_png_codes(original)!=render.to_png_codes(image))
        assert "torch" not in sys.modules
        # Windows does not permit removing the ZIP files while their arrays
        # are mapped by either the base or the standalone model.
        del packed, want, base, standalone
        gc.collect()
        return dict(passed=True,native_export_roundtrip=True,all_nonmeans_archive_members_unchanged=True,
                    independent_thermal_directions=True,synthetic_views=2,gradient_calls=[2,6,6],
                    input_and_parameter_sha_verified=True,standalone_render_bitwise_equal=True,
                    torch_imported=False,actual_scene_inputs=0)


if __name__=="__main__":
    if sys.argv[1:]==["--child"]:
        print(json.dumps(trial()))
    else:
        started=time.monotonic()
        cmd=[sys.executable,"-B",str(Path(__file__).resolve()),"--child"]
        utc=datetime.now(timezone.utc).isoformat()
        p=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        out,err=p.communicate()
        result=dict(command=cmd,pid=p.pid,started_utc=utc,finished_utc=datetime.now(timezone.utc).isoformat(),actual_exit_code=p.returncode,
                    stdout=out,stderr=err,elapsed_seconds=time.monotonic()-started,
                    source_sha256={str(f):train.sha(f) for f in [Path(__file__).resolve(),Path(train.__file__).resolve(),Path(render.__file__).resolve()]})
        if p.returncode==0:
            result["verification"]=json.loads(out.splitlines()[-1])
        path=HERE/"geometry_verification.json"
        with path.open("w",encoding="utf8") as f:json.dump(result,f,indent=2)
        print(out.strip(),err.strip())
        raise SystemExit(p.returncode)
