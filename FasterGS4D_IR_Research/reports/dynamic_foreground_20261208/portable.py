"""Package the calibrated inference-only scene models and compare them with recorded predictions."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from deployment.render_temporal_fusion import TemporalFusion, digest, export, native_renderer, query_camera, read, write
from PIL import Image
from io import BytesIO
import numpy as np


def verify(scene, native=False):
    out=HERE/"portable"
    scratch=ROOT/".runtime/dynamic_foreground_20261208/portable"/scene
    scratch.mkdir(parents=True,exist_ok=True)
    transport=HERE/"transport"
    if scene=="PourHotWater":
        spec=read(transport/"variants/pour0/binding.json")
        data=ROOT/".runtime/pourhotwater_rgb_sfm/static_keyframes/ready"
        rgb=Path(spec["frame_root"])/"rgb"
        base=ROOT/"artifacts/pourhotwater_sfm_ir_refine/base"
        fit=transport/"variants/pour0/PourHotWater_bands_fit.json"
        expected=ROOT/".runtime/dynamic_foreground_20261208/transport/variants/pour0/outputs/PourHotWater/faster_ir.npy"
        cfg=ROOT/"configs/pourhotwater_sfm_ir_s0.yaml"
    else:
        data=Path(read(ROOT/"reports/dtg_cross_scene/geometry"/scene/"ready.json")["faster_dataset"])
        rgb=data/"rgb"
        base=ROOT/"artifacts/dtg_cross_scene"/scene/"faster/base"
        fit=transport/f"{scene}_bands_fit.json"
        expected=ROOT/".runtime/dynamic_foreground_20261208/transport/bands"/scene/"faster_ir.npy"
        cfg=ROOT/"configs/dtg_cross_scene"/scene/"faster.yaml"
    if not expected.is_file():
        raise FileNotFoundError(expected)
    truth=np.load(expected,mmap_mode="r")
    # Remove the test manifest and all evaluation files from the scene supplied to inference.
    actual=read(data/"alignment.json")
    write(scratch/"alignment.json",{k:actual[k] for k in ("width","height","train")})
    shutil.copyfile(data/"points3d.ply",scratch/"points3d.ply")
    safe_rgb=scratch/"rgb"
    safe_rgb.mkdir(exist_ok=True)
    for r in actual["train"]:
        dst=safe_rgb/r["rgb"]
        if not dst.exists() or digest(dst)!=digest(rgb/r["rgb"]):
            shutil.copyfile(rgb/r["rgb"],dst)
    assert {p.name for p in safe_rgb.iterdir()}=={r["rgb"] for r in actual["train"]}
    product=out/(scene+".json")
    export(scratch,fit,base/"final.pt",product)
    bank=TemporalFusion(product,scratch)
    tests=list(np.linspace(0,len(truth)-1,7,dtype=int))
    if scene=="Bacon":
        tests+= [393,593]
    checks={}
    with ZipFile(base/"test_rgb.zip") as z:
        for i in tests:
            query={k:actual["test"][i][k] for k in ("timestamp","focal","c2w")}
            with Image.open(BytesIO(z.read(f"{i:05d}.png"))) as im:
                native_rgb=np.asarray(im.convert("RGB"))
            result=bank.render(query_camera(query),native_rgb)
            max_error=int(np.abs(truth[i].astype(np.int16)-result).max())
            assert max_error==0,(scene,i,max_error)
            checks[int(i)]=max_error
            if scene=="Bacon" and i==593:
                write(out/"Bacon_query_0593.json",query)
    gpu=None
    if native:
        i=593 if scene=="Bacon" else tests[len(tests)//2]
        r=actual["test"][i]
        query={k:r[k] for k in ("timestamp","focal","c2w")}
        with native_renderer(cfg,base/"final.pt",bank.metadata["checkpoint_sha256"]) as render:
            result=bank.render(query_camera(query),render(query))
        delta=np.abs(truth[i].astype(np.int16)-result)
        gpu=dict(index=int(i),max_channel=int(delta.max()),mean_channel=float(delta.mean()))
        assert gpu["mean_channel"]<=.03
    write(out/(scene+"_check.json"),dict(cached_native_max_errors=checks,native_cuda_check=gpu,
         test_entries_in_runtime_manifest=0,thermal_images_in_runtime_dataset=0,train_rgb_files=len(actual["train"]),
         fit_sha256=digest(fit),model_sha256=digest(product),expected_array_sha256=digest(expected)))
    print(scene,len(checks),gpu,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scenes",nargs="+")
    p.add_argument("--native",action="store_true")
    args=p.parse_args()
    for name in args.scenes:
        verify(name,args.native)
