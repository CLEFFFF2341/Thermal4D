"""Freeze and evaluate V2 on the remaining scenes with archived Faster weights."""
import argparse
import gzip
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile, ZipInfo
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0,str(ROOT))
from deployment.render_temporal_fusion import TemporalFusion, apply, digest, fit_native, query_camera, read, write
from reports.dynamic_foreground_20261208.evaluation.evaluate import SUITE, load_references, score_scene, summarize

SCENES = ("DeliverIcePacks","HairDryer","Hotwind","IroningClothes","LightTheCandles","WhiteFoamCovers")


def run(scene):
    out = HERE/scene
    art = ROOT/"artifacts/dynamic_foreground_20261208/transfer"/scene
    art.mkdir(parents=True, exist_ok=True)
    geo = read(SUITE/"geometry"/scene/"ready.json")
    data = Path(geo["faster_dataset"])
    native = read(SUITE/scene/"faster/render_base.json")
    base = ROOT/"artifacts/dtg_cross_scene"/scene/"faster/base"
    assert digest(data/"points3d.ply")==geo["points_sha256"] and digest(data/"alignment.json")==geo["alignment_sha256"]
    assert digest(base/"final.pt")==native["checkpoint_sha256"]
    for side in ("train","test"):
        assert digest(base/f"{side}_rgb.zip")==native["predictions"][side]["sha256"]
    model = out/"model.json"
    if not model.exists():
        fit_native(data,base/"final.pt",base/"train_rgb.zip",model)
    assert read(model)["checkpoint_sha256"]==native["checkpoint_sha256"]
    assert read(model)["calibration"]["native_training_predictions_sha256"]==digest(base/"train_rgb.zip")
    # Query RGB and IR are opened only after immutable prediction archives have been written.
    rendering = out/"render.json"
    archives = [art/"test_rgb.zip",art/"plain_flow_rgb.zip"]
    if not rendering.exists():
        started = perf_counter()
        bank = TemporalFusion(model,data)
        targets = read(data/"alignment.json")["test"]
        with ZipFile(base/"test_rgb.zip") as original, ZipFile(archives[0].with_suffix(".pending"),"w") as fused, ZipFile(archives[1].with_suffix(".pending"),"w") as flow:
            for i,r in enumerate(targets):
                name = f"{i:05d}.png"
                with Image.open(BytesIO(original.read(name))) as im:
                    rgb = np.asarray(im.convert("RGB"))
                common,gates,src,pc = bank.refs(query_camera(r))
                assert all(abs(bank.cameras[j].t-r["timestamp"])>1e-8 for j in src)
                prediction = apply(bank.options(common,rgb),gates,{"ir":bank.metadata["weights"]},pc,rgb)["ir"]
                plain = np.rint(common[1]).clip(0,255).astype("u1")
                for archive,frame in ((fused,prediction),(flow,plain)):
                    buf = BytesIO()
                    Image.fromarray(frame).save(buf,format="PNG",compress_level=1)
                    archive.writestr(ZipInfo(name),buf.getvalue())
        for file in archives:
            file.with_suffix(".pending").replace(file)
        write(rendering,dict(scene=scene,model_sha256=digest(model),test_inputs="poses, focal, times and native predictions",
              same_time_reference_images=0,frames=len(targets),output_sha256=[digest(p) for p in archives],
              seconds_including_io=perf_counter()-started))
    receipt = read(rendering)
    assert receipt["model_sha256"]==digest(model) and receipt["output_sha256"]==[digest(p) for p in archives]
    targets, official, data, hashes, provenance = load_references(scene,True)
    fused, flow = score_scene([dict(stage="base",archive=p) for p in archives],targets,official,data,hashes)
    for f, r, b in zip(fused,flow,official,strict=True):
        assert f["index"]==r["index"]==b["index"]
        f["models"]["plain_training_flow"] = r["models"]["candidate"]
        f["models"]["faster_refined"] = b["faster_refined"]
    packed = gzip.compress(json.dumps(fused,separators=(",",":"),allow_nan=False).encode(),mtime=0)
    (out/"rows.json.gz").write_bytes(packed)
    write(out/"metrics.json",dict(scene=scene,seed=0,summary=summarize(fused),reference=provenance,
          render_receipt_sha256=digest(rendering),rows_sha256=digest(out/"rows.json.gz")))
    print(scene,summarize(fused)["models"]["candidate"],flush=True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scenes",nargs="*",choices=SCENES)
    for name in (cli.parse_args().scenes or SCENES):
        run(name)
