"""Replay a few complete held-out images using only the three Gaussian weights and camera queries."""
from io import BytesIO
from pathlib import Path
import tempfile
from zipfile import ZipFile
import numpy as np
from PIL import Image
import yaml

from windows import HERE,ROOT,read,save,digest
from deployment.render_time_windows import load_renderer


def verify():
    experiment=HERE/"Bacon/seed0"
    training=read(experiment/"train.json")
    bundle=ROOT/training["checkpoint_path"]
    expected=bundle.with_name("test_rgb.zip")
    queries=read(experiment/"native_test_views.json")
    indices=[0,119,196,212,332,393,593,607]
    differences=[]
    with tempfile.TemporaryDirectory() as scratch, ZipFile(expected) as archive:
        config=Path(scratch)/"standalone.yaml"
        cfg=yaml.safe_load((experiment/"w0/config.yaml").read_bytes())
        cfg["DATASET"]["PATH"]=str(Path(scratch)/"absent_dataset")
        cfg["TRAINING"]["THERMAL_ROOT"]=str(Path(scratch)/"absent_ir")
        config.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding="utf8")
        with load_renderer(config,bundle) as predict:
            for i in indices:
                query={k:queries[i][k] for k in ("timestamp","focal","c2w")}
                out=predict(query)
                with Image.open(BytesIO(archive.read(f"{i:05d}.png"))) as im:
                    err=np.abs(out.astype("i2")-np.asarray(im).astype("i2"))
                differences.append(dict(frame=i,experts=len(queries[i]["experts"]),max_u8=int(err.max()),mean_u8=float(err.mean())))
                assert err.max()<=2 and err.mean()<.002,(i,err.max(),err.mean())
    save(HERE/"portable_check.json",dict(scene="Bacon",seed=0,bundle_sha256=digest(bundle),
         reference_renders_sha256=digest(expected),training_images_required=0,ground_truth_images_required=0,
         missing_data_and_ir_directories=True,frames=differences))


if __name__=="__main__":
    verify()
