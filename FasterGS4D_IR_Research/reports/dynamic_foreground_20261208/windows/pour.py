"""Bind the older corrected PourHotWater data and matched RGB8 scorer to the frozen windows."""
import gzip
import json
from pathlib import Path
import numpy as np
from PIL import Image

from windows import HERE, ROOT, bound, digest, read, save
from reports.dynamic_foreground_20261208.evaluation.evaluate import score_scene, summarize, validate_native_views
from reports.pourhotwater_training_controls.verification import audit


def register():
    meta = read(ROOT/"reports/pourhotwater_sfm_ir_refine/inputs.json")
    folder = ROOT/".runtime/pourhotwater_rgb_sfm/static_keyframes/ready"
    frame_dir = ROOT/"data/generalization_20261124/PourHotWater"
    signatures = ROOT/"reports/generalization_20261124/PourHotWater/data/aligned_png_sha256.json"
    bound(folder/"alignment.json",meta["camera_sha256"])
    bound(folder/"points3d.ply",meta["initial_cloud_sha256"])
    bound(signatures,meta["aligned_images_manifest_sha256"])
    bound(ROOT/"configs/pourhotwater_sfm_ir_s0.yaml",meta["ir_config_sha256"])
    save(HERE/"PourHotWater/geometry.json",dict(scene="PourHotWater", faster_dataset=str(folder), image_directory=str(frame_dir),
         image_hashes_file=str(signatures),alignment_sha256=meta["camera_sha256"],points_sha256=meta["initial_cloud_sha256"],
         aligned_png_sha256=meta["aligned_images_manifest_sha256"]))


def evaluate(path):
    rec = read(path)
    g = read(HERE/"PourHotWater/geometry.json")
    assert rec["geometry_sha256"] == digest(HERE/"PourHotWater/geometry.json")
    target = read(bound(Path(g["faster_dataset"])/"alignment.json",g["alignment_sha256"]))["test"]
    data = Path(g["image_directory"])
    hashes = read(bound(Path(g["image_hashes_file"]),g["aligned_png_sha256"]))
    refs = {}
    for name,source in (("dtg_base","pourhotwater_sfm_dtg/scores/base/test.json"),
                        ("dtg_refined","pourhotwater_sfm_dtg/scores/refined/test.json"),
                        ("faster_base","pourhotwater_sfm_ir_refine/scores/pourhotwater_sfm_ir_s0/base/test.json")):
        old = read(ROOT/"reports"/source)
        assert old["split"] == "test"
        assert old["cameras_sha256"] == g["alignment_sha256"] and old["points_sha256"] == g["points_sha256"]
        bound(ROOT/old["predictions"]["path"],old["predictions"]["sha256"])
        refs[name] = old["rows"]
    mask_fn = audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]
    rows = []
    for i,r in enumerate(target):
        images = []
        for band in ("rgb","thermal"):
            key = band+"/"+r[band]
            with Image.open(bound(data/key,hashes[key])) as im:
                images.append(np.asarray(im.convert("RGB"),dtype="f4")/255)
        mask = mask_fn(*images)["dark_thermal_structure"]
        shape = 3*int((mask[1:]&mask[:-1]).sum()+(mask[:,1:]&mask[:,:-1]).sum())
        for baseline in refs.values():
            assert baseline[i]["index"]==i and baseline[i]["rgb"]==r["rgb"] and baseline[i]["gradient_samples"]==shape
        rows.append(dict(index=i,camera=refs["dtg_base"][i]["camera"],rgb=r["rgb"],thermal=r["thermal"],
                         timestamp=r["timestamp"],masked_pixels=int(mask.sum()),gradient_samples=shape,
                         **{k:{field:base[i][field] for field in ("psnr_db","sse_u8","gradient_sum_u8")} for k,base in refs.items()}))
    v = rec["native_test_views"]
    validate_native_views(read(bound(ROOT/v["path"],v["sha256"])),target)
    pred = rec["predictions"]["test"]
    bound(ROOT/rec["checkpoint_path"],rec["checkpoint_sha256"])
    result, = score_scene([dict(stage="base",archive=bound(ROOT/pred["path"],pred["sha256"]))],target,rows,data,hashes)
    dest = HERE.parent/"results/PourHotWater"/rec["method"]/f"seed{rec['seed']}"/"base"
    dest.mkdir(parents=True,exist_ok=True)
    file = dest/"frames.json.gz"
    file.write_bytes(gzip.compress(json.dumps(result,separators=(",",":")).encode(),mtime=0))
    groups = {"all":summarize(result)}
    for side in {r["camera"] for r in result}:
        groups[side] = summarize([r for r in result if r["camera"]==side])
    save(dest/"metrics.json",dict(scene="PourHotWater",method=rec["method"],seed=rec["seed"],stage="base",groups=groups,
         per_frame=dict(file=file.name,sha256=digest(file)), source=dict(checkpoint_sha256=rec["checkpoint_sha256"],
         archive_sha256=pred["sha256"],render_receipt_sha256=digest(path))))


if __name__ == "__main__":
    register()
