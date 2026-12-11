"""Measure the frozen official-test ROI and audit the two modality/camera splits from source truth only."""
import argparse
from collections import Counter
from pathlib import Path

from evaluate_temporal_anchor_filter import METRIC_SOURCE, reference_functions
from prepare_generalization_dtg import ROOT, SCENES, read, sha, write


def side(name):
    return next(k for k in ("left","right") if "_"+k+"_" in name.lower())


def split_counts(entries, metadata):
    warps={metadata[n]["warp_id"]:side(n) for n in entries}
    if len(warps)!=len(entries) or sorted(warps)!=list(range(len(entries))):
        raise ValueError("Expected all distinct contiguous scene warps")
    stats={"filename_side_counts":dict(Counter(warps.values())),
           "metadata_camera_id_counts":dict(Counter(str(metadata[n]["camera_id"]) for n in entries)),
           "warp_id_min":min(warps),"warp_id_max":max(warps),"distinct_warps":len(warps)}
    return stats,warps


def run(scene):
    source=ROOT.parent/"dataset/dtg"/scene
    folder=ROOT/"data/generalization_20261124"/scene
    report=ROOT/"reports/generalization_20261124"/scene/"data"
    images=read(report/"aligned_png_sha256.json")
    registration=read(report/"validation.json")
    manifest=read(folder/"alignment.json")
    assert registration["alignment_sha256"]==sha(folder/"alignment.json")
    funcs=reference_functions(METRIC_SOURCE.read_bytes())
    distributions={}
    for mode in ("rgb","thermal"):
        ds=read(source/mode/"dataset.json")
        meta=read(source/mode/"metadata.json")
        result={}
        split_sides={}
        for sub,key in (("train","train_ids"),("test","val_ids")):
            actual=[Path(row[mode]).stem for row in manifest[sub]]
            selected=set(ds[key])
            ordered=[name for name in ds["ids"] if name in selected]
            assert actual==ordered
            result[sub],split_sides[sub]=split_counts(actual,meta)
        assert set(split_sides["train"])==set(split_sides["test"])
        result["same_warp_opposite_filename_sides"]=sum(split_sides["train"][i]!=split_sides["test"][i] for i in split_sides["train"])
        distributions[mode]=result
    assert distributions["rgb"]==distributions["thermal"]
    counts={k:dict(frames=0,image_pixels=0,roi_pixels=0,gradient_samples=0,nonempty_roi_frames=0) for k in ("all","left","right")}
    for row in manifest["test"]:
        data=[]
        for band in ("rgb","thermal"):
            rel=Path(band)/row[band]
            assert sha(folder/rel)==images[rel.as_posix()]
            data.append(funcs["read_rgb"](folder/rel))
        mask=funcs["region_masks"](*data)["dark_thermal_structure"]
        pixels=int(mask.sum())
        samples=int(((mask[1:]&mask[:-1]).sum()+(mask[:,1:]&mask[:,:-1]).sum())*3)
        for where in ("all",side(row["rgb"])):
            c=counts[where]
            c["frames"]+=1
            c["image_pixels"]+=mask.size
            c["roi_pixels"]+=pixels
            c["gradient_samples"]+=samples
            c["nonempty_roi_frames"]+=int(pixels>0)
    for c in counts.values():
        c["roi_coverage"]=c["roi_pixels"]/c["image_pixels"]
    out=dict(scene=scene,official_split=distributions,test_roi=counts,metric_source_sha256=sha(METRIC_SOURCE),
             alignment_sha256=registration["alignment_sha256"],png_manifest_sha256=sha(report/"aligned_png_sha256.json"))
    write(report/"roi_coverage.json",out)
    print(scene,counts["all"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene",choices=SCENES)
    run(parser.parse_args().scene)
