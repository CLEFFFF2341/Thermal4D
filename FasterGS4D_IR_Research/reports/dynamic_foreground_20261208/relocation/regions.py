"""Score all 608 official Bacon test frames using the original spatial and change masks.

The dynamic set is the top fifth of valid registered RGB changes against adjacent
training observations. The physical-camera table curve and frame 593's left-view
64x64 crop both come from the original pre-relocation diagnosis.
"""
from contextlib import ExitStack
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DIAG = ROOT/"reports/dtg_pair_diagnosis"
sys.path[:0] = [str(ROOT),str(DIAG)]
from bacon_region_figure import change_mask
from reports.dtg_cross_scene.evaluate_suite import decode
from reports.dtg_pair_diagnosis.spatial import bacon_shapes
from reports.dynamic_foreground_20261208.windows.diagnosis.bacon import signed
from deployment.generalization_faster import digest, read


def analyze():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    geometry = ROOT/"reports/dtg_cross_scene/geometry/Bacon"
    ready = read(geometry/"ready.json")
    data = Path(ready["faster_dataset"])
    assert digest(data/"alignment.json") == ready["alignment_sha256"]
    assert digest(geometry/"aligned_png_sha256.json") == ready["aligned_png_sha256"]
    align, hashes = read(data/"alignment.json"), read(geometry/"aligned_png_sha256.json")
    frozen_regions = read(HERE.parent/"windows/diagnosis/Bacon_regions.json")["groups"]["all"]["regions"]
    box_spec, = [v for v in read(DIAG/"example_frames.json")["Bacon"] if v["index"] == 593]
    folder = HERE.parent/"results/Bacon/faster_ir_relocate/seed0/base"
    score = read(folder/"metrics.json")
    metadata = score["per_frame"]
    assert digest(folder/metadata["file"]) == metadata["sha256"]
    frames = json.loads(gzip.decompress((folder/metadata["file"]).read_bytes()))
    render_path = HERE.parent/"virtual/Bacon/relocate_s0/render.json"
    assert digest(render_path) == score["source"]["render_receipt_sha256"]
    assert (score["scene"], score["method"], score["seed"]) == ("Bacon","faster_ir_relocate",0)
    receipt = read(render_path)
    paths = [ROOT/f"artifacts/dtg_cross_scene/Bacon/{method}/base/test_rgb.zip" for method in ("faster","dtg")]
    old = read(ROOT/"reports/dtg_cross_scene/Bacon/comparison.json")
    assert all(digest(p) == old["prediction_sha256"][str(p.relative_to(ROOT))] for p in paths)
    paths.append(ROOT/receipt["predictions"]["test"]["path"])
    assert digest(paths[-1]) == score["source"]["archive_sha256"] == receipt["predictions"]["test"]["sha256"]

    @lru_cache(8)
    def gt(name):
        rel = f"rgb/{name}"
        raw = (data/rel).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == hashes[rel]
        return decode(raw)

    models = ("faster_ir","dtg","candidate")
    columns = ("dtg_minus_faster","relocation_minus_faster","relocation_minus_dtg")
    totals, psnr_rows, example = {}, [], {}
    with ExitStack() as stack:
        stores = [stack.enter_context(ZipFile(p)) for p in paths]
        for i,(view,frame) in enumerate(zip(align["test"],frames,strict=True)):
            assert frame["index"] == i and view["rgb"] == frame["rgb"] and view["timestamp"] == frame["timestamp"]
            target = gt(view["rgb"])
            predicted = np.array([decode(z.read(f"{i:05d}.png")) for z in stores],dtype=np.int32)
            energy = np.square(predicted-target).sum(axis=3,dtype=np.int32)
            sse = energy.sum(axis=(1,2),dtype=np.int64)
            assert np.array_equal(sse,[frame["models"][k]["sse_u8"] for k in models])
            psnr = 10*np.log10(255**2*target.size/sse)
            assert np.allclose(psnr,[frame["models"][k]["psnr_db"] for k in models],atol=1e-10,rtol=0)
            psnr_rows.append(psnr)
            neighbors = [cv2.cvtColor(gt(align["train"][j]["rgb"]),cv2.COLOR_RGB2BGR)
                         for j in (i-1,i+1) if 0 <= j < len(align["train"])]
            valid, high = change_mask(cv2.cvtColor(target,cv2.COLOR_RGB2BGR),neighbors)
            physical, _ = bacon_shapes(i,frame["camera"])
            areas = dict(full=np.ones_like(high),registered_top20_change=high,lower_change=valid&~high,
                         warp_border=~valid,above_table=physical==0,remaining_table=physical!=0,
                         above_and_top20_change=(physical==0)&high)
            parts = {name:signed(energy,sse,mask) for name,mask in areas.items()}
            assert np.allclose(parts["full"],parts["above_table"]+parts["remaining_table"],atol=1e-10)
            assert np.allclose(parts["full"],sum(parts[k] for k in ("registered_top20_change","lower_change","warp_border")),atol=1e-10)
            for name,part in parts.items():
                totals[name] = totals.get(name,0) + part
            if i == box_spec["index"]:
                x,y,x1,y1 = box_spec["xyxy"]
                region = np.zeros_like(high)
                region[y:y1,x:x1] = True
                area, *delta = signed(energy,sse,region)
                assert frame["camera"] == box_spec["camera"] and abs(delta[0]-box_spec["box_db"]) < 1e-9
                crop = 10*np.log10(255**2*3*area/energy[:,region].sum(axis=1,dtype=np.int64))
                example = dict(index=i,camera=frame["camera"],rgb=frame["rgb"],xyxy=box_spec["xyxy"],
                    full_psnr_db=dict(zip(models,psnr.tolist())),crop_psnr_db=dict(zip(models,crop.tolist())),
                    crop_contribution_to_frame_db=dict(zip(columns,delta)))
    n = len(psnr_rows)
    assert n == 608 and example
    means = dict(zip(models,np.mean(psnr_rows,axis=0).tolist()))
    assert all(abs(value-score["groups"]["all"]["models"][k]["psnr_db"])<1e-10 for k,value in means.items())
    regions = {name:dict(area_fraction=float(row[0]/(n*320*240)),
        **dict(zip(columns,(row[1:]/n).tolist()))) for name,row in totals.items()}
    assert set(regions)-set(frozen_regions) == {"remaining_table"}
    for name,region in regions.items():
        if name in frozen_regions:
            original = frozen_regions[name]
            assert abs(region["area_fraction"]-original["area_fraction"]) < 1e-10
            assert abs(region["dtg_minus_faster"]-original["dtg_minus_faster"]) < 1e-8
    for comparator in ("faster_ir","dtg"):
        contrast = "relocation_minus_faster" if comparator=="faster_ir" else "relocation_minus_dtg"
        assert abs(regions["full"][contrast]-score["groups"]["all"]["candidate_minus"][comparator]["psnr_db"]["difference"])<1e-10
    result = dict(scene="Bacon",seed=0,stage="base",official_test_frames=n,psnr_db=means,regions=regions,
        example=example,metrics_sha256=digest(folder/"metrics.json"),frame_metrics_sha256=metadata["sha256"],
        archives_sha256=dict(zip(models,[digest(p) for p in paths])),alignment_sha256=ready["alignment_sha256"],
        frozen_crop_sha256=digest(DIAG/"example_frames.json"),time_mask_source_sha256=digest(DIAG/"bacon_region_figure.py"),
        fixed_region_reference_sha256=digest(HERE.parent/"windows/diagnosis/Bacon_regions.json"),
        attribution="Signed contribution in dB to each pair's full-frame log-SSE ratio, averaged over official frames. Motion and table splits overlap.")
    (HERE/"Bacon/regions.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")


if __name__=="__main__":
    analyze()
