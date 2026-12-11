"""Combine recorded training wall times with the four-way official quality evaluation."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sources={}


def read(path):
    raw=path.read_bytes()
    sources[str(path)]=hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def main():
    f=read(ROOT.parent/"FasterGS4D_DTG_Aligned/deployment/ir_run.json")
    d=read(ROOT.parent/"DTG/deployment/results.json")
    f3=read(ROOT/"reports/native_rgb_polish_20261118/official/matched_ir/training.json")
    d3=read(HERE/"official/training.json")
    for refinement in (f3,d3):
        assert refinement["status"]=="complete" and refinement["split"]=="official"
        assert (refinement["optimization_epochs"], refinement["optimization_views"],
                refinement["rgb_view_visits"], refinement["thermal_images_opened"])==(3,736,2208,0)
    assert f3["optimization_rgb_order"]==d3["optimization_rgb_order"]
    assert f3["training_rgb_sha256"]==d3["training_rgb_sha256"]
    assert f3["threads"]==d3["threads"]==1 and f3["manifest_sha256"]==d3["manifest_sha256"]
    q=read(HERE/"quality/result.json")
    assert q["status"]=="complete" and q["frames"]==736
    assert d["iteration"]==f["iterations"]==30000
    for name in ("fit","render"):
        ex=read(HERE/"official/process"/name/"exit.json")
        assert ex["actual_exit_code"]==0
    groups={}
    for label,base,extra in (
        ("dtg",d["runtime"]["wall_seconds_including_loading"],0.),
        ("dtg_refined",d["runtime"]["wall_seconds_including_loading"],d3["seconds"]),
        ("native_ir",f["seconds_including_preload_and_save"],0.),
        ("matched_ir",f["seconds_including_preload_and_save"],f3["seconds"]),
    ):
        row=q["table"][label]
        groups[label]=dict(first_stage_seconds=base, refinement_seconds=extra, total_seconds=base+extra,
                           full_PSNR=row["full"]["PSNR"],dark_thermal_edge_MAE=row["regions"]["dark_thermal_structure"]["gradient_MAE"])
    faster,dtg=groups["matched_ir"],groups["dtg_refined"]
    savings=dtg["total_seconds"]-faster["total_seconds"]
    report=dict(official_frames=736,groups=groups,paired=q["paired"],
                Faster_time_saving_seconds=savings,Faster_time_saving_percent=100*savings/dtg["total_seconds"],
                dtg_to_faster_time_ratio=dtg["total_seconds"]/faster["total_seconds"],
                sources_sha256=sources)
    (HERE/"comparison.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
