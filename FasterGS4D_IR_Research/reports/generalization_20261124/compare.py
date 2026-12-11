"""Aggregate the registered two-scene benchmark without weighting longer videos more."""
import hashlib
import json
from datetime import datetime
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCENES = ("PourHotWater","Heatingtable")
GROUPS = ("dtg","faster_refined")


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def scene_result(scene):
    directory = HERE/scene
    sources = {}
    def read(rel):
        p=directory/rel
        sources[rel]=sha(p)
        return json.loads(p.read_bytes())
    q,l=read("native_evaluation/quality/result.json"),read("native_evaluation/lpips/result.json")
    assert l["quality_sha256"]==sources["native_evaluation/quality/result.json"]
    assert q["scene"]==l["scene"]==scene and q["frames"]==l["frames"]
    assert q["faster_renderer"]=="native_cuda"
    dtg,base,polish=read("dtg/train.json"),read("faster/train.json"),read("faster/refine.json")
    alignment,render=read("data/validation.json"),read("faster/refined_native.json")
    assert render["checkpoint_sha256"]==polish["checkpoint_sha256"]
    assert base["checkpoint_sha256"]==polish["source_checkpoint_sha256"]
    assert base["iterations"]==30000 and base["seed"]==0 and base["thermal_weight"]==.1
    assert polish["optimization_epochs"]==3 and polish["thermal_images_opened"]==0
    assert q["train_views"]==base["train_frames"]==alignment["train_frames"]
    assert q["frames"]==base["test_frames"]==alignment["test_frames"]
    assert polish["rgb_view_visits"]==3*q["train_views"]
    points=ROOT/"output/generalization_20261124"/scene/"dtg/input.ply"
    assert sha(points)==alignment["initial_ply_sha256"]==base["initial_points_sha256"]
    def process_time(rel):
        rec=read(rel)
        assert rec["actual_exit_code"]==0
        return (datetime.fromisoformat(rec["finished_utc"])-datetime.fromisoformat(rec["started_utc"])).total_seconds()
    final_dtg_process=process_time("dtg/process/train/exit.json")
    lineage=read("dtg/timing_lineage.json")
    dtg_wall=lineage["effective_training_seconds"]
    dtg_spent=lineage["all_attempts_process_seconds"]
    discarded=lineage["discarded_attempt_seconds"]
    assert dtg_wall >= final_dtg_process - .01 and abs(dtg_spent-dtg_wall-discarded)<.1
    faster_wall=process_time("faster/process/train/exit.json")+process_time("faster/process/refine/exit.json")
    faster_lineage=read("faster/timing_lineage.json")
    faster_spent=faster_lineage["all_attempts_process_seconds"]
    faster_discarded=faster_lineage["discarded_attempt_seconds"]
    assert abs(base["seconds"]+polish["seconds"]-faster_lineage["effective_training_seconds"])<.1
    assert abs(faster_spent-faster_wall-faster_discarded)<.1
    groups={}
    for g in GROUPS:
        t=q["table"][g]
        area=t["regions"]["dark_thermal_structure"]
        first=dtg["runtime"]["wall_seconds_including_loading"] if g=="dtg" else base["seconds"]
        extra=0. if g=="dtg" else polish["seconds"]
        groups[g]=dict(psnr=t["full"]["PSNR"],ssim=t["full"]["SSIM"],**l["table"][g],
                       region_gradient_mae=area["gradient_MAE"],training_seconds=first+extra,
                       training_process_wall_seconds=dtg_wall if g=="dtg" else faster_wall,
                       all_attempts_process_seconds=dtg_spent if g=="dtg" else faster_spent,
                       discarded_attempt_seconds=discarded if g=="dtg" else faster_discarded,
                       initial_training_seconds=first,refinement_seconds=extra)
    for stage in ("quality","lpips"):
        assert read(f"native_evaluation/score_process/{stage}/exit.json")["actual_exit_code"]==0
    contrasts={}
    for metric,paired in q["paired_faster_minus_dtg"].items():
        contrasts[metric]={"faster_minus_dtg":paired["difference_run_minus_reference"],
                           "ci95":paired["ci95_difference_run_minus_reference"]}
        if metric=="gradient_MAE":
            contrasts[metric].update(error_reduction_percent=paired["improvement_percent"],
                                     ci95_error_reduction_percent=paired["ci95_improvement_percent"])
    return dict(train=q["train_views"],test=q["frames"],coverage=area["coverage"],
                region_gradient_samples=area["gradient_samples"],groups=groups,
                paired_contrasts=contrasts,sources_sha256=sources)


if __name__=="__main__":
    scenes={s:scene_result(s) for s in SCENES}
    macro={g:{m:mean(results["groups"][g][m] for results in scenes.values())
              for m in ("psnr","ssim","vgg","alex","region_gradient_mae","training_seconds",
                        "training_process_wall_seconds","all_attempts_process_seconds")} for g in GROUPS}
    (HERE/"comparison.json").write_text(json.dumps(dict(scenes=scenes,equal_scene_mean=macro),indent=2,
                                             allow_nan=False)+"\n",encoding="utf8")
