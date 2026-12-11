"""Score pose/time interventions against a fixed target image for each held-out view."""
import math
import hashlib
import os
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from probe import HERE, JOB, OUT, TARGETS, digest, read
from score import decode, metrics, write_json


def mean(values):
    return float(np.mean(values, dtype=np.float64))


def main():
    exits = [HERE/"probe_process"/arm/"exit.json" for arm in ("dtg","faster")]
    assert all(read(p)["actual_exit_code"]==0 for p in exits)
    data=JOB.split()
    fit_rows=read(HERE/"per_view.json")
    fit={(r["split"],r["index"]):r for r in fit_rows}
    cases=("C_t__t","C_t__j","C_j__t","C_j__j")
    colors={}
    def load(path):
        colors[str(path.relative_to(OUT))]=digest(path)
        return decode(path.read_bytes())
    rows=[]
    for t in TARGETS:
        held=data["test"][t]
        truth=decode((JOB.data/"rgb"/held["rgb"]).read_bytes())
        side=fit["test",t]["side"]
        row=dict(index=t,side=side,models={},geometry=[])
        for j in (t-1,t+1):
            target_c2w,next_c2w=(np.array(v["c2w"]) for v in (held,data["train"][j]))
            rotation_angle=math.degrees(math.acos(np.clip((np.trace(target_c2w[:3,:3].T@next_c2w[:3,:3])-1)/2,-1,1)))
            row["geometry"].append(dict(train_index=j,
                               distance=float(np.linalg.norm(target_c2w[:3,3]-next_c2w[:3,3])),
                               rotation_deg=rotation_angle,delta_time=data["train"][j]["timestamp"]-held["timestamp"]))
        for arm in ("dtg","faster_refined"):
            folder=OUT/arm/f"{t:05d}"
            nominal=load(folder/"C_t__t.png")
            psnr=metrics.psnr(nominal,truth)
            scores={"C_t__t":dict(mean_neighbor_psnr=psnr,psnr_of_mean_image=psnr,
                                   previous_nominal_psnr=fit["test",t]["psnr"][arm],mean_abs_change_codes=0.)}
            for case in cases[1:]:
                minus,plus=(load(folder/f"{case}_{sign}.png") for sign in ("minus","plus"))
                pair=[metrics.psnr(pred,truth) for pred in (minus,plus)]
                scores[case]=dict(minus_psnr=pair[0],plus_psnr=pair[1],mean_neighbor_psnr=mean(pair),
                       psnr_of_mean_image=metrics.psnr((minus+plus)*np.float32(.5),truth),
                       mean_abs_change_codes=mean([np.mean(np.abs(im-nominal),dtype=np.float64)*255 for im in (minus,plus)]))
            if arm=="faster_refined":
                alternative=load(folder/"train_api.png")
                scores["train_api"]=dict(psnr=metrics.psnr(alternative,truth),
                                         max_abs_codes=float(np.abs(alternative-nominal).max())*255,
                                         differing_channels=int(np.count_nonzero(alternative!=nominal)))
            row["models"][arm]=scores
        checkpoint_scores={}
        for stage in ("10000","20000","30000","refined"):
            checkpoint_scores[stage]={}
            for split in ("train","test"):
                if stage in ("10000","20000"):
                    frame=load(OUT/"trajectory"/stage/split/f"{t:05d}.png")
                    gt=decode((JOB.data/"rgb"/data[split][t]["rgb"]).read_bytes())
                    value=metrics.psnr(frame,gt)
                else:
                    value=fit[split,t]["psnr"]["faster_base" if stage=="30000" else "faster_refined"]
                checkpoint_scores[stage][split] = value
        row["learning_curve"]=checkpoint_scores
        rows.append(row)
    overall={}
    for side in ("all","left","right"):
        group=[r for r in rows if side=="all" or r["side"]==side]
        values={}
        for arm in ("dtg","faster_refined"):
            result={case:{metric:mean([r["models"][arm][case][metric] for r in group])
                          for metric in ("mean_neighbor_psnr","psnr_of_mean_image","mean_abs_change_codes")}
                    for case in cases}
            single={case:v["mean_neighbor_psnr"] for case,v in result.items()}
            values[arm]={"settings":result,"psnr_deltas_from_nominal":{case:v-single["C_t__t"] for case,v in single.items()},
                         "targets_improved_over_nominal":{case:sum(r["models"][arm][case]["mean_neighbor_psnr"] >
                                   r["models"][arm]["C_t__t"]["mean_neighbor_psnr"] for r in group) for case in cases[1:]},
                         "time_by_pose_interaction_db":single["C_j__j"]-single["C_j__t"]-single["C_t__j"]+single["C_t__t"]}
        values["learning_curve"]={}
        for stage in ("10000","20000","30000","refined"):
            values["learning_curve"][stage]={}
            for split in ("train","test"):
                # Training and test camera sides are opposite at any selected timestamp.
                sample=[r for r in rows if side=="all" or fit[split,r["index"]]["side"]==side]
                values["learning_curve"][stage][split]=mean([r["learning_curve"][stage][split] for r in sample])
        overall[side]=values
    parity=read(HERE/"probe_forward_parity.json")
    angles=[j["rotation_deg"] for r in rows for j in r["geometry"]]
    distances=[j["distance"] for r in rows for j in r["geometry"]]
    write_json(HERE/"probe_rows.json",rows)
    write_json(HERE/"probe_image_hashes.json",colors)
    archive=HERE/"probe_predictions.zip"
    temporary=archive.with_suffix(".partial")
    with zipfile.ZipFile(temporary,"w",compression=zipfile.ZIP_STORED) as z:
        for relative in sorted(colors):
            z.write(OUT/relative,Path(relative).as_posix())
    with temporary.open("rb+") as f:
        os.fsync(f.fileno())
    os.replace(temporary,archive)
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist())==len(colors)==988
        for relative,expected in colors.items():
            with z.open(Path(relative).as_posix()) as f:
                assert hashlib.file_digest(f,"sha256").hexdigest()==expected
    write_json(HERE/"probe_result.json",dict(scene=JOB.scene, targets=list(TARGETS), total=len(TARGETS),
         left=sum(r["side"]=="left" for r in rows), right=sum(r["side"]=="right" for r in rows),
         deltas_time_nominal=1/808, per_target_neighbors=2,
         sensitivity=overall,
         inference_train_api=dict(differing_u8_channels=sum(r["models"]["faster_refined"]["train_api"]["differing_channels"] for r in rows),
                 max_clamped_float_abs_diff=max(r["max_abs_clamped"] for r in parity),
                 mean_clamped_float_abs_diff=mean([r["mean_abs_clamped"] for r in parity]),
                 mean_outside_0_1_fraction_raw_training_api=mean([r["changed_by_clamp"] for r in parity])),
         neighboring_poses=dict(rotation_degrees_median=float(np.median(angles)),rotation_degrees_max=max(angles),
                               translation_scene_units_median=float(np.median(distances)),translation_scene_units_max=max(distances)),
         archive_sha256=digest(archive),
         source_sha256={p.name if p.name!="exit.json" else p.parent.name+"_exit":digest(p) for p in
                        [HERE/"probe.py",HERE/"probe_score.py",HERE/"probe_provenance.json",HERE/"probe_rows.json",
                         HERE/"probe_image_hashes.json",HERE/"probe_forward_parity.json",HERE/"probe_replay_faster_refined.json",HERE/"per_view.json",
                         JOB.manifest,*exits]}))


if __name__=="__main__":
    main()
