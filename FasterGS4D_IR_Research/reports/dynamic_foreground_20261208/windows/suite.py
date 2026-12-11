"""Validate native window endpoints and perform matched infrared ablations before releasing the GPU."""
import argparse
import gzip
import json
from pathlib import Path
from zipfile import ZipFile
import yaml

from windows import HERE, ROOT, bound, digest, read, save
from reports.dynamic_foreground_20261208.evaluation.evaluate import summarize

SCENES = ("Bacon","HotPressMachine","Covers","Heatingtable","HairDryerDark","PourHotWater")


def endpoint(scene, seed=0, rgb=False):
    name = "time_windows_rgb" if rgb else "time_windows"
    base = (HERE/"rgb_controls" if rgb else HERE)/scene/f"seed{seed}"
    render = read(base/"render_base.json")
    train = read(base/"train.json")
    metrics_path = HERE.parent/"results"/scene/name/f"seed{seed}"/"base/metrics.json"
    result = read(metrics_path)
    assert render["train_receipt_sha256"] == digest(base/"train.json")
    assert (train["method"],train["seed"],train["iterations"],train["cap"]) == (name,seed,30_000,1_500_000)
    assert result["source"]["checkpoint_sha256"]==train["checkpoint_sha256"]==render["checkpoint_sha256"]
    assert result["source"]["archive_sha256"]==render["predictions"]["test"]["sha256"]
    assert train["total_gaussians"] == sum(r["gaussians"] for r in train["experts"]) <= train["cap"]
    bundle = bound(ROOT/train["checkpoint_path"],train["checkpoint_sha256"])
    with ZipFile(bundle) as z:
        header=json.loads(z.read("model.json"))
        assert header["windows"]==[[0.,.375],[.3125,.6875],[.625,1.]]
    for i,expert in enumerate(train["experts"]):
        assert (expert["expert"],expert["seed"],expert["iterations"],expert["thermal_weight"]) == (i,seed,10000,0. if rgb else .1)
        assert expert["schedule_verified"] and expert["gaussians"]<=500000
    frames=result["per_frame"]
    rows=json.loads(gzip.decompress(bound(metrics_path.parent/frames["file"],frames["sha256"]).read_bytes()))
    assert len(rows)==result["groups"]["all"]["frames"]==render["predictions"]["test"]["frames"]
    record=dict(model=name,seed=seed,frames=len(rows),scores=result["groups"]["all"]["models"],
        contrasts=result["groups"]["all"]["candidate_minus"],optimizer_steps=30000,
        training_seconds=train["seconds_including_preload_and_save"],gaussians=train["total_gaussians"],
        test_forwards=render["native_test_forwards"],render_export_seconds=render["inference_seconds_including_load_export_and_archive"],
        metrics_sha256=digest(metrics_path),checkpoint_sha256=train["checkpoint_sha256"],test_rgb_sha256=render["predictions"]["test"]["sha256"])
    return record, rows, base


def paired_infrared(scene,seed,ir_dir,ir_rows):
    rgb, rows, rgb_dir=endpoint(scene,seed,True)
    for expert in range(3):
        a,b = (yaml.safe_load((p/f"w{expert}/config.yaml").read_bytes()) for p in (ir_dir,rgb_dir))
        for cfg in (a,b):
            cfg["TRAINING"].pop("MODEL_NAME")
            cfg["TRAINING"].pop("THERMAL_WEIGHT")
        assert a==b
    for r,control in zip(ir_rows,rows,strict=True):
        assert (r["index"],r["rgb"],r["gradient_samples"]) == (control["index"],control["rgb"],control["gradient_samples"])
        r["models"]={"candidate":r["models"]["candidate"],"rgb_only":control["models"]["candidate"]}
    return {"rgb_only":rgb,"ir_minus_rgb":summarize(ir_rows)["candidate_minus"]["rgb_only"]}


def all_ir_seeds():
    result={}
    for scene in SCENES[:2]:
        result[scene]={}
        for seed in (0,1):
            ir,rows,ir_dir=endpoint(scene,seed)
            pair=paired_infrared(scene,seed,ir_dir,rows)
            result[scene][str(seed)]={**pair,"ir":ir}
    save(HERE/"infrared_seeds.json",result)


def main(release):
    out={"scenes":{},"infrared":{}}
    for scene in SCENES:
        out["scenes"][scene]={}
        for seed in ([0,1] if scene in SCENES[:2] else [0]):
            stats, ir_rows, ir_dir=endpoint(scene,seed)
            out["scenes"][scene][str(seed)]=stats
            if seed or scene not in SCENES[:2]:
                continue
            out["infrared"][scene]=paired_infrared(scene,seed,ir_dir,ir_rows)
    save(HERE/"native_replication.json",out)
    if release:
        from portable_check import verify
        verify()
        save(HERE/"validated_queue.json",dict(scenes=list(SCENES),matched_development_seeds=[0,1],
             rgb_ablations=list(SCENES[:2]),result_sha256=digest(HERE/"native_replication.json"),
             portable_test_sha256=digest(HERE/"portable_check.json"),native_models_validated=10))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    group=cli.add_mutually_exclusive_group()
    group.add_argument("--release",action="store_true")
    group.add_argument("--all-ir-seeds",action="store_true",help="Verify the same RGB/IR ablation at two training seeds in both development scenes")
    args=cli.parse_args()
    if args.all_ir_seeds:
        all_ir_seeds()
    else:
        main(args.release)
