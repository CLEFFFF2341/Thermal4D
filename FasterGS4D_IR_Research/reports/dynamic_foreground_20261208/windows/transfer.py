"""Freeze and run six native time-window transfers with audited Faster-only controls."""
import argparse
import subprocess
import time

from replicate import RESULTS, ROOT, STORE, SUITE, archive_job, execute_job, split_lock, verify
from windows import HERE, bound, digest, prepare, read, require, save

SCENES = ("DeliverIcePacks","HairDryer","Hotwind","IroningClothes","LightTheCandles","WhiteFoamCovers")
INVENTORY = HERE/"transfer_inventory.json"


def inventory():
    scenes = []
    for scene in SCENES:
        prep = prepare(scene)
        control_file = SUITE/scene/"faster/metrics.json"
        independent = SUITE/"integrity"/scene/"faster_audit.json"
        audit = read(independent)
        require((audit["status"],audit["scene"],audit["geometry_sha256"]) == ("verified",scene,prep["geometry_sha256"]),
                "Faster audit identity")
        require(not (SUITE/scene/"comparison.json").exists() and not (independent.parent/"audit.json").exists(),
                "expected the unpaired cohort")
        ctrl = read(bound(control_file,audit["comparison_sha256"]))
        require(ctrl["seed"] == 0 and ctrl["iterations"] == 30000 and ctrl["geometry_sha256"] == prep["geometry_sha256"],
                "control budget/geometry")
        groups = ctrl["splits"]["test"]
        require(groups["all"]["frames"] == prep["test_frames"] and "dtg_base" not in groups["all"]["models"],
                "full-test comparator")
        scenes.append(dict(scene=scene, seed=0, matched_dtg=False, comparator="native FasterGS4D+IR seed 0, 30k",
             official_test_frames=prep["test_frames"], frames_by_camera={c:groups[c]["frames"] for c in ("left","right")},
             test_gradient_samples=groups["all"]["gradient_samples"], reference_scores=groups["all"]["models"]["faster_base"],
             expert_training_rows=[len(w["global_train_indices"]) for w in prep["windows"]],
             geometry_sha256=prep["geometry_sha256"], points_sha256=prep["points_sha256"], cameras_sha256=prep["cameras_sha256"],
             control_report=control_file.relative_to(ROOT).as_posix(), control_report_sha256=digest(control_file),
             control_audit=independent.relative_to(ROOT).as_posix(), control_audit_sha256=digest(independent)))
    save(INVENTORY,dict(status="preflight verified", seed=0, steps=30000, cap=1500000, protocol_sha256=digest(HERE/"PROTOCOL_zh.md"),
                       test_pixels_opened_in_preparation=0, scenes=scenes))


def run(wait):
    handoff = RESULTS/"Bacon/faster_ir_relocate/seed0/base/metrics.json"
    dtg_seed1 = HERE.parent/"dtg/Bacon/seed1/metrics.json"
    if wait:
        while not (handoff.is_file() and dtg_seed1.is_file()):
            time.sleep(15)
    other_dtg = read(dtg_seed1)
    require(other_dtg.get("scene","Bacon") == "Bacon" and other_dtg.get("seed",1) == 1, "independent DTG receipt")
    outside = read(handoff)
    require((outside["scene"],outside["method"],outside["seed"],outside["stage"]) == ("Bacon","faster_ir_relocate",0,"base"),
            "awaiting relocation handoff")
    old = read(INVENTORY)
    require([r["scene"] for r in old["scenes"]] == list(SCENES), "inventory changed")
    with split_lock(STORE/"transfer.lock"):
        for scene,r in zip(SCENES,old["scenes"],strict=True):
            bound(ROOT/r["control_report"], r["control_report_sha256"])
            bound(ROOT/r["control_audit"], r["control_audit_sha256"])
            metrics = RESULTS/scene/"time_windows/seed0/base/metrics.json"
            if not metrics.is_file():
                print("Training Faster-only transfer",scene,flush=True)
                execute_job(scene,0,matched_dtg=False,log=STORE/f"transfer_{scene}_s0.log")
            complete = verify(scene,0,matched_dtg=False)
            print(scene,complete["scores"],flush=True)


def finish():
    recs = [verify(scene,0,True,matched_dtg=False) for scene in SCENES]
    save(HERE/"transfer_results.json",dict(status="complete", cohort="six scenes with native Faster control",
         inventory_sha256=digest(INVENTORY), protocol_sha256=digest(HERE/"PROTOCOL_zh.md"), reference_seed=0,
         matched_dtg=False, scene_count=len(recs), total_official_test_frames=sum(r["test_frames"] for r in recs),
         bootstrap="2000 paired resamples of contiguous 32-frame blocks within each scene", records=recs))


def archive_all():
    for scene in SCENES:
        metrics = RESULTS/scene/"time_windows/seed0/base/metrics.json"
        while not metrics.is_file():
            time.sleep(10)
        archive_job(scene,0,matched_dtg=False)
    finish()
    result = (HERE/"transfer_results.json").relative_to(ROOT).as_posix()
    subprocess.run(["git","add","--",result],cwd=ROOT,check=True)
    changed = subprocess.run(["git","diff","--quiet","HEAD","--",result],cwd=ROOT)
    if changed.returncode == 1:
        subprocess.run(["git","commit","--only","-m","Report six fully archived Faster-only scene transfers","--",result],
                       cwd=ROOT,check=True)
    else:
        changed.check_returncode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","run","archive","archive-all","finish"))
    parser.add_argument("scene",nargs="?",choices=SCENES)
    parser.add_argument("--wait",action="store_true",help="await both independent DTG and relocation completion before training")
    args = parser.parse_args()
    if args.action == "prepare":
        inventory()
    elif args.action == "run":
        run(args.wait)
    elif args.action == "finish":
        finish()
    elif args.action == "archive-all":
        archive_all()
    else:
        require(args.scene in SCENES, "specify a registered transfer scene")
        archive_job(args.scene,0,matched_dtg=False)
