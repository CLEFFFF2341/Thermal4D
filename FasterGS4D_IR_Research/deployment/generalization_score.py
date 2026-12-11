"""Evaluate independently trained original DTG and RGB-polished FasterGS4D+IR on a new official scene."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from compare_results import paired_block_bootstrap
import evaluate_rgb_thermal_alternation as common
from evaluate_rgb_thermal_alternation import score, perception, sha

ROOT = score.ROOT
STUDY = "generalization_20261124"
SCENES = ("PourHotWater", "Heatingtable")
ARMS = ("dtg", "faster_refined")


def quality(scene, manifest, output, report, native=False):
    dtg = output / "dtg/test/ours_30000"
    refined_folder = "faster_native_refined" if native else "faster_refined"
    renders = {"dtg": dtg/"test_rgb/renders", "faster_refined": output/refined_folder/"renders"}
    truth = {"gt": dtg/"test_rgb/gt", "thermal": dtg/"test_thermal/gt"}
    data = json.loads(manifest.read_bytes())
    if (data["width"],data["height"]) != (320,240) or not data["test"]:
        raise ValueError("Unexpected image dimensions or empty test set")
    for band in ("rgb","thermal"):
        train, test = [{v[band] for v in data[phase]} for phase in ("train","test")]
        if train & test or len(test)!=len(data["test"]):
            raise ValueError(f"Invalid official holdout identities: {band}")
    finer = report/"faster"/("refined_native.json" if native else "render.json")
    receipts = [report/"dtg/render.json", finer, report/"data/validation.json"]
    dr, fr, alignment = (json.loads(p.read_bytes()) for p in receipts)
    names = [f"{i:05d}.png" for i in range(len(data["test"]))]
    if (alignment["alignment_sha256"]!=sha(manifest) or fr["manifest_sha256"]!=sha(manifest)
            or fr["scene"]!=scene or fr["status"]!="complete"
            or Path(fr["pred_root"]).resolve()!=renders["faster_refined"].resolve()
            or dr["frames"]!=len(names)):
        raise ValueError("New-scene render bindings do not match the aligned inputs")
    if native:
        checkpoint = report/"faster/refine.json"
        finished = report/"faster/process/refined_native/exit.json"
        terminal = json.loads(finished.read_bytes())
        if (terminal["actual_exit_code"] != 0 or terminal["pid"] != fr["pid"]
                or fr["checkpoint_sha256"] != json.loads(checkpoint.read_bytes())["checkpoint_sha256"]):
            raise ValueError("Final native render does not match the polished checkpoint and successful process")
        receipts.extend([checkpoint,finished,ROOT/"reports"/STUDY/"NATIVE_EVALUATION_zh.md"])
        predictions = fr["png_sha256"]
    else:
        if not fr["native_parity_passed"]:
            raise ValueError("CPU renderer calibration failed")
        predictions = {n:v["sha256"] for n,v in fr["frames"].items()}
    if sorted(predictions) != names:
        raise ValueError("Missing predictions for the official test sequence")
    expected={"dtg":dr["png_sha256"]["rgb_renders"],
              "faster_refined":predictions}
    bound = {str(p):sha(p) for p in (*receipts,manifest,Path(__file__).resolve(),Path(common.__file__),Path(score.__file__),
                                    score.METRIC_SOURCE, ROOT/"reports"/STUDY/"PROTOCOL_zh.md")}
    functions = score.reference_functions(score.METRIC_SOURCE.read_bytes())
    table, rows, hashes, sources, decoded = common.evaluate_views(
        renders, truth, expected, manifest, data["test"], functions)
    if hashes["gt"]!=dr["png_sha256"]["rgb_gt"] or hashes["thermal"]!=dr["png_sha256"]["thermal_gt"]:
        raise ValueError("DTG test ground truth changed since rendering")
    counts = [r["dtg"]["regions"][score.ROI]["gradient_samples"] for r in rows.values()]
    def contrast(getter, weights):
        a,b = [[getter(r[g]) for r in rows.values()] for g in ARMS]
        return paired_block_bootstrap(a,b,weights,block_size=32,repetitions=2000,seed=20261114)
    pair = {"gradient_MAE": contrast(lambda x:x["regions"][score.ROI]["gradient_abs_error_sum"],counts)}
    for m in ("PSNR","SSIM"):
        pair[m]=contrast(lambda x:x["full"][m],[1]*len(rows))
    if native:
        report=report/"native_evaluation"
    report.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=report) as tmp:
        stage=Path(tmp)/"quality"
        stage.mkdir()
        score.write(stage/"per_view.json",functions["json_safe"](rows))
        score.write(stage/"inputs.json",dict(png_sha256=hashes,folders={k:str(v) for k,v in {**truth,**renders}.items()},
                    manifest_ground_truth_sha256=sources,implementations_and_manifest_sha256=bound,decoded_gt_sha256=decoded))
        score.write(stage/"result.json",functions["json_safe"](dict(scene=scene,train_views=len(data["train"]),
                    frames=len(data["test"]),table=table,paired_faster_minus_dtg=pair,
                    faster_renderer="native_cuda" if native else "calibrated_cpu",
                    per_view_sha256=sha(stage/"per_view.json"),inputs_sha256=sha(stage/"inputs.json"))))
        stage.rename(report/"quality")


def lpips(scene, report):
    directory=report/"lpips"
    directory.mkdir(parents=True,exist_ok=True)
    quality_path=report/"quality/result.json"
    q=json.loads(quality_path.read_bytes())
    inp=report/"quality/inputs.json"
    if sha(inp)!=q["inputs_sha256"] or q["scene"]!=scene: raise ValueError("Scored inputs changed")
    data=json.loads(inp.read_bytes()); hashes=data["png_sha256"]
    folders={k:Path(p) for k,p in data["folders"].items()}
    cal=perception.read(perception.CALIBRATION)
    if (sha(perception.BACKEND)!=cal["script_sha256"] or perception.cpu.HASHES!=cal["expected_weight_sha256"] or
            (perception.cpu.cv2.__version__,np.__version__)!=(cal["opencv"],cal["numpy"])):
        raise ValueError("LPIPS calibration mismatch")
    names=list(hashes["gt"])
    nets={k:perception.cpu.OpenCVLPIPS(k) for k in perception.NETS}
    key=sha(quality_path)
    rows={}; chunks={}
    for i in range(0,len(names),16):
        batch=names[i:i+16]; path=directory/f"chunk_{i:04d}.json"
        if path.exists():
            rec=perception.read(path)
            if rec["quality_sha256"]!=key or list(rec["rows"])!=batch:
                raise ValueError("Perceptual checkpoint belongs to a different run")
            for n in batch:
                for g in ("gt",*ARMS): perception.bound_png(folders[g],n,hashes[g][n])
        else:
            results={}
            for n in batch:
                im=perception.decode(perception.bound_png(folders["gt"],n,hashes["gt"][n]))
                gt={k:m.features(im) for k,m in nets.items()}
                results[n]={}
                for g in ARMS:
                    pred=perception.decode(perception.bound_png(folders[g],n,hashes[g][n]))
                    results[n][g]={k:m.distance(m.features(pred),gt[k]) for k,m in nets.items()}
            rec=dict(quality_sha256=key,rows=results)
            perception.save_once(path,rec)
        rows.update(rec["rows"]); chunks[path.name]=sha(path)
    table={g:{k:float(np.mean([r[g][k] for r in rows.values()],dtype=np.float32)) for k in nets} for g in ARMS}
    perception.save_once(directory/"result.json",dict(scene=scene,frames=len(rows),table=table,
                 quality_sha256=key,backend_sha256=sha(perception.BACKEND),weights=perception.cpu.HASHES,chunks_sha256=chunks))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene",choices=SCENES)
    ap.add_argument("manifest",type=Path)
    ap.add_argument("--stage",choices=("quality","lpips","all"),default="all")
    ap.add_argument("--native",action="store_true",help="Score the complete native CUDA renders of the refined checkpoint")
    args=ap.parse_args()
    report=ROOT/"reports"/STUDY/args.scene
    if args.stage in ("quality","all"):
        quality(args.scene,args.manifest.resolve(),ROOT/"output"/STUDY/args.scene,report,native=args.native)
    if args.stage in ("lpips","all"):
        lpips(args.scene,report/"native_evaluation" if args.native else report)
