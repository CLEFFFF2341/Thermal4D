"""Pair pure RGB and IR models before and after refinement on all official test frames."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from stages import METRIC_SOURCE, ROOT, ROI, STUDY, image, mean, paired_block_bootstrap, read, reference_functions, residual_scores, sha
from generalization_faster import save


def summarize(rows):
    models = ("dtg", "faster_base", "faster_refined", "rgb_base", "rgb_refined")
    counts = [r["gradient_samples"] for r in rows]
    table = {}
    for name in models:
        table[name] = dict(psnr=mean([v[name]["psnr"] for v in rows]),
                           gradient_mae=sum(v[name]["error_sum"] for v in rows)/sum(counts))
    contrasts = {}
    for ref, candidate in (("rgb_base","faster_base"),("rgb_refined","faster_refined"),
                           ("rgb_base","rgb_refined"),("dtg","rgb_base"),("dtg","rgb_refined")):
        metrics = {}
        for measure, key, weights in (("PSNR","psnr",[1]*len(rows)), ("gradient_MAE","error_sum",counts)):
            a, b = ([v[model][key] for v in rows] for model in (ref,candidate))
            bs = paired_block_bootstrap(a,b,weights,block_size=32,repetitions=2000,seed=20261114)
            better = sum(y>x if measure=="PSNR" else y<x for x,y in zip(a,b))
            metrics[measure] = {"difference":bs["difference_run_minus_reference"],
                                "ci95":bs["ci95_difference_run_minus_reference"],"better_frames":better}
        contrasts[candidate+"_minus_"+ref] = metrics
    return dict(frames=len(rows), gradient_samples=sum(counts), models=table, contrasts=contrasts)


def evaluate():
    old_report = STUDY/"PourHotWater"/"native_evaluation/quality"
    original = read(old_report/"inputs.json")
    native = read(HERE/"native.json")
    terminal = read(HERE/"process/native/exit.json")
    assert terminal["actual_exit_code"]==0 and terminal["pid"]==native["pid"]
    fit = read(HERE/"refine.json")
    train = read(HERE/"train.json")
    assert native["frames"]==808 and train["thermal_weight"]==0 and train["seed"]==0
    assert native["checkpoints"] == {"rgb_base":train["checkpoint_sha256"],"rgb_refined":fit["checkpoint_sha256"]}
    assert sha(Path(train["checkpoint"]))==train["checkpoint_sha256"]==fit["source_checkpoint_sha256"]
    assert sha(Path(fit["export"]["path"]))==fit["checkpoint_sha256"]
    assert train["initial_points_sha256"]==read(STUDY/"PourHotWater/faster/train.json")["initial_points_sha256"]
    old_rows = HERE.parent/"stages_PourHotWater_per_view.json"
    assert sha(old_rows)==read(HERE.parent/"stages_PourHotWater.json")["per_view_sha256"]
    rows = read(old_rows)
    masks = reference_functions(METRIC_SOURCE.read_bytes())["region_masks"]
    expected = {f"{i:05d}.png" for i in range(808)}
    assert len(rows)==808 and all(set(v)==expected for v in native["png_sha256"].values())
    for i,row in enumerate(rows):
        name = f"{i:05d}.png"
        assert row["index"]==i
        gt, thermal = [image(Path(original["folders"][key])/name,original["png_sha256"][key][name])
                       for key in ("gt","thermal")]
        mask = masks(gt,thermal)[ROI]
        mx, my = mask[:,1:] & mask[:,:-1], mask[1:] & mask[:-1]
        assert row["gradient_samples"]==3*int(mx.sum()+my.sum())
        for arm in ("rgb_base","rgb_refined"):
            prediction = image(Path(native["pred_roots"][arm])/name,native["png_sha256"][arm][name])
            psnr, error = residual_scores(prediction,gt,mx,my)
            row[arm] = dict(psnr=psnr,error_sum=error)
    save(HERE/"scores_per_view.json", rows)
    result = dict(source_scores_sha256=sha(old_rows), pure_native_sha256=sha(HERE/"native.json"),
                  gt_receipt_sha256=sha(old_report/"inputs.json"), per_view_sha256=sha(HERE/"scores_per_view.json"),
                  all=summarize(rows), by_camera={c:summarize([r for r in rows if r["camera"]==c])
                                                  for c in ("left","right")})
    save(HERE/"scores.json",result)
    print(result["all"],flush=True)


if __name__=="__main__":
    evaluate()
