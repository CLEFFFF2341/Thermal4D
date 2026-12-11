"""Measure historical IR supervision before and after equal-budget RGB-only refinement."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import re
import tempfile
import time

import compare_results
import evaluate_rgb_thermal_alternation as shared
from evaluate_rgb_thermal_alternation import np, perception, score, sha
from gaussian_cpu_render import split_paths
from gaussian_rgb_base import rgb_paths

ROOT = score.ROOT
METHOD = "native_rgb_polish"
REPORTS = ROOT/"reports/native_rgb_polish_20261118"
OUTPUT = ROOT/"output/native_rgb_polish_20261118"
ARMS = ("matched_ir","pure_rgb")
BASE = {"matched_ir":"native_ir","pure_rgb":"native_rgb"}
PROTOCOL = ROOT/"reports/NATIVE_RGB_POLISH_PROTOCOL_zh.md"


def groups(split):
    if split not in ("seed0","seed1","official"):
        raise ValueError(split)
    return ("native_ir","native_rgb",*ARMS,"dtg" if split=="official" else "val_uniform")


def bind_sha(path, expected, bindings):
    path = Path(path).resolve()
    key = str(path)
    if key not in bindings:
        bindings[key] = sha(path)
    if expected != bindings[key]:
        raise ValueError(f"File changed since fitting/rendering: {path}")


def training_rgb_paths(manifest, data):
    return {(manifest.parent/"rgb"/r["rgb"]).resolve() for r in data["train"]}


def predictions(split, root, hashes):
    folder = REPORTS/split
    render = score.read_record(folder/"render/render.json",hashes)
    init = {"matched_ir":split_paths(split),"pure_rgb":rgb_paths(split)}
    manifest = Path(init["matched_ir"][2]).resolve()
    data = score.read_record(manifest,hashes)
    n_train,n = shared.number_of_views(split)
    if (render["schema"] != METHOD+".render.v1" or render["status"] != "complete" or render["split"] != split
            or render["quality_claims_allowed"] is not True or any_failed(render["cpu_native_failed_indices"])
            or Path(render["manifest"]).resolve() != manifest or render["manifest_sha256"] != hashes[str(manifest)]
            or Path(render["pred_root"]).resolve() != root or len(render["frames"]) != n
            or (data["width"],data["height"],len(data["train"]),len(data["test"])) != (320,240,n_train,n)):
        raise ValueError("Incomplete matched registration or native-baseline parity")
    for mapping in ("fit_receipt","fit_receipt_sha256","weights_sha256","checkpoints","candidate_checkpoints","native_render_roots"):
        if set(render[mapping]) != set(ARMS):
            raise ValueError(f"Paired receipt must bind both runs: {mapping}")
    if not render["sources_sha256"]:
        raise ValueError("Missing render implementation dependencies")
    for p,d in render["sources_sha256"].items():
        bind_sha(p,d,hashes)
    allowed = training_rgb_paths(manifest,data)
    labels = {g:{} for g in ("native_ir","native_rgb",*ARMS)}
    for arm in ARMS:
        checkpoint,native,mpath = init[arm]
        fit_file = folder/arm/"training.json"
        fit = score.read_record(fit_file,hashes)
        original = render["checkpoints"][arm]
        final = render["candidate_checkpoints"][arm]
        if (fit["schema"] != METHOD+".training.v1" or fit["status"] != "complete" or fit["arm"] != arm
                or fit["split"] != split or fit["optimization_epochs"] != 3 or len(fit["epochs"]) != 3
                or fit["thermal_images_opened"] != 0 or fit["optimization_views"] != n_train
                or fit["rgb_view_visits"] != 3*n_train or fit["protocol_sha256"] != sha(PROTOCOL)
                or fit["epochs"][-1]["total_sha256"] != fit["delta_means_sha256"]
                or list(map(Path,fit["optimization_rgb_order"])) != [(manifest.parent/"rgb"/row["rgb"]).resolve() for row in data["train"]]
                or Path(mpath).resolve() != manifest or Path(fit["manifest_path"]).resolve() != manifest
                or fit["manifest_sha256"] != hashes[str(manifest)] or fit["checkpoint_sha256"] != checkpoint["sha256"]
                or Path(fit["checkpoint_path"]).resolve() != Path(checkpoint["path"]).resolve()
                or Path(original["path"]).resolve() != Path(checkpoint["path"]).resolve() or original["sha256"] != checkpoint["sha256"]
                or final["base_sha256"] != checkpoint["sha256"] or render["weights_sha256"][arm] != fit["weights_sha256"]
                or Path(render["native_render_roots"][arm]).resolve() != Path(native).resolve()
                or Path(render["fit_receipt"][arm]).resolve() != fit_file or render["fit_receipt_sha256"][arm] != hashes[str(fit_file)]):
            raise ValueError(f"Different optimizer budget, start point or checkpoint lineage: {arm}")
        opt_hashes = {Path(p).resolve():d for p,d in fit["training_rgb_sha256"].items()}
        if len(allowed) != n_train or set(opt_hashes) != allowed:
            raise ValueError(f"RGB-only training paths do not match the optimization set: {arm}")
        for p,d in opt_hashes.items():
            bind_sha(p,d,hashes)
        if not fit["source_sha256"]:
            raise ValueError("Training source fingerprints are missing")
        for p,d in fit["source_sha256"].items():
            bind_sha(p,d,hashes)
        for p,d in ((checkpoint["path"],checkpoint["sha256"]),(fit["weights_path"],fit["weights_sha256"]),
                    (final["path"],final["sha256"])):
            bind_sha(p,d,hashes)
        with np.load(fit["weights_path"],allow_pickle=False) as weights:
            if weights.files != ["delta_means"]:
                raise ValueError("Expected a single native center displacement")
            d = weights["delta_means"]
            if (d.shape != (fit["point_count"],3) or d.dtype != np.float32 or not np.isfinite(d).all() or
                    score.digest(memoryview(np.ascontiguousarray(d)).cast("B")) != fit["delta_means_sha256"]):
                raise ValueError("Gaussian center displacement is inconsistent with the three training epochs")
        prediction_root = (root/arm).resolve()
        if prediction_root == Path(native).resolve():
            raise ValueError("Native and refined prediction paths must be distinct")
    for i,(row,f) in enumerate(zip(data["test"],render["frames"],strict=True)):
        name = f"{i:05d}.png"
        if ((f["index"],f["filename"],f["manifest_rgb_identity"],f["timestamp"]) != (i,name,row["rgb"],row["timestamp"])
                or any(set(f[k]) != set(ARMS) for k in ("native_audit","png_sha256","cpu_base_codes_sha256"))):
            raise ValueError(f"Unbound matched predictions at {name}")
        for arm in ARMS:
            audit = f["native_audit"][arm]
            if (audit["passed"] is not True or not 0 <= audit["mean_code_difference"] <= .25
                    or not 0 <= audit["fraction_over_two"] <= .001 or not 0 <= audit["max_code_difference"] <= 255
                    or not re.fullmatch("[0-9a-f]{64}",f["cpu_base_codes_sha256"][arm])):
                raise ValueError(f"Unverified original CPU/native parity: {arm}/{name}")
            labels[BASE[arm]][name] = audit["native_sha256"]
            labels[arm][name] = f["png_sha256"][arm]
    return {arm:root/arm for arm in ARMS},labels,manifest,data["test"]


def any_failed(failed):
    return any(failed.values()) if isinstance(failed,dict) else bool(failed)


def contrasts(split):
    labels = groups(split)
    # First four contrasts identify the training question, followed by all other pairs.
    preferred = [("matched_ir","pure_rgb"),("native_ir","native_rgb"),("matched_ir","native_ir"),("pure_rgb","native_rgb")]
    done = {frozenset(pair) for pair in preferred}
    for a,b in combinations(labels,2):
        if frozenset((a,b)) not in done:
            preferred.append((a,b))
    return preferred


def intervals(split, series, counts):
    """Paired differences on 23 calendar blocks; preserve per-edge pooling for the ROI."""
    args = dict(block_size=32 if split=="official" else 4,repetitions=2000,seed=20261114)
    def one(a,b):
        result = compare_results.paired_block_bootstrap(b,a,counts,**args)
        return dict(difference=result["difference_run_minus_reference"],ci95=result["ci95_difference_run_minus_reference"],
                    blocks=result["blocks"],valid_repetitions=result["valid_repetitions"])
    results = {f"{a}_minus_{b}":one(series[a],series[b]) for a,b in contrasts(split)}
    ir_gain = [x-y for x,y in zip(series["matched_ir"],series["native_ir"],strict=True)]
    rgb_gain = [x-y for x,y in zip(series["pure_rgb"],series["native_rgb"],strict=True)]
    results["matched_ir_minus_native_ir__minus__pure_rgb_minus_native_rgb"] = one(ir_gain,rgb_gain)
    return dict(direction="signed first minus second; interaction is difference between within-base changes",
                block_size=args["block_size"],replicates=args["repetitions"],seed=args["seed"],contrasts=results)


def quality_intervals(split, rows):
    labels, frames = groups(split), list(rows.values())
    samples = [r["native_ir"]["regions"][score.ROI]["gradient_samples"] for r in frames]
    if any(samples != [r[g]["regions"][score.ROI]["gradient_samples"] for r in frames] for g in labels):
        raise ValueError("Region sample counts must agree for all models")
    error = {g:[r[g]["regions"][score.ROI]["gradient_abs_error_sum"] for r in frames] for g in labels}
    result = {"gradient_MAE":intervals(split,error,samples)}
    for k in ("PSNR","SSIM"):
        result[k] = intervals(split,{g:[r[g]["full"][k] for r in frames] for g in labels},[1]*len(frames))
    return result


def benchmark(split,table):
    primary = lambda g:table[g]["regions"][score.ROI]["gradient_MAE"]
    third = groups(split)[-1]
    rows = {}
    for ref in ("native_ir","pure_rgb",third):
        e = primary("matched_ir") - primary(ref)
        rows[ref] = {"ROI_gradient_MAE_difference":e,
            "ROI_gradient_MAE_reduction_percent":100*(-e)/primary(ref) if primary(ref)>0 else None,
            "full_differences":{k:table["matched_ir"]["full"][k]-table[ref]["full"][k]
                                for k in ("PSNR","SSIM","gradient_MAE")}}
    return {"direction":"matched_ir minus reference; positive reduction percent means lower error",
            "comparisons":rows,"official_local_goal_met":(
                primary("matched_ir") < min(primary("native_ir"),primary("dtg")) if split=="official" else None),
            "DTG_full_PSNR_above_matched_ir":(
                table["dtg"]["full"]["PSNR"] > table["matched_ir"]["full"]["PSNR"] if split=="official" else None)}


def quality(split, root, out):
    if out.exists():
        raise FileExistsError(out)
    start = time.monotonic()
    source_paths = (Path(__file__),Path(shared.__file__),Path(score.__file__),Path(compare_results.__file__),
                    score.METRIC_SOURCE,PROTOCOL)
    sources = {str(p.resolve()):sha(p) for p in source_paths}
    refs, old = score.references(split,sources)
    new, expected, manifest, views = predictions(split,root,sources)
    mapping = {"identity":"native_ir","val_rgb":"native_rgb"}
    renders = {mapping.get(k,k):v["renders"] for k,v in old.items()}
    renders.update(new)
    if set(renders) != set(groups(split)):
        raise ValueError("Missing registered baseline")
    truth = {k:old["identity"][k] for k in ("gt","thermal")}
    funcs = score.reference_functions(score.METRIC_SOURCE.read_bytes())
    table,rows,hashes,originals,decoded = shared.evaluate_views(renders,truth,expected,manifest,views,funcs)
    parity = {mapping.get(k,k):score.check_reference(table[mapping.get(k,k)],v,decoded) for k,v in refs.items()}
    paired = quality_intervals(split,rows)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix="polish-quality-") as temp:
        stage = Path(temp)/"ready"
        stage.mkdir()
        score.write(stage/"inputs.json",dict(method=METHOD,split=split,folders={k:str(v) for k,v in {**truth,**renders}.items()},
            png_sha256=hashes,manifest_ground_truth_sha256=originals,sources_sha256=sources,gt_sha256=decoded[0],thermal_sha256=decoded[1]))
        score.write(stage/"per_view.json",funcs["json_safe"](rows))
        score.write(stage/"result.json",funcs["json_safe"](dict(method=METHOD,split=split,status="complete",frames=len(views),
            table=table,reference_parity_differences=parity,paired_time_blocks=paired,benchmark=benchmark(split,table),seconds=time.monotonic()-start,
            inputs_sha256=sha(stage/"inputs.json"),per_view_sha256=sha(stage/"per_view.json"))))
        stage.rename(out)
    print(f"{split}: all five quality tables archived",flush=True)


def verified_quality(split, directory):
    src = directory/"inputs.json"
    inputs, result, rows = [json.loads((directory/n).read_bytes()) for n in ("inputs.json","result.json","per_view.json")]
    labels = groups(split)
    names = [f"{i:05d}.png" for i in range(shared.number_of_views(split)[1])]
    if (any(r["method"] != METHOD or r["split"] != split for r in (inputs,result)) or result["status"] != "complete"
            or result["inputs_sha256"] != sha(src) or result["per_view_sha256"] != sha(directory/"per_view.json")
            or result["frames"] != len(names) or set(result["table"]) != set(labels) or list(rows) != names
            or set(inputs["folders"]) != {"gt","thermal",*labels} or set(inputs["png_sha256"]) != set(inputs["folders"])
            or any(sorted(h) != names for h in inputs["png_sha256"].values()) or any(set(r) != set(labels) for r in rows.values())):
        raise ValueError("Five complete scored groups and identical ordered inputs are required")
    for g in labels:
        frame = [r[g] for r in rows.values()]
        data = [r["regions"][score.ROI] for r in frame]
        count = sum(e["gradient_samples"] for e in data)
        table = result["table"][g]
        if (count <= 0 or table["regions"][score.ROI]["gradient_MAE"] != sum(e["gradient_abs_error_sum"] for e in data)/count
                or any(float(np.mean([r["full"][k] for r in frame],dtype=np.float32)) != table["full"][k] for k in ("PSNR","SSIM"))):
            raise ValueError(f"Stored quality values failed paired-row replay: {g}")
    return inputs,names


def lpips(split, qdir, out):
    inputs,names = verified_quality(split,qdir)
    labels = groups(split)
    cal = perception.read(perception.CALIBRATION)
    cpu = perception.cpu
    if (sha(perception.BACKEND) != cal["script_sha256"] or cpu.HASHES != cal["expected_weight_sha256"]
            or (cpu.cv2.__version__,np.__version__) != (cal["opencv"],cal["numpy"])
            or any(cal["scores"][m]["within_tolerance"] is not True for m in perception.NETS)
            or cpu.cv2.getNumThreads() != 1 or cpu.cv2.ocl.useOpenCL()):
        raise ValueError("Uncalibrated LPIPS implementation")
    folders = {k:Path(p) for k,p in inputs["folders"].items()}
    hashes = inputs["png_sha256"]
    with perception.exclusive_run(ROOT/".runtime/thermal_radiance_lpips.lock"):
        out.mkdir(parents=True,exist_ok=True)
        source = out/"sources.json"
        perception.save_once(source,dict(method=METHOD,split=split,labels=list(labels),nets=list(perception.NETS),
            frames=len(names),chunk_size=perception.CHUNK_SIZE,inputs_sha256=sha(qdir/"inputs.json"),
            quality_sha256=sha(qdir/"result.json"),backend_sha256=sha(perception.BACKEND),
            calibration_sha256=sha(perception.CALIBRATION),script_sha256=sha(Path(__file__)),
            measured_networks_source_sha256=sha(Path(perception.__file__)),weight_sha256=cpu.HASHES))
        bound = sha(source)
        all_rows,models,parts = [],{},{}
        for i in range(0,len(names),perception.CHUNK_SIZE):
            batch = names[i:i+perception.CHUNK_SIZE]
            path = out/f"frames_{i:03d}.json"
            if path.exists():
                part = perception.read(path)
                if (part["sources_sha256"] != bound or list(part["rows"]) != batch
                        or any(not perception.valid_row(part["rows"][n],labels,hashes,n) for n in batch)):
                    raise ValueError(f"Corrupted LPIPS partial results: {path}")
                for n in batch:
                    for g in ("gt",*labels):
                        perception.bound_png(folders[g],n,hashes[g][n])
            else:
                if not models:
                    models = {m:cpu.OpenCVLPIPS(m) for m in perception.NETS}
                batch_rows = {}
                for n in batch:
                    target = perception.decode(perception.bound_png(folders["gt"],n,hashes["gt"][n]))
                    feats = {m:model.features(target) for m,model in models.items()}
                    each = {}
                    for g in labels:
                        pred = perception.decode(perception.bound_png(folders[g],n,hashes[g][n]))
                        values = {m:model.distance(model.features(pred),feats[m]) for m,model in models.items()}
                        each[g] = dict(scores=values,render_sha256=hashes[g][n])
                    row = dict(gt_sha256=hashes["gt"][n],groups=each)
                    if not perception.valid_row(row,labels,hashes,n):
                        raise ValueError(f"Invalid perceptual score: {n}")
                    batch_rows[n] = row
                part = dict(sources_sha256=bound,rows=batch_rows)
                perception.save_once(path,part)
                print(f"{split}: measured {i+len(batch)}/{len(names)} on both LPIPS networks",flush=True)
            all_rows.extend(part["rows"].values())
            parts[path.name] = sha(path)
        series = {m:{g:[r["groups"][g]["scores"][m] for r in all_rows] for g in labels} for m in perception.NETS}
        table = {g:{m:float(np.mean(series[m][g],dtype=np.float32)) for m in perception.NETS} for g in labels}
        paired = {m:intervals(split,v,[1]*len(names)) for m,v in series.items()}
        perception.save_once(out/"result.json",dict(method=METHOD,split=split,status="complete",frames=len(names),
            sources_sha256=bound,chunks_sha256=parts,table=table,paired_time_blocks=paired))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=("seed0","seed1","official"),required=True)
    p.add_argument("--stage",choices=("all","quality","lpips"),default="all")
    p.add_argument("--pred-root",type=Path)
    p.add_argument("--quality-dir",type=Path)
    p.add_argument("--lpips-dir",type=Path)
    a = p.parse_args()
    q = (a.quality_dir or REPORTS/a.split/"quality").resolve()
    if a.stage == "quality" or a.stage == "all" and not q.exists():
        quality(a.split,(a.pred_root or OUTPUT/a.split).resolve(),q)
    if a.stage in ("all","lpips"):
        lpips(a.split,q,(a.lpips_dir or REPORTS/a.split/"lpips").resolve())
