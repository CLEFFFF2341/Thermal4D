"""Ten-arm evaluation of registered thermal supervision on the frozen DTG-aligned ROI."""
import argparse
import json
import math
import os
import tempfile
import time
from pathlib import Path

import evaluate_rgb_thermal_alternation as shared
import compare_results
from evaluate_rgb_thermal_alternation import np, perception, score, sha, train_pairs
from gaussian_cpu_render import split_paths

ROOT = score.ROOT
METHOD = "registered_ir_structure"
ARMS = ("candidate", "raw_ir", "wrongtime", "rgb_orientation", "isotropic", "rgb_pixel")
NEW = (*ARMS, "cpu_base")
GUARDS = ("identity", "val_rgb", *ARMS[1:], "cpu_base")
REPORTS = ROOT / "reports/registered_ir_structure_20261118"
OUTPUT = ROOT / "output/registered_ir_structure_20261118"
PROTOCOL = ROOT / "reports/REGISTERED_IR_STRUCTURE_PROTOCOL_zh.md"


def groups(split):
    return ("identity", "val_rgb", "dtg" if split == "official" else "val_uniform", *NEW)


def gates(split, table):
    labels = groups(split)
    if set(table) != set(labels):
        raise ValueError("Expected ten registered models")
    e = {g: table[g]["regions"][score.ROI]["gradient_MAE"] for g in labels}
    p = {g: table[g]["full"]["PSNR"] for g in labels}
    if not all(math.isfinite(v) for v in (*e.values(), *p.values())):
        raise ValueError("Nonfinite primary endpoint or PSNR")
    return {**{f"E<{g}": e["candidate"] < e[g] for g in labels if g != "candidate"},
            **{f"PSNR-{g}>=-0.1": p["candidate"] - p[g] >= -.1 for g in GUARDS}}


def paired_intervals(split, rows):
    """Same 23 contiguous time blocks used by the archived aligned seed statistics."""
    frame_rows = list(rows.values())
    labels = groups(split)
    counts = [r["candidate"]["regions"][score.ROI]["gradient_samples"] for r in frame_rows]
    errors, psnr = {}, {}
    for g in labels:
        regions = [r[g]["regions"][score.ROI] for r in frame_rows]
        if [s["gradient_samples"] for s in regions] != counts:
            raise ValueError("Frozen ROI edge counts differ across registered models")
        errors[g] = [s["gradient_abs_error_sum"] for s in regions]
        psnr[g] = [r[g]["full"]["PSNR"] for r in frame_rows]
    block_size = 32 if split == "official" else 4
    comparisons = {}
    for g in labels:
        if g == "candidate":
            continue
        item = {}
        for key, values, denom in (("gradient_MAE",errors,counts),("PSNR_dB",psnr,[1]*len(counts))):
            res = compare_results.paired_block_bootstrap(values[g],values["candidate"],denom,
                block_size=block_size,repetitions=2000,seed=20261114)
            item[key] = dict(difference=res["difference_run_minus_reference"],
                             ci95=res["ci95_difference_run_minus_reference"],blocks=res["blocks"],
                             valid_repetitions=res["valid_repetitions"])
        comparisons[g] = item
    return dict(direction="candidate minus named reference",block_size_evaluated_frames=block_size,
                replicates=2000,seed=20261114,comparisons=comparisons)


def bind_digests(records, hashes):
    if not records:
        raise ValueError("Missing dependency fingerprints")
    for name, expected in records.items():
        key = str(Path(name).resolve())
        if key not in hashes:
            hashes[key] = sha(Path(key))
        if hashes[key] != expected:
            raise ValueError(f"Changed dependency: {key}")


def native_parity(cpu, native, audit, expected_cpu):
    """Independently recompute the per-channel integer audit from both actual PNGs."""
    a, b = (p.read_bytes() for p in (cpu, native))
    if score.digest(a) != expected_cpu or score.digest(b) != audit["native_sha256"]:
        raise ValueError("CPU/native file hashes changed")
    images = [score.cv2.imdecode(np.frombuffer(blob, np.uint8), score.cv2.IMREAD_UNCHANGED) for blob in (a,b)]
    if any(x is None or x.dtype != np.uint8 or x.shape != (240,320,3) for x in images):
        raise ValueError("CPU/native audit requires actual RGB8 320×240 PNGs")
    diff = np.abs(images[0].astype(np.int16) - images[1])
    mean, fraction = float(diff.mean()), float(np.mean(diff > 2))
    if (audit["passed"] is not True or mean > .25 or fraction > .001 or
            (mean, fraction, int(diff.max())) !=
            (audit["mean_code_difference"], audit["fraction_over_two"], audit["max_code_difference"])):
        raise ValueError(f"Stored calibrated rendering parity cannot be reproduced: {cpu.name}")


def bound_predictions(split, pred_root, hashes):
    from registered_ir_training_operator import load_operator, operator_path
    folder = REPORTS / split
    fit_path, render_path, calibration_path = (folder / s for s in
        ("training.json", "render/render.json", "base_calibration.json"))
    fit, render, cal = [score.read_record(p, hashes) for p in (fit_path, render_path, calibration_path)]
    checkpoint, native, manifest = split_paths(split)
    native, manifest = Path(native).resolve(), Path(manifest).resolve()
    data = score.read_record(manifest, hashes)
    n_train, n = shared.number_of_views(split)
    if (fit["schema"] != METHOD+".training.v1" or render["schema"] != METHOD+".render.v1"
            or any(r["split"] != split for r in (cal, fit, render)) or cal["pass"] is not True
            or any(r["status"] != "complete" for r in (fit, render))
            or render["quality_claims_allowed"] is not True or render["cpu_native_failed_indices"]
            or fit["optimization_views"] != n_train or (len(data["train"]), len(data["test"])) != (n_train,n)
            or (data["width"], data["height"]) != (320,240) or len(render["frames"]) != n
            or set(fit["weights_sha256"]) != set(ARMS) or set(fit["arms"]) != set(ARMS)
            or render["weights_sha256"] != fit["weights_sha256"]
            or any(r["manifest_sha256"] != hashes[str(manifest)] for r in (cal, fit, render))
            or Path(fit["manifest_path"]).resolve() != manifest or Path(render["manifest"]).resolve() != manifest
            or Path(fit["checkpoint_path"]).resolve() != Path(checkpoint["path"]).resolve()
            or Path(render["checkpoint"]["path"]).resolve() != Path(checkpoint["path"]).resolve()
            or any(h != checkpoint["sha256"] for h in (fit["checkpoint_sha256"], cal["checkpoint_sha256"],
                                                       render["checkpoint"]["sha256"]))
            or Path(render["fit_receipt"]).resolve() != fit_path or render["fit_receipt_sha256"] != hashes[str(fit_path)]
            or Path(render["calibration"]).resolve() != calibration_path or render["calibration_sha256"] != hashes[str(calibration_path)]
            or Path(fit["base_calibration"]).resolve() != calibration_path or fit["base_calibration_sha256"] != hashes[str(calibration_path)]
            or render["candidate_rendered_from_reopened_final"] is not True
            or render["candidate_checkpoint"]["load_model_sh0_equal"] is not True
            or render["candidate_checkpoint"]["base_sha256"] != checkpoint["sha256"]
            or Path(render["weights_root"]).resolve() != Path(fit["weights_dir"]).resolve()
            or fit["point_count"] != render["point_count"]
            or Path(render["pred_root"]).resolve() != pred_root or Path(render["native_render_root"]).resolve() != native):
        raise ValueError("Training, native IR calibration or render provenance mismatch")
    for digests in (cal["sources"], fit["source_sha256"], render["sources_sha256"],
                    {checkpoint["path"]:checkpoint["sha256"],
                     render["candidate_checkpoint"]["path"]:render["candidate_checkpoint"]["sha256"]},
                    {Path(fit["weights_dir"])/f"{a}.npz":d for a,d in fit["weights_sha256"].items()}):
        bind_digests(digests, hashes)
    if not set(cal["sources"]).issubset(render["sources_sha256"]):
        raise ValueError("Calibrated forward sources missing from inference receipt")
    op = load_operator(split)
    op_path = operator_path(split).resolve()
    if op_path not in {Path(p).resolve() for p in fit["source_sha256"]}:
        raise ValueError("Training did not bind the deployed registration")
    pairs = train_pairs(manifest, split)
    actual_training = {Path(p).resolve():d for p,d in fit["training_image_sha256"].items()}
    if set(actual_training) != {Path(row[m]).resolve() for row,_,_,_ in pairs for m in ("rgb","thermal")}:
        raise ValueError("Training input set differs from the optimization partition")
    registrations = json.loads(op_path.read_bytes())["rows"]
    for i, ((row,c,t,wrong), used, registration) in enumerate(zip(pairs,fit["inputs"],registrations,strict=True)):
        if ((used["row"], used["camera"], used["original_frame"], used["wrong_frame"]) != (i,c,t,(t+368)%736)
                or (registration["manifest_train_index"],registration["camera"],registration["time"]) != (i,c,t)
                or any(registration[band+"_sha256"] != actual_training[Path(path).resolve()]
                       for band,path in (("rgb",row["rgb"]),("thermal",row["thermal"]),("wrong_thermal",wrong)))
                or any(Path(a).resolve() != Path(b).resolve() for a,b in (
                    (row["rgb"],used["rgb"]), (row["thermal"],used["thermal"]), (wrong,used["wrong_thermal"]),
                    (op.source(c,t,"correct"),row["thermal"]), (op.source(c,t,"wrongtime"),wrong)))):
            raise ValueError(f"Training source mismatch at ordinal {i}")
    bind_digests(actual_training, hashes)
    expected = {g:{} for g in (*NEW,"identity")}
    for i,(view,frame) in enumerate(zip(data["test"],render["frames"],strict=True)):
        name = f"{i:05d}.png"
        if ((frame["index"],frame["filename"],frame["manifest_rgb_identity"],frame["timestamp"]) !=
                (i,name,view["rgb"],view["timestamp"]) or set(frame["png_sha256"]) != set(NEW)):
            raise ValueError(f"Unbound prediction identity at {name}")
        for g in NEW:
            expected[g][name] = frame["png_sha256"][g]
        expected["identity"][name] = frame["native_audit"]["native_sha256"]
        native_parity(pred_root/"cpu_base"/name, native/name, frame["native_audit"], expected["cpu_base"][name])
    if ([f["index"] for f in cal["frames"]] != list(range(0,n,n//4)) or
            any(f["passed"] is not True or expected["identity"][f"{f['index']:05d}.png"] != f["native_sha256"]
                for f in cal["frames"])):
        raise ValueError("The four-view native baseline calibration failed")
    return {g:pred_root/g for g in NEW}, expected, manifest, data["test"]


def quality(split, pred_root, out):
    require_previous_pass(split)
    if out.exists():
        raise FileExistsError(out)
    start = time.monotonic()
    sources = {str(p):sha(p) for p in
        (Path(__file__).resolve(), Path(shared.__file__), Path(score.__file__), Path(compare_results.__file__),
         score.METRIC_SOURCE, PROTOCOL)}
    refs, old = score.references(split, sources)
    new, expected, manifest, views = bound_predictions(split,pred_root,sources)
    functions = score.reference_functions(score.METRIC_SOURCE.read_bytes())
    truth = {k:old["identity"][k] for k in ("gt","thermal")}
    renders = {**{g:v["renders"] for g,v in old.items()}, **new}
    table, rows, png, originals, decoded = shared.evaluate_views(renders,truth,expected,manifest,views,functions)
    parity = {g:score.check_reference(table[g],ref,decoded) for g,ref in refs.items()}
    conditions = gates(split, table)
    paired = paired_intervals(split,rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix="registered-score-") as tmp:
        stage = Path(tmp)/"quality"
        stage.mkdir()
        score.write(stage/"inputs.json",dict(method=METHOD,split=split,folders={k:str(v) for k,v in {**truth,**renders}.items()},
            png_sha256=png,manifest_ground_truth_sha256=originals,sources_sha256=sources,gt_sha256=decoded[0],thermal_sha256=decoded[1]))
        score.write(stage/"per_view.json",functions["json_safe"](rows))
        score.write(stage/"result.json",functions["json_safe"](dict(method=METHOD,split=split,pid=os.getpid(),
            seconds=time.monotonic()-start,table=table,reference_parity_differences=parity,
            paired_time_blocks=paired,stage_gates=conditions,
            stage_all_pass=all(conditions.values()),stage_passed=sum(conditions.values()),
            inputs_sha256=sha(stage/"inputs.json"),per_view_sha256=sha(stage/"per_view.json"))))
        stage.rename(out)
    print(f"{split} quality {sum(conditions.values())}/17", flush=True)


def verified_quality(split, folder):
    src = folder/"inputs.json"
    inputs, stage, rows = (json.loads((folder/f).read_bytes()) for f in ("inputs.json","result.json","per_view.json"))
    labels = groups(split)
    names = [f"{i:05d}.png" for i in range(shared.number_of_views(split)[1])]
    conditions = gates(split, stage["table"])
    if (any(r["method"] != METHOD or r["split"] != split for r in (stage,inputs))
            or stage["inputs_sha256"] != sha(src) or stage["per_view_sha256"] != sha(folder/"per_view.json")
            or stage["stage_gates"] != conditions or stage["stage_all_pass"] is not True
            or stage["stage_passed"] != 17 or not all(conditions.values()) or list(rows) != names
            or set(inputs["png_sha256"]) != {"gt","thermal",*labels}
            or any(sorted(h) != names for h in inputs["png_sha256"].values())
            or any(set(r) != set(labels) for r in rows.values())):
        raise ValueError("Promotion requires a verified complete ROI/PSNR pass")
    for label in labels:
        values = [r[label] for r in rows.values()]
        region = [r["regions"][score.ROI] for r in values]
        count = sum(s["gradient_samples"] for s in region)
        table = stage["table"][label]
        if (count <= 0 or sum(s["gradient_abs_error_sum"] for s in region)/count != table["regions"][score.ROI]["gradient_MAE"]
                or any(float(np.mean([r["full"][m] for r in values],dtype=np.float32)) != table["full"][m]
                       for m in ("PSNR","SSIM"))):
            raise ValueError(f"Quality summary disagrees with actual rows for {label}")
    return inputs, names


def lpips(split, folder, out, max_chunks=None):
    require_previous_pass(split)
    verified_quality(split,folder)
    perception.METHOD_ARMS[METHOD] = NEW
    perception.METHOD_GUARDRAILS[METHOD] = GUARDS
    with perception.exclusive_run(ROOT/".runtime/thermal_radiance_lpips.lock"):
        perception.evaluate(folder/"inputs.json",out,max_chunks)


def completed_split(split):
    """Verify light and both-network per-view measurements before promoting a split."""
    q, p = REPORTS/split/"quality", REPORTS/split/"lpips"
    inputs, names = verified_quality(split,q)
    final, sources = [json.loads((p/f).read_bytes()) for f in ("result.json","sources.json")]
    labels = groups(split)
    if (sources["schema"] != METHOD+".lpips.sources.v1" or sources["split"] != split
            or tuple(sources["groups"]) != labels or set(sources["nets"]) != {"vgg","alex"}
            or sources["inputs_sha256"] != sha(q/"inputs.json") or sources["stage_result_sha256"] != sha(q/"result.json")
            or sources["protocol_sha256"] != sha(PROTOCOL) or sources["calibration_sha256"] != sha(perception.CALIBRATION)
            or sources["backend_sha256"] != sha(perception.BACKEND) or sources["weight_sha256"] != perception.cpu.HASHES
            or final["sources_sha256"] != sha(p/"sources.json") or final["frames"] != len(names)):
        raise ValueError("LPIPS sources or groups do not match the registered evaluation")
    chunks = [f"frames_{i:03d}.json" for i in range(0,len(names),perception.CHUNK_SIZE)]
    if set(final["chunks_sha256"]) != set(chunks):
        raise ValueError("Missing registered LPIPS frames")
    rows = []
    for ordinal, filename in enumerate(chunks):
        start = ordinal*perception.CHUNK_SIZE
        part = json.loads((p/filename).read_bytes())
        if (sha(p/filename) != final["chunks_sha256"][filename] or part["sources_sha256"] != final["sources_sha256"]
                or list(part["rows"]) != names[start:start+perception.CHUNK_SIZE]
                or any(not perception.valid_row(r,labels,inputs["png_sha256"],n) for n,r in part["rows"].items())):
            raise ValueError("LPIPS paired frame provenance disagrees")
        rows.extend(part["rows"].values())
    table = {g:{m:float(np.mean([r["groups"][g]["scores"][m] for r in rows],dtype=np.float32))
                for m in ("alex","vgg")} for g in labels}
    conditions = {f"VGG<={g}":table["candidate"]["vgg"] <= table[g]["vgg"] for g in GUARDS}
    if (table != final["table"] or conditions != final["stage_gates"] or not all(conditions.values())
            or final["stage_all_pass"] is not True or final["stage_passed"] != 8):
        raise ValueError("Candidate failed or unverifiable on registered VGG guardrails")
    return {str(f):sha(f) for f in (q/"result.json",p/"result.json",p/"sources.json")}


def require_previous_pass(split):
    if split not in ("seed0","seed1","official"):
        raise ValueError(split)
    prior = {"seed0":(), "seed1":("seed0",), "official":("seed0","seed1")}[split]
    return {p:d for s in prior for p,d in completed_split(s).items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("quality","lpips"),required=True)
    parser.add_argument("--split",choices=("seed0","seed1","official"),required=True)
    parser.add_argument("--pred-root",type=Path)
    parser.add_argument("--inputs",type=Path,help="Bound quality/inputs.json for LPIPS")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--max-chunks",type=int)
    a = parser.parse_args()
    if a.max_chunks is not None and (a.stage != "lpips" or a.max_chunks < 1):
        parser.error("--max-chunks applies to LPIPS and must be positive")
    out = (a.out or REPORTS/a.split/a.stage).resolve()
    if a.stage == "quality":
        quality(a.split,(a.pred_root or OUTPUT/a.split).resolve(),out)
    else:
        src = (a.inputs or REPORTS/a.split/"quality/inputs.json").resolve()
        if src.name != "inputs.json":
            parser.error("Expected quality/inputs.json")
        lpips(a.split,src.parent,out,a.max_chunks)
