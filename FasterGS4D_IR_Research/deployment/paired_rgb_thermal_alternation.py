"""Recheck bound RGB/GT pixels and give descriptive within-sequence paired block intervals."""
import argparse
import hashlib
import io
import math
from pathlib import Path
import tempfile
import time

import evaluate_rgb_thermal_alternation as experiment
import compare_results as paired
import numpy as np

score = experiment.score
sha = experiment.sha


def require(value, message):
    if not value:
        raise ValueError(message)


def wins(candidate, reference, *, lower, mask=None):
    delta = np.asarray(candidate) - np.asarray(reference)
    if mask is not None:
        delta = delta[mask]
    if lower:
        delta = -delta
    return dict(win=int(np.sum(delta > 0)), tie=int(np.sum(delta == 0)), loss=int(np.sum(delta < 0)))


def comparisons(split, errors, psnr, counts, table):
    block = 32 if split == "official" else 4
    params = dict(block_size=block, repetitions=2000, seed=paired.DEFAULT_SEED)
    positive = np.asarray(counts) > 0
    groups = experiment.groups(split)
    output = {}
    for g in groups:
        if g == "candidate":
            continue
        e = paired.paired_block_bootstrap(errors[g], errors["candidate"], counts, **params)
        # A frame contributes one observation to the PSNR-in-dB mean.
        p = paired.paired_block_bootstrap(psnr[g], psnr["candidate"], [1]*len(counts), **params)
        require(e["blocks"] == p["blocks"] == 23 and e["valid_repetitions"] == p["valid_repetitions"] == 2000,
                f"Unexpected block coverage for {g}")
        for arm, field in ((g, "reference_gradient_MAE"), ("candidate", "gradient_MAE")):
            pooled = table[arm]["regions"][score.ROI]["gradient_MAE"]
            require(math.isclose(e[field], pooled, abs_tol=1e-14, rel_tol=1e-12), f"ROI summary differs: {arm}")
            require(float(np.mean(psnr[arm], dtype=np.float32)) == table[arm]["full"]["PSNR"], f"PSNR differs: {arm}")
        output[g] = dict(
            roi_gradient_mae=dict(candidate=e["gradient_MAE"], reference=e["reference_gradient_MAE"],
                difference=e["difference_run_minus_reference"], difference_ci95=e["ci95_difference_run_minus_reference"],
                reduction_percent=e["improvement_percent"], reduction_percent_ci95=e["ci95_improvement_percent"],
                frame_outcomes=wins(errors["candidate"], errors[g], lower=True, mask=positive),
                excluded_empty_frames=int(np.sum(~positive))),
            psnr_db=dict(candidate=table["candidate"]["full"]["PSNR"], reference=table[g]["full"]["PSNR"],
                registered_difference=table["candidate"]["full"]["PSNR"] - table[g]["full"]["PSNR"],
                paired_frame_mean_difference=p["difference_run_minus_reference"],
                paired_frame_mean_difference_ci95=p["ci95_difference_run_minus_reference"],
                frame_outcomes=wins(psnr["candidate"], psnr[g], lower=False)))
    return output


def run(split):
    start = time.monotonic()
    directory = experiment.REPORTS / split
    quality = directory / "quality"
    sources = {}
    exit_path = directory / "process/quality/exit.json"
    process = score.read_record(exit_path, sources)
    require(process["actual_exit_code"] == 0 and process["stage"] == "quality" and process["split"] == split,
            "Quality must finish successfully before reading any predictions or quality outputs")
    result = score.read_record(quality/"result.json", sources)
    require(result["pid"] == process["pid"] and result["method"] == experiment.METHOD and result["split"] == split,
            "Quality result and exited process differ")
    inputs = score.read_record(quality/"inputs.json", sources)
    rows = score.read_record(quality/"per_view.json", sources)
    require(result["inputs_sha256"] == sources[str(quality/"inputs.json")]
            and result["per_view_sha256"] == sources[str(quality/"per_view.json")]
            and inputs["method"] == experiment.METHOD and inputs["split"] == split, "Quality inputs or rows changed")
    frozen = inputs["sources_sha256"]
    require(all(sha(Path(p)) == d for p,d in frozen.items()), "Bound quality sources changed")
    old, old_paths = score.references(split, sources)
    render_path = directory/"render/render.json"
    render = score.read_record(render_path, sources)
    manifest_path = Path(render["manifest"]).resolve()
    data = score.read_record(manifest_path, sources)
    require(sources[str(render_path)] == frozen[str(render_path)] and sources[str(manifest_path)] == render["manifest_sha256"]
            and render["schema"] == experiment.METHOD+".render.v1" and render["split"] == split
            and render["status"] == "complete" and render["quality_claims_allowed"] is True
            and not render["cpu_native_failed_indices"], "Stale or unverified native render/manifest")
    folders = {**{k: v["renders"] for k,v in old_paths.items()},
               **{k: Path(render["pred_root"])/k for k in experiment.NEW},
               **{k: old_paths["identity"][k] for k in ("gt","thermal")}}
    require(folders == {k:Path(v) for k,v in inputs["folders"].items()}, "Scored directory differs from its receipt")
    groups = experiment.groups(split)
    names = [f"{i:05d}.png" for i in range(experiment.number_of_views(split)[1])]
    require(list(rows) == names and len(data["test"]) == len(render["frames"]) == len(names)
            and set(inputs["png_sha256"]) == set(folders)
            and all(sorted(d) == names for d in inputs["png_sha256"].values()), "Frame inventory differs")
    functions = score.reference_functions(score.METRIC_SOURCE.read_bytes())
    target_hashes = {k:hashlib.sha256() for k in ("gt","thermal")}
    original_hashes = {}
    counts, errors, psnr = [], {g:[] for g in groups}, {g:[] for g in groups}
    for i,(name,frame,view) in enumerate(zip(names,render["frames"],data["test"],strict=True)):
        require((frame["index"],frame["filename"],frame["manifest_rgb_identity"],frame["timestamp"]) ==
                (i,name,view["rgb"],view["timestamp"]) and frame["native_audit"]["passed"] is True
                and set(rows[name]) == set(groups), "Rendered view identity or frame groups differ")
        images = {}
        for key,folder in folders.items():
            raw = (folder/name).read_bytes()
            digest = score.digest(raw)
            require(digest == inputs["png_sha256"][key][name], f"Scored bytes changed: {key}/{name}")
            if key in experiment.NEW:
                require(digest == frame["png_sha256"][key], f"Prediction digest differs: {key}/{name}")
            if key == "val_rgb":
                require(digest == frame["native_audit"]["native_sha256"], f"Native RGB changed: {name}")
            images[key] = functions["read_rgb"](io.BytesIO(raw))
            require(images[key].shape == (240,320,3), f"Unexpected image shape: {key}/{name}")
            if key in target_hashes:
                band = "rgb" if key == "gt" else "thermal"
                path = (manifest_path.parent/band/view[band]).resolve()
                original = path.read_bytes()
                original_hashes[str(path)] = score.digest(original)
                if original_hashes[str(path)] != digest:
                    require(np.array_equal(functions["read_rgb"](io.BytesIO(original)), images[key]), "Wrong GT pixels")
                target_hashes[key].update(name.encode())
                target_hashes[key].update(images[key].tobytes())
        target = images["gt"]
        mask = functions["region_masks"](target, images["thermal"])[score.ROI]
        pixels = int(mask.sum())
        for g in groups:
            r = rows[name][g]
            e = functions["gradient_error"](images[g],target,mask)
            p = score.psnr(images[g],target)
            region = r["regions"][score.ROI]
            require(p == r["full"]["PSNR"] and pixels == region["pixels"] and
                    all(e[k] == region[k] for k in ("gradient_samples","gradient_abs_error_sum")),
                    f"Pixel audit differs from per-view measurements: {g}/{name}")
            errors[g].append(e["gradient_abs_error_sum"])
            psnr[g].append(p)
        counts.append(rows[name]["candidate"]["regions"][score.ROI]["gradient_samples"])
    gt_hash, ir_hash = (h.hexdigest() for h in target_hashes.values())
    require(original_hashes == inputs["manifest_ground_truth_sha256"] and gt_hash == inputs["gt_sha256"]
            and ir_hash == inputs["thermal_sha256"] and all((r["gt_sha256"],r["thermal_sha256"]) ==
            (gt_hash,ir_hash) for r in old.values()), "Ground-truth identity differs from registered baseline")
    conditions = experiment.gates(split, result["table"])
    require(conditions == result["stage_gates"] and all(conditions.values()) == result["stage_all_pass"]
            and sum(conditions.values()) == result["stage_passed"], "Registered quality gates differ")
    comparisons_by_ref = comparisons(split, errors, psnr, counts, result["table"])
    for p in (Path(__file__).resolve(), Path(paired.__file__).resolve()):
        sources[str(p)] = sha(p)
    return dict(method=experiment.METHOD, split=split, frames=len(names), region=score.ROI, gradient_samples=sum(counts),
                block_size=32 if split=="official" else 4, blocks=23, repetitions=2000, seed=paired.DEFAULT_SEED,
                confidence=.95, scope="Within this fixed seed and scene; contiguous nonoverlapping evaluation-frame blocks",
                difference_direction="candidate minus reference; negative ROI and positive PSNR favor candidate",
                roi_reduction_percent="100*(1-candidate/reference); positive favors candidate",
                gate_pass=result["stage_passed"], gate_total=len(conditions), all_gates_pass=result["stage_all_pass"],
                gt_sha256=gt_hash, thermal_sha256=ir_hash, sources_sha256=sources,
                audited_prediction_pngs=len(names)*len(groups), audited_scored_gt_pngs=2*len(names),
                audited_original_gt_pngs=len(original_hashes), comparisons=comparisons_by_ref, seconds=time.monotonic()-start)


def markdown(record):
    lines = [f"# {record['split']} 同帧配对统计", "",
             f"共 {record['frames']} 帧，按连续 {record['block_size']} 帧分成 23 块，同步有放回抽样 2,000 次。"
             "区间为当前场景和种子内的 95% 百分位区间。六项比较共享同一组抽样。",
             "", "差值均为候选减参照。梯度误差越低越好；PSNR 越高越好。胜／平／负为逐帧计数。"
             "PSNR 点估计按正式 float32 汇总相减，区间来自逐帧 PSNR 的配对均值差。",
             "", "| 参照 | 暗区热结构梯度 MAE 差 [95% 区间] | 胜／平／负 | PSNR 差 dB [95% 区间] | 胜／平／负 |",
             "|---|---:|---:|---:|---:|"]
    labels = dict(identity="旧 IR 0.1", val_rgb="原生纯 RGB", val_uniform="内部 uniform", dtg="DTG",
                  rgb_base="CPU 纯 RGB", rgb_only="仅 RGB 几何更新", wrongtime="错时 IR")
    def cell(point, bounds):
        return f"{point:+.8g} [{bounds[0]:+.8g}, {bounds[1]:+.8g}]"
    def tally(t):
        return f"{t['win']}/{t['tie']}/{t['loss']}"
    for g, v in record["comparisons"].items():
        e, p = v["roi_gradient_mae"], v["psnr_db"]
        lines.append(f"| {labels[g]} | {cell(e['difference'],e['difference_ci95'])} | {tally(e['frame_outcomes'])} "
                     f"| {cell(p['registered_difference'],p['paired_frame_mean_difference_ci95'])} | {tally(p['frame_outcomes'])} |")
    return "\n".join(lines)+"\n"


def self_check():
    for split, n in (("seed0",92),("official",736)):
        groups = experiment.groups(split)
        counts = [3+i%3 for i in range(n)]
        e = {g:[(.5 if g=="candidate" else 1.)*c for c in counts] for g in groups}
        p = {g:[32. if g=="candidate" else 31. for _ in counts] for g in groups}
        table = {g:dict(full=dict(PSNR=p[g][0]),regions={score.ROI:dict(gradient_MAE=e[g][0]/counts[0])}) for g in groups}
        comparisons_by_ref = comparisons(split,e,p,counts,table)
        require(len(comparisons_by_ref)==6,"Wrong reference count")
        for item in comparisons_by_ref.values():
            require(item["roi_gradient_mae"]["difference_ci95"]==[-.5,-.5]
                    and item["roi_gradient_mae"]["reduction_percent_ci95"]==[50.,50.]
                    and item["psnr_db"]["paired_frame_mean_difference_ci95"]==[1.,1.]
                    and item["psnr_db"]["frame_outcomes"]==dict(win=n,tie=0,loss=0),"Synthetic paired CI failed")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--split",choices=("seed0","seed1","official"))
    group.add_argument("--self-check",action="store_true")
    args=parser.parse_args()
    if args.self_check:
        self_check()
        print("Synthetic 92- and 736-frame statistics passed.")
    else:
        out=experiment.REPORTS/args.split/"paired_statistics"
        if out.exists():
            raise FileExistsError(out)
        record=run(args.split)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            stage=Path(tmp)/out.name
            stage.mkdir()
            score.write(stage/"statistics.json",record)
            (stage/"RESULTS_zh.md").write_text(markdown(record),encoding="utf-8")
            stage.rename(out)
        print(out)
