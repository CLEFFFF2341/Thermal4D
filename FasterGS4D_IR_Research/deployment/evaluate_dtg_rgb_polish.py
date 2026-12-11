"""Evaluate equally RGB-polished official DTG and FasterGS4D with the frozen image metrics."""
import argparse
import json
from pathlib import Path
import tempfile

import compare_results
import evaluate_rgb_thermal_alternation as shared
from evaluate_rgb_thermal_alternation import score, sha


ROOT = score.ROOT
REPORT = ROOT / "reports/dtg_polish_20261123"
ARCHIVE = ROOT / "reports/native_rgb_polish_20261118/official/quality"
MANIFEST = ROOT.parent / "FasterGS4D_DTG_Aligned/data/HairDryerDark/alignment.json"
OFFICIAL_SHA = "fd2d616d9c9a9e44a834abb6cacbb9cf3eb6cbf922e5e8b8b017f70a0f223f46"
QUALITY_SHA = "2f1a05071907f767104affb62b2782c3feb585856149143bd158c97963ef17e4"
REFERENCES = ("dtg", "matched_ir", "native_ir")
CANDIDATE = "dtg_refined"
NAMES = [f"{i:05d}.png" for i in range(736)]


def paired(rows, arm, reference):
    roi = score.ROI
    per = list(rows.values())
    counts = [r[reference]["regions"][roi]["gradient_samples"] for r in per]
    if counts != [r[arm]["regions"][roi]["gradient_samples"] for r in per]:
        raise ValueError("The two predictions were scored on different thermal-edge samples")
    error = lambda row, group: row[group]["regions"][roi]["gradient_abs_error_sum"]
    psnr = lambda row, group: row[group]["full"]["PSNR"]
    out = {}
    for metric, read, weights in (("gradient_MAE", error, counts), ("PSNR", psnr, [1]*len(per))):
        result = compare_results.paired_block_bootstrap(
            [read(r, reference) for r in per], [read(r, arm) for r in per], weights,
            block_size=32, repetitions=2000, seed=20261114,
        )
        out[metric] = dict(difference=result["difference_run_minus_reference"],
                           ci95=result["ci95_difference_run_minus_reference"],
                           lower_frames=sum(read(r, arm)<read(r, reference) for r in per),
                           equal_frames=sum(read(r, arm)==read(r, reference) for r in per))
        if metric == "gradient_MAE":
            out[metric]["reduction_percent"] = result["improvement_percent"]
            out[metric]["ci95_reduction_percent"] = result["ci95_improvement_percent"]
    return out


def evaluate(reference_only):
    old_path = ARCHIVE / "result.json"
    old = json.loads(old_path.read_bytes())
    old_inputs = ARCHIVE / "inputs.json"
    if (sha(old_path) != QUALITY_SHA or sha(old_inputs) != old["inputs_sha256"]
            or sha(MANIFEST) != OFFICIAL_SHA):
        raise ValueError("Official FasterGS4D score or split changed")
    frozen = json.loads(old_inputs.read_bytes())
    sources = {str(p.resolve()):sha(p) for p in (
        Path(__file__), Path(shared.__file__), Path(score.__file__), Path(compare_results.__file__),
        score.METRIC_SOURCE, MANIFEST, old_path, old_inputs)}
    for module in (shared, score, compare_results):
        key = str(Path(module.__file__).resolve())
        if sources[key] != frozen["sources_sha256"][key]:
            raise ValueError(f"The official metric dependency changed: {key}")
    if sha(score.METRIC_SOURCE) != frozen["sources_sha256"][str(score.METRIC_SOURCE)]:
        raise ValueError("The registered ROI metric changed")
    truth = {k:Path(frozen["folders"][k]) for k in ("gt", "thermal")}
    renders = {k:Path(frozen["folders"][k]) for k in REFERENCES}
    expected = {k:frozen["png_sha256"][k] for k in REFERENCES}
    if not reference_only:
        record = score.read_record(REPORT / "render.json", sources)
        pred = Path(record["pred_root"]).resolve()
        if (record["status"] != "complete" or record["manifest_sha256"] != OFFICIAL_SHA
                or sorted(record["png_sha256"]) != NAMES or pred in renders.values()):
            raise ValueError("Incomplete official refined DTG render")
        renders[CANDIDATE] = pred
        expected[CANDIDATE] = record["png_sha256"]
    views = json.loads(MANIFEST.read_bytes())["test"]
    functions = score.reference_functions(score.METRIC_SOURCE.read_bytes())
    table, rows, hashes, originals, decoded = shared.evaluate_views(
        renders, truth, expected, MANIFEST, views, functions)
    if (list(rows) != NAMES or decoded != (frozen["gt_sha256"], frozen["thermal_sha256"])
            or originals != frozen["manifest_ground_truth_sha256"]
            or any(table[g] != old["table"][g] for g in REFERENCES)
            or any(hashes[g] != frozen["png_sha256"][g] for g in truth)):
        raise ValueError("The reference experiment did not reproduce exactly")
    pairs = [("matched_ir","dtg"), ("matched_ir","native_ir")]
    if not reference_only:
        pairs += [("matched_ir",CANDIDATE), (CANDIDATE,"dtg")]
    comparisons = {f"{a}_minus_{b}":paired(rows, a, b) for a,b in pairs}
    dest = REPORT / ("reference_quality" if reference_only else "quality")
    if dest.exists():
        raise FileExistsError(dest)
    REPORT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=REPORT) as td:
        tmp = Path(td) / "ready"
        tmp.mkdir()
        score.write(tmp/"per_view.json", functions["json_safe"](rows))
        score.write(tmp/"inputs.json", dict(sources_sha256=sources, png_sha256=hashes,
                    folders={k:str(v) for k,v in {**truth, **renders}.items()}))
        score.write(tmp/"result.json", functions["json_safe"](dict(status="complete", split="official", frames=len(rows),
                    table=table, paired=comparisons, time_blocks=23, block_size=32, bootstrap_draws=2000,
                    bootstrap_seed=20261114, exact_archive_parity=list(REFERENCES),
                    inputs_sha256=sha(tmp/"inputs.json"), per_view_sha256=sha(tmp/"per_view.json"))))
        tmp.rename(dest)
    for name, stats in table.items():
        print(name, stats["full"]["PSNR"], stats["regions"][score.ROI]["gradient_MAE"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-only", action="store_true")
    evaluate(parser.parse_args().reference_only)
