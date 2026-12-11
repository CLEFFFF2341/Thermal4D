"""Replay archived native Faster renders and compare every frame, endpoint and paired CI."""
import argparse
import copy
import gzip
import json
from pathlib import Path
import tempfile

from evaluate import (EDGE, HERE, PSNR, ROOT, SUITE, bound, digest, load_references, read, require,
                      run_evaluation, save, score_scene, validate_native_views)

MATCHED = ("Bacon", "HotPressMachine", "HairDryerDark")
UNMATCHED = "Hotwind"


def max_error(actual, expected):
    if isinstance(expected, (tuple, list)):
        return max(max_error(a, b) for a, b in zip(actual, expected, strict=True))
    if expected is None:
        require(actual is None, "unexpected value for missing estimate")
        return 0.
    return abs(actual - expected)


def direct_dtg(scene):
    test, refs, data, hashes, prov = load_references(scene, False)
    comparison = read(SUITE / scene / "comparison.json")
    archive_hashes = {Path(k): v for k, v in comparison["prediction_sha256"].items()}
    runs = []
    for stage in ("base", "refined"):
        path = SUITE / scene / "dtg" / f"render-{stage}.json"
        rec = read(path)
        zp = Path("artifacts/dtg_cross_scene") / scene / "dtg" / stage / "test_rgb.zip"
        sha = archive_hashes[zp]
        require((rec["stage"], rec["scene"], rec["alignment_sha256"], rec["points_sha256"]) ==
                (stage, scene, prov["alignment_sha256"], prov["points_sha256"]), "DTG geometry")
        require(rec["camera_checks"]["verified_views"] >= len(test) and rec["archives"]["test_rgb.zip"] == sha,
                "DTG camera/ZIP receipt")
        runs.append(dict(stage=stage, archive=bound(ROOT / zp, sha), sha256=sha))
    audit_rows = []
    for run, rows in zip(runs, score_scene(runs, test, refs, data, hashes), strict=True):
        max_frame = 0.
        for row in rows:
            fresh, old = row["models"]["candidate"], row["models"]["dtg"]
            max_frame = max(max_frame, *(max_error(fresh[k], old[k]) for k in ("sse_u8", "gradient_sum_u8", PSNR, EDGE)))
        require(max_frame < 1e-12, "DTG archive recovery")
        audit_rows.append(dict(scene=scene, stage=run["stage"], frames=len(rows),
                               archive_sha256=run["sha256"], max_abs_frame_discrepancy=max_frame))
    return audit_rows


def replay(dest):
    receipts = [SUITE / scene / "faster" / f"render_{stage}.json"
                for scene in (*MATCHED, UNMATCHED)
                for stage in (("base", "refined") if scene in MATCHED else ("base",))]
    records = []
    with tempfile.TemporaryDirectory() as temp:
        outputs = run_evaluation(receipts, Path(temp), allow_missing=True)
        for path in outputs:
            actual = read(path)
            scene, stage = actual["scene"], actual["stage"]
            test, refs, _, _, prov = load_references(scene, allow_missing=True)
            paired = prov["dtg_matched"]
            original = read(SUITE / scene / ("comparison.json" if paired else "faster/metrics.json"))
            frames = json.loads(gzip.decompress(bound(path.with_name(actual["per_frame"]["file"]),
                                                      actual["per_frame"]["sha256"]).read_bytes()))
            source_key = "faster_" + stage
            max_frame = 0.
            for row, ref in zip(frames, refs, strict=True):
                samples = ref["gradient_samples"]
                expected = ref[source_key]
                score = row["models"]["candidate"]
                errors = [max_error(score[k], expected[k]) for k in ("sse_u8", PSNR, "gradient_sum_u8")]
                errors.append(max_error(score[EDGE], expected["gradient_sum_u8"]/(255*samples) if samples else None))
                max_frame = max([max_frame, *errors])
            max_point = max_ci = 0.
            for group, out in actual["groups"].items():
                past = original["splits"]["test"][group]
                require((out["frames"], out["gradient_samples"]) == (past["frames"], past["gradient_samples"]), group)
                for metric in (PSNR, EDGE):
                    max_point = max(max_point, max_error(out["models"]["candidate"][metric], past["models"][source_key][metric]))
                    require(out["candidate_minus"]["faster_ir"][metric]["difference"] in (0, None), "Faster recovery delta")
                    if paired:
                        contrast = "faster_minus_dtg_" + ("30k" if stage == "base" else "refined")
                        expected = past["differences"][contrast][metric]
                        actual_diff = out["candidate_minus"]["dtg"][metric]
                        max_point = max(max_point, max_error(actual_diff["difference"], expected["difference"]))
                        max_ci = max(max_ci, max_error(actual_diff["ci95"], expected["ci95"]))
                        require(actual_diff["bootstrap_finite_draws"] == expected["bootstrap_finite_draws"], "finite draws")
                require(("dtg" in out["models"]) == paired, "missing-control fallback")
            require(max(max_point, max_ci, max_frame) < 1e-12, f"replay mismatch: {path}")
            group = actual["groups"]["all"]
            records.append(dict(scene=scene, stage=stage, test_frames=len(test), groups=list(actual["groups"]),
                                matched_dtg=paired, candidate=group["models"]["candidate"],
                                faster_minus_dtg=group["candidate_minus"].get("dtg"), source=actual["source"],
                                references=prov, max_abs_frame_discrepancy=max_frame,
                                max_abs_point_discrepancy=max_point, max_abs_ci_endpoint_discrepancy=max_ci))
        test = load_references("Bacon", False)[0]
        views = [{k: row[k] for k in ("rgb", "timestamp", "focal", "c2w")} for row in test]
        validate_native_views(views, test)
        corruptions = {}
        for key in ("rgb", "timestamp", "focal", "c2w", "member"):
            broken = copy.deepcopy(views)
            if key == "rgb":
                broken[0][key] = broken[1][key]
            elif key in ("timestamp", "focal"):
                broken[0][key] += .01
            elif key == "c2w":
                broken[0][key][0][3] += .01
            else:
                broken[0][key] = "00001.png"
            try:
                validate_native_views(broken, test)
            except ValueError as err:
                corruptions[key] = str(err)
            else:
                raise ValueError("accepted modified native mapping: " + key)
        try:
            load_references(UNMATCHED, False)
        except ValueError as err:
            require("no matched DTG" in str(err), err)
        else:
            raise ValueError("strict mode accepted missing DTG")
    dtg_replays = [result for scene in MATCHED for result in direct_dtg(scene)]
    save(dest, dict(status="passed", evaluator_sha256=digest(HERE/"evaluate.py"), selftest_sha256=digest(__file__),
                    negative_native_mapping_checks=corruptions, strict_mode_rejected_missing_dtg=True,
                    dtg_direct_archive_replays=dtg_replays, runs=records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "selftest.json")
    replay(parser.parse_args().output)
