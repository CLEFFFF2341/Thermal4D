"""Separate native IR training from IR-weighted multiband calibration on matched seed-0 backbones."""
from experiment import HERE, ROOT, SUITE, read, save, sha
import argparse
import gzip
import json
import numpy as np
import yaml


def load_arm(scene, path):
    binding = path / "binding.json"
    return (read(binding) if binding.exists() else None, read(path / f"{scene}_bands_fit.json"),
            read(path / f"{scene}_bands.json"), json.loads(gzip.decompress((path / f"{scene}_bands_rows.json.gz").read_bytes())))


def pour_inputs():
    receipt = ROOT / "reports/pourhotwater_sfm_ir_refine/inputs.json"
    cfg = read(receipt)
    assert cfg["config_changes"]["TRAINING.THERMAL_WEIGHT"] == [0, .1]
    assert set(cfg["config_changes"]) == {"TRAINING.THERMAL_WEIGHT", "TRAINING.MODEL_NAME"}
    rgb = load_arm("PourHotWater", HERE / "variants/pour_rgb0")
    ir = load_arm("PourHotWater", HERE / "variants/pour0")
    for i, (arm, config_name) in enumerate(zip((rgb, ir), ("pourhotwater_sfm_rgb_s0", "pourhotwater_sfm_ir_s0"), strict=True)):
        train = read(ROOT / "reports" / config_name / "run.json")
        assert train["seed"] == arm[0]["faster_seed"] == 0 and train["thermal_weight"] == (.1 if i else 0.)
        assert train["iterations"] == 30_000 and train["resumed_from"] is None
        assert sha(ROOT / "configs" / (config_name + ".yaml")) == train["config_sha256"]
        assert train["checkpoint"]["sha256"] == arm[0]["files"]["faster_checkpoint"]["sha256"]
    assert rgb[0]["core_sha256"] == ir[0]["core_sha256"]
    for name in ("alignment", "cloud", "image_hashes", "dtg_train", "dtg_test", "dtg_refined"):
        assert rgb[0]["files"][name] == ir[0]["files"][name]
    return rgb, ir, sha(receipt), cfg["config_changes"]


def bacon_inputs():
    directory = ROOT / "reports/dynamic_foreground_20261208/virtual/Bacon/rgb_s0"
    pure = read(directory / "train.json")
    baseline = read(SUITE / "Bacon/faster/train.json")
    test_render = read(SUITE / "Bacon/faster/render_base.json")
    assert pure["iterations"] == baseline["iterations"] == 30000 and pure["seed"] == baseline["seed"] == 0
    assert pure["real_ir_calls"] == 0 and baseline["thermal_weight"] == .1 and pure["real_rgb_calls"] == 120000
    for k in ("geometry_sha256", "cameras_sha256", "points_sha256"):
        assert pure[k] == baseline[k] == test_render[k]
    paths = [directory / "config.yaml", ROOT / "configs/dtg_cross_scene/Bacon/faster.yaml"]
    assert sha(paths[0]) == pure["config_sha256"] and sha(paths[1]) == test_render["config_sha256"]
    diffs = {}
    def compare(a, b, prefix=""):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                compare(a.get(k), b.get(k), prefix + k + ".")
        elif a != b:
            diffs[prefix[:-1]] = [a, b]
    compare(*(yaml.safe_load(path.read_bytes()) for path in paths))
    assert set(diffs) <= {"TRAINING.THERMAL_WEIGHT", "TRAINING.MODEL_NAME", "TRAINING.BACKUP.TRAINING_STATE",
                          "TRAINING.BACKUP.INTERVAL"} and diffs["TRAINING.THERMAL_WEIGHT"] == [0., .1]
    rgb = load_arm("Bacon", HERE / "variants/bacon_rgb0")
    ir = load_arm("Bacon", HERE)
    assert rgb[0]["files"]["faster_checkpoint"]["sha256"] == pure["checkpoint_sha256"]
    assert read(HERE / "Bacon.json")["source_archives_sha256"]["faster"]["test"] == test_render["predictions"]["test"]["sha256"]
    return rgb, ir, sha(directory / "train.json"), diffs


def main(scene):
    rgb, ir, protocol_sha, config_changes = (bacon_inputs if scene == "Bacon" else pour_inputs)()
    assert rgb[1]["pseudo_query_records"] == ir[1]["pseudo_query_records"]
    assert rgb[1]["source_code_sha256"] == ir[1]["source_code_sha256"]
    scores = {"native_rgb": [], "native_ir": [], **{f"{native}_{loss}": [] for native in ("rgb", "ir") for loss in ("rgb", "ir")},
              **{key: [] for key in ("dtg_base", "dtg_refined", "dtg_rgb", "dtg_ir", "reference_rgb", "reference_ir")}}
    counts = []
    for a, b in zip(rgb[3], ir[3], strict=True):
        for name in ("i", "train_sources", "gradient_samples", "dtg_base", "dtg_refined", "dtg_rgb", "dtg_ir",
                     "reference_rgb", "reference_ir"):
            assert a[name] == b[name], (a["i"], name)
        counts.append(a["gradient_samples"])
        for key in ("dtg_base", "dtg_refined", "dtg_rgb", "dtg_ir", "reference_rgb", "reference_ir"):
            scores[key].append(a[key])
        for native, row in (("rgb", a), ("ir", b)):
            scores["native_" + native].append(row["faster_base"])
            for loss in ("rgb", "ir"):
                scores[f"{native}_{loss}"].append(row[f"faster_{loss}"])
    n = len(counts)
    ids = np.arange(n) // 32
    groups = ids[-1] + 1
    draws = np.random.default_rng(20261114).integers(0, groups, (2000, groups))
    def sums(arr):
        return np.bincount(ids, weights=arr, minlength=groups)[draws].sum(axis=1)
    metrics = {}
    resamples = {}
    for name, rows in scores.items():
        metrics[name], resamples[name] = {}, {}
        for key, num, den in (("psnr_db", "psnr_db", np.ones(n)), ("dark_thermal_edge_gradient_mae", "gradient_sum_u8", 255 * np.asarray(counts))):
            x = np.array([r[num] for r in rows])
            metrics[name][key] = float(x.sum() / den.sum())
            resamples[name][key] = sums(x) / sums(den)
    pairs = {"effect_of_native_ir_before_fusion": ("native_ir", "native_rgb"),
             "effect_of_native_ir_at_rgb_loss": ("ir_rgb", "rgb_rgb"), "effect_of_native_ir_at_ir_loss": ("ir_ir", "rgb_ir"),
             "effect_of_ir_loss_at_rgb_backbone": ("rgb_ir", "rgb_rgb"), "effect_of_ir_loss_at_ir_backbone": ("ir_ir", "ir_rgb"),
             "fully_ir_minus_fully_rgb": ("ir_ir", "rgb_rgb"),
             "fully_ir_minus_bare_dtg": ("ir_ir", "dtg_base"), "fully_ir_minus_refined_dtg": ("ir_ir", "dtg_refined"),
             "fully_ir_minus_symmetrically_wrapped_dtg": ("ir_ir", "dtg_ir"),
             "fully_rgb_minus_symmetrically_wrapped_dtg_rgb_loss": ("rgb_rgb", "dtg_rgb")}
    contrasts = {}
    for label, (a, b) in pairs.items():
        contrasts[label] = {m: {"difference": metrics[a][m] - metrics[b][m],
                               "paired_ci95": np.quantile(resamples[a][m] - resamples[b][m], [.025, .975]).tolist()}
                          for m in metrics[a]}
    terms = (("ir_ir", 1), ("ir_rgb", -1), ("rgb_ir", -1), ("rgb_rgb", 1))
    contrasts["factorial_interaction"] = {m: {"difference": sum(s * metrics[a][m] for a, s in terms),
                 "paired_ci95": np.quantile(sum(s * resamples[a][m] for a, s in terms), [.025, .975]).tolist()}
                 for m in metrics["ir_ir"]}
    record = {"scene": scene, "seed": 0, "frames": n, "naming": "first term is the native Faster training modality, "
              "second term is the fusion calibration loss. DTG is held fixed across the factorial.",
              "inputs_report_sha256": protocol_sha,
              "native_config_changes": config_changes, "identical_training_pseudo_queries_and_reference_indices": True,
              "common_dtg_and_reference_controls_match_all_frames_exactly": True, "metrics": metrics, "contrasts": contrasts}
    save(HERE / (scene + "_factorial.json"), record)
    print(json.dumps(record["contrasts"], indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scene", choices=("PourHotWater", "Bacon"), default="PourHotWater")
    main(cli.parse_args().scene)
