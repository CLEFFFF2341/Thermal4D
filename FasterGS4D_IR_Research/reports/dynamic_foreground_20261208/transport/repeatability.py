"""Compare independently trained Faster seeds against the shared DTG and reference controls."""
from experiment import HERE, ROOT, read, save, sha
import gzip
import json
import yaml


def main():
    output = {"faster_seeds": [0, 1], "dtg_seed": 0, "paired_time_block_length": 32,
              "intervals_cover_frame_sampling_not_between_seed_variance": True, "scenes": {}}
    for scene, label in (("Bacon", "bacon_s1"), ("HotPressMachine", "hotpress_s1")):
        variant = HERE / "variants" / label
        original_cfg = ROOT / "configs/dtg_cross_scene" / scene / "faster.yaml"
        repeat_cfg = ROOT / "reports/dynamic_foreground_20261208/virtual" / scene / "native_s1/config.yaml"
        a_cfg, b_cfg = (yaml.safe_load(p.read_bytes()) for p in (original_cfg, repeat_cfg))
        assert a_cfg["GLOBAL"]["RANDOM_SEED"] == 0 and b_cfg["GLOBAL"]["RANDOM_SEED"] == 1
        differences = {}
        def compare(a, b, prefix=""):
            if isinstance(a, dict) and isinstance(b, dict):
                for k in sorted(set(a) | set(b)):
                    compare(a.get(k), b.get(k), prefix + k + ".")
            elif a != b:
                differences[prefix[:-1]] = [a, b]
        compare(a_cfg, b_cfg)
        assert set(differences) <= {"GLOBAL.RANDOM_SEED", "TRAINING.MODEL_NAME", "TRAINING.BACKUP.TRAINING_STATE",
                                    "TRAINING.BACKUP.INTERVAL"}
        dirs = (HERE, variant)
        runs = [read(p / f"{scene}_bands.json") for p in dirs]
        rows = [json.loads(gzip.decompress((p / f"{scene}_bands_rows.json.gz").read_bytes())) for p in dirs]
        fit = [read(p / f"{scene}_bands_fit.json") for p in dirs]
        assert fit[0]["source_code_sha256"] == fit[1]["source_code_sha256"]
        assert fit[0]["pseudo_query_records"] == fit[1]["pseudo_query_records"]
        bound = read(variant / "binding.json")
        base_hash = read(ROOT / "reports/dtg_cross_scene" / scene / "faster/train.json")["checkpoint_sha256"]
        assert bound["faster_seed"] == 1 and bound["files"]["faster_checkpoint"]["sha256"] != base_hash
        assert any(a["faster_base"] != b["faster_base"] for a, b in zip(*rows, strict=True))
        frozen = ("dtg_base", "dtg_refined", "dtg_rgb", "dtg_ir", "reference_rgb", "reference_ir")
        for a, b in zip(*rows, strict=True):
            for key in ("i", "gradient_samples", "train_sources", *frozen):
                assert a[key] == b[key], (scene, a["i"], key)
        table = {}
        for seed, run in enumerate(runs):
            values = run["metrics"]
            table[str(seed)] = {"scores": {k: values[k] for k in ("faster_base", "faster_ir", "faster_rgb", *frozen)},
                                "against": {}}
            for key in ("dtg_base", "dtg_refined", "dtg_ir", "reference_ir", "faster_rgb"):
                ci = run["paired_ci95_faster_ir_minus"][key]
                table[str(seed)]["against"][key] = {
                    "psnr_db": values["faster_ir"]["psnr_db"] - values[key]["psnr_db"],
                    "edge_mae": values["faster_ir"]["dark_thermal_edge_gradient_mae"] - values[key]["dark_thermal_edge_gradient_mae"],
                    "psnr_ci95": ci["psnr_db"], "edge_ci95": ci["gradient_sum_u8"]}
        output["scenes"][scene] = {"frames": len(rows[0]), "all_framewise_shared_controls_equal": True,
                                  "native_config_differences": differences,
                                  "native_seed1_receipts_sha256": sha(variant / "seed_receipts.json"), "seeds": table}
    save(HERE / "seed_repeatability.json", output)
    for scene, table in output["scenes"].items():
        print(scene, {s: row["against"]["dtg_base"] for s, row in table["seeds"].items()})


if __name__ == "__main__":
    main()
