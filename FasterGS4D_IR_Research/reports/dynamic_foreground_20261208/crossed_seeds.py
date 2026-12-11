"""Pair each independently trained Bacon renderer with both independently trained DTGs."""
import gzip
import hashlib
import json
from pathlib import Path

from evaluation.evaluate import summarize


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def main():
    folder = HERE / "dtg/Bacon/seed1"
    dtg_path = folder / "evaluated_frames.json.gz"
    dtg_receipt = read(folder / "metrics.json")
    assert dtg_receipt["seed"] == 1 and dtg_receipt["method"] == "original_DTG"
    assert digest(dtg_path) == dtg_receipt["evaluated_frames_sha256"]
    independent = rows(dtg_path)
    result = {"scene": "Bacon", "faster_seeds": {}, "native_window_seeds": {}, "independent_dtg_receipt_sha256": digest(folder / "metrics.json"),
              "confidence_intervals": "Paired 32-frame time blocks within this sequence; two training replicates per method."}
    for seed, directory in enumerate((HERE / "transport", HERE / "transport/variants/bacon_s1")):
        record = read(directory / "Bacon_bands.json")
        table = rows(directory / "Bacon_bands_rows.json.gz")
        assert len(table) == len(independent) == record["frames"] == 608
        pair = []
        for i, (candidate, baseline) in enumerate(zip(table, independent, strict=True)):
            assert i == candidate["i"] == baseline["index"]
            assert candidate["gradient_samples"] == baseline["gradient_samples"]
            for k in ("psnr_db", "sse_u8", "gradient_sum_u8"):
                assert candidate["dtg_base"][k] == baseline["models"]["dtg"][k]
            pair.append(dict(index=i, gradient_samples=baseline["gradient_samples"], models={
                "candidate": candidate["faster_ir"], "dtg_seed0": candidate["dtg_base"],
                "dtg_seed1": baseline["models"]["candidate"], "native_Faster": candidate["faster_base"]}))
        summary = summarize(pair)
        assert summary["models"]["candidate"] == record["metrics"]["faster_ir"]
        assert summary["models"]["dtg_seed1"] == dtg_receipt["groups"]["all"]["models"]["candidate"]
        result["faster_seeds"][str(seed)] = summary
        window = HERE/"results/Bacon/time_windows"/f"seed{seed}"/"base"
        receipt = read(window/"metrics.json")
        sealed = receipt["per_frame"]
        assert digest(window/sealed["file"])==sealed["sha256"]
        native=[]
        for original, row in zip(pair, rows(window/sealed["file"]), strict=True):
            assert row["index"] == original["index"] and row["gradient_samples"] == original["gradient_samples"]
            native.append(dict(index=row["index"],gradient_samples=row["gradient_samples"],
                           models={**original["models"], "candidate":row["models"]["candidate"]}))
        native_result = summarize(native)
        assert native_result["models"]["candidate"]==receipt["groups"]["all"]["models"]["candidate"]
        result["native_window_seeds"][str(seed)] = native_result
    (HERE / "Bacon_crossed_seeds.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
