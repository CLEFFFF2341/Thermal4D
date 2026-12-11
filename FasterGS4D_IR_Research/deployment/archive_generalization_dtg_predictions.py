"""Archive both native DTG prediction modalities for the official held-out views."""
import argparse
from pathlib import Path

from archive_generalization_faster import pack_predictions
from run_center_mixture_split import ROOT, read, sha, write


def archive(scene):
    evidence = ROOT / "reports/generalization_20261124" / scene / "dtg"
    model = ROOT / "output/generalization_20261124" / scene / "dtg"
    protocol_path = evidence / "protocol.json"
    render_path = evidence / "render.json"
    exit_path = evidence / "process/render/exit.json"
    protocol, render, terminal = map(read, (protocol_path, render_path, exit_path))
    if (protocol["scene"] != scene or Path(protocol["model"]) != model
            or render["stage"] != terminal["stage"] or terminal["stage"] != "render"
            or terminal["split"] != scene or terminal["actual_exit_code"] != 0
            or render["pid"] != terminal["pid"] or render["exit_sha256"] != sha(exit_path)
            or render["protocol_sha256"] != sha(protocol_path)):
        raise ValueError(f"Render receipts did not match the successful {scene} native run")

    count = protocol["views"]["val_ids"]
    if count <= 0 or render["frames"] != count:
        raise ValueError(f"Expected all official {scene} test views")
    names = {f"{index:05d}.png" for index in range(count)}
    native = model / "test/ours_30000"
    groups = {
        modality: (native / f"test_{modality}" / "renders", render["png_sha256"][f"{modality}_renders"])
        for modality in ("rgb", "thermal")
    }
    destination = ROOT / "artifacts/generalization_native_dtg" / scene / "native_predictions.zip"
    destination.parent.mkdir(parents=True, exist_ok=True)
    pack_predictions(destination, groups, names)
    write(evidence / "archive_predictions.json", {
        "scene": scene,
        "iteration": 30000,
        "modalities": list(groups),
        "per_modality_test_views": count,
        "prediction_count": count * len(groups),
        "archive": destination.relative_to(ROOT).as_posix(),
        "archive_sha256": sha(destination),
        "archive_bytes": destination.stat().st_size,
        "render_receipt_sha256": sha(render_path),
        "render_exit_sha256": sha(exit_path),
        "protocol_sha256": sha(protocol_path),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=("Heatingtable", "PourHotWater"))
    archive(parser.parse_args().scene)
