"""Compare the standalone training-only fit with the original six-control experiment."""
import argparse
from pathlib import Path
import shutil
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from deployment.render_temporal_fusion import digest, export, fit_native, read, write


def verify(scene):
    test_area = ROOT/".runtime/dynamic_foreground_20261208/portable"/scene
    rows = read(test_area/"alignment.json")
    assert "test" not in rows
    portable = HERE/"portable"
    frozen = read(portable/f"{scene}.json")
    if scene == "PourHotWater":
        record = read(HERE/"transport/variants/pour0/binding.json")
        thermal = Path(record["frame_root"])/"thermal"
        checkpoint = Path(record["files"]["faster_checkpoint"]["path"])
        train = Path(record["files"]["faster_train"]["path"])
        fit = HERE/"transport/variants/pour0/PourHotWater_bands_fit.json"
    else:
        cfg = read(ROOT/"reports/dtg_cross_scene/geometry"/scene/"ready.json")
        thermal = Path(cfg["faster_dataset"])/"thermal"
        base = ROOT/"artifacts/dtg_cross_scene"/scene/"faster/base"
        checkpoint,train = base/"final.pt",base/"train_rgb.zip"
        fit = HERE/"transport"/f"{scene}_bands_fit.json"
    thermal_train = test_area.parent/"thermal_train"/scene
    thermal_train.mkdir(parents=True,exist_ok=True)
    names = {r["thermal"] for r in rows["train"]}
    for name in names:
        if not (thermal_train/name).exists() or digest(thermal_train/name)!=digest(thermal/name):
            shutil.copyfile(thermal/name,thermal_train/name)
    assert {p.name for p in thermal_train.iterdir()} == names
    output = test_area/"single_model.json"
    fit_native(test_area,checkpoint,train,output,thermal_root=thermal_train)
    model = read(output)
    assert model["checkpoint_sha256"] == frozen["checkpoint_sha256"]
    assert model["rgb_sha256"] == frozen["rgb_sha256"]
    errors = [float(np.max(np.abs(np.asarray(a)-np.asarray(b)))) for a,b in zip(model["weights"],frozen["weights"],strict=True)]
    assert max(errors)<1e-7,errors
    legacy = test_area/"export_comparison.json"
    export(test_area,fit,checkpoint,legacy)
    assert digest(legacy) == digest(portable/f"{scene}.json")
    write(portable/f"{scene}_single_fit.json",dict(scene=scene,checkpoint_sha256=model["checkpoint_sha256"],
          coefficient_max_error_by_band=errors,training_views=len(rows["train"]),test_files=0,dtg_files=0,
          standalone_seconds=model["calibration"]["fit_seconds"],frozen_weight_hash=digest(portable/f"{scene}.json"),
          matching_native_checkpoint_train_zip=digest(train)))
    print(scene,errors,model["calibration"]["fit_seconds"],flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scenes",nargs="+")
    for name in cli.parse_args().scenes:
        verify(name)
