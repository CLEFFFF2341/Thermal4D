"""Apply frozen V2 to a separately trained backbone after checking both render receipts."""
from experiment import HERE, OUT, ROOT, SUITE, read, save, sha
import argparse
import subprocess
import sys
import time


def main(scene, wait, stereo=False, pure_rgb=False):
    if stereo:
        if scene != "Bacon":
            raise ValueError("The secondary stereo initialization control was requested for Bacon")
        label, route, tag, seed, test_name, method = "stereo_s0", "native", "seed0", 0, "render_base.json", "stereo_temporal"
    elif pure_rgb:
        if scene != "Bacon":
            raise ValueError("The additional native RGB factorial is scoped to Bacon")
        label, route, tag, seed, test_name, method = "bacon_rgb0", "virtual", "rgb_s0", 0, "render.json", "faster_rgb_native"
    else:
        label = {"Bacon": "bacon_s1", "HotPressMachine": "hotpress_s1"}[scene]
        route, tag, seed, test_name, method = "virtual", "native_s1", 1, "render.json", "faster_ir_native"
    path = f"dynamic_foreground_20261208/{route}/{scene}/{tag}"
    directory, archive = ROOT / "reports" / path, ROOT / "artifacts" / path
    train_record, test_record = directory / "render_train.json", directory / test_name
    while not train_record.exists():
        if not wait:
            raise FileNotFoundError(train_record)
        time.sleep(15)
    receipts = {key: read(directory / key) for key in ("train.json", test_name, "render_train.json")}
    geometry = read(SUITE / "geometry" / scene / "ready.json")
    checkpoint = sha(archive / "final.pt")
    for name, item in receipts.items():
        assert item["scene"] == scene and item["seed"] == seed and item["checkpoint_sha256"] == checkpoint
        if stereo and name == "train.json":
            assert item["initialization_sha256"] == receipts[test_name]["stereo_cloud_sha256"]
            assert item["iterations"] == 30000 and item["thermal_weight"] == .1
        else:
            assert item["cameras_sha256"] == geometry["alignment_sha256"]
            assert item["method"] == method
    if pure_rgb:
        assert receipts["train.json"]["real_ir_calls"] == 0 and receipts["train.json"]["iterations"] == 30000
    assert receipts["render_train.json"]["sha256"] == sha(archive / "train_rgb.zip")
    assert receipts[test_name]["predictions"]["test"]["sha256"] == sha(archive / "test_rgb.zip")
    launcher = [sys.executable, "-B", "-X", "utf8", str(HERE / "variants.py")]
    subprocess.run([*launcher, "bind", label, scene, "--faster-seed", str(seed), "--faster-train", str(archive / "train_rgb.zip"),
                    "--faster-test", str(archive / "test_rgb.zip"), "--faster-checkpoint", str(archive / "final.pt"),
                    "--faster-receipt", str(test_record)], check=True)
    out = HERE / "variants" / label
    save(out / "seed_receipts.json", {name: {"path": str(directory / name), "sha256": sha(directory / name)}
                                      for name in receipts})
    if not (out / f"{scene}_bands_fit.json").exists():
        subprocess.run([*launcher, "fit", label], check=True)
    if not (OUT / "variants" / label / "outputs" / scene / "render.json").exists():
        subprocess.run([*launcher, "render", label], check=True)
    subprocess.run([*launcher, "score", label], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene", choices=("Bacon", "HotPressMachine"))
    cli.add_argument("--wait", action="store_true")
    alternatives = cli.add_mutually_exclusive_group()
    alternatives.add_argument("--stereo", action="store_true")
    alternatives.add_argument("--pure-rgb", action="store_true")
    args = cli.parse_args()
    main(args.scene, args.wait, args.stereo, args.pure_rgb)
