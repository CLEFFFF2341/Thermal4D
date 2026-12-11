"""Preserve the development renderer gate independently of the all-native evaluation."""
import json
from pathlib import Path
from verify import HERE, read, sha


def inspect(scene):
    directory = HERE.parent / scene / "faster"
    cpu, native = (read(directory / (stage + ".json")) for stage in ("render","native"))
    exit_file = directory / "process/render/exit.json"
    exit_record = read(exit_file)
    assert exit_record["pid"] == cpu["pid"]
    failures = {}
    maxima = {"mean_code_difference":0., "fraction_over_two":0.}
    for name, item in cpu["frames"].items():
        tested = item["base_audit"]
        native_path = Path(native["pred_root"]) / name
        assert sha(native_path) == tested["native_sha256"] == native["png_sha256"][name]
        assert sha(Path(cpu["pred_root"]) / name) == item["sha256"]
        passed = tested["mean_code_difference"] <= .25 and tested["fraction_over_two"] <= .001
        if not passed:
            failures[name] = {k:tested[k] for k in ("mean_code_difference","fraction_over_two","max_code_difference")}
        assert passed == tested["passed"]
        maxima = {k:max(v,tested[k]) for k,v in maxima.items()}
    assert (not failures) == cpu["native_parity_passed"] == (exit_record["actual_exit_code"] == 0)
    output = dict(scene=scene, evaluated_frames=len(cpu["frames"]), accepted_frames=len(cpu["frames"])-len(failures),
                  rejected_frames=len(failures), max_across_frames=maxima, failures=failures,
                  thresholds=dict(mean_code_difference=.25, fraction_over_two=.001),
                  cpu_render_exit_code=exit_record["actual_exit_code"], cpu_receipt_sha256=sha(directory/"render.json"),
                  native_base_receipt_sha256=sha(directory/"native.json"), cpu_exit_sha256=sha(exit_file))
    target = HERE / (scene + "_secondary_cpu_calibration.json")
    target.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(scene, len(failures), "failures of", len(cpu["frames"]))


if __name__ == "__main__":
    for scene in ("Heatingtable","PourHotWater"):
        inspect(scene)
