"""Archive one complete native DTG baseline, matching weights and PNGs to the run receipts."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np
from plyfile import PlyData
from generalization_dtg import ROOT, verified_artifact_loss
from run_center_mixture_split import read, sha, write


def timing_lineage(scene, model, evidence):
    attempts = []
    for folder in [*sorted(evidence.parent.glob("dtg_failed_*")), evidence]:
        endpoint = folder/"process/train/exit.json"
        ex = read(endpoint)
        assert ex["split"] == scene and ex["stage"] == "train"
        started = datetime.fromisoformat(ex["started_utc"])
        ended = datetime.fromisoformat(ex["finished_utc"])
        info = dict(name=folder.name, started_utc=ex["started_utc"], finished_utc=ex["finished_utc"],
                    process_seconds=(ended-started).total_seconds(), retained_seconds=0.0,
                    start_step=0, retained_end_step=None, actual_exit_code=ex["actual_exit_code"],
                    exit_sha256=sha(endpoint), retained_timing_source=None)
        if folder != evidence and ex["actual_exit_code"] == 0:
            assert verified_artifact_loss(folder)
            info["corrupted_endpoint_sha256"] = sha(folder/"artifact_loss.json")
        recovery = read(folder/"protocol.json").get("recovery")
        if recovery:
            predecessor = Path(recovery["source_attempt"]).name
            prior = next(item for item in attempts if item["name"] == predecessor)
            step = recovery["step"]
            restored = read(model/f"recovery_{step}.json")
            assert restored["iteration"] == step
            retained = restored["elapsed_seconds"] - prior.get("cumulative_seconds_at_resume",0)
            assert 0 < retained <= prior["process_seconds"]
            prior.update(retained_seconds=retained, retained_end_step=step,
                         retained_timing_source="Training wrapper monotonic elapsed through the full post-update native checkpoint and digest",
                         recovery_sha256=sha(model/f"recovery_{step}.json"), checkpoint_sha256=restored["model_sha256"])
            info.update(start_step=step, cumulative_seconds_at_resume=restored["elapsed_seconds"])
            shutil.copyfile(model/f"recovery_{step}.json",evidence/f"recovery_{step}.json")
        attempts.append(info)
    assert attempts[-1]["actual_exit_code"]==0 and all(a["actual_exit_code"]!=0 or
        "corrupted_endpoint_sha256" in a for a in attempts[:-1])
    end=attempts[-1]
    end.update(retained_seconds=end["process_seconds"], retained_end_step=30000,
               retained_timing_source="Whole successful training process from launch through exit, including dataset loading")
    for attempt in attempts:
        attempt["discarded_seconds"] = attempt["process_seconds"] - attempt["retained_seconds"]
    result = dict(scene=scene, effective_training_seconds=sum(a["retained_seconds"] for a in attempts),
                  all_attempts_process_seconds=sum(a["process_seconds"] for a in attempts),
                  discarded_attempt_seconds=sum(a["discarded_seconds"] for a in attempts),
                  wrapper_training_seconds=read(model/"runtime.json")["wall_seconds_including_loading"],
                  attempts=attempts)
    probes=[]
    for attempt in attempts:
        folder=evidence.parent/attempt["name"]
        probe=(model if folder==evidence else folder)/"finite_probe_runtime.json"
        if not probe.is_file():
            continue
        runtime=read(folder/"train.json")["runtime"]
        snapshots=[x for x in runtime["checkpoint_writes"] if x["additional_diagnostic_checkpoint"]]
        probes.append(dict(attempt=folder.name, **read(probe), source_sha256=sha(probe),
                           extra_checkpoints=len(snapshots),
                           extra_checkpoint_seconds=sum(x["wall_seconds"] for x in snapshots)))
    if probes:
        result["diagnostic_attempts"]=probes
        result["diagnostic_note"]="Observed probe and extra checkpoint durations are included in the process totals. A partially retained attempt has whole-segment probe time only."
    write(evidence/"timing_lineage.json",result)


def pack_weights(model, dest, expected):
    """Persist the final weight bundle independently of test rendering."""
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=dest.parent) as temporary:
            stage = Path(temporary)/dest.name
            with zipfile.ZipFile(stage, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as packed:
                for rel in sorted(expected):
                    packed.write(model/rel,rel)
            with stage.open("r+b") as durable:
                os.fsync(durable.fileno())
            stage.rename(dest)
    with zipfile.ZipFile(dest) as packed:
        assert sorted(packed.namelist()) == sorted(expected)
        for rel,digest in expected.items():
            with packed.open(rel) as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == digest


def verify_export(model, vertices):
    """Check the inference-only PLY and deformation weights against the terminal native checkpoint."""
    import torch
    tensors,step=torch.load(model/"chkpnt30000.pth",map_location="cpu",weights_only=False)
    assert step==30000
    deform=torch.load(model/"point_cloud/iteration_30000/deformation.pth",map_location="cpu",weights_only=True)
    assert deform.keys()==tensors[2].keys() and all(torch.equal(v,tensors[2][k]) for k,v in deform.items())
    xyz=tensors[1].detach().numpy()
    arrays=[xyz,np.zeros_like(xyz)]
    arrays.extend(tensors[k].detach().transpose(1,2).flatten(1).numpy() for k in (3,4,5,6))
    arrays.extend(tensors[k].detach().numpy() for k in (9,10,11,7,8,12,13))
    names=iter(vertices.dtype.names)
    for array in arrays:
        for column in array.T:
            assert np.array_equal(vertices[next(names)],column)
    assert next(names,None) is None
    return dict(deformation_tensors=len(deform),ply_fields=len(vertices.dtype.names),points=len(xyz))


def archive(scene, weights_only=False):
    if not scene.isalnum():
        raise ValueError("Invalid scene")
    evidence = ROOT / "reports/generalization_20261124" / scene / "dtg"
    model = ROOT / "output/generalization_20261124" / scene / "dtg"
    dest = ROOT / "artifacts/generalization_native_dtg" / scene / "native_30000.zip"
    train=read(evidence/"train.json")
    assert train["exit_sha256"] == sha(evidence/"process/train/exit.json")
    expected = {Path(path).relative_to(model).as_posix():h for path,h in train["model_sha256"].items()}
    if weights_only:
        pack_weights(model,dest,expected)
        write(evidence/"durable_weights.json",dict(train_receipt_sha256=sha(evidence/"train.json"),
              zip_sha256=sha(dest),members_sha256=expected,bytes=dest.stat().st_size))
        return
    timing_lineage(scene, model, evidence)
    spec, train, render, metrics = [read(evidence/f"{tag}.json") for tag in ("protocol","train","render","metrics")]
    spec_sha = sha(evidence/"protocol.json")
    for stage in (train, render, metrics):
        if (stage["protocol_sha256"] != spec_sha or
                stage["exit_sha256"] != sha(evidence/"process"/stage["stage"]/"exit.json")):
            raise ValueError("Stage evidence changed")
    if (spec["scene"] != scene or Path(spec["model"]) != model or
            render["frames"] != spec["views"]["val_ids"] or not all(metrics["table"].values())):
        raise ValueError("Incomplete native experiment")
    for rel,h in expected.items():
        assert sha(model/rel) == h
    from audit_dtg_finite_checkpoint import audit
    finite = audit(model/"chkpnt30000.pth")
    assert finite["step"]==30000
    for name,tensor in finite["tensors"].items():
        if tensor["nonfinite"]:
            assert name.endswith("/exp_avg_sq") and tensor["positive_infinity"]==tensor["nonfinite"]
    (evidence/"native_finite_30000.json").write_text(json.dumps(finite,indent=2),encoding="utf8")
    if (model/"finite_probe_runtime.json").is_file():
        shutil.copyfile(model/"finite_probe_runtime.json",evidence/"finite_probe_runtime.json")
    if (model/"adam_second_moment_overflow.jsonl").is_file():
        shutil.copyfile(model/"adam_second_moment_overflow.jsonl",evidence/"adam_second_moment_overflow.jsonl")
    points = PlyData.read(model/"point_cloud/iteration_30000/point_cloud.ply")["vertex"].data
    assert len(points)>0 and all(np.isfinite(points[name]).all() for name in points.dtype.names)
    export=verify_export(model,points)
    checked=0
    for modality in ("rgb", "thermal"):
        for kind in ("gt","renders"):
            folder = model/f"test/ours_30000/test_{modality}"/kind
            names = render["png_sha256"][f"{modality}_{kind}"]
            assert len(names) == render["frames"]
            for name,digest in names.items():
                assert sha(folder/name) == digest
                checked+=1
    pack_weights(model,dest,expected)
    write(evidence/"archive.json",dict(scene=scene, zip_path=str(dest), zip_sha256=sha(dest), bytes=dest.stat().st_size,
                                      members_sha256=expected, gaussians=len(points), checked_test_pngs=checked,
                                      native_export_field_verification=export, score_sha256=sha(evidence/"metrics.json")))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scene", required=True)
    cli.add_argument("--weights-only",action="store_true",help="Persist and validate the checkpoint before test evaluation")
    args=cli.parse_args()
    archive(args.scene,args.weights_only)
