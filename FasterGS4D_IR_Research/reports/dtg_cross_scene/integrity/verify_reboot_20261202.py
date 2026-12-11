"""Verify the interrupted batch's persisted, pre-boot evidence using its historical Git tree."""
from datetime import datetime
import gzip
import json
import os
from pathlib import Path
import re
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audit_results as audit


def files_at(rev, roots):
    listing = audit.git("ls-tree", "-r", "--name-only", "-z", rev, "--", *roots).decode()
    return [k for k in listing.split("\0") if k]


def main():
    root = audit.ROOT
    boot = datetime.fromisoformat("2026-12-02T06:51:35+08:00")
    found = datetime.fromisoformat("2026-12-02T11:03:00+08:00")
    snapshot = audit.git("rev-list", "-1", "--before=" + boot.isoformat(), "HEAD").decode().strip()
    archive = audit.Archive(snapshot)
    stages = {}
    names = ("report", "weights")
    log = audit.git("log", snapshot, "--format=%H%x09%s", "--grep=on corrected geometry$").decode().splitlines()
    for line in reversed(log):
        m = re.fullmatch(r"([a-f0-9]{40})\tArchive (\w+) (dtg|faster|compare) (\S+) on corrected geometry", line)
        if not m or m[2] not in audit.official():
            continue
        rev, scene, family, stage = m.groups()
        receipt = audit.HERE / scene / "comparison.json" if stage == "compare" else audit.HERE / scene / family / ((stage.replace("-", "_") if family=="faster" else stage) + ".json")
        pointer = audit.git("rev-parse", "--verify", f"{rev}:{audit.rel(receipt)}").decode().strip()
        sha = archive.bind(receipt)
        audit.same(archive.files[audit.rel(receipt)]["git_blob"], pointer, receipt)
        stages.setdefault(scene, {})[family+"/"+stage] = dict(commit=rev, receipt_sha256=sha)
    for scene in stages:
        paths = [f"{d}/{scene}" for d in ("artifacts/dtg_cross_scene", "configs/dtg_cross_scene", "reports/dtg_cross_scene", "reports/dtg_cross_scene/integrity")]
        for key in files_at(snapshot, paths):
            path = root / key
            binary = key.startswith("artifacts/") and path.suffix.lower() in (".ply", ".pth", ".pt", ".zip", ".npz")
            archive.bind(path, lfs=binary)
    scored = {}
    for scene, records in stages.items():
        if "compare/compare" not in records:
            continue
        ready, manifest, hashes, counts = audit.geometry(scene, archive)
        comp = archive.json(audit.HERE / scene / "comparison.json")
        audit.same(comp["geometry"], ready, scene)
        audit.same(comp["geometry_sha256"], audit.sha(audit.HERE/"geometry"/scene/"ready.json"), scene)
        prior = archive.json(audit.DEST / scene / "audit.json")
        audit.same(prior["comparison_revision"], records["compare/compare"]["commit"], scene)
        audit.same(prior["comparison_sha256"], records["compare/compare"]["receipt_sha256"], scene)
        # Identify and hash every previously verified file and all supplemental launch/diagnostic evidence.
        for key, details in prior["archived_files"].items():
            archive.bind(root / key, details["sha256"], lfs="lfs_oid" in details)
        for key, digest in prior["supplemental_evidence_sha256"].items():
            archive.bind(root / key, digest)
        packed = audit.HERE / scene / "rows.json.gz"
        archive.bind(packed, comp["rows_sha256"])
        rows = json.loads(gzip.decompress(packed.read_bytes()))
        region = audit.mask_function(archive.archived_source(audit.METRIC, comp["metric_source_sha256"]))
        for split in ("train", "test"):
            paths = {}
            for model in audit.MODELS:
                family, stage = model.split("_")
                paths[model] = root / "artifacts/dtg_cross_scene" / scene / family / stage / (split + "_rgb.zip")
            audit.replay(split, paths, manifest[split], rows[split], Path(ready["faster_dataset"]), hashes, region, comp["splits"][split])
        scored[scene] = dict(archive_count=8, official_frames={k:len(manifest[k]) for k in ("train","test")},
                             four_model_native_predictions_replayed=4*(len(manifest["train"])+len(manifest["test"])),
                             audit_revision=audit.revision_for(audit.DEST / scene / "audit.json"),
                             test_models=comp["splits"]["test"]["all"]["models"])
    # Scan all suite output/report/artifact files. Explicitly exclude our preserved copy of status.json.
    changed = []
    start = boot.replace(second=0).timestamp()
    for folder in (audit.OUTPUT, audit.HERE, root/"artifacts/dtg_cross_scene"):
        for path in folder.rglob("*"):
            if not path.is_file() or path.name == "pre_boot_20261202_065105.nul":
                continue
            mtime = path.stat().st_mtime
            if start <= mtime < found.timestamp():
                changed.append(dict(path=audit.rel(path), mtime=datetime.fromtimestamp(mtime, boot.tzinfo).isoformat(), bytes=path.stat().st_size))
    changed.sort(key=lambda row:row["mtime"])
    bad = audit.OUTPUT / "integrity/pre_boot_20261202_065105.nul"
    raw = bad.read_bytes()
    audit.require(raw and not any(raw), "expected preserved all-NUL audit status")
    unique = {r["lfs_oid"]:r["bytes"] for r in archive.files.values() if "lfs_oid" in r}
    report = dict(revision=snapshot, boot_time=boot.isoformat(), rediscovered_at=found.isoformat(),
                  scan_window_start=boot.replace(second=0).isoformat(), files_modified_in_window=changed,
                  saved_pre_boot_audit_status=dict(bytes=len(raw), nul_bytes=raw.count(b"\0"), sha256=audit.sha(bad)),
                  stage_commits=stages, files_checked=len(archive.files), unique_lfs_objects=len(unique),
                  unique_lfs_bytes=sum(unique.values()), native_pixel_replay=scored, files=archive.files,
                  script_sha256=audit.sha(Path(__file__)))
    out = audit.DEST / "reboot_20261202.json"
    audit.save(out, report)
    print("VERIFIED", {s:len(v) for s,v in stages.items()}, {s:r["four_model_native_predictions_replayed"] for s,r in scored.items()},
          len(archive.files), len(unique), sum(unique.values()), flush=True)


if __name__ == "__main__":
    main()
