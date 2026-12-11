"""Calibrate grouped Gaussian center proposals on held-back optimization RGB and transfer the mixture to the full proposals."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from build_gaussian_cpu_blend import sha
from fit_gaussian_ir_consensus import read_bound, train_pairs
from gaussian_cpu_geometry import load_model
from gaussian_cpu_render import DLL, ROOT, split_paths

ARMS = ("candidate","rgb_only","curvature_only","wrongtime")
COLUMNS = ("zero","curvature_only","candidate","wrongtime")


def split_indices(pairs):
    from fit_center_proposal_subset import select_indices, validate_separation
    proposal, calibration = select_indices(pairs)
    validate_separation(pairs,proposal,calibration)
    if (len(calibration) != 64 or sorted(proposal+calibration) != list(range(len(pairs)))
            or len(proposal) not in (580,672)):
        raise ValueError("Unexpected optimization partition")
    return proposal,calibration


def binding(receipt, weights_dir, split, ckpt, manifest, count):
    raw = receipt.read_bytes()
    d = json.loads(raw)
    if (d["status"] != "complete" or d["split"] != split or d["checkpoint_sha256"] != ckpt["sha256"]
            or Path(d["checkpoint_path"]).resolve() != Path(ckpt["path"]).resolve()
            or Path(d["manifest_path"]).resolve() != manifest.resolve() or d["manifest_sha256"] != sha(manifest)
            or Path(d["weights_dir"]).resolve() != weights_dir.resolve()
            or len(d["arms"]) != len(ARMS) or set(d["arms"]) != set(ARMS)
            or set(d["weights_sha256"]) != set(ARMS) or d["optimization_views"] != count or d["optimization_epochs"] != 1):
        raise ValueError(f"Proposal metadata does not bind these optimization rows, weights and checkpoint: {receipt}")
    return d, hashlib.sha256(raw).hexdigest()


def image_identities(pairs, indices):
    return {pairs[i][0][band] for i in indices for band in ("rgb","thermal")}


def bind_partitions(pairs, proposal_indices, calibration_indices, subset, full):
    if (subset["proposal_indices"] != proposal_indices or subset["calibration_indices"] != calibration_indices
            or subset["calibration_excluded_from_new_fit"] is not True or full["point_count"] != subset["point_count"]):
        raise ValueError("Subset receipt does not match the frozen partition or full model")
    subset_files = subset["training_image_sha256"]
    full_files = full["training_image_sha256"]
    if (set(subset_files) != image_identities(pairs,proposal_indices)
            or set(full_files) != image_identities(pairs,range(len(pairs)))
            or any(full_files[p] != digest for p,digest in subset_files.items())):
        raise ValueError("Training file identities or historical full/subset hashes disagree")
    for rows, indices in ((subset["inputs"],proposal_indices),(full["inputs"],range(len(pairs)))):
        for used,i in zip(rows,indices,strict=True):
            row, camera, t, shifted = pairs[i]
            if (used["row"] != i or (used["camera"],used["original_frame"],used["wrong_frame"]) != (camera,t,(t+368)%736)
                    or (used["rgb"],used["thermal"],used["wrong_thermal"]) != (row["rgb"],row["thermal"],shifted)):
                raise ValueError(f"Unexpected optimization input for row {i}")


def load_proposals(path, digests, n):
    values = {}
    for arm in ARMS:
        with (path/f"{arm}.npz").open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest() != digests[arm]:
                raise ValueError(f"Changed {arm} proposal under {path}")
            stream.seek(0)
            with np.load(stream,allow_pickle=False) as archive:
                if archive.files != ["delta_means"]:
                    raise ValueError(f"Unexpected {arm} proposal archive layout")
                delta = archive["delta_means"]
        if delta.dtype != np.float32 or delta.shape != (n,3) or not np.isfinite(delta).all():
            raise ValueError(f"Invalid {arm} center displacement")
        delta.setflags(write=False)
        values[arm] = delta
    return values


def effective_weights(matrix):
    c = np.asarray(matrix,np.float64)
    if c.shape != (4,4) or not np.isfinite(c).all() or np.min(c) < -1e-9 or np.max(c.sum(axis=1)) > 1+1e-9:
        raise ValueError("Expected one finite nonnegative capped-simplex coefficient row per Gaussian group")
    return [dict(zip(COLUMNS,map(float,row),strict=True),rgb_only=float(1-row.sum())) for row in c]


def group_stats(delta, labels, weights):
    if delta.shape != (len(labels),3) or delta.dtype != np.float32 or not np.isfinite(delta).all():
        raise ValueError("Invalid calibrated center displacement")
    norm2 = np.einsum("ij,ij->i",delta,delta,dtype=np.float64)
    return [dict(group=g, dark=bool(g//2), short=bool(g%2), points=int(np.count_nonzero(labels==g)),
                 nonzero_delta_points=int(np.count_nonzero(norm2[labels==g])),
                 effective_weights=weights[g], squared_world_norm_sum=float(norm2[labels==g].sum()))
            for g in range(4)]


def calibration_check(path):
    evidence = json.loads(path.read_bytes())
    files = [Path(__file__).with_name(name) for name in (
        "center_mixture_calibration.py","gaussian_cpu_render.py","build_gaussian_cpu_blend.py")]
    files.append(DLL)
    actual = {f.name:sha(f) for f in files}
    if (evidence["passed"] is not True or evidence["per_view_full_renders"] != 17 or
            evidence["transferred_full_proposals_verified"] is not True or actual != evidence["source_sha256"]):
        raise ValueError("Active mixture implementation differs from the tested calibration")
    return {str(f.resolve()): actual[f.name] for f in files}


def train(split):
    import center_mixture_calibration as cm
    import fit_center_proposal_subset as subset_module
    started = time.monotonic()
    utc = datetime.now(timezone.utc).isoformat()
    report_root = ROOT/"reports/center_mixture_20261118"/split
    weight_root = ROOT/"artifacts/center_mixture"/split
    report, fitted = report_root/"training.json", weight_root/"fitted"
    if report.exists() or fitted.exists():
        raise FileExistsError("Existing fitted mixture directory or receipt")
    proposal_file = report_root/"proposal_fit.json"
    full_file = ROOT/"reports/gaussian_center_update_20261118"/split/"training.json"
    proposal_dir = weight_root/"proposals"
    full_dir = ROOT/"artifacts/gaussian_center_update"/split
    ckpt, _, manifest = split_paths(split)
    pairs = train_pairs(manifest,split)
    pidx,cidx = split_indices(pairs)
    subset, subset_sha = binding(proposal_file,proposal_dir,split,ckpt,manifest,len(pidx))
    full, full_sha = binding(full_file,full_dir,split,ckpt,manifest,len(pairs))
    bind_partitions(pairs,pidx,cidx,subset,full)
    # These are implementation/manifest bindings kept in training receipts. Historical
    # RGB/thermal hashes are verified against each other above without reopening sensor images.
    sources = dict(full["source_sha256"])
    verification = report_root.parent/"calibration_verification.json"
    for source_map in (subset["source_sha256"],calibration_check(verification)):
        for p,digest in source_map.items():
            if sources.setdefault(p,digest) != digest:
                raise ValueError(f"Fitting and calibration receipts used different sources for {p}")
    for p in (Path(__file__).resolve(),Path(cm.__file__).resolve(),Path(subset_module.__file__).resolve(),
              ROOT/"reports/CENTER_MIXTURE_PROTOCOL_zh.md",verification):
        if sources.setdefault(str(p),sha(p)) != sha(p):
            raise ValueError(f"Active mixture source differs from the proposal receipt: {p}")
    if any(sha(Path(p)) != digest for p,digest in sources.items()):
        raise ValueError("A bound implementation input changed before calibration")
    timings = dict(binding_seconds=time.monotonic()-started)
    begin = time.monotonic()
    model = load_model(ckpt["path"],ckpt["sha256"])
    n = len(model["means"])
    if n != subset["point_count"]:
        raise ValueError("Point count differs from proposal fit")
    labels, counts = cm.point_groups(model)
    if (labels.shape != (n,) or labels.dtype != np.int8 or counts.shape != (4,) or np.any(labels<0)
            or np.any(labels>=4) or not np.array_equal(np.bincount(labels,minlength=4),counts)):
        raise ValueError("Invalid frozen Gaussian grouping")
    proposals = load_proposals(proposal_dir,subset["weights_sha256"],n)
    timings["load_subset_and_model_seconds"] = time.monotonic()-begin
    stats = cm.CalibrationStats()
    images, inputs = {},[]
    begin = time.monotonic()
    for k,i in enumerate(cidx):
        at = time.monotonic()
        row,camera,t,_ = pairs[i]
        target = read_bound(row["rgb"],images)
        if images[row["rgb"]] != full["training_image_sha256"][row["rgb"]]:
            raise ValueError(f"Calibration RGB bytes changed for row {i}")
        base, response = cm.response_images(model,proposals,labels,row)
        stats.add(base,response,target)
        del base,response,target
        inputs.append(dict(row=i,camera=camera,original_frame=t,rgb=row["rgb"],seconds=time.monotonic()-at))
        if (k+1)%8 == 0:
            print(f"{split} calibrated {k+1}/64 optimization views",flush=True)
    if len(images) != 64:
        raise ValueError("Calibration did not read exactly 64 unique optimization RGB images")
    timings["response_and_accumulate_seconds"] = time.monotonic()-begin
    del proposals,model
    begin = time.monotonic()
    fitted_coeff, diagnostic = cm.fit_coefficients(stats)
    if (set(fitted_coeff) != set(ARMS) or diagnostic["views"] != len(cidx) or
            tuple(diagnostic["columns"]) != COLUMNS or set(diagnostic["arms"]) != set(ARMS)):
        raise ValueError("Calibration heads, basis or training support differ from the registered fit")
    weights = {arm:effective_weights(fitted_coeff[arm]) for arm in ARMS}
    timings["solve_seconds"] = time.monotonic()-begin
    begin = time.monotonic()
    all_proposals = load_proposals(full_dir,full["weights_sha256"],n)
    deltas = cm.mix_displacements(all_proposals,labels,fitted_coeff)
    del all_proposals
    if set(deltas) != set(ARMS):
        raise ValueError("Missing full-proposal output")
    weight_root.mkdir(parents=True,exist_ok=True)
    arms, hashes = {},{}
    with tempfile.TemporaryDirectory(prefix="mixture-build-",dir=weight_root) as tmp:
        stage = Path(tmp)/"fitted"
        stage.mkdir()
        for arm in ARMS:
            delta = deltas.pop(arm)
            arms[arm] = group_stats(delta,labels,weights[arm])
            path = stage/f"{arm}.npz"
            np.savez_compressed(path,delta_means=delta)
            hashes[arm] = sha(path)
        timings["transfer_and_write_seconds"] = time.monotonic()-begin
        if (any(sha(Path(p)) != digest for p,digest in sources.items()) or sha(proposal_file) != subset_sha
                or sha(full_file) != full_sha):
            raise ValueError("Model fitting receipts or implementation changed during calibration")
        result = dict(status="complete",schema="center_mixture.training.v1",split=split,arms=ARMS,point_count=n,
                      checkpoint_path=ckpt["path"],checkpoint_sha256=ckpt["sha256"],
                      manifest_path=str(manifest),manifest_sha256=full["manifest_sha256"],weights_dir=str(fitted),
                      weights_sha256=hashes,optimization_views=len(pairs),calibration_views=len(cidx),
                      calibration_rgb_renders=17*len(cidx),
                      proposal_indices=pidx,calibration_indices=cidx,source_sha256=sources,
                      subset_proposals=dict(receipt=str(proposal_file),sha256=subset_sha,weights_sha256=subset["weights_sha256"]),
                      full_proposals=dict(receipt=str(full_file),sha256=full_sha,weights_sha256=full["weights_sha256"]),
                      calibration_rgb_sha256=images,inputs=inputs,group_counts=counts.tolist(),
                      group_labels_sha256=hashlib.sha256(labels.tobytes()).hexdigest(),coefficient_columns=COLUMNS,
                      coefficients={a:fitted_coeff[a].tolist() for a in ARMS},group_statistics=arms,
                      calibration_diagnostics=diagnostic,elapsed_stages=timings,started_utc=utc,
                      finished_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),
                      threads=1,seconds=time.monotonic()-started,numpy=np.__version__)
        # Serialize before publishing weights so schema/NaN failures cannot leave usable-looking artifacts.
        content = json.dumps(result,indent=2,allow_nan=False)+"\n"
        with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=report_root,delete=False,suffix=".tmp") as f:
            f.write(content)
            temp_report = Path(f.name)
        try:
            stage.rename(fitted)
            temp_report.rename(report)
        finally:
            temp_report.unlink(missing_ok=True)
    print(f"Saved {len(ARMS)} fitted Gaussian center mixtures and {report}",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",required=True,choices=("seed0","seed1","official"))
    args = parser.parse_args()
    train(args.split)
