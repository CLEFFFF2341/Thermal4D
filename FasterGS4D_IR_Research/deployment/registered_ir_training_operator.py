"""Bind the internal training operator; fit the identical official version after promotion."""
import argparse
import json
from pathlib import Path
import tempfile
import time

import ir_training_registration as internal
from ir_training_registration import np

ROOT = internal.ROOT
OFFICIAL = ROOT/"reports/registered_ir_structure_20261118/official/registration"
OFFICIAL_MANIFEST = ROOT.parent/"FasterGS4D_DTG_Aligned/data/HairDryerDark/alignment.json"


def operator_path(split):
    if split in internal.SPLITS:
        return internal.OPERATOR
    if split == "official":
        return OFFICIAL/"operator.json"
    raise ValueError(split)


def verification_path(split):
    return operator_path(split).with_name("verification.json")


def prior_passes(split):
    from evaluate_registered_ir_structure import require_previous_pass
    return require_previous_pass(split)


def official_pairs():
    from fit_gaussian_ir_consensus import train_pairs
    return train_pairs(OFFICIAL_MANIFEST, "official")


def official_operator(doc, pairs, prior):
    if (doc["schema"] != "registered_ir_structure.official_registration.v1" or doc["status"] != "complete"
            or doc["split"] != "official" or doc["prior_passes_sha256"] != prior
            or doc["manifest_sha256"] != internal.digest(OFFICIAL_MANIFEST.read_bytes())
            or doc["probe_sha256"] != internal.FROZEN_PROBE_SHA or doc["time_sigma"] != 16
            or doc["roi_xyxy_exclusive"] != [64,40,256,200] or len(pairs) != 736 or len(doc["rows"]) != 736):
        raise ValueError("Unbound official registration, split promotion or score support")
    by_id = {(r["camera"],r["time"]):r for r in doc["rows"]}
    if len(by_id) != 736:
        raise ValueError("Duplicate training identity")
    for i,((row,c,t,wrong),used) in enumerate(zip(pairs,doc["rows"],strict=True)):
        tau = (t+368)%736
        if ((used["manifest_train_index"],used["camera"],used["time"],used["wrong_time"]) != (i,c,t,tau)
                or set(used["offsets"]) != set(internal.ARMS) or used["offsets"]["identity"] != [0,0]
                or any(Path(a).resolve() != Path(b).resolve() for a,b in
                    ((row["rgb"],used["rgb"]),(row["thermal"],used["thermal"]),(wrong,used["wrong_thermal"])))
                or used["wrong_thermal_sha256"] != by_id[c,tau]["thermal_sha256"]):
            raise ValueError(f"Wrong official training pair or displacement at {i}")
        for d in used["offsets"].values():
            internal.checked_offset(d)
    return internal.TrainingOperator(by_id)


def load_operator(split):
    prior = prior_passes(split)
    if split in internal.SPLITS:
        return internal.load_operator(split)
    op = operator_path(split).read_bytes()
    check = json.loads(verification_path(split).read_bytes())
    if (check["passed"] is not True or check["operator_sha256"] != internal.digest(op)
            or check["adapter_sha256"] != internal.digest(Path(__file__).read_bytes())):
        raise ValueError("Changed or incomplete official operator")
    return official_operator(json.loads(op),official_pairs(),prior)


def fit_official():
    # Promotion precedes opening the official manifest or any official image.
    prior = prior_passes("official")
    if OFFICIAL.exists():
        raise FileExistsError(OFFICIAL)
    probe = internal.diagnostic()
    test = internal.synthetic_check()
    pairs = official_pairs()
    start = time.monotonic()
    by_id = {(c,t):(i,row,wrong) for i,(row,c,t,wrong) in enumerate(pairs)}
    rows, digests, counts = {}, {}, {}
    for c in probe.CAMERAS:
        times = sorted(t for camera,t in by_id if camera == c)
        src = {t: probe.thermal(probe.load(Path(by_id[c,t][1]["thermal"]),digests)) for t in times}
        selected, surfaces = [], []
        for t in times:
            axes,masks = probe.visible(probe.load(Path(by_id[c,t][1]["rgb"]),digests))
            if masks["full"].sum() >= 16:
                selected.append(t)
                surfaces.append([probe.score_surface(axes,masks["full"],src[s]) for s in (t,(t+368)%736)])
        del src
        maps = probe.displacement_maps(np.asarray(selected),np.asarray(surfaces),times)
        counts[c] = {"training":len(times),"eligible_fit":len(selected)}
        for t in times:
            i,row,wrong = by_id[c,t]
            rgb,th,shift = (Path(p).as_posix() for p in (row["rgb"],row["thermal"],wrong))
            rows[i] = dict(camera=c,time=t,wrong_time=(t+368)%736,manifest_train_index=i,
                rgb=rgb,rgb_sha256=digests[rgb],thermal=th,thermal_sha256=digests[th],
                wrong_thermal=shift,wrong_thermal_sha256=digests[shift],offsets={"identity":[0,0],
                    "correct":maps[t]["correct_varying"],"wrongtime":maps[t]["wrong_varying"]})
    if len(digests) != 1472:
        raise ValueError("Expected 736 optimization RGB and 736 thermal source files")
    doc = dict(schema="registered_ir_structure.official_registration.v1",status="complete",split="official",
        manifest_sha256=internal.digest(OFFICIAL_MANIFEST.read_bytes()),manifest=str(OFFICIAL_MANIFEST),
        probe_sha256=internal.FROZEN_PROBE_SHA,prior_passes_sha256=prior,time_sigma=16,
        roi_xyxy_exclusive=[64,40,256,200],input_files=len(digests),counts=counts,rows=[rows[i] for i in range(736)])
    official_operator(doc,pairs,prior)
    OFFICIAL.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OFFICIAL.parent,prefix="registration-") as tmp:
        stage = Path(tmp)/"ready"
        stage.mkdir()
        internal.write(stage/"operator.json",doc)
        receipt = dict(passed=True,operator_sha256=internal.digest((stage/"operator.json").read_bytes()),
            adapter_sha256=internal.digest(Path(__file__).read_bytes()),synthetic=test,
            training_files=len(digests),counts=counts,seconds=time.monotonic()-start,prior_passes_sha256=prior)
        internal.write(stage/"verification.json",receipt)
        stage.rename(OFFICIAL)
    print(json.dumps(receipt,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-official",action="store_true",required=True)
    parser.parse_args()
    fit_official()
