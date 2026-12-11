"""Training-only thermal translations fit from the 644 internal optimization rows.

At an RGB pixel (x,y), sample native thermal at (x+dx,y+dy). Offsets are
integer pixels of the 320×240 source. ROI is identical across all three arms.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/validation/alignment.json"
DIAGNOSTIC = ROOT / "reports/ir_spatial_registration_20261118"
STORE = ROOT / "reports/ir_training_registration_20261118"
OPERATOR = STORE / "operator.json"
FROZEN_PROBE_SHA = "1123e8a209b94b0c562b9ff6a3976ad770acaadcb9403059cd850fe298ac6fc9"
MANIFEST_SHA = "efcd9e60652582b20c9937fca278b347aa9cbd6a58347d011820b7be2a20582b"
ARMS = ("identity", "correct", "wrongtime")
SPLITS = ("seed0", "seed1")
Y0, Y1, X0, X1 = 40, 200, 64, 256


def digest(data):
    return hashlib.sha256(data).hexdigest()


def diagnostic():
    path = DIAGNOSTIC / "probe.py"
    if digest(path.read_bytes()) != FROZEN_PROBE_SHA:
        raise ValueError("Diagnostic code differs from the preregistered estimator")
    spec = importlib.util.spec_from_file_location("ir_registration_probe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def checked_offset(offset):
    if len(offset) != 2 or any(type(v) not in (int, np.int32, np.int64) for v in offset):
        raise ValueError("Expected an integer pair (dx,dy)")
    dx, dy = map(int, offset)
    if abs(dx) > 48 or abs(dy) > 24 or dx % 4 or dy % 4:
        raise ValueError("Offset outside the frozen search lattice")
    return dx, dy


def sample_aligned(raw_thermal, displacement):
    """Return image and H×W Boolean mask. Pixels outside the common ROI are zero."""
    if raw_thermal.shape != (240, 320, 3):
        raise ValueError("Expected a three-channel 320×240 native thermal image")
    dx, dy = checked_offset(displacement)
    mask = np.zeros(raw_thermal.shape[:2], dtype=bool)
    mask[Y0:Y1, X0:X1] = True
    aligned = np.zeros_like(raw_thermal)
    aligned[Y0:Y1, X0:X1] = raw_thermal[Y0+dy:Y1+dy, X0+dx:X1+dx]
    return aligned, mask


class TrainingOperator:
    def __init__(self, rows):
        self._rows = rows

    def _row(self, cam, t, arm):
        if arm not in ARMS:
            raise ValueError(f"Unknown registration arm: {arm}")
        if type(t) not in (int, np.int32, np.int64) or (cam, t) not in self._rows:
            raise ValueError(f"Row outside the 644 optimization times: {(cam,t)}")
        return self._rows[cam, t]

    def displacement(self, cam, t, arm):
        return tuple(self._row(cam, t, arm)["offsets"][arm])

    def source(self, cam, t, arm):
        row = self._row(cam, t, arm)
        key = "wrong_thermal" if arm == "wrongtime" else "thermal"
        return Path(row[key])

    def read_source(self, cam, t, arm):
        """Load and hash-verify the native three-band sensor PNG as float32 RGB."""
        import cv2
        raw = self.source(cam, t, arm).read_bytes()
        row = self._row(cam, t, arm)
        key = "wrong_thermal_sha256" if arm == "wrongtime" else "thermal_sha256"
        if digest(raw) != row[key]:
            raise ValueError("Thermal source bytes disagree with the fitted operator")
        pixels = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        if pixels is None or pixels.shape != (240, 320, 3) or pixels.dtype != np.uint8:
            raise ValueError("Thermal source format changed")
        return cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB).astype(np.float32) / 255

    def target(self, cam, t, arm, raw_thermal, prediction):
        """Supply the native source from source/read_source; suppress exterior residual."""
        if raw_thermal.dtype != prediction.dtype or raw_thermal.shape != prediction.shape:
            raise ValueError("Native thermal and thermal prediction must share shape/dtype")
        aligned, mask = sample_aligned(raw_thermal, self.displacement(cam, t, arm))
        aligned[~mask] = prediction[~mask]
        return aligned, mask


def validate(document, rows):
    if (document["status"] != "complete" or document["schema"] != "ir_training_registration.v1"
            or document["splits"] != list(SPLITS) or document["manifest_sha256"] != MANIFEST_SHA
            or document["probe_sha256"] != FROZEN_PROBE_SHA
            or document["roi_xyxy_exclusive"] != [X0, Y0, X1, Y1]
            or document["script_sha256"] != digest(Path(__file__).read_bytes())):
        raise ValueError("Operator provenance, schema or support disagrees")
    indexed = {(s["camera"], s["time"]): s for s in document["rows"]}
    if indexed.keys() != rows.keys() or len(document["rows"]) != 644:
        raise ValueError("Operator fails to cover exactly the optimization rows")
    for (cam, t), (i, paths) in rows.items():
        s = indexed[cam, t]
        twin_t = (t+368) % 736
        twin = indexed[cam, twin_t]
        if (s["manifest_train_index"] != i or s["wrong_time"] != twin_t
                or Path(s["rgb"]) != paths["rgb"] or Path(s["thermal"]) != paths["thermal"]
                or s["wrong_thermal"] != twin["thermal"] or s["wrong_thermal_sha256"] != twin["thermal_sha256"]
                or set(s["offsets"]) != set(ARMS) or s["offsets"]["identity"] != [0, 0]):
            raise ValueError(f"Unbound row {cam}, {t}")
        for arm in ARMS:
            checked_offset(s["offsets"][arm])
    return TrainingOperator(indexed)


def load_operator(split):
    if split not in SPLITS:
        raise ValueError("Registration is bound to seed0 and seed1 internal optimization only")
    manifest = MANIFEST.read_bytes()
    raw = OPERATOR.read_bytes()
    receipt = json.loads((STORE / "verification.json").read_bytes())
    if (digest(manifest) != MANIFEST_SHA or not receipt["passed"]
            or receipt["operator_sha256"] != digest(raw)):
        raise ValueError("Manifest or operator digest mismatch")
    return validate(json.loads(raw), diagnostic().indexed_rows(manifest))


def synthetic_check():
    y, x = np.mgrid[:240, :320]
    img = np.stack((x, y, x + y*320), axis=-1).astype(np.float32)
    prior = np.full_like(img, -1)
    row = {"offsets": {"identity": [0, 0], "correct": [48, -24], "wrongtime": [-48, 24]}}
    toy = TrainingOperator({("left", 4): row})
    for arm in ARMS:
        dx, dy = row["offsets"][arm]
        aligned, mask = toy.target("left", 4, arm, img, prior)
        assert mask.sum() == 30720 and mask.shape == (240, 320)
        assert np.array_equal(aligned[mask], img[Y0+dy:Y1+dy, X0+dx:X1+dx].reshape(-1,3))
        assert np.array_equal(aligned[~mask], prior[~mask])
    rejected = []
    for cam, t in (("left", 5), ("right", 4), ("left", 4.0)):
        try:
            toy.displacement(cam, t, "correct")
        except ValueError:
            rejected.append([cam,t])
    assert len(rejected) == 3
    try:
        load_operator("official")
    except ValueError:
        pass
    else:
        raise AssertionError("Official split must be rejected before opening any file")
    return {"passed": True, "per_arm_common_pixels": 30720, "roi_xyxy_exclusive": [X0,Y0,X1,Y1],
            "extreme_offsets_verified": [[48,-24], [-48,24]], "out_of_set_rows_rejected": rejected,
            "official_rejected": True}


def fit():
    start = time.perf_counter()
    probe = diagnostic()
    synthetic = synthetic_check()
    manifest = MANIFEST.read_bytes()
    if digest(manifest) != MANIFEST_SHA:
        raise ValueError("Unexpected optimization manifest")
    rows = probe.indexed_rows(manifest)
    out_rows = {}
    digests = {}
    counts = {}
    for cam in probe.CAMERAS:
        times = sorted(t for c,t in rows if c == cam)
        h = {t: probe.thermal(probe.load(rows[cam,t][1]["thermal"], digests)) for t in times}
        fit_times, surfaces = [], []
        for t in times:
            axes, masks = probe.visible(probe.load(rows[cam,t][1]["rgb"], digests))
            mask = masks["full"]
            if mask.sum() >= 16:
                fit_times.append(t)
                surfaces.append([probe.score_surface(axes, mask, h[tau]) for tau in (t, (t+368)%736)])
        del h
        maps = probe.displacement_maps(np.array(fit_times), np.array(surfaces), times)
        counts[cam] = dict(optimization=len(times), eligible_fit=len(fit_times))
        for t, result in maps.items():
            i, paths = rows[cam,t]
            rgb, th = (paths[m].as_posix() for m in ("rgb","thermal"))
            twin = (t+368)%736
            wrong = rows[cam,twin][1]["thermal"].as_posix()
            out_rows[i] = dict(camera=cam, time=t, wrong_time=twin, manifest_train_index=i,
                rgb=rgb, rgb_sha256=digests[rgb], thermal=th, thermal_sha256=digests[th],
                wrong_thermal=wrong, wrong_thermal_sha256=digests[wrong], offsets={
                    "identity": [0,0], "correct": result["correct_varying"],
                    "wrongtime": result["wrong_varying"]})
    if digests != json.loads((DIAGNOSTIC / "optimization_inputs.json").read_bytes()):
        raise ValueError("Fit did not consume the exact registered 1,288 internal PNGs")
    STORE.mkdir(exist_ok=True)
    doc = dict(schema="ir_training_registration.v1", status="complete", splits=list(SPLITS),
               manifest=MANIFEST.as_posix(), manifest_sha256=MANIFEST_SHA, probe_sha256=FROZEN_PROBE_SHA,
               script_sha256=digest(Path(__file__).read_bytes()), preregistered_protocol_sha256=
               digest((DIAGNOSTIC / "protocol.md").read_bytes()), roi_xyxy_exclusive=[X0,Y0,X1,Y1],
               input_files=len(digests), fit_rows=counts, time_sigma=16, query_times_include_fit_times=True,
               offset_convention="aligned[y,x] = native_thermal[y+dy,x+dx]",
               rows=[out_rows[i] for i in range(644)])
    operator = validate(doc, rows)
    absent_rejected = 0
    for cam in probe.CAMERAS:
        for t in range(736):
            if (cam,t) in rows:
                continue
            try:
                operator.displacement(cam,t,"correct")
            except ValueError:
                absent_rejected += 1
    if absent_rejected != 2*736-len(rows):
        raise AssertionError("Non-optimization identity accepted")
    write(OPERATOR, doc)
    verification = dict(passed=True, operator_sha256=digest(OPERATOR.read_bytes()), synthetic=synthetic,
        manifest_sha256=MANIFEST_SHA, source_sha256=doc["script_sha256"], input_file_count=len(digests),
        missing_camera_times_rejected=absent_rejected, camera_time_rows=len(rows), fit_rows=counts,
        exact_input_digests_equal_held_block_experiment=True, seconds=time.perf_counter()-start)
    write(STORE / "verification.json", verification)
    for split in SPLITS:
        loaded = load_operator(split)
        for cam,t in rows:
            for arm in ARMS:
                assert loaded.displacement(cam,t,arm) == operator.displacement(cam,t,arm)
                assert loaded.source(cam,t,arm) == operator.source(cam,t,arm)
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", action="store_true", help="Fit both cameras using the shared 644 rows")
    if parser.parse_args().fit:
        fit()
    else:
        print(json.dumps(synthetic_check(), indent=2))
