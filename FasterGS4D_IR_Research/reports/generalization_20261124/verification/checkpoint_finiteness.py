"""Audit every saved FasterGS4D state_dict member from native FP32 tensor storage on CPU."""
import argparse
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "deployment"))
from generalization_faster import digest, read
from gaussian_cpu_geometry import _MetadataReader, _map_storage


def examine(path, expected_sha):
    if digest(path) != expected_sha:
        raise ValueError("Model file no longer matches measured checkpoint")
    tensors = {}
    with path.open("rb") as file, zipfile.ZipFile(file) as archive:
        metadata = _MetadataReader(io.BytesIO(archive.read("final/data.pkl"))).load()
        state = metadata["model_state_dict"]
        blobs = {key for key in archive.namelist() if key.startswith("final/data/")}
        assert blobs == {"final/data/" + spec.storage[0] for spec in state.values()}
        for name, spec in state.items():
            values = _map_storage(file, archive, "final", spec, spec.shape).reshape(-1)
            summary = dict(shape=list(spec.shape), elements=len(values), nan=0, posinf=0, neginf=0)
            minimum, maximum = None, None
            for start in range(0, len(values), 1 << 19):
                block = values[start:start+(1 << 19)]
                summary["nan"] += int(np.isnan(block).sum())
                summary["posinf"] += int(np.isposinf(block).sum())
                summary["neginf"] += int(np.isneginf(block).sum())
                finite = block[np.isfinite(block)]
                if len(finite):
                    lo, hi = float(finite.min()), float(finite.max())
                    minimum = lo if minimum is None else min(minimum, lo)
                    maximum = hi if maximum is None else max(maximum, hi)
            tensors[name] = dict(**summary, finite_min=minimum, finite_max=maximum)
    return dict(checkpoint_sha256=expected_sha, saved_keys=sorted(metadata),
                model_tensor_count=len(tensors), tensors=tensors,
                totals={k:sum(v[k] for v in tensors.values()) for k in ("elements","nan","posinf","neginf")})


def validate(scene):
    data = HERE.parent / scene / "faster"
    base, refine = (read(data / (stage + ".json")) for stage in ("train","refine"))
    result = dict(scene=scene, base=examine(Path(base["checkpoint"]), base["checkpoint_sha256"]),
                  refined=examine(Path(refine["export"]["path"]), refine["checkpoint_sha256"]))
    out = HERE / (scene + "_checkpoint_finiteness.json")
    out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(scene, result["base"]["totals"], result["refined"]["totals"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=("Heatingtable","PourHotWater"))
    validate(parser.parse_args().scene)
