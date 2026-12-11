"""Read saved native camera permutations without unpickling a trainer or allocating CUDA memory."""
import argparse
import hashlib
import pickletools
from pathlib import Path
from zipfile import ZipFile

from audit import HERE, ORIGINAL, ROOT, bound, read, require, save, sha
import numpy as np
import yaml


def snapshot(path, batches):
    with ZipFile(path) as archive:
        pkl_name, = [name for name in archive.namelist() if name.endswith("/data.pkl")]
        meta = archive.read(pkl_name)
        ops = [arg for _, arg, _ in pickletools.genops(meta)]
        index_at, = [i for i, arg in enumerate(ops) if arg == "indices"]
        cursor_at, = [i for i, arg in enumerate(ops) if arg == "current_id"]
        storage = ops[index_at:cursor_at]
        k = storage.index("torch LongStorage")
        storage_id, device, n = storage[k+2], storage[k+4], storage[k+6]
        require(str(storage_id).isdigit() and device == "cuda:0" and n == 808,
                f"Unexpected sampler storage: {path}")
        cursor = ops[cursor_at+2]
        require(cursor == (4*batches) % n, f"Unexpected native camera cursor: {path}")
        tensor = archive.read(pkl_name.removesuffix("data.pkl") + "data/" + storage_id)
        indices = np.frombuffer(tensor, dtype="<i8")
        require(np.array_equal(np.sort(indices), np.arange(808)), f"Invalid stored permutation: {path}")
        return dict(batches_completed=batches, cursor=int(cursor), device=device, metadata_sha256=hashlib.sha256(meta).hexdigest(),
                    permutation_sha256=hashlib.sha256(tensor).hexdigest(), indices=indices.tolist())


def audit_sampler(arm):
    folder = ORIGINAL / "faster" if arm == "baseline" else HERE.parent / arm
    require(Path(arm).name == arm, "Use an arm name")
    train = read(folder / "train.json")
    config = yaml.safe_load(bound(folder / "ir.yaml", train["config_sha256"]).read_bytes())
    require(config["TRAINING"]["BATCH_SIZE"] == 4 and config["TRAINING"].get("THERMAL_BATCH_MODE", "first") == "first",
            "This sampler audit counts the first paired IR view of each four-camera minibatch")
    bound(train["checkpoint"], train["checkpoint_sha256"])
    checkpoints = Path(train["source_model"]).parent
    # Iteration-indexed backups run after that index's minibatch. Final saves follow exactly 30,000 updates.
    names = {"0010000.train": 10001, "0020000.train": 20001, "final.train": 30000}
    snapshots = {name: snapshot(checkpoints / name, n) for name, n in names.items()}
    reference = None
    for_seed = "seed1_baseline" if train["seed"] == 1 else "baseline"
    if arm in ("final_seed0", "final_seed1"):
        for_seed = f"production_base{train['seed']}"
    if arm != for_seed:
        reference = {}
        path = HERE / f"{for_seed}_sampling.json"
        base = read(path)["snapshots"]
        for name, after in snapshots.items():
            bi = np.array(base[name]["indices"])
            ai = np.array(after["indices"])
            cutoff = after["cursor"]
            require(cutoff == base[name]["cursor"], "Unequal sample count")
            reference[name] = dict(identical_slots=int(np.sum(bi==ai)), slots=len(bi),
                                   identical_drawn_slots=int(np.sum(bi[:cutoff]==ai[:cutoff])),
                                   consumed_in_current_sweep=cutoff,
                                   common_images_in_drawn_prefix=len(set(bi[:cutoff]) & set(ai[:cutoff])),
                                   optimizer_ir_views_in_drawn_prefix=len(bi[:cutoff:4]),
                                   common_optimizer_ir_views_in_drawn_prefix=len(set(bi[:cutoff:4]) & set(ai[:cutoff:4])))
        reference = dict(arm=for_seed, evidence_sha256=sha(path), comparisons=reference)
    src = ROOT.parent / "FasterGS4D_DTG_Aligned/src"
    paths = [src / p for p in ("Framework.py", "Optim/Samplers/utils.py", "Optim/Samplers/DatasetSamplers.py",
                               "Methods/FasterGS4D/Trainer.py", "Methods/FasterGS4D/Model.py")]
    quotient, remainder = divmod(4*30000, 808)
    counts = {str(quotient):808-remainder, str(quotient+1):remainder}
    save(HERE / f"{arm}_sampling.json", dict(arm=arm, seed=train["seed"], checkpoint_sha256=train["checkpoint_sha256"],
            registered_train_sha256=sha(folder / "train.json"), samplers_sha256={str(p.relative_to(src)):sha(p) for p in paths},
            final_rgb_exposures_histogram=counts, snapshots=snapshots, relative_to_seed_baseline=reference), compact=True)
    print(arm, counts, reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    audit_sampler(parser.parse_args().arm)
