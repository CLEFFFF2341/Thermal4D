"""Frozen three-window routing, native callback schedules and train-only manifests."""
from collections import Counter
import math
from pathlib import Path
import shutil
import sys

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SUITE = ROOT / "reports/dtg_cross_scene"
STORE = ROOT / ".runtime/dynamic_foreground_20261208/windows"
ART = ROOT / "artifacts/dynamic_foreground_20261208/windows"
sys.path.insert(0, str(ROOT))
from deployment.generalization_faster import read, digest, save
from deployment.run_center_mixture_split import split_lock

WINDOWS = ((0., 6/16), (5/16, 11/16), (10/16, 1.))
STEPS = 10000
CAP = 500000


def require(test, detail):
    if not test:
        raise ValueError(str(detail))


def bound(path, sha):
    require(digest(path) == sha, f"SHA-256: {path}")
    return path


def global_time(t, lo, hi):
    require(math.isfinite(t) and hi > lo, "invalid global time")
    return min(1., max(0., (t-lo)/(hi-lo)))


def local_time(t, expert):
    a, b = WINDOWS[expert]
    return (t-a)/(b-a)


def routing(t):
    require(0 <= t <= 1, "router expects normalized query time")
    for left in (0, 1):
        start, stop = WINDOWS[left+1][0], WINDOWS[left][1]
        if t <= start:
            return [(left, 1.)]
        if t < stop:
            right = .5 - .5*math.cos(math.pi*(t-start)/(stop-start))
            return [(left, 1.-right), (left+1, right)]
    return [(2, 1.)]


def schedules(cfg):
    t = cfg["TRAINING"]
    end = t["DENSIFICATION_END_ITERATION"]
    scale = lambda seq: [(i+1)//3 for i in seq]
    return {
        "densify": scale(range(t["DENSIFICATION_START_ITERATION"], end+1, t["DENSIFICATION_INTERVAL"])),
        "increase_sh_degree": scale(range(1000, t["NUM_ITERATIONS"], 1000)),
        "morton_ordering": scale(range(0, t["MORTON_ORDERING_END_ITERATION"]+1, t["MORTON_ORDERING_INTERVAL"])),
        "reset_opacities": scale(range(t["OPACITY_RESET_INTERVAL"], end+1, t["OPACITY_RESET_INTERVAL"])),
        "reset_opacities_extra": scale([t["EXTRA_OPACITY_RESET_ITERATION"]]),
        "_save_intermediate_checkpoint": scale(range(t["BACKUP"]["INTERVAL"], t["NUM_ITERATIONS"], t["BACKUP"]["INTERVAL"])),
    }


def geometry_file(scene):
    if scene == "PourHotWater":
        return HERE/scene/"geometry.json"
    return SUITE/"geometry"/scene/"ready.json"


def base_config(scene):
    if scene == "PourHotWater":
        return ROOT/"configs/pourhotwater_sfm_ir_s0.yaml"
    return ROOT/"configs/dtg_cross_scene"/scene/"faster.yaml"


def geom(scene):
    ready_file = geometry_file(scene)
    ready = read(ready_file)
    require(ready["scene"] == scene, "unknown scene")
    data = Path(ready["faster_dataset"])
    full = read(bound(data/"alignment.json", ready["alignment_sha256"]))
    require((full["width"],full["height"]) == (320, 240), "resolution")
    bound(data/"points3d.ply", ready["points_sha256"])
    return ready, data, full


def link_file(source, target, signature):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        try:
            target.hardlink_to(source)
        except OSError:
            tmp = target.with_suffix(".copy")
            shutil.copyfile(source, tmp)
            bound(tmp, signature).replace(target)
    bound(target, signature)


def prepare(scene):
    with split_lock(STORE/scene/"prepare.lock"):
        return build_manifests(scene)


def build_manifests(scene):
    ready, data, full = geom(scene)
    descriptor = geometry_file(scene)
    hashes = read(bound(Path(ready.get("image_hashes_file",descriptor.with_name("aligned_png_sha256.json"))), ready["aligned_png_sha256"]))
    images = Path(ready.get("image_directory",data))
    train = full["train"]
    times = [row["timestamp"] for row in train]
    lo, hi = min(times), max(times)
    require(times == sorted(set(times)), "expected unique increasing train times")
    expected = {row["rgb"] for row in train}
    held = {row["rgb"] for row in full["test"]}
    require(len(expected) == len(train) and not expected & held, "train/test overlap")
    normalized = [global_time(t, lo, hi) for t in times]
    windows = []
    for i, (a, b) in enumerate(WINDOWS):
        store = STORE/scene/f"w{i}"
        indices = [j for j, t in enumerate(normalized) if a <= t <= b]
        require(len(indices) >= 4, "insufficient train views")
        rows = []
        for j in indices:
            r = train[j]
            key = "rgb/" + r["rgb"]
            link_file(images/key, store/key, hashes[key])
            tk = "thermal/" + r["thermal"]
            bound(images/tk, hashes[tk])
            rows.append({**r, "timestamp": local_time(normalized[j], i)})
        link_file(data/"points3d.ply", store/"points3d.ply", ready["points_sha256"])
        manifest = dict(width=320, height=240, train=rows, test=[])
        save(store/"alignment.json", manifest)
        require({p.name for p in (store/"rgb").glob("*.png")} == {r["rgb"] for r in rows}, "unexpected RGB cache")
        windows.append(dict(expert=i, support=[a, b], observed_local_train_range=[rows[0]["timestamp"], rows[-1]["timestamp"]],
                            global_train_indices=indices, training_manifest_sha256=digest(store/"alignment.json")))
    counts = Counter(j for row in windows for j in row["global_train_indices"])
    require(set(counts) == set(range(len(train))) and max(counts.values()) <= 2, "invalid temporal coverage")
    queries = [(global_time(row["timestamp"], lo, hi), row) for row in full["test"]]
    for t, _ in queries:
        pairs = routing(t)
        require(math.isclose(sum(w for _, w in pairs), 1., abs_tol=1e-12) and
                all(0 <= local_time(t, i) <= 1 and w > 0 for i, w in pairs), "invalid test routing")
    base = base_config(scene)
    cfg = yaml.safe_load(base.read_bytes())
    require(cfg["TRAINING"]["NUM_ITERATIONS"] == 30000 and cfg["TRAINING"]["BATCH_SIZE"] == 4 and
            cfg["TRAINING"]["MAX_GAUSSIANS"] == 1500000 and cfg["TRAINING"]["THERMAL_WEIGHT"] == .1, "base settings")
    planned = schedules(cfg)
    result = dict(scene=scene, training_time_domain=[lo, hi], windows=windows, unique_training_frames=len(train),
                  window_training_memberships=sum(counts.values()), test_frames=len(queries),
                  native_test_forwards=sum(len(routing(t)) for t,_ in queries), test_pixels_opened=0,
                  geometry_sha256=digest(descriptor), cameras_sha256=ready["alignment_sha256"],
                  points_sha256=ready["points_sha256"], aligned_png_sha256=ready["aligned_png_sha256"],
                  source_config_sha256=digest(base), protocol_sha256=digest(HERE/"PROTOCOL_zh.md"),
                  schedule=planned, total_optimizer_steps=STEPS*3, max_total_gaussians=CAP*3)
    save(HERE/scene/"prepare.json", result)
    return result


def config_for(scene, seed, expert, prepared):
    base = base_config(scene)
    conf = yaml.safe_load(bound(base, prepared["source_config_sha256"]).read_bytes())
    tr = conf["TRAINING"]
    plan = prepared["schedule"]
    tr.update(NUM_ITERATIONS=STEPS, MAX_GAUSSIANS=CAP, MODEL_NAME=f"time_windows_{scene}_s{seed}_w{expert}",
              DENSIFICATION_START_ITERATION=plan["densify"][0], DENSIFICATION_END_ITERATION=plan["densify"][-1],
              DENSIFICATION_INTERVAL=33, OPACITY_RESET_INTERVAL=plan["reset_opacities"][0],
              EXTRA_OPACITY_RESET_ITERATION=plan["reset_opacities_extra"][0], MORTON_ORDERING_INTERVAL=1667,
              MORTON_ORDERING_END_ITERATION=plan["morton_ordering"][-1])
    tr["OPTIMIZER"]["LEARNING_RATE_MEANS_MAX_STEPS"] = STEPS
    conf["GLOBAL"]["RANDOM_SEED"] = seed
    conf["DATASET"]["PATH"] = str(STORE/scene/f"w{expert}")
    return conf
