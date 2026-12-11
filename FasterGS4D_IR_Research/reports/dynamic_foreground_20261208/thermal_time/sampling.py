"""Train-only, bounded temporal difficulty sampling around the unmodified FasterGS4D iteration."""
from functools import wraps
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    path.write_bytes((json.dumps(data, indent=2) + "\n").encode())


def distribution(features, ids, targets):
    n = len(features)
    if len(ids) < 30 or len(set(ids)) < 12:
        return np.full(n, 1/n)
    x, y = features[np.asarray(ids)], np.log(np.asarray(targets).clip(1e-6))
    mu, sd = x.mean(0), x.std(0).clip(1e-6)
    x = (x-mu)/sd
    coef = np.linalg.solve(x.T@x + 5*np.eye(x.shape[1]), x.T@(y-y.mean()))
    pred = ((features-mu)/sd)@coef
    if np.ptp(pred) < 1e-10:
        return np.full(n, 1/n)
    return (.5 + (rankdata(pred, method="average")-1)/(n-1))/n


def native_gradient_target(image, gt, masks, count):
    delta = image.detach() - gt.detach()
    return ((delta[:, :, 1:] - delta[:, :, :-1]).abs().mul_(masks[:, 1:] & masks[:, :-1]).sum() +
            (delta[:, 1:, :] - delta[:, :-1, :]).abs().mul_(masks[1:] & masks[:-1]).sum()) / count


class OnlinePolicy:
    def __init__(self, values, seed, expert):
        self.features = values
        self.rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(expert), 20261208]))
        self.p = np.full(len(values), 1/len(values))
        self.history = []
        self.sample_counts = np.zeros((4, len(values)), "i8")
        self.steps = self.forward_rgb = self.forward_ir = self.changed = self.weighted = 0
        self.observed = self.valid_labels = 0
        self.updates = []

    def update(self, step, identities, labels):
        observed = [(int(i), float(v)) for i, v in zip(identities, labels, strict=True) if np.isfinite(v) and v >= 0]
        self.valid_labels += len(observed)
        self.history = (self.history + observed)[-200:]
        if step >= 600 and self.history:
            ids, y = zip(*self.history)
            self.p = distribution(self.features, ids, y)
        p, n = self.p, len(self.features)
        assert abs(p.sum()-1) < 1e-8 and p.min()*n >= .5-1e-8 and p.max()*n <= 1.5+1e-8
        self.updates.append(dict(completed_steps=step, labels_in_batch=len(observed),
                                 rolling_labels=len(self.history), min_relative=float(p.min()*n),
                                 max_relative=float(p.max()*n), total_variation=float(.5*abs(p-1/n).sum())))

    def choose(self, original, slot, step):
        chosen = original
        if step >= 600 and slot >= 2 and self.updates and self.updates[-1]["total_variation"] > 1e-8:
            chosen = int(self.rng.choice(len(self.features), p=self.p))
            self.weighted += 1
            self.changed += chosen != original
        self.sample_counts[slot, chosen] += 1
        return chosen


def install(trainer, scene, seed, expert_index, prepared, predictor, report):
    import torch
    from Methods.Base.utils import post_training_callback
    from Optim.Samplers.DatasetSamplers import DatasetSampler

    if predictor not in ("rgb", "joint") or trainer.BATCH_SIZE != 4 or trainer.THERMAL_WEIGHT <= 0:
        raise ValueError("Temporal sampling requires 4 RGB, 1 paired IR and rgb or joint features")
    assert trainer.THERMAL_BATCH_MODE == "first" and trainer.NUM_ITERATIONS == 10000
    receipt_path = HERE / "features" / (scene + ".json")
    array_path = receipt_path.with_suffix(".npz")
    source = json.loads(receipt_path.read_bytes())
    assert source["scene"] == scene and source["array_sha256"] == digest(array_path)
    assert source["protocol_sha256"] == digest(HERE/"SAMPLING_PROTOCOL.md")
    assert source["points_sha256"] == prepared["points_sha256"] and source["alignment_sha256"] == prepared["cameras_sha256"]
    ids = prepared["windows"][expert_index]["global_train_indices"]
    with np.load(array_path) as arr:
        fields = 6 if predictor == "rgb" else 10
        features = arr["features"][ids, :fields]
        masks_cpu = np.unpackbits(arr["packed_edges"][ids], axis=1).reshape(len(ids),240,320).astype(bool)
        counts = arr["edge_counts"][ids]
        names = arr["names"][ids].tolist()
    assert np.isfinite(features).all() and all(len(n) for n in names)
    policy = OnlinePolicy(features, seed, expert_index)
    masks = None
    batch_ids, batch_losses = [], []
    current = {"step": None, "slot": 0, "rgb": 0, "ir": 0}
    original_step = type(trainer).training_iteration
    original_sample = DatasetSampler.get
    render_cls = type(trainer.renderer)
    original_render = render_cls.render_image_training

    @wraps(original_sample)
    def get(self, dataset, ray_batch_size=None):
        item = original_sample(self, dataset, ray_batch_size)
        if current["step"] is None or self is not trainer.train_sampler:
            return item
        assert dataset.mode == "train" and ray_batch_size is None
        slot = current["slot"]
        assert slot < 4
        idx = policy.choose(int(item["sample_id"]), slot, current["step"])
        if idx != item["sample_id"]:
            item = {**item, "sample_id": idx, "view": dataset[idx]}
        assert item["view"].frame_idx == idx and item["view"]._rgb.path.name == names[idx]
        current["slot"] += 1
        return item

    @wraps(original_render)
    def render(self, *args, **kwargs):
        nonlocal masks
        result = original_render(self, *args, **kwargs)
        if current["step"] is None or self is not trainer.renderer:
            return result
        thermal = kwargs.get("thermal", args[3] if len(args) > 3 else False)
        current["ir" if thermal else "rgb"] += 1
        if thermal or current["slot"] != 1 or current["step"] % 8:
            return result
        view = kwargs["view"] if "view" in kwargs else args[0]
        i = int(view.frame_idx)
        policy.observed += 1
        if counts[i]:
            with torch.no_grad():
                image = result[0]
                assert image.shape == (3,240,320) and view.alpha is None
                if masks is None:
                    masks = torch.from_numpy(masks_cpu).to(image.device)
                label = native_gradient_target(image, view.rgb, masks[i], int(counts[i]))
                batch_ids.append(i)
                batch_losses.append(label)
        return result

    @wraps(original_step)
    def step(self, iteration, dataset):
        assert self is trainer and current["step"] is None and iteration == policy.steps
        current.update(step=iteration, slot=0, rgb=0, ir=0)
        try:
            original_step(self, iteration, dataset)
        finally:
            current["step"] = None
        assert (current["slot"], current["rgb"], current["ir"]) == (4,4,1)
        policy.steps += 1
        policy.forward_rgb += current["rgb"]
        policy.forward_ir += current["ir"]
        if policy.steps % 200 == 0:
            loss_values = torch.stack(batch_losses).detach().cpu().numpy() if batch_losses else []
            policy.update(policy.steps, batch_ids, loss_values)
            batch_ids.clear()
            batch_losses.clear()

    @post_training_callback(priority=1010)
    def finish(self, *unused):
        assert self is trainer and policy.steps == self.NUM_ITERATIONS and (policy.forward_rgb, policy.forward_ir) == (40000,10000)
        assert policy.valid_labels >= 30 and policy.observed == 1250 and policy.weighted > 0 and policy.changed > 0
        assert min(policy.sample_counts.sum(axis=1)) == 10000 and len(policy.updates) == 50
        output = dict(scene=scene, seed=seed, expert=expert_index, predictor=predictor, features=source["features"][:fields],
                      algorithm_sha256=digest(__file__), preparation_receipt_sha256=digest(receipt_path),
                      sampling_protocol_sha256=source["protocol_sha256"], native_training_iterations=policy.steps,
                      rgb_training_forwards=policy.forward_rgb, ir_training_forwards=policy.forward_ir,
                      extra_neural_forwards=0, observed_uniform_rgb=policy.observed, valid_labels=policy.valid_labels,
                      weighted_draws=policy.weighted, draws_changed_from_native=policy.changed,
                      window_global_training_indices=ids, selected_counts_by_slot=policy.sample_counts.tolist(),
                      update_history=policy.updates)
        save(Path(report)/"sampling.json", output)

    DatasetSampler.get = get
    render_cls.render_image_training = render
    type(trainer).training_iteration = step
    type(trainer).audit_temporal_sampling = finish
