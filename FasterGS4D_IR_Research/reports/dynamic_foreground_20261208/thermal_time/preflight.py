"""CPU-only mock of the trainer contract and comparison against the exact training-mask error."""
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace

import numpy as np
import torch

from sampling import HERE, digest, install, native_gradient_target, save


def mock_modules(sampler):
    utils = ModuleType("Methods.Base.utils")
    utils.post_training_callback = lambda **kwargs: lambda fn: fn
    methods = ModuleType("Optim.Samplers.DatasetSamplers")
    methods.DatasetSampler = sampler
    sys.modules[utils.__name__] = utils
    sys.modules[methods.__name__] = methods


def run(predictor, directory, spec, archive):
    class Sampler:
        def __init__(self):
            self.rng = np.random.default_rng(404)
        def get(self, dataset, ray_batch_size=None):
            idx = int(self.rng.integers(len(dataset.rows)))
            return {"sample_id": idx, "view": dataset[idx]}
    mock_modules(Sampler)
    class Renderer:
        def render_image_training(self, view, update, bg, thermal=False):
            return images[view.frame_idx % len(images)], None
    class Data:
        mode = "train"
        def __getitem__(self, i):
            return self.rows[i]
    class Trainer:
        BATCH_SIZE, THERMAL_WEIGHT, THERMAL_BATCH_MODE, NUM_ITERATIONS = 4, .1, "first", 10000
        def training_iteration(self, iteration, dataset):
            for k in range(4):
                view = self.train_sampler.get(dataset=dataset)["view"]
                self.renderer.render_image_training(view, False, None)
                if k == 0:
                    self.renderer.render_image_training(view, False, None, thermal=True)
    data, trainer = Data(), Trainer()
    trainer.renderer, trainer.train_sampler = Renderer(), Sampler()
    ids = spec["windows"][0]["global_train_indices"]
    names = archive["names"][ids]
    gt = torch.zeros((3,240,320), device="cpu")
    x = torch.arange(320, dtype=torch.float32, device="cpu").remainder(2).expand(3,240,320)
    images = [x.mul(g) for g in (.001,.002,.004,.008,.016,.032,.064)]
    data.rows = [SimpleNamespace(frame_idx=i, _rgb=SimpleNamespace(path=Path(n)), alpha=None, rgb=gt) for i,n in enumerate(names)]
    install(trainer, "HotPressMachine", 0, 0, spec, predictor, directory)
    for i in range(10000):
        trainer.training_iteration(i, data)
    trainer.audit_temporal_sampling()
    record = json.loads((directory/"sampling.json").read_bytes())
    assert record["weighted_draws"] == 18800 and record["update_history"][1]["total_variation"] == 0
    return {k: record[k] for k in ("native_training_iterations", "rgb_training_forwards", "ir_training_forwards",
                                   "observed_uniform_rgb", "weighted_draws", "draws_changed_from_native",
                                   "valid_labels", "features")}


def main():
    torch.set_num_threads(1)
    spec = json.loads((HERE.parent/"windows/HotPressMachine/prepare.json").read_bytes())
    source = json.loads((HERE/"features/HotPressMachine.json").read_bytes())
    assert (source["test_rgb_or_ir_images_read"], source["pretrained_predictions_read"]) == (0,0)
    assert source["points_sha256"] == spec["points_sha256"] and source["alignment_sha256"] == spec["cameras_sha256"]
    assert source["preparation_sha256"] == digest(HERE/"prepare.py") and source["array_sha256"] == digest(HERE/"features/HotPressMachine.npz")
    with np.load(HERE/"features/HotPressMachine.npz") as archive, tempfile.TemporaryDirectory() as tmp:
        for window in spec["windows"]:
            subset = window["global_train_indices"]
            assert len(set(subset)) == len(subset) and np.all(archive["edge_counts"][subset] > 0)
        results = {pred: run(pred, Path(tmp), spec, archive) for pred in ("rgb","joint")}
        edge = np.unpackbits(archive["packed_edges"][0]).reshape(240,320).astype(bool)
        rng = np.random.default_rng(14)
        pred, gt = rng.random((2,3,240,320)).astype("f4")
        mask = torch.from_numpy(edge)
        measured = native_gradient_target(torch.from_numpy(pred),torch.from_numpy(gt),mask,archive["edge_counts"][0]).item()
        raw = sum(np.abs(np.diff(pred,axis=k)-np.diff(gt,axis=k))[:, m].sum(dtype="f8") for k,m in
                  ((2,edge[:,1:]&edge[:,:-1]),(1,edge[1:]&edge[:-1])))
        expected = raw/archive["edge_counts"][0]
        assert abs(measured-expected) < 1e-6
    data = dict(protocol="CPU contract mock with synthetic RGB values and real train-only feature identities and masks; "
                "no model or neural training", sampling_sha256=digest(HERE/"sampling.py"), exact_gradient_error=abs(measured-expected),
                preflight=results)
    save(HERE/"sampling_preflight.json", data)
    files = ("SAMPLING_PROTOCOL.md", "sampling.py", "prepare.py", "preflight.py", "features/HotPressMachine.json",
             "features/HotPressMachine.npz", "sampling_preflight.json")
    save(HERE/"HotPressMachine_sampling_ready.json", dict(scene="HotPressMachine", status="ready", seed=0,
        predictors=["rgb","joint"], package_sha256={name:digest(HERE/name) for name in files},
        three_windows_training_preparation_sha256=digest(HERE.parent/"windows/HotPressMachine/prepare.json")))
    print(data)


if __name__ == "__main__":
    main()
