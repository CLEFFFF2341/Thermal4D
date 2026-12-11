"""Pure RGB FasterGS4D with training-only same-camera optical-flow constraints."""
import hashlib
import json
from pathlib import Path
import random

import torch

import Framework
from Logging import Logger
from Methods.Base.utils import pre_training_callback, training_callback, post_training_callback
from Methods.FasterGS4D.Trainer import FasterGS4DTrainer
from Methods.FasterGS4DFlow.observations import flow_cache, geometry_loss


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@Framework.Configurable.configure(FLOW_CACHE="output/pourhotwater_training_flows",
                                  FLOW_START=1000, FLOW_STRIDE=4, FLOW_POINTS=8192, FLOW_WEIGHT=.008)
class FlowTrainer(FasterGS4DTrainer):
    @pre_training_callback(priority=35)
    def configure_flow(self, _, dataset):
        if self.model.motion_grid is None or self.THERMAL_WEIGHT != 0:
            raise ValueError("Flow supervision expects the RGB-only persistent Gaussian grid")
        root = Path(__file__).resolve().parents[3]
        folder = root/self.FLOW_CACHE
        receipt = json.loads((folder/"manifest.json").read_bytes())
        self.flow_file = folder/"flow.npy"
        views = dataset.data["train"]
        assert receipt["split"] == "train" and receipt["fixedpoint_scale"] == 32
        assert receipt["manifest_sha256"] == sha(dataset.dataset_path/"alignment.json")
        assert receipt["rgb_files"] == [v._rgb.path.name for v in views]
        assert all(receipt["rgb_sha256"][v._rgb.path.name] == sha(v._rgb.path) for v in views)
        assert receipt["flow_sha256"] == sha(self.flow_file)
        assert flow_cache(self.flow_file).shape == (len(views)-2,2,240,320,3)
        self.flow_order = list(range(2*(len(views)-2)))
        self.flow_seed = int(Framework.config.GLOBAL.RANDOM_SEED)
        random.Random(self.flow_seed).shuffle(self.flow_order)
        self.flow_stats = dict(attempts=0, updates=0, matched_centers=0, sum_penalty_pixels=0.,
                               flow_cache_sha256=receipt["flow_sha256"])
        Logger.log_info(f"flow supervision: {len(self.flow_order)} directed training RGB pairs, "
                        f"weight={self.FLOW_WEIGHT} every {self.FLOW_STRIDE} steps")

    # Densification/opacity callbacks run at priority >=90 and optimization at 80.
    # The model's regular RGB backward calls accumulate these gradients.
    @training_callback(priority=85, start_iteration="FLOW_START", iteration_stride="FLOW_STRIDE")
    def supervise_flow(self, iteration, dataset):
        step = (iteration-self.FLOW_START)//self.FLOW_STRIDE
        pair, sign = divmod(self.flow_order[step % len(self.flow_order)], 2)
        source, target = (pair+2,pair) if sign else (pair,pair+2)
        views = dataset.data["train"]
        g = self.model.gaussians
        packed = torch.from_numpy(flow_cache(self.flow_file)[pair, sign].copy()).to(g.spatial_means.device)
        with torch.enable_grad():
            loss, count = geometry_loss(self.model.motion_grid, g.spatial_means, g.opacities,
                                        views[source], views[target], packed, self.FLOW_POINTS,
                                        self.flow_seed + iteration)
            self.flow_stats["attempts"] += 1
            if loss is not None:
                (self.FLOW_WEIGHT * loss).backward()
                self.flow_stats["updates"] += 1
                self.flow_stats["matched_centers"] += count
                self.flow_stats["sum_penalty_pixels"] += float(loss.detach())

    @post_training_callback(priority=20)
    def save_flow_stats(self, *_):
        path = self.output_directory / "flow_supervision.json"
        path.write_text(json.dumps(self.flow_stats, indent=2)+"\n", encoding="utf8")
