"""Train-only motion and paired thermal support for native RGB supervision."""
import argparse
from functools import lru_cache
import hashlib
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from reports.dynamic_foreground_20261208.virtual.prepare import HERE, ROOT, SUITE, read, save, sha
from reports.dtg_pair_diagnosis.temporal_change import gt_alignment
from reports.pourhotwater_training_controls.verification import audit


def mask_path(scene):
    return ROOT / ".runtime/dynamic_foreground_20261208/foreground_loss" / f"{scene}.npz"


def prepare_masks(scene):
    started = time.perf_counter()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    geo = SUITE / "geometry" / scene
    ready = read(geo / "ready.json")
    data = Path(ready["faster_dataset"])
    hashes = read(geo / "aligned_png_sha256.json")
    assert sha(data / "alignment.json") == ready["alignment_sha256"]
    rows = read(data / "alignment.json")["train"]
    region = audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]
    @lru_cache(maxsize=12)
    def pic(key):
        raw = (data / key).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == hashes[key]
        return cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    tracks = {}
    for i,r in enumerate(rows):
        track = r["rgb"].rsplit("_rgb_",1)[0]
        tracks.setdefault(track,[]).append(i)
    archive = ROOT / "artifacts/dtg_cross_scene" / scene / "faster/base/train_rgb.zip"
    assert sha(archive) == read(SUITE / scene / "faster/render_base.json")["predictions"]["train"]["sha256"]
    sums = np.zeros((3,4), dtype=np.float64)
    masks = np.empty((len(rows),240,320),np.uint8)
    with ZipFile(archive) as z:
        for ids in tracks.values():
            ids.sort(key=lambda i: rows[i]["timestamp"])
            for j, i in enumerate(ids):
                target = pic("rgb/" + rows[i]["rgb"])
                neighbors = [k for k in (j-1,j+1) if 0 <= k < len(ids)]
                smooth = cv2.GaussianBlur(target.astype(np.float32), (5,5), 1.)
                aligned = [gt_alignment(target,pic("rgb/"+rows[ids[k]]["rgb"])) for k in neighbors]
                common = np.logical_and.reduce([p[1] for p in aligned])
                changes = np.mean([np.abs(smooth-p[0]).mean(axis=2) for p in aligned],axis=0)
                high = common & (changes > np.quantile(changes[common],.8))
                ir = pic("thermal/" + rows[i]["thermal"])
                hotedge = region(target[:,:,::-1].astype(np.float32)/255,
                                 ir[:,:,::-1].astype(np.float32)/255)["dark_thermal_structure"]
                masks[i] = high.astype(np.uint8) + 2*hotedge.astype(np.uint8)
                pred = cv2.imdecode(np.frombuffer(z.read(f"{i:05d}.png"),np.uint8),cv2.IMREAD_COLOR)
                err = np.abs(pred.astype(np.float32)-target)
                for k,mask in enumerate((np.ones_like(high), high, hotedge)):
                    vals = err[mask]
                    sums[k] += [vals.size, np.count_nonzero(vals), vals.sum(dtype=np.float64),
                                np.square(vals).sum(dtype=np.float64)]
    out = mask_path(scene)
    out.parent.mkdir(parents=True,exist_ok=True)
    # Pack as bits for a compact reproducible training input.
    np.savez_compressed(out, motion=np.packbits(masks & 1,axis=2), edge=np.packbits(masks >> 1,axis=2))
    save(HERE / scene / "motion_labels.json",dict(scene=scene,frames=len(rows),geometry_sha256=sha(geo/"ready.json"),
         training_prediction_sha256=sha(archive),mask_sha256=sha(out),metric_sha256=sha(audit.METRIC_SOURCE),
         code_sha256=sha(Path(__file__)),seconds=time.perf_counter()-started,heldout_images_read=0,
         columns=["area_fraction","active_l1_gradient_fraction","absolute_error_fraction","squared_error_fraction"],
         motion=(sums[1]/sums[0]).tolist(), thermal_edge=(sums[2]/sums[0]).tolist()))


def install(trainer, scene, torch):
    from Methods.Base.utils import pre_training_callback
    path = mask_path(scene)
    assert sha(path) == read(HERE/scene/"motion_labels.json")["mask_sha256"]
    with np.load(path) as packed:
        motion = torch.from_numpy(np.unpackbits(packed["motion"],axis=2)).cuda()
        edge = torch.from_numpy(np.unpackbits(packed["edge"],axis=2)).cuda()
    n = edge.flatten(1).sum(1).clamp_min(1).float()
    mx = motion.flatten(1).sum(1).clamp_min(1).float()

    @pre_training_callback(priority=29)
    def add_loss(self, iteration, dataset):
        sampler = self.train_sampler
        base_get = sampler.get
        selected = [None]
        def get(*args, **kwargs):
            sample = base_get(*args, **kwargs)
            selected[0] = sample["view"].frame_idx
            return sample
        sampler.get = get
        def weight_rgb(module, args, original):
            index = selected[0]
            rendered, target = args
            delta = rendered - target
            selected_sse = (delta.square() * motion[index]).sum() / (3 * mx[index])
            # Keep a global component in the RMS term to avoid favoring motion at the expense of still objects.
            rms = (.5 * delta.square().mean() + .5 * selected_sse + (2/255)**2).sqrt()
            ex = edge[index,:,:-1]*edge[index,:,1:]
            ey = edge[index,:-1,:]*edge[index,1:,:]
            gx = ((delta[:,:,1:]-delta[:,:,:-1]).abs() * ex).sum()
            gy = ((delta[:,1:,:]-delta[:,:-1,:]).abs() * ey).sum()
            grad = (gx + gy) / (6*n[index])
            return .70*original + .22*rms + .08*grad
        self.loss.register_forward_hook(weight_rgb)
    type(trainer).add_foreground_objective = add_loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene",nargs="+")
    for item in parser.parse_args().scene:
        prepare_masks(item)
