"""Check seed depth on nearby training images that were not used to triangulate the seed."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

from seed_cloud import HERE, ROOT, camera, destination, digest, save_json


def measure(scene):
    data = ROOT/".runtime/dtg_cross_scene"/scene/"faster"
    rows = json.loads((data/"alignment.json").read_bytes())["train"]
    geom = ROOT/"reports/dtg_cross_scene/geometry"/scene
    hashes = json.loads((geom/"aligned_png_sha256.json").read_bytes())
    @lru_cache(maxsize=8)
    def rgb(i):
        name = rows[i]["rgb"]
        path = data/"rgb"/name
        assert digest(path) == hashes["rgb/"+name]
        return cv2.imread(str(path))[:,:,::-1].copy()
    with np.load(destination(scene)) as cloud:
        xyz = cloud["xyz"].copy()
        times = cloud["timestamp"].copy()
        colors = cloud["rgb"].astype(np.float32)
        changing = cloud["sigma_time"] < .04
    source = json.loads((HERE/scene/"cloud.json").read_bytes())
    assert digest(destination(scene)) == source["cloud_sha256"]
    factors = (.85, 1., 1.15)
    samples = {"same_side_lag4":[], "opposite_side_lag3":[]}
    for anchor in source["frames"]:
        i = anchor["index"]
        pick = np.isclose(times, rows[i]["timestamp"], atol=1e-7, rtol=0)
        assert int(pick.sum()) == anchor["seeds"]
        pos, ref = xyz[pick], colors[pick]
        center = np.asarray(rows[i]["c2w"])[:3,3]
        for label, lag in (("same_side_lag4",4), ("opposite_side_lag3",3)):
            for j in (i-lag,i+lag):
                if not 0 <= j < len(rows):
                    continue
                im = rgb(j)
                k, c = camera(rows[j])
                mask = np.ones(len(pos),dtype=bool)
                errors = []
                for scale in factors:
                    warped = center + (pos-center)*scale
                    cam = (warped-c[:3,3]) @ c[:3,:3]
                    proj = cam @ k.T
                    xy = (proj[:,:2]/np.maximum(proj[:,2:], 1e-4)).astype(np.float32)
                    mask &= (proj[:,2]>0) & (xy[:,0]>=2) & (xy[:,0]<im.shape[1]-2)
                    mask &= (xy[:,1]>=2) & (xy[:,1]<im.shape[0]-2)
                    prediction = cv2.remap(im,xy[:,None,:],None,cv2.INTER_LINEAR)[:,0].astype(np.float32)
                    errors.append(np.abs(prediction-ref).mean(axis=1))
                samples[label].append(np.column_stack([changing[pick],*errors])[mask])
    result = {}
    for label, parts in samples.items():
        stats = {}
        samples_array = np.concatenate(parts)
        for sub, sel in (("all", np.ones(len(samples_array),dtype=bool)),
                         ("shorter_lifetime", samples_array[:,0]>0), ("longer_lifetime", samples_array[:,0]==0)):
            values = samples_array[sel,1:]
            if len(values):
                stats[sub] = dict(point_view_pairs=len(values), per_channel_mean_abs_u8=values.mean(axis=0,dtype=np.float64).tolist(),
                                  per_point_channel_mae_median_u8=np.median(values,axis=0).tolist())
        result[label] = stats
    save_json(HERE/scene/"cloud_check.json",dict(scene=scene,train_only=True,check_source_sha256=digest(Path(__file__)),
              train_index_lags=[3,4], fit_index_lags=[1], depth_scale_order=factors,
              protocol="Each depth factor reuses exactly the same points, cameras and RGB samples (intersection of valid projections).",
              cloud_sha256=source["cloud_sha256"], controls=result))
    print(scene, {label:stats["all"] for label,stats in result.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene")
    measure(cli.parse_args().scene)
