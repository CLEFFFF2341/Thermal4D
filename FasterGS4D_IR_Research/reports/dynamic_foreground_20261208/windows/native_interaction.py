"""Measure whether time partitioning changes the marginal effect of IR on Bacon's RGB reconstruction."""
import gzip
import json
import numpy as np

from windows import HERE, bound, digest, read, save
from reports.dynamic_foreground_20261208.evaluation.evaluate import BLOCK, BOOT_SEED, DRAWS, EDGE, PSNR, summarize


def arm(method):
    path = HERE.parent / "results/Bacon" / method / "seed0/base/metrics.json"
    receipt = read(path)
    assert (receipt["scene"],receipt["method"],receipt["seed"]) == ("Bacon",method,0)
    stored = receipt["per_frame"]
    frames = json.loads(gzip.decompress(bound(path.parent/stored["file"],stored["sha256"]).read_bytes()))
    return frames,digest(path)


def run():
    single, single_hash = arm("faster_rgb_native")
    windows_rgb, rgb_hash = arm("time_windows_rgb")
    windows_ir, ir_hash = arm("time_windows")
    assert len(single)==len(windows_rgb)==len(windows_ir)==608
    full, split = [], []
    for no_ir, rgb, ir in zip(single, windows_rgb, windows_ir, strict=True):
        for key in ("index","camera","rgb","timestamp","gradient_samples"):
            assert no_ir[key] == rgb[key] == ir[key]
        for baseline in ("dtg","faster_ir"):
            assert no_ir["models"][baseline] == rgb["models"][baseline] == ir["models"][baseline]
        keys = dict(index=ir["index"],gradient_samples=ir["gradient_samples"])
        full.append(dict(**keys,models=dict(candidate=no_ir["models"]["faster_ir"],rgb=no_ir["models"]["candidate"])))
        split.append(dict(**keys,models=dict(candidate=ir["models"]["candidate"],rgb=rgb["models"]["candidate"])))
    single_delta=summarize(full)["candidate_minus"]["rgb"]
    split_delta=summarize(split)["candidate_minus"]["rgb"]
    groups=np.array([r["index"]//BLOCK for r in full])
    frame_counts=np.bincount(groups)
    draws=np.random.default_rng(BOOT_SEED).integers(0,len(frame_counts),size=(DRAWS,len(frame_counts)))
    contrasts={}
    for name,key in ((PSNR,PSNR),(EDGE,"gradient_sum_u8")):
        def difference(r):
            return r["models"]["candidate"][key]-r["models"]["rgb"][key]
        values=[difference(w)-difference(f) for w,f in zip(split,full,strict=True)]
        numerators=np.bincount(groups,weights=values)
        support=(frame_counts if name==PSNR else 255*np.bincount(groups,weights=[r["gradient_samples"] for r in full]))
        assert np.all(support>0)
        delta=float(numerators.sum()/support.sum())
        assert abs(delta-(split_delta[name]["difference"]-single_delta[name]["difference"]))<1e-12
        resamples=numerators[draws].sum(axis=1)/support[draws].sum(axis=1)
        contrasts[name]=dict(difference=delta,ci95=np.quantile(resamples,[.025,.975]).tolist())
    save(HERE/"Bacon_native_interaction.json",dict(scene="Bacon",seed=0,frames=len(single),
         comparison="Exploratory within-seed interaction: (windows IR - windows RGB) - (single IR - single RGB)",
         frame_block=BLOCK,bootstrap_replicates=DRAWS,single_ir_minus_rgb=single_delta,
         windows_ir_minus_rgb=split_delta,interaction=contrasts,
         metric_receipts=dict(single_rgb_with_bound_single_ir_control=single_hash,windows_rgb=rgb_hash,windows_ir=ir_hash)))


if __name__=="__main__":
    run()
