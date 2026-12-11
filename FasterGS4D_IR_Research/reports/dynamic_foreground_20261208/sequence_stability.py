"""Time-block win counts and multiplicity-adjusted paired intervals for the six-scene primary."""
import gzip
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SCENES = ("Bacon", "HotPressMachine", "Covers", "Heatingtable", "HairDryerDark", "PourHotWater")
BLOCK, REPLICATES = 32, 100_000


def compare(scene, native=False, native_baseline="dtg"):
    if native:
        folder=HERE/"results"/scene/"time_windows/seed0/base"
        metrics=json.loads((folder/"metrics.json").read_bytes())
        table=json.loads(gzip.decompress((folder/metrics["per_frame"]["file"]).read_bytes()))
        rows=[(r["index"],r["gradient_samples"],r["models"]["candidate"],r["models"][native_baseline]) for r in table]
    else:
        path = HERE / "transport" / ("variants/pour0" if scene == "PourHotWater" else "") / f"{scene}_bands_rows.json.gz"
        table=json.loads(gzip.decompress(path.read_bytes()))
        rows=[(r["i"],r["gradient_samples"],r["faster_ir"],r["dtg_base"]) for r in table]
    assert len(rows) > BLOCK and all(r[0] == i for i,r in enumerate(rows))
    sums = []
    for i in range(0,len(rows),BLOCK):
        group = rows[i:i+BLOCK]
        sums.append((len(group),sum(support for _,support,_,_ in group),
                     sum(candidate["psnr_db"]-baseline["psnr_db"] for _,_,candidate,baseline in group),
                     sum(baseline["gradient_sum_u8"]-candidate["gradient_sum_u8"] for _,_,candidate,baseline in group)))
    sums = np.asarray(sums)
    if (sums[:,1] <= 0).any():
        raise ValueError("A time block has no dark-edge support")
    rng = np.random.default_rng(20261208)
    dist = []
    for j in range(0,REPLICATES,4000):
        draw = rng.integers(0,len(sums),(min(4000,REPLICATES-j),len(sums)))
        total = sums[draw].sum(axis=1)
        dist.append(np.column_stack((total[:,2]/total[:,0], total[:,3]/(255*total[:,1]))))
    dist = np.concatenate(dist)
    tail = .05/(2*2*len(SCENES))
    intervals = np.quantile(dist,[tail,1-tail],axis=0).T
    positive = sums[:,2:] > 0
    return dict(frames=len(rows),blocks=len(sums),positive_psnr_blocks=int(positive[:,0].sum()),
                positive_edge_blocks=int(positive[:,1].sum()),positive_both_blocks=int(positive.all(axis=1).sum()),
                family95_psnr_gain=intervals[0].tolist(),family95_edge_reduction=intervals[1].tolist(),
                frame_psnr_wins=sum(candidate["psnr_db"]>baseline["psnr_db"] for _,_,candidate,baseline in rows))


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native",action="store_true")
    native=parser.parse_args().native
    result = dict(baseline="original DTG seed 0",candidate="Native three-window FasterGS4D+IR seed 0" if native else "FasterGS4D+IR with V2 seed 0",
        method="Bonferroni-adjusted paired percentile block bootstrap across 12 contrasts; positive is better for each metric",
        frame_block=BLOCK,replicates=REPLICATES,scenes={scene:compare(scene,native) for scene in SCENES})
    target=HERE/("native_sequence_stability.json" if native else "sequence_stability.json")
    target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8",newline="\n")
