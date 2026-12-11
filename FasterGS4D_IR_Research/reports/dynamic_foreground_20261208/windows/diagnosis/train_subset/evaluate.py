"""Check trained-view fitting with frozen native windows on 32 preselected temporal bins per camera."""
import gc
from io import BytesIO
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
from zipfile import ZipFile, ZipInfo

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
WINDOW = HERE.parents[1]
ROOT = WINDOW.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"deployment")]
from gaussian_cpu_geometry import load_model
from gaussian_cpu_render import project, _rgb_sh, blend, to_png_codes
from deployment.render_temporal_fusion import digest, read
from reports.pourhotwater_training_controls.verification import audit
from reports.pourhotwater_rgb_repair.compare import geometry_error


def checked(path, expected):
    assert digest(path) == expected, path
    return path


def image(blob):
    with Image.open(BytesIO(blob)) as im:
        return np.array(im.convert("RGB"))


def render(models, spec, query):
    lo, hi = spec["training_time_domain"]
    t = np.clip((query["timestamp"]-lo)/(hi-lo), 0., 1.)
    windows = spec["windows"]
    active = [i for i,(a,b) in enumerate(windows) if a <= t <= b]
    weights = [1.]
    if len(active) == 2:
        left, right = windows[active[1]][0], windows[active[0]][1]
        w = math.sin(.5*math.pi*(t-left)/(right-left))**2
        weights = [1-w,w]
    assert 1 <= len(active) <= 2
    result = np.zeros((240,320,3), dtype="f4")
    for k, weight in zip(active, weights, strict=True):
        a,b = windows[k]
        ids, params, pos = project(models[k], {**query, "timestamp": (t-a)/(b-a)})
        rgb, _ = blend(params,_rgb_sh(models[k],ids,pos),np.zeros(3,"f4"),240,320)
        result += weight*np.clip(rgb,0,1)
    return to_png_codes(result)


def summarize(rows):
    names = rows[0]["scores"].keys()
    groups = np.array([r["index"]//32 for r in rows])
    blocks = int(groups.max())+1
    assert len(set(groups)) == blocks
    draws = np.random.default_rng(20261114).integers(0, blocks, (2000,blocks))
    def sums(x):
        return np.bincount(groups, weights=x, minlength=blocks)[draws].sum(axis=1)
    table, samples = {}, {}
    for name in names:
        table[name], samples[name] = {}, {}
        for k, key, den in (("psnr_db","psnr_db",np.ones(len(rows))),
                            ("dark_edge_mae","gradient_sum_u8",255*np.array([r["gradient_samples"] for r in rows]))):
            v = np.array([r["scores"][name][key] for r in rows])
            table[name][k], samples[name][k] = float(v.sum()/den.sum()), sums(v)/sums(den)
    pairs = {}
    for seed in (0,1):
        for a,b in ((f"windows_s{seed}", f"faster_s{seed}"),(f"windows_s{seed}", "dtg_s0"),(f"faster_s{seed}", "dtg_s0")):
            pairs[a+"_minus_"+b] = {k: {"estimate": v-table[b][k], "paired_ci95": np.quantile(
                                    samples[a][k]-samples[b][k], [.025,.975]).tolist()} for k,v in table[a].items()}
    return {"metrics": table, "paired": pairs}


def main():
    geo = ROOT/"reports/dtg_cross_scene/geometry/Bacon"
    ready = read(geo/"ready.json")
    data = Path(ready["faster_dataset"])
    alignment = read(checked(data/"alignment.json", ready["alignment_sha256"]))
    hashes = read(checked(geo/"aligned_png_sha256.json",ready["aligned_png_sha256"]))
    train = alignment["train"]
    ids = {}
    for side in ("left","right"):
        indices = sorted((i for i,r in enumerate(train) if f"_{side}_" in r["rgb"].lower()),
                         key=lambda i:train[i]["timestamp"])
        for k,b in enumerate(np.array_split(indices,32)):
            ids[int(b[len(b)//2])] = (side,k)
    assert len(ids) == 64
    region = audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]
    targets, rows = {}, []
    for i in sorted(ids):
        gt, ir = [image(checked(data/b/train[i][b], hashes[b+"/"+train[i][b]]).read_bytes()) for b in ("rgb","thermal")]
        edge = region(gt.astype("f4")/255,ir.astype("f4")/255)["dark_thermal_structure"]
        mx,my = edge[:,1:]&edge[:,:-1],edge[1:]&edge[:-1]
        targets[i] = (gt,mx,my)
        rows.append(dict(index=i, camera=ids[i][0], temporal_bin=ids[i][1], rgb=train[i]["rgb"],
                         gradient_samples=3*int(mx.sum()+my.sum()),scores={}))
    receipts = {}
    def add(out,row,pred):
        gt,mx,my = targets[row["index"]]
        row["scores"][out] = geometry_error(gt,pred,mx,my)
    for name,sub in (("faster_s0","faster"),("dtg_s0","dtg"),("faster_s1","faster")):
        if sub == "dtg":
            item = read(ROOT/"reports/dtg_cross_scene/Bacon/dtg/render-base.json")
            trained = read(ROOT/"reports/dtg_cross_scene/Bacon/dtg/train.json")
            assert trained["files"] == item["model_files"] and item["alignment_sha256"] == ready["alignment_sha256"]
            assert item["points_sha256"] == ready["points_sha256"]
            path = ROOT/"artifacts/dtg_cross_scene/Bacon/dtg/base/train_rgb.zip"
            source = item["archives"]["train_rgb.zip"]
            checkpoint = trained["full_checkpoint_sha256"]
        elif name.endswith("s0"):
            item = read(ROOT/"reports/dtg_cross_scene/Bacon"/sub/"render_base.json")
            archive = item["predictions"]["train"]
            path, source = ROOT/archive["path"], archive["sha256"]
            assert item["cameras_sha256"] == ready["alignment_sha256"]
            checkpoint = item["checkpoint_sha256"]
        else:
            item = read(ROOT/"reports/dynamic_foreground_20261208/virtual/Bacon/native_s1/render_train.json")
            path, source = ROOT/item["archive"], item["sha256"]
            assert item["cameras_sha256"] == ready["alignment_sha256"]
            checkpoint = item["checkpoint_sha256"]
        receipts[name] = dict(archive_sha256=source, checkpoint_sha256=checkpoint)
        with ZipFile(checked(path,source)) as stored:
            for row in rows:
                add(name,row,image(stored.read(f"{row['index']:05d}.png")))
    for seed in (0,1):
        name = f"windows_s{seed}"
        rec = read(WINDOW/"Bacon"/f"seed{seed}"/"render_base.json")
        assert rec["cameras_sha256"] == ready["alignment_sha256"] and rec["points_sha256"] == ready["points_sha256"]
        cpu_check = []
        with tempfile.TemporaryDirectory() as tmp, ZipFile(checked(ROOT/rec["checkpoint_path"],rec["checkpoint_sha256"])) as packed:
            spec = json.loads(packed.read("model.json"))
            assert spec["windows"] == [[0.,.375],[.3125,.6875],[.625,1.]]
            models = []
            for j,e in enumerate(spec["experts"]):
                path = Path(tmp)/f"w{j}.pt"
                with packed.open(e["file"]) as source, path.open("wb") as dest:
                    shutil.copyfileobj(source,dest,1<<20)
                models.append(load_model(path,e["sha256"]))
            archive = rec["predictions"]["test"]
            with ZipFile(checked(ROOT/archive["path"], archive["sha256"])) as native:
                for i in (0,203,396,607):
                    test = render(models,spec,alignment["test"][i])
                    diff = np.abs(test.astype("i2")-image(native.read(f"{i:05d}.png")))
                    cpu_check.append(dict(index=i, mean_abs_code=float(diff.mean()), max_abs_code=int(diff.max())))
            assert all(r["mean_abs_code"] < .25 for r in cpu_check)
            dest_dir = ROOT/"artifacts/dynamic_foreground_20261208/windows/diagnosis/Bacon_train_subset"
            dest_dir.mkdir(parents=True,exist_ok=True)
            out = dest_dir/(name+".zip")
            with ZipFile(out,"w") as targets_zip:
                for row in rows:
                    i = row["index"]
                    pred = render(models,spec,train[i])
                    buf = BytesIO()
                    Image.fromarray(pred).save(buf,format="PNG")
                    targets_zip.writestr(ZipInfo(f"{i:05d}.png"),buf.getvalue())
                    add(name,row,pred)
            del models
            gc.collect()
        receipts[name] = dict(checkpoint_sha256=rec["checkpoint_sha256"], prediction_archive=out.relative_to(ROOT).as_posix(),
                              prediction_sha256=digest(out), frozen_native_cpu_agreement=cpu_check)
        print(name, "64 trained views rendered", flush=True)
    assert "torch" not in sys.modules
    output = dict(scene="Bacon", split="train", selection="Chronological training-camera groups. Split each physical "
                  "camera into 32 equal-count temporal bins and take index floor(len(bin)/2) within each.",
                  frames=64, native_training_views=len(train), independent_cpu_threads=1, torch_imported=False,
                  dtg_seeds=[0], faster_seeds=[0,1], windows_seeds=[0,1], input_receipts=receipts,
                  official_metric_sha256=digest(audit.METRIC_SOURCE), camera_sha256=ready["alignment_sha256"],
                  points_sha256=ready["points_sha256"], source_sha256=digest(__file__),
                  uncertainty="paired 2000 draws of 32-original-frame blocks on these 64 fixed training observations",
                  interpretation="Training reconstruction only. Not an independent held-out or new-scene result.",
                  all=summarize(rows), rows=rows)
    (HERE/"Bacon.json").write_bytes((json.dumps(output,indent=2)+"\n").encode())
    print(json.dumps(output["all"]))


if __name__ == "__main__":
    main()
