"""Fit a compact radiance/motion cache, then render without training images and score separately."""
import argparse
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

from field import (HERE, ROOT, Camera, basis, choose, coefficients, cv2, design, fit_flow,
                   interp_camera, np, pose_distance, radiance)
from plyfile import PlyData
from scipy.optimize import lsq_linear
from reports.pourhotwater_training_controls.verification import audit
from reports.dynamic_foreground_20261208.evaluation.evaluate import summarize
sys.path.insert(0,str(HERE.parent / "transport"))
from reports.dynamic_foreground_20261208.transport.experiment import ART, SUITE, decode, read, read_manifest, sha
from reports.dynamic_foreground_20261208.virtual.prepare import save

ASSETS = ROOT / "artifacts/dynamic_foreground_20261208/field"
WORK = ROOT / ".runtime/dynamic_foreground_20261208/field"
FAMILIES = ("faster","dtg")
ARMS = ("field","faster_rgb","faster_ir","dtg_rgb","dtg_ir")


def stage_archives(stack,scene,split):
    archives = {}
    expected = read(SUITE / scene / "comparison.json")["prediction_sha256"]
    for family in FAMILIES:
        path = ART / scene / family / "base" / (split+"_rgb.zip")
        assert sha(path) == expected[str(path.relative_to(ROOT))]
        archives[family] = stack.enter_context(ZipFile(path))
    return archives


def fit(scene):
    started = time.perf_counter()
    data,manifest,ready = read_manifest(scene)
    rows = manifest["train"]
    signatures = read(SUITE / "geometry" / scene / "aligned_png_sha256.json")
    def load(key):
        assert sha(data / key) == signatures[key]
        return decode((data / key).read_bytes())
    images = [load("rgb/"+r["rgb"]) for r in rows]
    initial_bytes = sum((data/"rgb"/r["rgb"]).stat().st_size for r in rows)
    paths = {}
    for i,row in enumerate(rows):
        paths.setdefault(row["rgb"].rsplit("_rgb_",1)[0],[]).append(i)
    tracks = [sorted(ids,key=lambda i:rows[i]["timestamp"]) for ids in paths.values()]
    coefs = np.stack([coefficients(im) for im in images])
    # The last node in each track has no outgoing interval.
    flow = np.zeros((len(rows),2,60,80,2),"i2")
    for ids in tracks:
        for a,b in zip(ids,ids[1:]):
            flow[a] = fit_flow(images[a],images[b])
    points = PlyData.read(data/"points3d.ply")["vertex"].data
    xyz = np.stack([points[k] for k in "xyz"],axis=1)
    subset = np.linspace(0,len(xyz)-1,min(1024,len(xyz)),dtype=int)
    cloud = xyz[subset].astype("f4")
    cams = [Camera.from_row(r) for r in rows]
    model = ASSETS / scene / "radiance.npz"
    model.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(model,coefs=coefs,flow=flow,cloud=cloud,pose=np.stack([c.pose for c in cams]),
                        t=np.array([c.t for c in cams]),f=np.array([c.focal for c in cams]),
                        track_index=np.array([next(k for k,ids in enumerate(tracks) if i in ids) for i in range(len(rows))]))
    region = audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]
    grams = {f+"_"+mode:np.zeros((7,7),"f8") for f in FAMILIES for mode in ("rgb","ir")}
    checks = []
    with ExitStack() as stack:
        archives = stage_archives(stack,scene,"train")
        for ids in tracks:
            for j in np.linspace(1,len(ids)-2,min(40,len(ids)-2),dtype=int):
                a,i,b = ids[j-1:j+2]
                phase = (cams[i].t-cams[a].t)/(cams[b].t-cams[a].t)
                query,confidence = radiance(coefs[a],coefs[b],fit_flow(images[a],images[b]),phase)
                ir = load("thermal/"+rows[i]["thermal"])
                mask = region(images[i].astype("f4")/255,ir.astype("f4")/255)["dark_thermal_structure"]
                d = pose_distance(cloud,cams[i],interp_camera(cams[a],cams[b],phase))
                checks.append(dict(target=i,source=[a,b],distance_px=d))
                for family,z in archives.items():
                    native = decode(z.read(f"{i:05d}.png")).astype("f4")
                    A = design(native,query,confidence)
                    complete = np.concatenate((A,(images[i]-native)[...,None]),axis=-1)
                    for dx,dy in ((0,0),(1,0),(0,1)):
                        # A fixed sparse grid has enough samples for six global coefficients.
                        base = complete[::4,::4]
                        m = mask[::4,::4]
                        if dx or dy:
                            base = complete[dy::4,dx::4]-base
                            m = mask[dy::4,dx::4] & m
                        w = 1.0 if not (dx or dy) else .5
                        g = base.reshape(-1,7).astype("f8")
                        gm = base[m].reshape(-1,7).astype("f8")
                        normal = w*g.T @ g
                        grams[family+"_rgb"] += normal
                        grams[family+"_ir"] += normal + 4*w*gm.T @ gm
    learned = {}
    for key,G in grams.items():
        M = G[:6,:6]+np.eye(6)*max(np.trace(G[:6,:6])*1e-6,1)
        L = np.linalg.cholesky(M)
        solved = lsq_linear(L.T,np.linalg.solve(L,G[:6,6]),bounds=(0,1),tol=1e-10)
        assert solved.success
        learned[key] = solved.x.tolist()
    fit_record = dict(scene=scene,points_sha256=ready["points_sha256"],cameras_sha256=ready["alignment_sha256"],
                      source_training_png_bytes=initial_bytes,field_bytes=model.stat().st_size,
                      field_sha256=sha(model),weights=learned,fit_checks=checks,heldout_pixels_opened=0,
                      fit_seconds=time.perf_counter()-started,source_sha256=[sha(HERE/n) for n in ("experiment.py","field.py")])
    save(HERE / scene / "fit.json",fit_record)
    print(scene,"fitted",model.stat().st_size,flush=True)


def render(scene):
    started = time.perf_counter()
    fit_info = read(HERE / scene / "fit.json")
    path = ASSETS / scene / "radiance.npz"
    assert sha(path) == fit_info["field_sha256"]
    # Query poses only. The renderer needs no train images, train-view predictions or online flow.
    data = Path(read(SUITE/"geometry"/scene/"ready.json")["faster_dataset"])
    assert sha(data/"alignment.json") == fit_info["cameras_sha256"]
    targets = [Camera.from_row(r) for r in read(data/"alignment.json")["test"]]
    with np.load(path) as packed:
        colors,flows,cloud = (packed[k] for k in ("coefs","flow","cloud"))
        cameras = [Camera(p,f,t) for p,f,t in zip(packed["pose"],packed["f"],packed["t"])]
        track = packed["track_index"]
        tracks = [np.flatnonzero(track == k) for k in np.unique(track)]
    out = WORK/scene
    out.mkdir(parents=True,exist_ok=True)
    predictions={k:np.lib.format.open_memmap(out/(k+".npy"),mode="w+",dtype="u1",shape=(len(targets),240,320,3)) for k in ARMS}
    gates = []
    with ExitStack() as stack:
        archives = stage_archives(stack,scene,"test")
        for i,cam in enumerate(targets):
            dist,a,b,fraction = choose(tracks,cameras,cam,cloud)
            if a==b:
                value=np.zeros((240,320,3),"f4")
                confidence=np.zeros((240,320),"f4")
            else:
                assert min(abs(cameras[a].t-cam.t),abs(cameras[b].t-cam.t))>1e-9
                value,confidence=radiance(colors[a],colors[b],flows[a],fraction)
            gate = max(0.,1.-(dist/12.)**2)**2
            gates.append(gate)
            predictions["field"][i]=np.rint(value).clip(0,255).astype("u1")
            for fam,z in archives.items():
                nat=decode(z.read(f"{i:05d}.png")).astype("f4")
                matrix=design(nat,value,confidence)
                for mode in ("rgb","ir"):
                    key=fam+"_"+mode
                    proposed=nat+gate*(matrix @ np.asarray(fit_info["weights"][key],dtype="f4"))
                    predictions[key][i]=np.rint(proposed).clip(0,255).astype("u1")
    for p in predictions.values():
        p.flush()
    save(HERE/scene/"render.json",dict(frames=len(targets),field_sha256=sha(path),raw_training_images_opened=0,
         online_flow_evaluations=0,gates_p0_p50_p100=np.percentile(gates,[0,50,100]).tolist(),
         inference_seconds_all_five_arms=time.perf_counter()-started,
         predictions={k:sha(out/(k+".npy")) for k in ARMS}))
    print(scene,"rendered",flush=True)


def score(scene):
    from reports.pourhotwater_rgb_repair.compare import geometry_error
    data,manifest,_ = read_manifest(scene)
    recorded=read(HERE/scene/"render.json")
    out=WORK/scene
    region=audit.reference_functions(audit.METRIC_SOURCE.read_bytes())["region_masks"]
    with gzip.open(SUITE/scene/"rows.json.gz","rt") as stream:
        original=json.load(stream)["test"]
    arrays={}
    for k in ARMS:
        p=out/(k+".npy")
        assert sha(p)==recorded["predictions"][k]
        arrays[k]=np.load(p,mmap_mode="r")
    rows=[]
    for i,r in enumerate(manifest["test"]):
        gt,thermal=[decode((data/band/r[band]).read_bytes()) for band in ("rgb","thermal")]
        mask=region(gt.astype("f4")/255,thermal.astype("f4")/255)["dark_thermal_structure"]
        mx,my=mask[:,1:]&mask[:,:-1],mask[1:]&mask[:-1]
        count=3*int(mx.sum()+my.sum())
        gtrow=original[i]
        assert gtrow["gradient_samples"]==count and gtrow["rgb"]==r["rgb"]
        scores={k:geometry_error(gt,arr[i],mx,my) for k,arr in arrays.items()}
        scores.update({k:gtrow[k] for k in ("faster_base","dtg_base","dtg_refined")})
        rows.append(dict(index=i,gradient_samples=count,models={"candidate":scores.pop("faster_ir"),**scores}))
    record=summarize(rows)
    packed=gzip.compress(json.dumps(rows,separators=(",",":")).encode(),mtime=0)
    (HERE/scene/"rows.json.gz").write_bytes(packed)
    save(HERE/scene/"metrics.json",record)
    print(scene,record["models"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scenes",nargs="+")
    p.add_argument("--stage",choices=["fit","render","score","all"],default="all")
    args=p.parse_args()
    for scene_name in args.scenes:
        for func in (fit,render,score):
            if args.stage in ("all",func.__name__):
                func(scene_name)
