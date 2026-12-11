"""Export and use train-calibrated multiband fusion for a posed RGB query."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports/dynamic_foreground_20261208/transport"
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(SOURCE))
from bands import Bank, apply, moments, weights_for
from experiment import decode
from transport import Camera, Transport
import cv2
import numpy as np
from PIL import Image
from plyfile import PlyData


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")


def train_views(data):
    manifest=read(data/"alignment.json")
    if (manifest["width"],manifest["height"]) != (320,240):
        raise ValueError("This calibrated model requires 320 x 240 views")
    return manifest["train"]


def training_key(rows):
    raw=json.dumps([{k:r[k] for k in ("c2w","timestamp","focal","rgb")} for r in rows],
                   sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def metadata(data, checkpoint, rgb_root):
    rows=train_views(data)
    folder=rgb_root or data/"rgb"
    if len({r["rgb"] for r in rows}) != len(rows):
        raise ValueError("Duplicated training image")
    for r in rows:
        if Path(r["rgb"]).name != r["rgb"]:
            raise ValueError("Expected a basename in the aligned RGB manifest")
    return dict(version=1,checkpoint_sha256=digest(checkpoint),
          training_camera_sha256=training_key(rows),point_cloud_sha256=digest(data/"points3d.ply"),
          rgb_sha256={r["rgb"]:digest(folder/r["rgb"]) for r in rows},width=320,height=240)


def export(data, fit, checkpoint, target, rgb_root=None):
    info = metadata(data, checkpoint, rgb_root)
    write(target,dict(version=info["version"],fit_sha256=digest(fit),checkpoint_sha256=info["checkpoint_sha256"],
          training_camera_sha256=info["training_camera_sha256"],point_cloud_sha256=info["point_cloud_sha256"],
          rgb_sha256=info["rgb_sha256"],weights=read(fit)["weights"]["faster"]["ir"],
          width=info["width"],height=info["height"]))


class TemporalFusion(Bank):
    """Keep only the training RGB bank, sparse geometry and the fitted Faster coefficients in memory."""
    def __init__(self, model, data, rgb_root=None):
        self.metadata=read(model) if isinstance(model,(Path,str)) else model
        rows=train_views(data)
        if self.metadata["version"] != 1 or training_key(rows)!=self.metadata["training_camera_sha256"]:
            raise ValueError("Training cameras differ from the calibrated model")
        cloud_path=data/"points3d.ply"
        if digest(cloud_path)!=self.metadata["point_cloud_sha256"]:
            raise ValueError("The sparse cloud differs from the calibrated model")
        folder=rgb_root or data/"rgb"
        self.colors=[]
        for row in rows:
            if Path(row["rgb"]).name!=row["rgb"]:
                raise ValueError("Invalid training image basename")
            name=folder/row["rgb"]
            blob=name.read_bytes()
            if hashlib.sha256(blob).hexdigest()!=self.metadata["rgb_sha256"][row["rgb"]]:
                raise ValueError(f"Training RGB differs: {name}")
            rgb=cv2.imdecode(np.frombuffer(blob,dtype=np.uint8),cv2.IMREAD_COLOR)
            if rgb is None or rgb.shape!=(240,320,3):
                raise ValueError(f"Invalid training image: {name}")
            self.colors.append(cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB))
        self.cameras=[Camera.from_row(r) for r in rows]
        vertices=PlyData.read(cloud_path)["vertex"].data
        self.geom=Transport(self.cameras,self.colors,np.stack([vertices[k] for k in "xyz"],axis=-1))
        self.flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.flow.setFinestScale(0)

    def render(self, camera, native_rgb):
        if native_rgb.shape!=(240,320,3) or native_rgb.dtype!=np.uint8:
            raise ValueError("Expected a 320 x 240 native uint8 RGB prediction")
        common,gates,_,pose_conf=self.refs(camera)
        return apply(self.options(common,native_rgb),gates,{"ir":self.metadata["weights"]},
                     pose_conf,native_rgb)["ir"]


def fit_native(data, checkpoint, train_predictions, output, rgb_root=None, thermal_root=None):
    """Fit a single Faster model from its training predictions with no DTG input."""
    from calibration import region_fn
    started = perf_counter()
    info = metadata(data, checkpoint, rgb_root)
    bank = TemporalFusion(info, data, rgb_root)
    rows = train_views(data)
    mask_function = region_fn()
    rng = np.random.default_rng(20261208)
    bins = np.array_split(np.arange(len(rows)), min(96,len(rows)))
    indices = [int(group[rng.integers(len(group))]) for group in bins]
    totals = [None]*4
    hashes, records = {}, []
    with ZipFile(train_predictions) as archive:
        if sorted(archive.namelist()) != [f"{i:05d}.png" for i in range(len(rows))]:
            raise ValueError("Expected one native prediction per training view in official order")
        for i in indices:
            name = rows[i]["thermal"]
            if Path(name).name != name:
                raise ValueError("Invalid training thermal image basename")
            blob = ((thermal_root or data/"thermal")/name).read_bytes()
            hashes[name] = hashlib.sha256(blob).hexdigest()
            rgb = bank.colors[i]
            mask = mask_function(rgb.astype("f4")/255, decode(blob).astype("f4")/255)["dark_thermal_structure"]
            common, gates, refs, _ = bank.refs(bank.cameras[i])
            assert i not in refs
            yy = rng.integers(0, rgb.shape[0]-1, 1024)
            xx = rng.integers(0, rgb.shape[1]-1, 1024)
            fold = (i//32)%4
            native = decode(archive.read(f"{i:05d}.png"))
            terms = moments(bank.options(common,native),gates,rgb,mask,yy,xx)
            if totals[fold] is None:
                totals[fold] = terms
            else:
                for total, term in zip(totals[fold],terms,strict=True):
                    total += term
            records.append(dict(index=i,sources=[int(r) for r in refs]))
    weights, _ = weights_for({"faster":[v for v in totals if v is not None]})
    info.update(weights=weights["faster"]["ir"], calibration=dict(
        thermal_sha256=hashes, native_training_predictions_sha256=digest(train_predictions),
        queries=records, fit_seconds=perf_counter()-started))
    write(output,info)


def query_camera(row):
    pose=np.asarray(row["c2w"],dtype=np.float64)
    if pose.shape==(3,4):
        pose=np.vstack((pose,[0.,0.,0.,1.]))
    f,t=float(row["focal"]),float(row["timestamp"])
    if (pose.shape!=(4,4) or not np.isfinite(pose).all() or not np.allclose(pose[3],[0,0,0,1])
            or not np.isfinite([f,t]).all() or f<=0 or np.linalg.det(pose[:3,:3])<=0
            or not np.allclose(pose[:3,:3].T @ pose[:3,:3],np.eye(3),atol=1e-4)):
        raise ValueError("Invalid pinhole camera pose, focal length or time")
    return Camera(pose.astype("f4"),f,t)


@contextmanager
def native_renderer(config, checkpoint, expected):
    if digest(checkpoint)!=expected:
        raise ValueError("The native checkpoint differs from the fitted scene model")
    from reports.dtg_cross_scene.faster import native_framework
    with native_framework(config) as (torch, framework, _, methods):
        from Cameras.Perspective import PerspectiveCamera
        from Cameras.utils import SharedCameraSettings
        from Datasets.utils import View
        model=methods.get_model("FasterGS4D",checkpoint=str(checkpoint)).eval()
        renderer=methods.get_renderer("FasterGS4D",model)
        dc=framework.config.DATASET
        settings=SharedCameraSettings(background_color=torch.tensor(dc.BACKGROUND_COLOR,dtype=torch.float32,
                         device=framework.config.GLOBAL.DEFAULT_DEVICE),near_plane=dc.NEAR_PLANE,far_plane=dc.FAR_PLANE)
        @torch.inference_mode()
        def predict(row):
            camera=PerspectiveCamera(shared_settings=settings,width=320,height=240,
                                     focal_x=row["focal"],focal_y=row["focal"])
            pose=np.asarray(row["c2w"],dtype="f8")
            if pose.shape==(3,4):
                pose=np.vstack((pose,[0,0,0,1]))
            view=View(camera=camera,camera_index=0,frame_idx=0,global_frame_idx=0,c2w=pose,
                      timestamp=float(row["timestamp"]))
            pred=renderer.render_image_inference(view,to_chw=True)["rgb"]
            return pred.mul(255).add_(.5).clamp_(0,255).to(torch.uint8).permute(1,2,0).cpu().numpy()
        yield predict


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="action",required=True)
    make=commands.add_parser("export")
    make.add_argument("--fit",type=Path,required=True)
    make.add_argument("--checkpoint",type=Path,required=True)
    fit=commands.add_parser("fit")
    fit.add_argument("--checkpoint",type=Path,required=True)
    fit.add_argument("--native-train",type=Path,required=True,help="Ordered training predictions from the supplied Faster checkpoint")
    fit.add_argument("--thermal-root",type=Path,help="Training IR PNG directory (defaults to data/thermal)")
    use=commands.add_parser("render")
    use.add_argument("--model",type=Path,required=True)
    use.add_argument("--query",type=Path,required=True)
    sources=use.add_mutually_exclusive_group(required=True)
    sources.add_argument("--native-rgb",type=Path,help="Previously rendered RGB for the same camera and checkpoint")
    sources.add_argument("--checkpoint",type=Path)
    use.add_argument("--config",type=Path,help="Native Faster configuration used with --checkpoint")
    for c in (make,fit,use):
        c.add_argument("--data",type=Path,required=True,help="Directory containing alignment.json and points3d.ply")
        c.add_argument("--rgb-root",type=Path,help="Training PNG directory (defaults to data/rgb)")
        c.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output=args.output.resolve()
    if args.action=="fit":
        cv2.setNumThreads(1)
        fit_native(args.data,args.checkpoint,args.native_train,args.output,args.rgb_root,args.thermal_root)
        return
    if args.action=="export":
        export(args.data,args.fit,args.checkpoint,args.output,args.rgb_root)
        return
    row=read(args.query)
    camera=query_camera(row)
    predictor=TemporalFusion(args.model,args.data,args.rgb_root)
    if args.native_rgb:
        with Image.open(args.native_rgb) as im:
            native=np.asarray(im.convert("RGB")).copy()
    else:
        if not args.config:
            parser.error("--checkpoint requires --config")
        with native_renderer(args.config.resolve(),args.checkpoint.resolve(),predictor.metadata["checkpoint_sha256"]) as run:
            native=run(row)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(predictor.render(camera,native)).save(args.output)


if __name__=="__main__":
    main()
