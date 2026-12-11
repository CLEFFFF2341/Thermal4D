"""Render a native three-window FasterGS4D scene from its Gaussian bundle and a posed query."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import sys
import tempfile
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from deployment.generalization_faster import digest
from reports.dtg_cross_scene.faster import native_framework
from reports.dynamic_foreground_20261208.windows.windows import WINDOWS, global_time, local_time, routing


@contextmanager
def load_renderer(config, bundle):
    with tempfile.TemporaryDirectory() as folder, ZipFile(bundle) as z:
        spec=json.loads(z.read("model.json"))
        assert spec["format"]=="three_native_fastergs4d_time_experts_v1" and spec["windows"]==[list(w) for w in WINDOWS]
        assert len(spec["experts"])==3 and spec["routing"]=="raised_cosine"
        checkpoints=[]
        for i,expert in enumerate(spec["experts"]):
            if expert["file"]!=f"w{i}/final.pt":
                raise ValueError("Unexpected expert name")
            file=Path(folder)/f"w{i}.pt"
            with z.open(expert["file"]) as source, file.open("wb") as dst:
                shutil.copyfileobj(source,dst,1<<20)
            if digest(file)!=expert["sha256"]:
                raise ValueError("Gaussian checkpoint checksum mismatch")
            checkpoints.append(file)
        with native_framework(Path(config).resolve()) as (torch,framework,_,methods):
            from Cameras.Perspective import PerspectiveCamera
            from Cameras.utils import SharedCameraSettings
            from Datasets.utils import View
            models=[methods.get_model("FasterGS4D",checkpoint=str(file)).eval() for file in checkpoints]
            if any(m.num_iterations_trained!=10000 for m in models):
                raise ValueError("Incomplete time-window model")
            renderers=[methods.get_renderer("FasterGS4D",m) for m in models]
            dc=framework.config.DATASET
            settings=SharedCameraSettings(background_color=torch.tensor(dc.BACKGROUND_COLOR,dtype=torch.float32,
                device=framework.config.GLOBAL.DEFAULT_DEVICE),near_plane=dc.NEAR_PLANE,far_plane=dc.FAR_PLANE)
            @torch.inference_mode()
            def predict(row):
                c2w=np.asarray(row["c2w"],dtype=np.float64)
                if c2w.shape==(3,4):
                    c2w=np.vstack((c2w,[0.,0.,0.,1.]))
                t,f=float(row["timestamp"]),float(row["focal"])
                if (c2w.shape!=(4,4) or not np.isfinite(c2w).all() or not np.isfinite([t,f]).all() or f<=0
                        or not np.allclose(c2w[3],[0,0,0,1]) or np.linalg.det(c2w[:3,:3])<=0
                        or not np.allclose(c2w[:3,:3].T@c2w[:3,:3],np.eye(3),atol=1e-4)):
                    raise ValueError("Invalid camera, focal length or query time")
                camera=PerspectiveCamera(shared_settings=settings,width=320,height=240,focal_x=f,focal_y=f)
                u=global_time(t,*spec["training_time_domain"])
                view=View(camera=camera,camera_index=0,frame_idx=0,global_frame_idx=0,c2w=c2w,timestamp=t)
                result=None
                for expert,weight in routing(u):
                    view.timestamp=local_time(u,expert)
                    pred=renderers[expert].render_image_inference(view,to_chw=True)["rgb"]*weight
                    result=pred if result is None else result+pred
                return result.mul(255).add_(.5).clamp_(0,255).to(torch.uint8).permute(1,2,0).cpu().numpy()
            yield predict


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bundle",type=Path,required=True)
    cli.add_argument("--config",type=Path,required=True)
    cli.add_argument("--query",type=Path,required=True,help="JSON object with c2w, focal and timestamp")
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    with load_renderer(args.config,args.bundle) as predict:
        pixels=predict(json.loads(args.query.read_bytes()))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(pixels).save(args.output)
