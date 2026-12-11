"""Isolate the 1.5M point-budget setting at the end of native 30k FasterGS4D+IR training."""
import argparse
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "deployment"))
from generalization_faster import ALIGNED, Run, digest, read, save
from run_center_mixture_split import launch, verify_terminal

SCENE = "PourHotWater"
ORIGINAL = Run(SCENE)


class CapacityControl(Run):
    def __init__(self, max_gaussians):
        super().__init__(SCENE)
        self.max_gaussians = max_gaussians
        self.label = f"{max_gaussians // 1000000}m"
        self.output = ROOT / "output/pourhotwater_diagnosis/capacity"
        self.report = HERE
        self.artifacts = ROOT / "artifacts/pourhotwater_diagnosis/capacity"
        if max_gaussians != 3000000:
            self.output = self.output / self.label
            self.report = self.report / self.label
            self.artifacts = self.artifacts / self.label
        self.config = self.report / f"ir_{self.label}.yaml"
        self.base = self.artifacts / "final.pt"

    def configure(self):
        import yaml
        if digest(ORIGINAL.config) != ORIGINAL.verify_stage("train")["config_sha256"]:
            raise ValueError("Original 30k IR configuration has changed")
        cfg = yaml.safe_load(ORIGINAL.config.read_bytes())
        assert cfg["TRAINING"]["MAX_GAUSSIANS"] == 1500000 and cfg["TRAINING"]["THERMAL_WEIGHT"] == .1
        cfg["TRAINING"].update(MAX_GAUSSIANS=self.max_gaussians, MODEL_NAME=f"PourHotWater_ir_cap{self.label}")
        self.report.mkdir(parents=True, exist_ok=True)
        if self.config.exists():
            if yaml.safe_load(self.config.read_bytes()) != cfg:
                raise ValueError("Stored control configuration differs from the experiment")
        else:
            self.config.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding="utf8")


def render(job):
    from contextlib import ExitStack
    sys.path.insert(0,str(HERE.parent/"fit"))
    from render import pin
    pin()
    with ExitStack() as stack:
        dll = Path(sys.prefix)/"Library/bin"
        stack.enter_context(os.add_dll_directory(str(dll)))
        os.environ["PATH"] = str(dll)+os.pathsep+os.environ["PATH"]
        os.chdir(ALIGNED)
        sys.path.insert(0,str(ALIGNED/"src"))
        import torch
        from torchvision.utils import save_image
        import Framework
        from Implementations import Datasets, Methods
        torch.set_num_threads(8)
        torch.set_num_interop_threads(4)
        Framework.Directories.OUTPUT_DIR=job.output/"faster_training"
        Framework.setup(config_path=job.config,require_custom_config=True)
        stack.callback(Framework.teardown)
        cfg=Framework.config
        ds=Datasets.get_dataset(cfg.GLOBAL.DATASET_TYPE,cfg.DATASET.PATH)
        train=job.verify_stage("train")
        assert digest(job.base)==train["checkpoint_sha256"]
        model=Methods.get_model(cfg.GLOBAL.METHOD_TYPE,checkpoint=str(job.base)).eval()
        renderer=Methods.get_renderer(cfg.GLOBAL.METHOD_TYPE,model)
        split_hashes={}
        with torch.no_grad():
            for subset in ("train","test"):
                views=getattr(ds,subset)()
                names=[row["rgb"] for row in job.split()[subset]]
                assert [v._rgb.path.name for v in views]==names
                dest=job.output/"native"/subset
                dest.mkdir(parents=True,exist_ok=True)
                frames={}
                for i,view in enumerate(views):
                    frame=renderer.render_image_inference(view,to_chw=True)["rgb"]
                    assert frame.is_cuda and frame.shape==(3,240,320) and torch.isfinite(frame).all()
                    p=dest/f"{i:05d}.png"
                    save_image(frame,p)
                    frames[p.name]=digest(p)
                split_hashes[subset]=frames
        job.record("native",checkpoint_sha256=train["checkpoint_sha256"],frames=split_hashes)


def score(job):
    sys.path.insert(0,str(HERE.parent))
    import stages
    from archive_generalization_faster import pack_predictions
    native=job.verify_stage("native")
    original=ORIGINAL.report.parent
    gt_hashes=read(original/"data/aligned_png_sha256.json")
    binding=read(original/"data/validation.json")
    assert binding["aligned_png_sha256"]==digest(original/"data/aligned_png_sha256.json")
    assert native["manifest_sha256"]==binding["alignment_sha256"]
    funcs=stages.reference_functions(stages.METRIC_SOURCE.read_bytes())
    records=[]
    summary={}
    folders={}
    for subset,rows in job.split().items():
        if subset not in ("train","test"):
            continue
        directory=job.output/"native"/subset
        frames=native["frames"][subset]
        folders[subset]=(directory,frames)
        values=[]
        for i,row in enumerate(rows):
            name=f"{i:05d}.png"
            pred=stages.image(directory/name,frames[name])
            rgb,thermal=[stages.image(job.data/key/row[key],gt_hashes[f"{key}/{row[key]}"]) for key in ("rgb","thermal")]
            mask=funcs["region_masks"](rgb,thermal)[stages.ROI]
            mx=mask[:,1:] & mask[:,:-1]
            my=mask[1:] & mask[:-1]
            psnr,error=stages.residual_scores(pred,rgb,mx,my)
            values.append(dict(view=name,camera=stages.side(row["rgb"]),psnr=psnr,error_sum=error,
                               gradient_samples=int(3*(mx.sum()+my.sum()))))
        summary[subset]={}
        for cam in ("all","left","right"):
            selection=[v for v in values if cam=="all" or v["camera"]==cam]
            summary[subset][cam]=dict(frames=len(selection),psnr=stages.mean([v["psnr"] for v in selection]),
                                      roi_gradient_mae=sum(v["error_sum"] for v in selection)/sum(v["gradient_samples"] for v in selection))
        records.extend(dict(split=subset,**v) for v in values)
    archive=job.artifacts/"native_rgb.zip"
    pack_predictions(archive,folders,set(native["frames"]["test"]))
    save(job.report/"per_view.json",records)
    job.record("score",summary=summary,archive=str(archive),archive_sha256=digest(archive),
               per_view_sha256=digest(job.report/"per_view.json"),checkpoint_sha256=native["checkpoint_sha256"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-gaussians", type=int, choices=(2000000,3000000), default=3000000)
    parser.add_argument("--stage",choices=("configure","train","native","score"))
    args=parser.parse_args()
    job=CapacityControl(args.max_gaussians)
    job.configure()
    if args.stage=="train":
        job.gpu(False)
        with job.base.open("rb+") as f:
            os.fsync(f.fileno())
    elif args.stage=="native":
        render(job)
    elif args.stage=="score":
        score(job)
    elif args.stage is None:
        os.environ.update(GENERALIZATION_GPU_AFFINITY_MASK="0x00ff0000",PYTHONUNBUFFERED="1",
                          PYTHONIOENCODING="utf-8",PYTHONFAULTHANDLER="1")
        for stage in ("train","native","score"):
            command=[sys.executable,"-B",str(Path(__file__).resolve()),
                     "--max-gaussians",str(args.max_gaussians),"--stage",stage]
            directory=job.report/"process"/stage
            if not (directory/"exit.json").exists():
                launch(command,directory,stage,SCENE)
            receipt=verify_terminal(directory/"exit.json",command,stage,SCENE)
            assert receipt["pid"]==job.verify_stage(stage)["pid"]
