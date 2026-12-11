"""Paired same-camera neighbouring pose/time interventions and a fixed-checkpoint trajectory."""
from argparse import ArgumentParser
import copy
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "deployment"))
from generalization_faster import ALIGNED, Run, digest, read
from run_center_mixture_split import launch, verify_terminal

DTG = ROOT.parent / "DTG"
JOB = Run("PourHotWater")
OUT = ROOT / "output/pourhotwater_diagnosis/fit/probe"
TARGETS = tuple(i for start in range(0, 800, 32) for i in (start+15, start+16)) + (803,804)


def codes(image):
    import torch
    assert image.is_cuda and image.shape == (3,240,320) and torch.isfinite(image).all()
    return image.detach().mul(255).add_(.5).clamp_(0,255).permute(1,2,0).to(torch.uint8).cpu().numpy()


def save_codes(path, arr):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        Image.fromarray(arr).save(f, format="PNG")
        f.flush()
        os.fsync(f.fileno())


def sample(arm, training, held, time_field, forward, training_forward=None):
    import json
    import numpy as np
    from PIL import Image
    official = (JOB.output / "dtg/test/ours_30000/test_rgb/renders" if arm=="dtg"
                else Path(JOB.verify_stage("refined_native")["pred_root"]))
    fitted = (ROOT/"output/pourhotwater_diagnosis/fit/dtg/train/ours_30000/train_rgb/renders" if arm=="dtg"
              else ROOT/"output/pourhotwater_diagnosis/fit/faster_refined")
    data = JOB.split()
    comparison = []
    fidelity = []
    def check_replay(arr, path, label, index):
        with Image.open(path) as image:
            delta = np.abs(arr.astype(np.int16)-np.asarray(image))
        stats = dict(label=label, index=index, mean_codes=float(delta.mean()), max_codes=int(delta.max()),
                     over_two_fraction=float((delta>2).mean()), changed_channels=int(np.count_nonzero(delta)))
        fidelity.append(stats)
        if stats["mean_codes"]>.25 or stats["over_two_fraction"]>.001:
            raise ValueError(f"Native replay exceeded the registered renderer tolerance: {stats}")
    for t in TARGETS:
        target_view = held[t]
        directory = OUT / arm / f"{t:05d}"
        output = forward(target_view)
        nominal = codes(output)
        save_codes(directory / "C_t__t.png", nominal)
        check_replay(nominal,official/f"{t:05d}.png","held",t)
        if training_forward is not None:
            raw = training_forward(target_view)
            difference = (raw.clamp(0,1)-output).abs()
            comparison.append(dict(index=t, min_train=float(raw.min()),max_train=float(raw.max()),
                                   changed_by_clamp=float(((raw<0)|(raw>1)).float().mean()),
                                   max_abs_clamped=float(difference.max()),mean_abs_clamped=float(difference.mean())))
            save_codes(directory/"train_api.png", codes(raw))
        for sign,j in (("minus",t-1),("plus",t+1)):
            neighbor = training[j]
            assert ("_left_" in data["train"][j]["rgb"]) == ("_left_" in data["test"][t]["rgb"])
            for item,pose,clock in (("C_t__j",target_view,neighbor),("C_j__t",neighbor,target_view),("C_j__j",neighbor,neighbor)):
                view = copy.copy(pose)
                setattr(view, time_field, getattr(clock,time_field))
                arr = codes(forward(view))
                save_codes(directory/f"{item}_{sign}.png",arr)
                if item=="C_j__j":
                    check_replay(arr,fitted/f"{j:05d}.png","train",j)
    if comparison:
        (HERE/"probe_forward_parity.json").write_text(json.dumps(comparison,indent=2)+"\n",encoding="utf8")
    (HERE/f"probe_replay_{arm}.json").write_text(json.dumps(fidelity,indent=2)+"\n",encoding="utf8")


def dtg():
    import torch
    from arguments import ModelParams, OptimizationParams, PipelineParams, ModelHiddenParams, get_combined_args
    from gaussian_renderer import GaussianModel, render
    from scene import Scene
    from utils.general_utils import safe_state
    from utils.params_utils import merge_hparams
    from utils.python_config import load_python_config
    cfg = read(JOB.report.parent/"dtg/protocol.json")["native_args"]["render"]
    sys.argv = ["render.py", *cfg[1:]]
    parser = ArgumentParser()
    model,op,pipeline,hidden = ModelParams(parser,sentinel=True),OptimizationParams(parser),PipelineParams(parser),ModelHiddenParams(parser)
    parser.add_argument("--iteration",type=int,default=-1)
    for flag in ("--skip_train","--skip_test","--quiet","--skip_video"):
        parser.add_argument(flag,action="store_true")
    parser.add_argument("--configs",type=str)
    args = get_combined_args(parser)
    args = merge_hparams(args,load_python_config(args.configs))
    safe_state(args.quiet)
    dataset, hyper, opt, pipe = model.extract(args), hidden.extract(args), op.extract(args), pipeline.extract(args)
    bg = torch.tensor(([1.,1.,1.] if dataset.white_background else [0.,0.,0.]),device="cuda")
    with torch.no_grad():
        gaussians=GaussianModel(dataset.sh_degree, hyper)
        s=Scene(dataset,gaussians,load_iteration=30000,shuffle=False,duration=hyper.total_num_frames,loader=dataset.loader,opt=opt)
        def forward(v):
            return render(v,gaussians,pipe,bg,iter=30000,num_down_emb_c=hyper.min_embeddings,
                          num_down_emb_f=hyper.min_embeddings,modality_stage="D")["render_rgb"]
        train, test = s.getTrainCameras(), s.getTestCameras()
        for split,views in (("train",train),("test",test)):
            assert len(views)==808
            rows=JOB.split()[split]
            for idx,v in enumerate(views):
                assert v.frame_no==idx and abs(float(v.time)-rows[idx]["timestamp"]) < 1e-7
                assert Path(v.image_name).stem == Path(rows[idx]["rgb"]).stem
        sample("dtg", train,test,"time",forward)


def faster():
    import gc
    import json
    dll = Path(sys.prefix)/"Library/bin"
    handle = os.add_dll_directory(str(dll))
    os.environ["PATH"] = str(dll)+os.pathsep+os.environ["PATH"]
    os.chdir(ALIGNED)
    sys.path.insert(0,str(ALIGNED/"src"))
    import torch
    import Framework
    from Implementations import Datasets,Methods
    torch.set_num_threads(8)
    torch.set_num_interop_threads(4)
    Framework.Directories.OUTPUT_DIR=OUT/"framework"
    Framework.setup(config_path=JOB.config,require_custom_config=True)
    cfg=Framework.config
    dataset=Datasets.get_dataset(cfg.GLOBAL.DATASET_TYPE,cfg.DATASET.PATH)
    train,test=dataset.data["train"],dataset.data["test"]
    for key,views in (("train",train),("test",test)):
        assert [v._rgb.path.name for v in views]==[r["rgb"] for r in JOB.split()[key]]
    native=JOB.verify_stage("refined_native")
    assert digest(JOB.final)==native["checkpoint_sha256"]
    trainer=JOB.verify_stage("train")
    original=Path(trainer["source_model"])
    assert digest(original)==trainer["checkpoint_sha256"]
    archive = {"fit_source_sha256":digest(HERE/"per_view.json"),
               "gpu":torch.cuda.get_device_name(0),"faster_training_config_sha256":digest(JOB.config),
               "checkpoints_sha256":{}}
    with torch.no_grad():
        for name,weight in (("10000",original.parent/"0010000.pt"),("20000",original.parent/"0020000.pt"),("refined",JOB.final)):
            archive["checkpoints_sha256"][name]=digest(weight)
            model=Methods.get_model(cfg.GLOBAL.METHOD_TYPE,checkpoint=str(weight)).eval()
            if name != "refined":
                assert model.num_iterations_trained == int(name)
            renderer=Methods.get_renderer(cfg.GLOBAL.METHOD_TYPE,model)
            def forward(v):
                return renderer.render_image_inference(v,to_chw=True)["rgb"]
            if name=="refined":
                def training_forward(v):
                    assert torch.count_nonzero(v.camera.background_color).item()==0
                    black=torch.zeros_like(v.camera.background_color)
                    return renderer.render_image_training(v,update_densification_info=False,bg_color=black)[0]
                sample("faster_refined",train,test,"timestamp",forward,training_forward)
            else:
                for split,views in (("train",train),("test",test)):
                    for i in TARGETS:
                        save_codes(OUT/"trajectory"/name/split/f"{i:05d}.png",codes(forward(views[i])))
            del renderer,model
            gc.collect()
            torch.cuda.empty_cache()
    (HERE/"probe_provenance.json").write_text(json.dumps(archive,indent=2)+"\n",encoding="utf8")
    Framework.teardown()
    handle.close()


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--worker",choices=("dtg","faster"))
    args=parser.parse_args()
    if args.worker == "dtg":
        dtg()
    elif args.worker == "faster":
        faster()
    else:
        from render import pin
        pin()
        os.environ.update(PYTHONIOENCODING="utf8",PYTHONFAULTHANDLER="1",PYTHONDONTWRITEBYTECODE="1",PYTHONUNBUFFERED="1")
        for arm in ("dtg","faster"):
            worker=[str(Path(__file__).resolve()),"--worker",arm]
            args=([sys.executable,"-B",str(DTG/"deployment/run.py"),*worker] if arm=="dtg"
                  else [sys.executable,"-B",*worker])
            path=HERE/"probe_process"/arm
            if not (path/"exit.json").exists():
                launch(args,path,arm,JOB.scene)
            verify_terminal(path/"exit.json",args,arm,JOB.scene)
