"""A registered DTG density-policy transplant on the original FasterGS4D+IR PourHotWater training."""
import argparse
import ast
import difflib
import hashlib
from importlib.abc import Loader, MetaPathFinder
from importlib.util import spec_from_file_location
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DIAG = ROOT / "reports/pourhotwater_diagnosis"
sys.path.insert(0, str(ROOT / "deployment"))
sys.path.insert(0, str(DIAG))
from generalization_faster import ALIGNED, Run, digest, read, save
from run_center_mixture_split import launch, verify_terminal
from capacity.control import render

SCENE = "PourHotWater"
BASE = Run(SCENE)
DTG = ROOT.parent / "DTG"
NATIVE = ALIGNED / "src/Methods/FasterGS4D"
SRC = {f"Methods.FasterGS4D.{s}":NATIVE/f"{s}.py" for s in ("Trainer", "Model")}
KERNEL = NATIVE / "FasterGS4DCudaBackend/FasterGS4DCudaBackend"
BACKEND = Path(sys.prefix) / "Lib/site-packages/FasterGS4DCudaBackend/_C.cp311-win_amd64.pyd"
RADIUS = 8.693916729869287  # Native DTG 30k checkpoint's spatial LR scale and splitting extent.


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one native source expression: {old}")
    return source.replace(old, new)


def edited_sources():
    sources = {k:p.read_text(encoding="utf8") for k,p in SRC.items()}
    model = "Methods.FasterGS4D.Model"
    code = sources[model]
    code = replace(code, "torch.zeros((2, self._spatial_means.shape[0])", "torch.zeros((5, self._spatial_means.shape[0])")
    code = replace(code, "math.log(self.percent_dense * self.training_cameras_extent)",
                   f"math.log(self.percent_dense * {RADIUS!r})")
    code = replace(code, "        self.prune(prune_mask)\n\n    def apply_morton_ordering",
                   "        self.prune(prune_mask)\n        self.dtg_event_counts = (n_new_gaussians_duplicate, n_new_gaussians_split // 2)\n\n    def apply_morton_ordering")
    sources[model] = code
    trainer = "Methods.FasterGS4D.Trainer"
    code = sources[trainer]
    code = replace(code, "import Framework", "import operator_density as dtg_density\nimport Framework")
    code = replace(code, "        self.requires_empty_cache = True",
                   "        torch.cuda.set_per_process_memory_fraction(.75, device=0)\n        self.requires_empty_cache = True")
    code = replace(code, "        threshold = self.DENSIFICATION_GRAD_THRESHOLD",
                   "        before = len(gaussians.spatial_means)\n        dtg_density.select_scores(gaussians, iteration)\n        threshold = self.DENSIFICATION_GRAD_THRESHOLD\n        info = gaussians.densification_info\n        self.dtg_candidates = int((info[1] >= threshold * info[0].clamp_min(1.0)).sum().item())")
    code = replace(code, "            if count > self.MAX_GAUSSIANS:",
                   "            dtg_density.count_control(self, iteration, before, count, gaussians.dtg_event_counts)\n            if count > self.MAX_GAUSSIANS:")
    code = replace(code, "        new_densification_info = None\n        if iteration < self.DENSIFICATION_END_ITERATION:\n            new_densification_info = torch.zeros_like(self.model.gaussians.densification_info)",
                   "        batch = dtg_density.make_batch(self.model.gaussians) if iteration < self.DENSIFICATION_END_ITERATION else None")
    code = replace(code, "update_densification_info=iteration < self.DENSIFICATION_END_ITERATION,",
                   "update_densification_info=False,")
    code = replace(code, "            loss = self.loss(image, rgb_gt) / self.BATCH_SIZE",
                   "            if batch is not None:\n                dtg_density.collect_signal(self, image, rgb_gt, batch, 0, check=iteration == 0)\n            loss = self.loss(image, rgb_gt) / self.BATCH_SIZE")
    code = replace(code, "            if self.THERMAL_WEIGHT > 0 and _ == 0:",
                   "            if self.THERMAL_WEIGHT > 0 and (_ == 0 or batch is not None):")
    old_thermal = """                if self.THERMAL_PROJECT:
                    grad, = torch.autograd.grad((thermal - target).square().mean(), self.model.gaussians.thermal_dc)
                    self.model.gaussians.thermal_dc.grad = grad
                else:
                    (self.THERMAL_WEIGHT * (thermal - target).abs().mean()).backward()"""
    # Finish normal RGB backward before creating the IR forward. The one first-view IR optimizer
    # update now shares its forward with the density observation; other IR views affect density only.
    new_thermal = ("                if batch is not None:\n"
                   "                    dtg_density.collect_signal(self, thermal, target, batch, 1, check=iteration == 0)\n"
                   "                if _ == 0:\n"
                   + "\n".join("    "+line for line in old_thermal.splitlines())
                   + "\n                del thermal, target, _info")
    code = replace(code, old_thermal, new_thermal)
    begin = code.index("            if new_densification_info is not None:")
    end = code.index("        # optimizer step", begin)
    code = code[:begin] + "\n        if batch is not None:\n            dtg_density.finish_batch(self.model.gaussians, batch, iteration+1)\n\n" + code[end:]
    sources[trainer] = code
    for name, code in sources.items():
        compile(code, str(SRC[name]), "exec")
    return sources


class RuntimeModules(Loader, MetaPathFinder):
    def __init__(self, sources):
        self.sources = sources
        self.loaded = []

    def find_spec(self, fullname, path=None, target=None):
        return spec_from_file_location(fullname, SRC[fullname], loader=self) if fullname in SRC else None

    def exec_module(self, module):
        name = module.__name__
        assert name not in self.loaded
        exec(compile(self.sources[name], str(SRC[name]), "exec"), vars(module))
        self.loaded.append(name)


def save_locked(path, record):
    if path.exists():
        assert read(path) == record, path
    else:
        save(path, record)


class DensityRun(Run):
    def __init__(self):
        super().__init__(SCENE)
        self.report = HERE
        self.output = ROOT / "output/pourhotwater_training_controls/density"
        self.artifacts = ROOT / "artifacts/pourhotwater_training_controls/density"
        self.config = HERE / "ir.yaml"
        self.base = self.artifacts / "final.pt"

    def configure(self):
        import yaml
        original = BASE.verify_stage("train")
        assert all(digest(p) == h for p,h in original["source_sha256"].items())
        cfg = yaml.safe_load(BASE.config.read_bytes())
        cfg["TRAINING"].update(DENSIFICATION_END_ITERATION=19900, OPACITY_RESET_INTERVAL=6000000)
        body = yaml.safe_dump(cfg, sort_keys=False)
        if self.config.exists():
            assert self.config.read_text(encoding="utf8") == body
        else:
            self.config.write_text(body, encoding="utf8")
        actual = read(BASE.report.parent/"dtg/protocol.json")
        success = read(BASE.report.parent/"dtg/train.json")
        assert success["protocol_sha256"] == digest(BASE.report.parent/"dtg/protocol.json")
        opt = actual["effective_config"]["OptimizationParams"]
        assert (opt["batch_size"],opt["densify_from_iter"],opt["densification_interval"],opt["densify_until_iter"],
                opt["enable_modality_densify"],opt["opacity_reset_interval"],opt["lambda_dssim"]) == (4,500,100,20000,True,6000000,0)
        assert [opt[k] for k in ("densify_grad_threshold_fine_init","densify_grad_threshold_after","opacity_threshold_fine_init","opacity_threshold_fine_after")] == [.0002,.0002,.005,.005]
        radio = read(HERE.parent/"lr/registration.json")
        assert radio["dtg_radius"] == RADIUS and radio["original_faster"]["training_cameras_extent"] != RADIUS
        sources = [DTG / p for p in ("train.py","scene/gaussian_model.py","gaussian_renderer/__init__.py","arguments/MeetingRoom/PourHotWater.py")]
        assert all(digest(p) == actual["source_sha256"][str(p)] for p in sources)
        evidence = sources + [DTG/"arguments/__init__.py", DTG/"submodules/diff-gaussian-rasterization/cuda_rasterizer/backward.cu",
            KERNEL / "rasterization/include/kernels_backward.cuh", KERNEL / "rasterization/src/rasterization_api.cu",
            KERNEL / "torch_bindings/rasterization.py", BACKEND, HERE/"operator_density.py", HERE/"probe.py",
            HERE.parent/"lr/registration.json", BASE.report/"train.json", BASE.report.parent/"dtg/protocol.json"]
        variant = edited_sources()
        diff = "".join(line for name,code in variant.items() for line in difflib.unified_diff(
            SRC[name].read_text(encoding="utf8").splitlines(True), code.splitlines(True),fromfile=name,tofile=name+".density"))
        if (HERE/"runtime.diff").exists():
            assert (HERE/"runtime.diff").read_text(encoding="utf8") == diff
        else:
            (HERE/"runtime.diff").write_text(diff,encoding="utf8")
        record = dict(scene=SCENE, manifest_sha256=digest(self.manifest), config_sha256=digest(self.config),
                      inputs_sha256={str(p):digest(p) for p in evidence}, dtg_extent=RADIUS,
                      effective_modules_sha256={k:hashlib.sha256(s.encode()).hexdigest() for k,s in variant.items()},
                      last_density_step=19900, batch_size=4, score_threshold=.0002, prune_opacity=.005,
                      dtg_shared_from=10000, preserved_point_budget=1500000)
        save_locked(HERE/"registration.json", record)

    def record(self, stage, **fields):
        if stage == "train":
            assert set(self.loader.loaded) == set(SRC)
            events = read(HERE/"events.json")
            assert [x["step"] for x in events] == list(range(600,20000,100))
            assert all(x["pruned_outside_split_parents"] >= 0 and x["after"] <= 1500000 for x in events)
            assert all(sum(x["sampled_rgb_visibility_last_batch"]) == x["before"] and x["rejected_by_budget"] >= 0 for x in events)
            assert sum(e["clones"] for e in events)>0 and sum(e["split_parents"] for e in events)>0
            fields.update(loaded_modules=self.loader.loaded, events_sha256=digest(HERE/"events.json"))
        super().record(stage, registration_sha256=digest(HERE/"registration.json"), **fields)

    def train(self):
        self.loader = RuntimeModules(edited_sources())
        assert not (set(sys.modules) & set(SRC))
        import operator_density
        native_count = operator_density.count_control
        def write_event(trainer, step, before, after, children):
            native_count(trainer, step, before, after, children)
            save(HERE/"events.json",trainer.density_events)
        operator_density.count_control = write_event
        sys.meta_path.insert(0, self.loader)
        try:
            self.gpu(False)
        finally:
            sys.meta_path.remove(self.loader)
            operator_density.count_control = native_count


def score(job):
    sys.path.insert(0, str(DIAG/"temporal_split"))
    from assess import evaluate, temporal_support
    from archive_generalization_faster import pack_predictions
    native = job.verify_stage("native")
    rows, table = evaluate(job, original=False)
    reference = read(DIAG/"temporal_split/baseline.json")
    assert reference["manifest_sha256"] == native["manifest_sha256"]
    comparisons = {s:{c:{k:row[k]-reference["summary"][s][c][k] for k in ("psnr","gradient_mae")}
                         for c,row in cams.items()} for s,cams in table.items()}
    save(HERE/"per_view.json", rows)
    groups = {s:(job.output/"native"/s, native["frames"][s]) for s in ("train","test")}
    archive = job.artifacts / "native_rgb.zip"
    pack_predictions(archive, groups, {f"{i:05d}.png" for i in range(808)})
    job.record("score", summary=table, candidate_minus_original=comparisons, support=temporal_support(job),
               per_view_sha256=digest(HERE/"per_view.json"), checkpoint_sha256=native["checkpoint_sha256"],
               archive=str(archive), archive_sha256=digest(archive))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--stage",choices=("configure","probe","train","native","score"))
    group.add_argument("--probe-only",action="store_true")
    args=parser.parse_args()
    stage=args.stage
    job=DensityRun()
    job.configure()
    if stage is None:
        os.environ.update(GENERALIZATION_GPU_AFFINITY_MASK="0x00ff0000", PYTHONUNBUFFERED="1",
                          PYTHONIOENCODING="utf-8", PYTHONFAULTHANDLER="1")
        for substage in (("probe",) if args.probe_only else ("probe","train","native","score")):
            cmd=[sys.executable,"-B",str(Path(__file__).resolve()),"--stage",substage]
            dest=HERE/"process"/substage
            if not (dest/"exit.json").exists():
                launch(cmd,dest,substage,SCENE)
            assert verify_terminal(dest/"exit.json",cmd,substage,SCENE)["pid"] == job.verify_stage(substage)["pid"]
    elif stage=="probe":
        from probe import gpu_check
        job.record("probe", **gpu_check())
    elif stage=="train":
        job.verify_stage("probe")
        job.train()
    elif stage=="native":
        render(job)
    elif stage=="score":
        score(job)
