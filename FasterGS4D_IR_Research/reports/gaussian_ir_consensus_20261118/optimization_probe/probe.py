"""One preregistered optimization-view diagnostic of original val_ir_s0."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/"deployment"))
import fit_gaussian_ir_consensus as fit
from evaluate_temporal_anchor_filter import reference_functions, METRIC_SOURCE
from gaussian_cpu_adjoint import backproject
import numpy as np
from scipy.stats import rankdata


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def correlations(weights, masks):
    result = {}
    for region, mask in masks.items():
        ranks = {k:rankdata(w[mask], method="average") for k,w in weights.items()}
        centered = {k:r-r.mean() for k,r in ranks.items()}
        pairs = {}
        for left,right in (("candidate","wrongtime"),("candidate","rgb_only"),("wrongtime","rgb_only")):
            a,b = centered[left],centered[right]
            factor = np.linalg.norm(a)*np.linalg.norm(b)
            pairs[f"{left}__{right}"] = float(a @ b / factor) if factor else None
        result[region] = dict(pixels=int(mask.sum()), support_sha256=array_sha(mask), spearman=pairs,
                              mean_weights={k:float(v[mask].mean(dtype=np.float64)) for k,v in weights.items()})
    return result


def summary(v):
    return dict(positive=int(np.count_nonzero(v>0)), min=float(np.min(v)), max=float(v.max()),
                sum=float(v.sum()), percentiles=np.quantile(v, [0,.25,.5,.75,.95,1]).tolist())


def probe():
    checkpoint, _, manifest = fit.split_paths("seed0")
    bindings = fit.validated_bindings("seed0",checkpoint,manifest)
    sources = [Path(__file__).resolve(), HERE/"PLAN_zh.md", Path(METRIC_SOURCE),
               ROOT/"deployment/evaluate_temporal_anchor_filter.py"]
    bindings.update({str(p):fit.sha(p) for p in sources})
    row, camera, frame, wrong_path = fit.train_pairs(manifest, "seed0")[0]
    if (camera, frame, row["timestamp"]) != ("left", 0, 0.) or not wrong_path.endswith("left_thermal_0368.png"):
        raise ValueError("Registered view identity mismatch")
    digests = {}
    rgb, thermal, wrong = [fit.read_bound(p,digests) for p in (row["rgb"], row["thermal"], wrong_path)]
    model = fit.load_model(checkpoint["path"],checkpoint["sha256"])
    ids, params, position = fit.project(model,row)
    rgb_colors = fit._rgb_sh(model,ids,position)
    ir_colors = np.maximum(0, .5 + fit.C0*model["thermal_dc"][ids,0])
    image, tail = fit.blend(params, np.column_stack((rgb_colors,ir_colors)), np.zeros(6),fit.HEIGHT,fit.WIDTH)
    weights = dict(rgb_only=fit.reliability(image[:,:,:3],rgb), candidate=fit.reliability(image[:,:,3:],thermal),
                   wrongtime=fit.reliability(image[:,:,3:],wrong))
    masks = reference_functions(Path(METRIC_SOURCE).read_text(encoding="utf8"))["region_masks"](rgb,thermal)
    regions = correlations(weights, dict(all_pixels=np.ones(tail.shape,bool), dark=masks["dark"],
                                         thermal_structure=masks["thermal_structure"]))
    ones = np.ones(tail.shape,np.float32)
    grad, ws, diag = backproject(params,ones)
    assert np.array_equal(grad[:,0],ws) and np.all(diag>=0) and np.all(ws>=diag)
    choice = int(np.argmax(np.where(rgb_colors[:,0] > 0,diag,-np.inf)))
    assert diag[choice] > 0 and rgb_colors[choice,0] > 0
    picks = np.unique(np.append(np.linspace(0,len(ids)-1,8).astype(int),choice))
    features = np.zeros((len(ids),len(picks)),np.float32)
    features[picks,np.arange(len(picks))] = 1
    dense, tail_basis = fit.blend(params,features,np.zeros(len(picks)),fit.HEIGHT,fit.WIDTH)
    matrix = dense.reshape(-1,len(picks)).astype(np.float64)
    actual_ws, actual_diag = matrix.sum(0), (matrix**2).sum(0)
    np.testing.assert_allclose(ws[picks],actual_ws,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(diag[picks],actual_diag,rtol=1e-12,atol=1e-12)
    trial = dict(model)
    trial["sh0"] = np.array(model["sh0"],copy=True)
    point = int(ids[choice])
    trial["sh0"][point,0,0] += np.float32(.001)
    ids2, params2, position2 = fit.project(trial,row)
    assert np.array_equal(ids2,ids) and np.array_equal(params2,params) and np.array_equal(position2,position)
    colors2 = fit._rgb_sh(trial,ids2,position2)
    image2, tail2 = fit.blend(params2, np.column_stack((colors2,ir_colors)), np.zeros(6),fit.HEIGHT,fit.WIDTH)
    assert np.array_equal(tail,tail_basis) and np.array_equal(tail,tail2) and np.array_equal(image[:,:,1:],image2[:,:,1:])
    delta_radiance = float(colors2[choice,0]) - float(rgb_colors[choice,0])
    delta_image = image2[:,:,0].astype(np.float64) - image[:,:,0]
    error = np.abs(delta_image - dense[:,:,int(np.flatnonzero(picks==choice)[0])].astype(np.float64)*delta_radiance)
    assert np.any(delta_image != 0) and error.max() < 2e-6
    assert all(fit.sha(p)==d for p,d in bindings.items())
    return dict(model=checkpoint, manifest=str(manifest), source_sha256=bindings, seed="seed0", train_row=0,
                camera=camera, original_frame=frame, wrong_frame=368, timestamp=row["timestamp"],
                training_images=dict(rgb=row["rgb"], candidate=row["thermal"], wrongtime=wrong_path), input_sha256=digests,
                inferred_attributes={"rgb_only":"base RGB vs observed RGB","candidate":"base thermal vs paired thermal",
                                     "wrongtime":"same base thermal vs optimization frame 368 left thermal"},
                applied_residual="same observed RGB minus unbounded base RGB high-pass, all three arms",
                weight_sha256_float32={k:array_sha(a) for k,a in weights.items()}, regions=regions,
                visibility=dict(model_points=len(model["means"]), projected=len(ids), weight_sum=summary(ws),
                                weight_square_sum=summary(diag), selected_projected_rows=picks.tolist(),
                                selected_model_ids=ids[picks].tolist(), selected_weight_sum=actual_ws.tolist(),
                                selected_weight_square_sum=actual_diag.tolist(),
                                max_abs_selected_mass_error=float(np.max(np.abs(actual_ws-ws[picks]))),
                                max_abs_selected_diag_error=float(np.max(np.abs(actual_diag-diag[picks])))),
                isolated_parameter=dict(id=point, index_in_sorted_projection=choice, coefficient="sh0[point,0,0]",
                                        actual_delta_sh0=float(trial["sh0"][point,0,0])-float(model["sh0"][point,0,0]),
                                        actual_delta_red_radiance=delta_radiance, red_pixels_with_difference=int(np.count_nonzero(delta_image)),
                                        absolute_max_red_change=float(np.max(np.abs(delta_image))),
                                        max_abs_predicted_red_change_error=float(error.max()),
                                        projected_id_sha256=array_sha(ids), projected_splats_sha256=array_sha(params),
                                        transmittance_sha256=array_sha(tail), id_order_geometry_transmittance_bitwise_equal=True,
                                        green_blue_all_thermal_channels_bitwise_equal=True),
                fp_backend="single-thread CPU calibrated against native on four registered views; direct FP32 color operator",
                candidate_artifact_or_heldout_pixel_read=False, torch_imported="torch" in sys.modules)


if __name__ == "__main__":
    if sys.argv[1:] == ["--child"]:
        print(json.dumps(probe(), allow_nan=False))
    else:
        output = HERE/"verification.json"
        if output.exists():
            raise FileExistsError(output)
        start = time.monotonic()
        utc = datetime.now(timezone.utc).isoformat()
        command = [sys.executable,"-B",str(Path(__file__).resolve()),"--child"]
        proc = subprocess.run(command,cwd=ROOT,capture_output=True,text=True)
        receipt = dict(command=command, started_utc=utc, ended_utc=datetime.now(timezone.utc).isoformat(),
                       seconds=time.monotonic()-start, exit_code=proc.returncode, stderr=proc.stderr)
        if proc.returncode == 0:
            receipt["result"] = json.loads(proc.stdout)
        else:
            receipt["stdout"] = proc.stdout
            print(proc.stderr,file=sys.stderr)
        with output.open("x",encoding="utf8") as f:
            json.dump(receipt,f,indent=2,allow_nan=False)
        print(proc.returncode,output)
        raise SystemExit(proc.returncode)
