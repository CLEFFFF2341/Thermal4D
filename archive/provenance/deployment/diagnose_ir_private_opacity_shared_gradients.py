"""Frozen R10 partial-gradient diagnosis; prepare/CPU checks never initialize CUDA.

Execution requires a separately reviewed completed delta-2000 artifact SHA. No
optimizer is created, no original flags/counters/grad fields are changed, and no
numerical rendering tolerance is inferred from the repeatability audit.
"""
import argparse
import copy
import gc
import importlib
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import probe_shared_feature_private_opacity as probe
import probe_shared_feature_private_opacity_reviewed as reviewed
from audit_shared_opacity_ir_repeatability import FixedInputs, array, float_record, structure
from probe_shared_feature_private_opacity import (
    ROOT, REPORTS, SOURCE, sha, digest, read, write, replay, trace_hash,
    complete_snapshot, nested_record, rng_state, spectral, Framework, Datasets,
    temporal_std, hermite_values, rgb_to_sh0, extract_settings, fused_dssim,
)
from Methods.FasterGS4D.FasterGS4DCudaBackend import diff_rasterize as native_fn

base_renderer = importlib.import_module('Methods.FasterGS4D.Renderer')
DESIGN = REPORTS/'ir_private_opacity_gradient_diagnostic_design_20261106.md'
ADDENDUM = REPORTS/'ir_private_opacity_gradient_diagnostic_addendum_20261106.md'
OUT = REPORTS/'ir_private_opacity_shared_gradients_20261106'
FULL = REPORTS/'ir_shared_feature_private_opacity_reviewed2000_20261106'
FULL_AUDIT = REPORTS/'ir_shared_feature_private_opacity_reviewed2000_audit_20261106.json'
FULL_AUDIT_SHA = '762293f726df5863b3c11e42ad7881477c18610f04a4765afe41d557249c0d84'
RGB_ROOT = ROOT/'dataset/dtg_prepared/HairDryerDark'
IR_ROOT = ROOT/'dataset/dtg/HairDryerDark/thermal'
BATCHES = [[17,581,341,637],[187,595,545,81],[381,562,78,679],[271,71,625,578],
           [260,647,5,69],[388,132,709,258],[386,195,128,710],[67,66,514,64]]
REPEATS, WEIGHT = 3, .03
DESIGN_SHA = '6f0045510f0ea2cabad4f5d2553bc4ff59770ff140343e4bf68ef8a531c8f72a'
ADDENDUM_SHA = '3e7513402bad1d881ad5fce107e03efaf9b8e05b9a04d86ea0684b6bf6863342'
PROBE_SHA = '3e4fde8585e701a757512d66798c9fbffc533c7f79ed1e592d62dae5285476a4'
REVIEWED_SHA = 'e620e87b41f7b36f3f3f3625843abb60678ed17e7a740ab6b266b46e891c5f1a'
GEOMETRY = ['spatial_means','temporal_means','raw_spatial_scales','raw_temporal_scales',
            'raw_left_isoclinic_rotations','raw_right_isoclinic_rotations','raw_opacities']


def rel(path):
    return str(Path(path).resolve().relative_to(ROOT)).replace('\\','/')


def verify_files(manifest):
    for name, expected in manifest.items():
        assert sha(ROOT/name) == expected, name


def verify_backends():
    assert probe.diff_rasterize is spectral.diff_rasterize is base_renderer.diff_rasterize is native_fn


def fixed_batches():
    protocol = read(SOURCE/'protocol.json')
    ids = protocol['training_indices']
    fit = [i for i in ids if i % 64 >= 8]
    check = [i for i in ids if i % 64 < 8]
    assert [len(ids),len(fit),len(check)] == [640,544,96]
    assert not protocol['official_test_used']
    assert set(sum(BATCHES,[])).issubset(ids)
    assert set(sum(BATCHES,[])).isdisjoint(protocol['validation_indices'])
    historical = []
    for batch in range(4):
        frames = []
        for position in range(120000+4*batch,120004+4*batch):
            epoch, offset = divmod(position,len(ids))
            order = np.random.default_rng(np.random.SeedSequence([0,epoch])).permutation(len(ids))
            frames.append(ids[int(order[offset])])
        historical.append(frames)
    selected = [check[int(i)] for i in np.random.default_rng(np.random.SeedSequence([0,0])).permutation(96)[:16]]
    assert historical == BATCHES[:4]
    assert [selected[i:i+4] for i in range(0,16,4)] == BATCHES[4:]
    old = read(SOURCE/'feature_diagnostics.json')['cross_modal_gradients']['batches']
    assert [row['frames'] for row in old] == BATCHES[:4]
    assert all(batch[0] in fit for batch in BATCHES[:4])
    args = protocol['arguments']
    assert args['thermal_weight'] == WEIGHT and args['ir_crop_x'] == 48 and args['ir_crop_y'] == 40
    return protocol, fit, check


def native_layout_check(actual, expected):
    """Exact values/layout; only the expressly restored derivative flags differ."""
    assert probe.same_value(actual,expected), 'Native argument values differ'
    a, b = structure(actual), structure(expected)
    changes = []
    def visit(x,y,path):
        assert type(x) is type(y), path
        if isinstance(x,dict):
            assert x.keys() == y.keys(), path
            for key in x:
                if key == 'requires_grad':
                    if x[key] != y[key]:
                        changes.append(dict(path=path,adapter=x[key],reference=y[key]))
                else:
                    visit(x[key],y[key],path+'/'+str(key))
        elif isinstance(x,list):
            assert len(x) == len(y),path
            for i,(u,v) in enumerate(zip(x,y)):
                visit(u,v,path+'/'+str(i))
        else:
            assert x == y,path
    visit(a,b,'kwargs')
    return dict(values_equal=True,layouts_equal_except_requires_grad=True,
                requires_grad_differences=changes,adapter_layout=a,reference_layout=b)


def vector_stats(left,right):
    """Float64 reductions; zero norms are explicit, never replaced by epsilon."""
    aa = bb = dot = diff2 = 0.
    maximum = 0.
    for a,b in zip(left,right):
        assert a.shape == b.shape and torch.isfinite(a).all() and torch.isfinite(b).all()
        x,y = a.detach().reshape(-1).double(),b.detach().reshape(-1).double()
        aa += float(torch.dot(x,x)); bb += float(torch.dot(y,y)); dot += float(torch.dot(x,y))
        d = x-y
        diff2 += float(torch.dot(d,d)); maximum = max(maximum,float(d.abs().max()))
    nr,ni = math.sqrt(aa),math.sqrt(bb)
    s = WEIGHT*dot/aa if aa != 0 else None
    return dict(left_norm=nr,right_norm=ni,dot=dot,cosine=dot/(nr*ni) if nr and ni else None,
        weighted_right_over_left_norm=WEIGHT*ni/nr if nr else None,
        signed_projection=s,negative_projection=max(0.,-s) if s is not None else None,
        left_zero=aa==0,right_zero=bb==0,difference_norm=math.sqrt(diff2),maximum_absolute_difference=maximum)


def cpu_check():
    assert not torch.cuda.is_initialized()
    # Toy partial derivatives: the fixed SH addend/geometry can be detached when
    # differentiating only theta; delta must remain an unused sentinel.
    theta = torch.arange(15,dtype=torch.float64,device='cpu').reshape(3,5).div(20).requires_grad_()
    geometry = torch.tensor([-.4,.2,-.1],dtype=torch.float64,device='cpu',requires_grad=True)
    delta = torch.tensor([.1,-.15,.05],dtype=torch.float64,device='cpu',requires_grad=True)
    matrix = torch.arange(30,dtype=torch.float64,device='cpu').reshape(6,5)/30-.4
    def toy(t,detached):
        g = geometry.detach() if detached else geometry
        alpha = (g+delta.detach()).sigmoid()
        weights = alpha*torch.cat([torch.ones_like(alpha[:1]),(1-alpha).cumprod(0)[:-1]])
        f = torch.cat([F.softplus(t),torch.ones_like(t[:,:1])],1)
        latent = (weights[:,None]*f).sum(0)
        base = g.sin().sum()
        return (base+F.silu(latent@matrix).sum()).square()
    direct = torch.autograd.grad(toy(theta,False),theta)[0]
    adapted = torch.autograd.grad(toy(theta,True),[theta,geometry,delta],allow_unused=True)
    assert torch.equal(direct,adapted[0]) and adapted[1:] == (None,None)
    assert torch.autograd.gradcheck(lambda t:toy(t,True),(theta,),eps=1e-6,atol=1e-7,rtol=1e-5)
    assert all(t.grad is None for t in [theta,geometry,delta])
    z = vector_stats([torch.zeros(3,device='cpu')],[torch.ones(3,device='cpu')])
    assert z['left_zero'] and z['cosine'] is z['signed_projection'] is z['negative_projection'] is None
    p = torch.arange(6.,device='cpu').reshape(2,3).requires_grad_()
    layout = native_layout_check({'x':p},{'x':p.detach()})
    assert len(layout['requires_grad_differences']) == 1
    try:
        native_layout_check({'x':p},{'x':p.detach().t().contiguous().t()})
    except AssertionError:
        pass
    else:
        raise AssertionError('Layout mismatch was not detected')
    assert not torch.cuda.is_initialized()
    return dict(checks_passed=True,theta_double_gradcheck=True,theta_detach_equivalence_exact=True,
        auxiliary_geometry_and_delta_unused=True,original_grad_fields_none=True,
        zero_norm_explicit=True,layout_mismatch_detected=True,cuda_initialized=False,
        scope='Small algebra and bookkeeping checks, not native CUDA or fused-SSIM validation.')


def prepare():
    assert not torch.cuda.is_initialized() and not OUT.exists(), 'Preserve existing protocol/results'
    assert sha(DESIGN) == DESIGN_SHA and sha(ADDENDUM) == ADDENDUM_SHA
    assert sha(Path(probe.__file__)) == PROBE_SHA and sha(Path(reviewed.__file__)) == REVIEWED_SHA
    review = reviewed.reviewed_evidence()
    protocol,fit,check = fixed_batches()
    manifest = read(probe.CONSTANT_REPORT)
    probe.verify_initialization_inputs(manifest)
    import fused_ssim
    import fused_ssim_cuda
    sources = dict(review['audited_source_sha256'])
    extra = [Path(__file__),Path(reviewed.__file__),DESIGN,ADDENDUM,reviewed.REVIEW,
        ROOT/'deployment/audit_shared_opacity_ir_repeatability.py',SOURCE/'protocol.json',SOURCE/'feature_diagnostics.json',
        ROOT/'src/Optim/Losses/Base.py',ROOT/'src/Optim/Losses/utils.py',ROOT/'src/Optim/Losses/DSSIM.py',
        ROOT/'src/Methods/FasterGS4D/Loss.py',ROOT/'src/Thirdparty/FusedSSIM.py',
        ROOT/'src/Datasets/PlenopticVideoBlender.py',ROOT/'src/Datasets/utils.py',ROOT/'src/Datasets/Base.py',
        Path(fused_ssim.__file__),Path(fused_ssim_cuda.__file__)]
    sources.update({rel(p):sha(p) for p in extra})
    inputs = dict(review['audited_input_sha256'])
    metadata = read(RGB_ROOT/'transforms_train.json')
    paths = [RGB_ROOT/'transforms_train.json',RGB_ROOT/'transforms_test.json',RGB_ROOT/'points3d.ply',IR_ROOT/'dataset.json']
    # The dataset loader only reads the first RGB header to initialize its camera.
    paths += [RGB_ROOT/(metadata['frames'][i]['file_path']+'.png') for i in sorted({0,*sum(BATCHES,[])})]
    for batch in BATCHES:
        name = Path(metadata['frames'][batch[0]]['file_path']).name.replace('_rgb_','_thermal_')
        paths += [IR_ROOT/'camera'/(name+'.json'),IR_ROOT/'images/2x'/(name+'.png')]
    inputs.update({rel(p):sha(p) for p in paths})
    verify_files(sources); verify_files(inputs)
    math_result = cpu_check()
    plan = dict(status='fixed_before_gradient_execution',created_utc=datetime.now(timezone.utc).isoformat(),
        batches=BATCHES,repeats=REPEATS,order=['rgb_mean_of_four','ir_delta0','ir_delta2000'],shared_ir_weight=WEIGHT,
        fit_indices=fit,check_indices=check,source_sha256=sources,input_sha256=inputs,
        checkpoint_sha256=probe.CHECKPOINT_SHA,root_repeatability_review_sha256=reviewed.REVIEW_SHA,
        runtime_expected=review['runtime_expected'],native_binary_sha256=review['native_binary_sha256'],
        native_function='Methods.FasterGS4D.FasterGS4DCudaBackend.diff_rasterize',
        gradient_groups={'features':['gaussians.thermal_dc'],'shared_encoder':['shared_spectral_decoder.shared.*'],
                         'shared_prior':['shared_spectral_decoder.prior.*']},
        gradient_method='torch.autograd.grad; original .grad fields remain None; no optimizer construction',
        rgb_graph='Captured fixed original SH addend plus differentiable six-channel latent and original decoder; partial derivatives only for theta.',
        ir_graph='Original five softplus features plus 1, two premultiplied three-channel passes, original decoder/palette/affine/crop; geometry/raw opacity/delta detached.',
        crop_xy=[48,40],loss='.8 L1 + .2 fused_DSSIM',rgb_loss_unclamped_uncropped=True,
        pure_loss_check='Deepcopy loss container; exact scalar and prediction derivative comparison on each actual RGB prediction/target.',
        first_batch_unused_checks=['delta0','delta2000'],forward_evidence_every_call=True,
        numerical_tolerance_added=False,original_strict_failure_preserved=True,
        prepared_without_loading_final_delta=True,full_directory=rel(FULL),required_full_steps=2000,
        required_full_cpu_audit_sha256=FULL_AUDIT_SHA,
        required_full_trace_sha256=probe.FULL_TRACE_SHA,explicit_reviewed_full_complete_sha_required=True,
        minimum_free_vram_mib=8192,official_test_pixels_loaded=False,main_validation_pixels_loaded=False,
        selected_rgb_frames=sorted(set(sum(BATCHES,[]))),selected_ir_frames=[b[0] for b in BATCHES],
        input_scope='Only 32 selected RGB and eight selected training IR images enter losses; first RGB header and train/test camera metadata are read by dataset construction.',
        summary='All 24 repeats, per-group norms/dot/cosine/s/h, IR-state cosine, zero cases, losses, gradient hashes, and differences from fixed repeat0; no full gradients saved.',
        projection_scope='Only rgb_vs_delta0/rgb_vs_delta2000 signed_projection and negative_projection describe an RGB first-order opposing component. The generic values in IR-vs-IR/repeat comparisons are not RGB conflict; use their cosine and difference norms.',
        interpretation='Local Euclidean partial gradients, not Adam-preconditioned steps, global sequence evidence, or reconstruction improvement.',
        cpu_checks=math_result)
    assert not torch.cuda.is_initialized()
    OUT.mkdir()
    write(OUT/'protocol.json',plan)
    print(json.dumps(dict(prepared=True,protocol=str(OUT/'protocol.json'),protocol_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(Path(__file__)),cuda_initialized=False)),flush=True)


def full_binding(expected_complete_sha):
    """Only invoked by explicit run; no unfinished parameter file is inspected."""
    assert expected_complete_sha and len(expected_complete_sha) == 64
    assert sha(FULL_AUDIT) == FULL_AUDIT_SHA, 'Root-reviewed complete artifact audit differs'
    audit = read(FULL_AUDIT)
    assert audit['checks_passed'] and audit['steps'] == 2000 and audit['run'] == FULL.name
    assert audit['frozen_snapshot_files_exactly_equal'] and audit['all_source_data_native_and_old_smoke_hashes_unchanged']
    assert audit['original_strict_failed_smoke_preserved_without_training']
    verify_files(audit['inputs_sha256'])
    assert audit['inputs_sha256'][rel(FULL/'complete.json')] == expected_complete_sha
    assert sha(FULL/'complete.json') == expected_complete_sha, 'Explicit reviewed completion SHA differs'
    complete = read(FULL/'complete.json'); protocol = read(FULL/'protocol.json')
    assert complete['phase'] == 'full' and complete['steps'] == protocol['steps'] == 2000
    for flag in ['checks_passed','structural_equivalence_accepted','original_strict_failure_preserved',
                 'native_gradient_gate_passed','frozen_model_optimizer_sampler_flags_unchanged',
                 'frozen_model_gradients_all_none','decoder_copy_unchanged','rng_unchanged']:
        assert complete[flag],flag
    assert not complete['numerical_tolerance_added']
    assert complete['source_sha256'] == REVIEWED_SHA and complete['original_driver_sha256'] == PROBE_SHA
    assert complete['review_sha256'] == reviewed.REVIEW_SHA
    assert complete['checkpoint_sha256'] == protocol['checkpoint_sha256'] == probe.CHECKPOINT_SHA
    _,fit,check = fixed_batches()
    assert protocol['fit_indices'] == fit and protocol['check_indices'] == check
    assert protocol['runtime'] == reviewed.read(reviewed.REVIEW)['runtime_expected']
    assert protocol['loss'] == '.8 L1 + .2 fused_DSSIM' and protocol['crop_xy'] == [48,40]
    assert protocol['adam'] == dict(lr=.05,betas=[.9,.999],eps=1e-8,weight_decay=0)
    verify_files(protocol['source_sha256']); verify_files(protocol['reviewed_input_sha256'])
    smoke = REPORTS/reviewed.read(reviewed.REVIEW)['new_smoke_directory']
    for name,expected in protocol['reviewed_smoke_sha256'].items():
        assert sha(smoke/name) == expected,name
    fd = read(smoke/'native_gradient_audit.json')
    assert fd['checks_passed'] and fd['frame'] == 8 and fd['optimizer_steps'] == 0 and fd['rng_restored']
    assert [r['epsilon'] for r in fd['finite_differences']] == [.01,.003,.001]
    assert any(r['relative_error'] < .05 for r in fd['finite_differences'])
    sampling = read(FULL/'sampling_audit.json')
    assert sampling['draws'] == 2000 and sampling['frames'] == replay(fit,2000)
    assert sampling['trace_sha256'] == trace_hash(sampling['frames']) == complete['sampling_sha256'] == probe.FULL_TRACE_SHA
    files = {rel(p):sha(p) for p in FULL.iterdir() if p.is_file()}
    for name,actual in files.items():
        assert actual == audit['inputs_sha256'][name],name
    files[rel(FULL_AUDIT)] = FULL_AUDIT_SHA
    saved = torch.load(FULL/'external_parameters.pt',map_location='cpu',weights_only=False)
    assert saved['step'] == 2000 and saved['source_checkpoint_sha256'] == probe.CHECKPOINT_SHA
    delta = saved['delta']
    assert delta.device.type == 'cpu' and delta.dtype == torch.float32 and torch.isfinite(delta).all()
    assert nested_record(delta)['sha256'] == audit['external_parameters']['delta_sha256']
    assert list(delta.shape) == [protocol['gaussian_count'],1]
    assert digest(torch.zeros_like(delta)) == protocol['initial_delta_sha256']
    optimizer = saved['optimizer']
    assert len(optimizer['param_groups']) == len(optimizer['state']) == 1
    group = optimizer['param_groups'][0]
    assert len(group['params']) == 1 and group['lr'] == .05 and list(group['betas']) == [.9,.999]
    assert group['eps'] == 1e-8 and group['weight_decay'] == 0
    state = optimizer['state'][group['params'][0]]
    assert int(state['step']) == 2000
    for key in ['exp_avg','exp_avg_sq']:
        assert state[key].shape == delta.shape and torch.isfinite(state[key]).all()
    values = delta.flatten()
    assert float(values.min()) == complete['private_opacity_delta_distribution']['min']
    assert float(values.max()) == complete['private_opacity_delta_distribution']['max']
    binding = dict(reviewed_complete_sha256=expected_complete_sha,files_sha256=files,
        reviewed_full_cpu_audit_sha256=FULL_AUDIT_SHA,
        delta=nested_record(delta),zero_delta_sha256=protocol['initial_delta_sha256'],external_adam_step=2000,
        sampling_sha256=sampling['trace_sha256'],full_initial=complete['initial'],full_final=complete['final'],
        independent_initial_strict_image_equality=complete['strict_initial_image_equality'],
        numerical_tolerance_added=False,parameter_file_loaded_on_cpu_only=True)
    return delta.detach(),binding


def loss_snapshot(loss):
    def item(metric):
        fn = metric.metric_func
        return dict(name=metric.name,callable_module=fn.__module__,callable_qualname=fn.__qualname__,
            callable_id=id(fn),weight=getattr(metric,'weight',None),initial_weight=getattr(metric,'initial_weight',None),
            running_sum=nested_record(metric._running_sum),num_iters=list(metric._num_iters))
    return dict(module_training={k:m.training for k,m in loss.named_modules()},activate_logging=loss.activate_logging,
        state=nested_record(loss.state_dict()),loss_metrics=[item(m) for m in loss.loss_metrics],
        quality_metrics=[item(m) for m in loss.quality_metrics])


def validate_loss(trainer):
    terms = trainer.loss.loss_metrics
    assert len(terms) == 2
    for metric,name,fn,weight in zip(terms,['L1_Color','DSSIM_Color'],[F.l1_loss,fused_dssim],[.8,.2]):
        assert metric.name == name and metric.metric_func is fn
        assert metric.weight == metric.initial_weight == weight
    assert trainer.LOSS.LAMBDA_L1 == Framework.config.TRAINING.LOSS.LAMBDA_L1 == .8
    assert trainer.LOSS.LAMBDA_DSSIM == Framework.config.TRAINING.LOSS.LAMBDA_DSSIM == .2


def pure_loss(prediction,target):
    return .8*F.l1_loss(prediction,target)+.2*fused_dssim(prediction,target)


def check_pure_loss(original_loss,prediction,target):
    duplicate = copy.deepcopy(original_loss)
    leaf = prediction.detach().clone().requires_grad_(True)
    functional = pure_loss(leaf,target)
    container = duplicate(leaf,target)
    fg = torch.autograd.grad(functional,leaf)[0]
    cg = torch.autograd.grad(container,leaf)[0]
    assert torch.equal(functional,container), 'Pure/container loss values differ'
    assert torch.equal(fg,cg), 'Pure/container prediction derivatives differ'
    assert leaf.grad is None
    return dict(value=float(functional.detach()),value_exact=True,prediction_derivative_exact=True,
        prediction_derivative=nested_record(fg),copy_only_counters_advanced=True)


def selected_ir_targets():
    """Identical per-frame rectification to frozen Thermal.load_targets, selected only.

    Loading the entire original function would decode 96 main-validation frames;
    this subset implementation never opens those PNGs.
    """
    metadata = read(RGB_ROOT/'transforms_train.json')['frames']
    permitted = set(read(IR_ROOT/'dataset.json')['train_ids'])
    targets = {}
    for frame in [batch[0] for batch in BATCHES]:
        name = Path(metadata[frame]['file_path']).name.replace('_rgb_','_thermal_')
        assert name in permitted
        cam = read(IR_ROOT/'camera'/(name+'.json'))
        f = cam['focal_length']/2
        cx,cy = np.array(cam['principal_point'])/2
        K = np.array([[f,cam['skew']/2,cx],[0,f*cam['pixel_aspect_ratio'],cy],[0,0,1.]])
        k1,k2,k3 = cam['radial_distortion']
        image = cv2.imread(str(IR_ROOT/'images/2x'/(name+'.png')))
        image = cv2.undistort(image,K,np.array([k1,k2,*cam['tangential_distortion'],k3]))[12:-12,12:-12]
        targets[frame] = torch.from_numpy(image[:,:,::-1].copy()).permute(2,0,1)
    return targets


class GradientAdapter:
    def __init__(self,trainer):
        self.trainer = trainer

    def latent(self,view,delta,expected):
        gs = self.trainer.model.gaussians
        g = lambda value:value.detach()
        sigma = temporal_std(g(gs.raw_left_isoclinic_rotations),g(gs.raw_right_isoclinic_rotations),
                             g(gs.raw_spatial_scales),g(gs.raw_temporal_scales))
        u = ((float(view.timestamp)-g(gs.temporal_means))/sigma).clamp(-3,3)
        raw = (gs.thermal_dc*hermite_values(u)).sum(1)
        feature = F.softplus(raw)
        feature = torch.cat([feature,torch.ones_like(feature[:,:1])],1)
        opacity = g(gs.raw_opacities) if delta is None else g(gs.raw_opacities)+delta.detach()
        assert not opacity.requires_grad
        images,checks,guards = [],[],[]
        for number,start in enumerate([0,3]):
            coefficients = rgb_to_sh0(feature[:,start:start+3])[:,None].contiguous()
            assert coefficients.requires_grad
            arguments = dict(spatial_means=g(gs.spatial_means),temporal_means=g(gs.temporal_means),
                spatial_scales=g(gs.raw_spatial_scales),temporal_scales=g(gs.raw_temporal_scales),
                left_isoclinic_rotations=g(gs.raw_left_isoclinic_rotations),right_isoclinic_rotations=g(gs.raw_right_isoclinic_rotations),
                opacities=opacity,sh_coefficients_0=coefficients,sh_coefficients_rest=gs.sh_coefficients_rest.detach(),
                densification_info=torch.empty(0),rasterizer_settings=extract_settings(view,1,feature.new_zeros(3)))
            checks.append(native_layout_check(arguments,expected[number]))
            guard = FixedInputs(arguments)
            images.append(native_fn(**arguments)); guard.check(); guards.append(guard)
        return torch.cat(images,0),checks,guards

    def observe(self,features,view):
        model = self.trainer.model
        value = model.shared_spectral_decoder.ir_scalar(features)*255
        index = value.floor().long().clamp(0,254); fraction = value-index
        palette = model.thermal_palette.detach()
        image = (palette[index]*(1-fraction[...,None])+palette[index+1]*fraction[...,None]).permute(2,0,1).contiguous()
        rig = int(model.thermal_observation_rigs[view.global_frame_idx])
        theta = model.thermal_observation_affines[rig,round(view.timestamp*735)].detach()
        grid = F.affine_grid(theta[None],(1,*image.shape),align_corners=False)
        return F.grid_sample(image[None],grid,align_corners=False)[0][:,40:-40,48:-48]


@torch.no_grad()
def rgb_reference(trainer,view):
    arguments,latent,base = [],[],[]
    def feature_capture(**kwargs):
        arguments.append(kwargs)
        result = native_fn(**kwargs); latent.append(result); return result
    def base_capture(**kwargs):
        result = native_fn(**kwargs); base.append(result); return result
    verify_backends()
    with patch.object(spectral,'diff_rasterize',side_effect=feature_capture),patch.object(base_renderer,'diff_rasterize',side_effect=base_capture):
        image,_ = trainer.renderer.render_image_training(view,False,view.camera.background_color,thermal=False)
    verify_backends()
    assert len(arguments) == len(latent) == 2 and len(base) == 1
    common = torch.cat(latent,0)
    reconstructed = base[0]+trainer.model.shared_spectral_decoder.rgb_residual(common)
    assert torch.equal(image,reconstructed), 'Original RGB common-latent/base-SH mismatch'
    return image,arguments,common,base[0]


@torch.no_grad()
def ir_reference(field,adapter,view):
    arguments,outputs = [],[]
    def capture(**kwargs):
        arguments.append(kwargs)
        result = native_fn(**kwargs); outputs.append(result); return result
    verify_backends()
    with patch.object(probe,'diff_rasterize',side_effect=capture):
        image,*_ = field.render(view)
    verify_backends()
    assert len(arguments) == len(outputs) == 2
    latent = torch.cat(outputs,0)
    common = adapter.observe(latent,view)
    assert torch.equal(image,common), 'Original/frozen decoder common-latent mismatch'
    return image,arguments,latent


def partition_stats(left,right,groups):
    result,offset = {},0
    for name,parameters in groups.items():
        end = offset+len(parameters)
        result[name] = vector_stats(left[offset:end],right[offset:end])
        offset = end
    assert offset == len(left) == len(right)
    return result


def gradient_record(gradients,groups):
    result,offset = {},0
    for name,parameters in groups.items():
        end = offset+len(parameters)
        result[name] = nested_record(gradients[offset:end]); offset = end
    return result


def run(expected_complete_sha):
    assert not torch.cuda.is_initialized()
    plan = read(OUT/'protocol.json'); plan_sha = sha(OUT/'protocol.json')
    assert not (OUT/'result.json').exists() and not (OUT/'execution.json').exists(), 'Preserve prior attempt'
    assert plan['batches'] == BATCHES and plan['repeats'] == REPEATS
    verify_files(plan['source_sha256']); verify_files(plan['input_sha256']); reviewed.reviewed_evidence()
    delta_cpu,binding = full_binding(expected_complete_sha)
    assert not torch.cuda.is_initialized()
    free = int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
    assert free >= plan['minimum_free_vram_mib'],free
    write(OUT/'execution.json',dict(protocol_sha256=plan_sha,binding=binding,launch_free_vram_mib=free,
        started_utc=datetime.now(timezone.utc).isoformat(),optimizer_steps=0))
    sys.argv = [sys.argv[0]]
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
    torch.set_num_threads(2)
    assert reviewed.runtime_record() == plan['runtime_expected']
    import FasterGS4DCudaBackend._C as native
    assert sha(Path(native.__file__)) == plan['native_binary_sha256']
    verify_backends()
    dataset = Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE,path=Framework.config.DATASET.PATH)
    views = {v.frame_idx:v for v in dataset.data['train']}
    targets = selected_ir_targets()
    trainer = torch.load(SOURCE/'prefix.train',weights_only=False)
    assert trainer.model.num_iterations_trained == 30000 and trainer.renderer.model is trainer.model
    assert isinstance(trainer.renderer,spectral.SharedFeatureRenderer)
    validate_loss(trainer)
    frozen = complete_snapshot(trainer); loss_before = loss_snapshot(trainer.loss)
    assert frozen['gradients_all_none'] and frozen == read(reviewed.OLD_SMOKE/'frozen_state_before.json')
    field = probe.ExternalOpacity(trainer)
    assert digest(field.delta) == binding['zero_delta_sha256']
    delta_final = delta_cpu.to(field.delta).detach(); zero = torch.zeros_like(delta_final)
    assert delta_final.shape == field.delta.shape and digest(delta_final) == digest(delta_cpu)
    delta_hash = digest(delta_final); del delta_cpu
    adapter = GradientAdapter(trainer)
    decoder = trainer.model.shared_spectral_decoder
    groups = {'features':[trainer.model.gaussians.thermal_dc],
              'shared_encoder':list(decoder.shared.parameters()),'shared_prior':list(decoder.prior.parameters())}
    params = sum(groups.values(),[])
    assert [len(v) for v in groups.values()] == [1,4,2] and all(p.requires_grad for p in params)
    assert len({id(p) for p in params}) == 7
    initial_rng = digest(rng_state())
    write(OUT/'state_before.json',dict(model=frozen,loss=loss_before,rng_sha256=initial_rng,
        delta_sha256=delta_hash,theta_names=[name for name,p in trainer.model.named_parameters() if any(p is q for q in params)]))
    def guards():
        assert complete_snapshot(trainer) == frozen, 'Original model/optimizer/sampler/flags/grad changed'
        assert loss_snapshot(trainer.loss) == loss_before, 'Original loss state/counters changed'
        assert digest(rng_state()) == initial_rng and digest(delta_final) == delta_hash
        assert field.delta.grad is None and delta_final.grad is None and zero.grad is None
        assert torch.count_nonzero(zero) == 0
        field.assert_decoder_frozen(); verify_backends()
    rows,forward,unused_checks,state_checks = [],[],[],[]
    started = time.monotonic()
    for batch_index,frames in enumerate(BATCHES):
        reference_gradients = None
        for repeat in range(REPEATS):
            rgb_grad,rgb_loss = None,0.
            for frame in frames:
                view = views[frame]
                reference,expected,common,base = rgb_reference(trainer,view)
                latent,arguments_checks,input_guards = adapter.latent(view,None,expected)
                prediction = base.detach()+decoder.rgb_residual(latent)
                target = view.rgb
                assert not target.requires_grad
                pure_check = check_pure_loss(trainer.loss,prediction,target)
                loss = pure_loss(prediction,target)/4
                grad = list(torch.autograd.grad(loss,params))
                assert all(torch.isfinite(g).all() for g in grad)
                for guard in input_guards: guard.check()
                forward.append(dict(batch=batch_index,repeat=repeat,path='rgb',frame=frame,
                    common_latent_and_base_sh_exact=True,native_arguments=arguments_checks,pure_loss=pure_check,
                    independent_image=float_record(array(prediction),array(reference)),
                    independent_latent=float_record(array(latent),array(common)),
                    base_sh=nested_record(base),target=nested_record(target)))
                if rgb_grad is None:
                    rgb_grad = [g.detach() for g in grad]
                else:
                    for a,g in zip(rgb_grad,grad): a.add_(g)
                rgb_loss += float(loss.detach())
                del prediction,latent,loss,grad,reference,expected,common,base,input_guards,target
            ir_gradients,ir_losses = [],[]
            for label,delta in [('delta0',zero),('delta2000',delta_final)]:
                with torch.no_grad(): field.delta.copy_(delta)
                assert digest(field.delta) == digest(delta)
                frame = frames[0]; view = views[frame]
                reference,expected,common = ir_reference(field,adapter,view)
                check_unused = batch_index == 0 and repeat == 0
                sentinel = delta.detach().clone().requires_grad_(True) if check_unused else delta
                latent,arguments_checks,input_guards = adapter.latent(view,sentinel,expected)
                prediction = adapter.observe(latent,view)
                with torch.no_grad():
                    common_probe,_ = field.observe(latent.detach(),view)
                    assert torch.equal(prediction.detach(),common_probe)
                target = targets[frame][:,40:-40,48:-48].to(prediction)/255
                loss = pure_loss(prediction,target)
                extra = [getattr(trainer.model.gaussians,name) for name in GEOMETRY]+[sentinel] if check_unused else []
                assert all(p.requires_grad for p in extra)
                values = torch.autograd.grad(loss,params+extra,allow_unused=check_unused)
                gradients = [g.detach() for g in values[:len(params)]]
                assert all(torch.isfinite(g).all() for g in gradients)
                if check_unused:
                    assert all(g is None for g in values[len(params):]), 'IR geometry/raw opacity/delta path is not detached'
                    unused_checks.append(dict(state=label,frame=frame,unused=GEOMETRY+['independent_delta_sentinel'],all_unused=True))
                for guard in input_guards: guard.check()
                forward.append(dict(batch=batch_index,repeat=repeat,path=label,frame=frame,
                    common_input_original_vs_frozen_decoder_exact=True,native_arguments=arguments_checks,
                    independent_image=float_record(array(prediction),array(reference)),
                    independent_latent=float_record(array(latent),array(common)),target=nested_record(target)))
                ir_gradients.append(gradients); ir_losses.append(float(loss.detach()))
                del prediction,latent,loss,values,reference,expected,common,input_guards,target,extra,sentinel,common_probe
            all_gradients = [rgb_grad,*ir_gradients]
            if reference_gradients is None:
                reference_gradients = all_gradients
            row = dict(batch=batch_index,frames=frames,ir_frame=frames[0],repeat=repeat,
                scope='historical_four' if batch_index < 4 else 'internal_delta_check_four',
                rgb_loss=rgb_loss,ir_delta0_loss=ir_losses[0],ir_delta2000_loss=ir_losses[1],
                rgb_vs_delta0=partition_stats(rgb_grad,ir_gradients[0],groups),
                rgb_vs_delta2000=partition_stats(rgb_grad,ir_gradients[1],groups),
                ir_delta0_vs_delta2000=partition_stats(ir_gradients[0],ir_gradients[1],groups),
                gradients={key:gradient_record(g,groups) for key,g in zip(['rgb','delta0','delta2000'],all_gradients)},
                vs_fixed_repeat0={key:partition_stats(first,current,groups) for key,first,current in
                    zip(['rgb','delta0','delta2000'],reference_gradients,all_gradients)})
            rows.append(row)
            write(OUT/'partial_summary.json',dict(status='in_progress',completed_repeats=len(rows),rows=rows))
            write(OUT/'forward_evidence.json',forward)
            print(json.dumps(dict(batch=batch_index,repeat=repeat,rgb_loss=rgb_loss,ir_losses=ir_losses,elapsed=time.monotonic()-started)),flush=True)
            del all_gradients,rgb_grad,ir_gradients,gradients
        guards(); state_checks.append(dict(after_batch=batch_index,model_loss_flags_grad_sampler_rng_unchanged=True))
        del reference_gradients
        gc.collect()
    assert len(rows) == 24 and len(forward) == 144 and len(unused_checks) == 2
    guards()
    verify_files(plan['source_sha256']); verify_files(plan['input_sha256']); verify_files(binding['files_sha256'])
    assert sha(OUT/'protocol.json') == plan_sha
    reviewed.reviewed_evidence()
    assert reviewed.runtime_record() == plan['runtime_expected']
    write(OUT/'state_after.json',dict(model=complete_snapshot(trainer),loss=loss_snapshot(trainer.loss),
        rng_sha256=digest(rng_state()),delta_sha256=digest(delta_final)))
    ranges = []
    for batch in range(8):
        selected = [r for r in rows if r['batch'] == batch]
        result = dict(batch=batch,loss_ranges={k:dict(min=min(r[k] for r in selected),max=max(r[k] for r in selected))
            for k in ['rgb_loss','ir_delta0_loss','ir_delta2000_loss']},group_ranges={})
        for path in ['rgb_vs_delta0','rgb_vs_delta2000','ir_delta0_vs_delta2000']:
            result['group_ranges'][path] = {}
            for group in groups:
                result['group_ranges'][path][group] = {}
                for key in ['left_norm','right_norm','dot','cosine','weighted_right_over_left_norm','signed_projection','negative_projection']:
                    values = [r[path][group][key] for r in selected if r[path][group][key] is not None]
                    result['group_ranges'][path][group][key] = dict(min=min(values) if values else None,
                        max=max(values) if values else None,defined_count=len(values))
        ranges.append(result)
    result = dict(status='complete',checks_passed=True,checks_scope='Implementation/state/source controls only, not independent render equality or positive reconstruction benefit.',
        optimizer_steps=0,original_grad_fields_all_none=True,original_model_loss_counters_flags_sampler_rng_unchanged=True,
        fixed_delta_unchanged=True,source_data_native_full_artifacts_unchanged=True,
        original_strict_failure_preserved=True,numerical_tolerance_added=False,
        official_test_pixels_loaded=False,main_validation_pixels_loaded=False,protocol_sha256=plan_sha,
        binding=binding,rows=rows,repeat_ranges=ranges,unused_checks=unused_checks,state_checks=state_checks,
        forward_calls=len(forward),native_passes_with_exact_values_layout_checks=2*len(forward),
        independently_unequal_image_calls=sum(not r['independent_image']['strict_bitwise_equal'] for r in forward),
        maximum_independent_image_difference=max(r['independent_image']['maximum_float_difference'] for r in forward),
        output_sha256={name:sha(OUT/name) for name in ['execution.json','state_before.json','state_after.json','forward_evidence.json','partial_summary.json']},
        peak_allocated_vram_mib=torch.cuda.max_memory_allocated()/2**20,elapsed=time.monotonic()-started,
        interpretation=plan['interpretation'],projection_scope=plan['projection_scope'])
    write(OUT/'result.json',result)
    print(json.dumps(dict(status='complete',result=str(OUT/'result.json'),rows=len(rows),optimizer_steps=0)),flush=True)
    Framework.teardown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true')
    mode.add_argument('--cpu-check',action='store_true')
    mode.add_argument('--run',action='store_true')
    parser.add_argument('--reviewed-full-complete-sha')
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.cpu_check:
        print(json.dumps(cpu_check()),flush=True)
    else:
        run(args.reviewed_full_complete_sha)
