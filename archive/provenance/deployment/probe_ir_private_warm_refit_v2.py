"""Warm-initialized centered IR refit v2; the cold driver and R10 stay unchanged."""
import argparse
import gc
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import Framework
from Implementations import Datasets
from Methods.FasterGS4D.FasterGS4DCudaBackend import diff_rasterize
from Methods.FasterGS4D.Renderer import extract_settings
from Methods.FasterGS4D.ResearchTemporalBasis import temporal_std, hermite_values
from Methods.FasterGS4D.Thermal import load_targets
from Methods.FasterGS4D.utils import rgb_to_sh0
from Optim.Losses.DSSIM import fused_dssim
from diagnose_round10_resume_rendering import snapshot, nested_record
from train_shared_features import rng_state, restore_rng

REPORTS = ROOT / 'reports/thermal_v2'
SOURCE = REPORTS / 'round10_feature_ir_s0'
DESIGN = REPORTS / 'ir_private_warm_refit_v2_design_20261106.md'
CONSTANT_REPORT = REPORTS / 'ir_constant_initialization_20261106.json'
COLD_RUN = REPORTS / 'ir_private_refit2000_20261106'
ARMS = ['appearance_only', 'appearance_private_opacity']
SEED = 0
FULL_STEPS = 2000
SMOKE_STEPS = 2
MIN_FREE_MIB = 6369


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(nested_record(value), sort_keys=True).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def verify_initialization_inputs(report):
    assert report['checks_passed'] and not report['check_used_to_select_q']
    assert not report['main_validation_used_for_statistics_or_evaluation'] and not report['official_test_pixels_loaded']
    assert report['fit_frames'] == 544 and report['check_frames'] == 96
    assert 0 < report['selected']['q'] < 1
    for name, expected in report['source_sha256'].items():
        assert sha(ROOT / name) == expected, name
    assert len(report['input_file_sha256']) == 640
    for files in report['input_file_sha256'].values():
        for name, expected in files.items():
            assert sha(ROOT / name) == expected, name


def theta0_from_q(q):
    return float(np.float32(np.log(q / (1 - q))))


def cpu_math(q_star):
    u = torch.tensor([[-1.1], [.3], [1.2]], dtype=torch.float64, device='cpu')
    basis = hermite_values(u).squeeze(-1)
    c = torch.arange(12, dtype=torch.float64, device='cpu').reshape(3, 4).div(30).requires_grad_()
    raw = torch.tensor([-.4, .2, -.1], dtype=torch.float64, device='cpu')
    delta = torch.tensor([.1, -.15, .05], dtype=torch.float64, device='cpu', requires_grad=True)

    q0 = torch.tensor(theta0_from_q(q_star), dtype=torch.float32, device='cpu').sigmoid().double()
    def compose(coefficients, offsets, centered=False):
        alpha = (raw + offsets).sigmoid()
        weights = alpha * torch.cat([torch.ones_like(alpha[:1]), (1 - alpha).cumprod(0)[:-1]])
        q = (basis * coefficients).sum(1).sigmoid()
        a = weights.sum()
        safe = torch.where(a > 0, a, a.new_ones(()))
        if centered:
            color = .5 + .5 * (q - q0)
            value = q0 + 2 * ((weights * color).sum() - .5 * a) / safe
        else:
            value = (weights * q).sum() / safe
        return torch.where(a > 0, value, q0)

    assert torch.autograd.gradcheck(compose, (c, delta), eps=1e-6, atol=1e-7, rtol=1e-5)
    assert torch.autograd.gradcheck(lambda a,b: compose(a,b,True), (c, delta), eps=1e-6, atol=1e-7, rtol=1e-5)
    direct = compose(c, delta)
    centered = compose(c, delta, True)
    gd = torch.autograd.grad(direct, (c, delta), retain_graph=True)
    gc = torch.autograd.grad(centered, (c, delta), retain_graph=True)
    errors = [float((a-b).abs().max()) for a,b in zip(gd,gc)]
    assert abs(float(direct.detach()-centered.detach())) < 1e-12 and max(errors) < 1e-12
    constant_c = torch.zeros_like(c)
    constant_c[:, 0] = torch.logit(q0)
    constant_c.requires_grad_()
    z = compose(constant_c, delta, True)
    assert abs(float(z.detach()-q0)) < 1e-15
    constant_opacity_gradient = torch.autograd.grad(z, delta)[0]
    assert float(constant_opacity_gradient.abs().max()) < 1e-15
    assert torch.equal(raw, raw + torch.zeros_like(raw))
    zero_a = torch.tensor(0., dtype=torch.float64, device='cpu')
    zero_safe = torch.where(zero_a > 0, zero_a, zero_a.new_ones(()))
    fallback = torch.where(zero_a > 0, zero_a / zero_safe, q0)
    assert fallback == q0 and torch.isfinite(fallback)
    result = dict(checks_passed=True, double_gradcheck=True, constant_field_value=float(z.detach()),
                  constant_field_opacity_gradient_max=float(constant_opacity_gradient.abs().max()),
                  zero_delta_raw_opacity_bitwise_equal=True, exact_zero_support_fallback=float(fallback),
                  direct_centered_value_absolute_error=abs(float(direct.detach()-centered.detach())),
                  direct_centered_gradient_max_absolute_errors=errors,
                  q_star=q_star, theta0_float32=theta0_from_q(q_star), cpu_q0_float32=float(q0),
                  positive_support_denominator_has_no_epsilon=True, optimizer_steps=0)
    print(json.dumps(dict(stage='cpu_math', **result)), flush=True)
    return result


def replay(indices, count):
    trace = []
    for epoch in range((count + len(indices) - 1) // len(indices)):
        order = np.random.default_rng(np.random.SeedSequence([SEED, epoch])).permutation(len(indices))
        trace.extend(indices[int(i)] for i in order)
    return trace[:count]


def trace_hash(trace):
    return hashlib.sha256(np.asarray(trace, dtype='<i4').tobytes()).hexdigest()


class ExternalIRField:
    """External probe parameters; nothing is registered on the frozen trainer."""
    def __init__(self, trainer, private_opacity, q_star):
        self.trainer = trainer
        gs = trainer.model.gaussians
        self.coefficients = torch.nn.Parameter(torch.zeros((len(gs.spatial_means), 4), device=gs.spatial_means.device))
        self.theta0 = theta0_from_q(q_star)
        with torch.no_grad():
            self.coefficients[:, 0].fill_(self.theta0)
            self.q0 = self.coefficients[:, :1].sigmoid()[0, 0].detach().clone()
        self.initializing = False
        self.initial_constant_audit = dict(images=0, maximum_constant_scalar_error=0., maximum_constant_image_error=0.)
        self.delta = torch.nn.Parameter(torch.zeros_like(gs.raw_opacities)) if private_opacity else None
        self.geometry = dict(spatial_means=gs.spatial_means.detach(), temporal_means=gs.temporal_means.detach(),
            spatial_scales=gs.raw_spatial_scales.detach(), temporal_scales=gs.raw_temporal_scales.detach(),
            left_isoclinic_rotations=gs.raw_left_isoclinic_rotations.detach(),
            right_isoclinic_rotations=gs.raw_right_isoclinic_rotations.detach())
        self.original_opacity = gs.raw_opacities.detach()
        self.rest = gs.sh_coefficients_rest.detach()
        with torch.no_grad():
            self.sigma = temporal_std(self.geometry['left_isoclinic_rotations'], self.geometry['right_isoclinic_rotations'],
                                      self.geometry['spatial_scales'], self.geometry['temporal_scales'])

    def parameters(self):
        return [self.coefficients] + ([self.delta] if self.delta is not None else [])

    def scalar_raster(self, view, diagnostic=False):
        u = ((float(view.timestamp) - self.geometry['temporal_means']) / self.sigma).clamp(-3, 3)
        q = (self.coefficients * hermite_values(u).squeeze(-1)).sum(1, keepdim=True).sigmoid()
        encoded = .5 + .5 * (q - self.q0)
        if self.initializing:
            assert torch.equal(q, self.q0.expand_as(q)), 'Actual initialized sigmoid differs from recorded float32 q0'
            assert torch.equal(encoded, torch.full_like(encoded, .5)), 'Initial encoded colors must be exact .5'
        color = torch.cat([q if diagnostic else encoded, torch.ones_like(q), encoded], dim=1)
        opacity = self.original_opacity if self.delta is None else self.original_opacity + self.delta
        raster = diff_rasterize(**self.geometry, opacities=opacity,
            sh_coefficients_0=rgb_to_sh0(color)[:, None].contiguous(), sh_coefficients_rest=self.rest,
            densification_info=torch.empty(0), rasterizer_settings=extract_settings(view, 1, q.new_zeros(3)))
        alpha = raster[1]
        safe_alpha = torch.where(alpha > 0, alpha, torch.ones_like(alpha))
        conditional = torch.where(alpha > 0, self.q0 + 2 * (raster[2] - .5 * alpha) / safe_alpha, self.q0)
        if diagnostic:
            direct = torch.where(alpha > 0, raster[0] / safe_alpha, self.q0)
            return conditional, alpha, direct
        return conditional, alpha

    def observation(self, conditional, view, return_palette=False):
        # Bounds are mathematical for positive alpha. Track float excursions before enforcing them.
        value = conditional.clamp(0, 1) * 255
        index = value.floor().long().clamp(0, 254)
        fraction = value - index
        model = self.trainer.model
        palette = model.thermal_palette.detach()
        rgb = (palette[index] * (1 - fraction[..., None]) + palette[index + 1] * fraction[..., None]).permute(2, 0, 1).contiguous()
        rig = int(model.thermal_observation_rigs[view.global_frame_idx])
        theta = model.thermal_observation_affines[rig, round(float(view.timestamp) * 735)].detach()
        grid = F.affine_grid(theta[None], (1, *rgb.shape), align_corners=False)
        image = F.grid_sample(rgb[None], grid, align_corners=False)[0][:, 40:-40, 48:-48]
        return (image, grid, rgb) if return_palette else (image, grid)

    def render(self, view):
        conditional, alpha = self.scalar_raster(view)
        image, grid = self.observation(conditional, view)
        if self.initializing:
            expected, _ = self.observation(self.q0.expand_as(conditional), view)
            scalar_error = float((conditional - self.q0).abs().max())
            image_error = float((image - expected).abs().max())
            self.initial_constant_audit['images'] += 1
            self.initial_constant_audit['maximum_constant_scalar_error'] = max(scalar_error, self.initial_constant_audit['maximum_constant_scalar_error'])
            self.initial_constant_audit['maximum_constant_image_error'] = max(image_error, self.initial_constant_audit['maximum_constant_image_error'])
            assert torch.equal(conditional, self.q0.expand_as(conditional)) and torch.equal(image, expected), 'Retain strict initial constant mismatch'
        warped_alpha = F.grid_sample(alpha[None, None], grid, align_corners=False)[0, 0, 40:-40, 48:-48]
        return image, dict(alpha=warped_alpha, below=(conditional.detach() < 0).sum(), above=(conditional.detach() > 1).sum())


@torch.no_grad()
def evaluate(field, subsets, views, targets):
    result = {}
    hashes = {}
    for subset, indices in subsets.items():
        rows = []
        for position, frame in enumerate(indices):
            prediction, support = field.render(views[frame])
            prediction = prediction.clamp(0, 1)
            target = targets[frame, :, 40:-40, 48:-48].to(prediction) / 255
            error = (prediction - target) * 255
            mse = float(error.square().mean())
            rows.append(dict(frame=frame, psnr=float(-10 * (error.square().mean() / 255**2).clamp_min(1e-12).log10()),
                ssim=float(1 - fused_dssim(prediction, target)), mae=float(error.abs().mean()), mse=mse,
                mean_alpha=float(support['alpha'].mean()), zero_alpha_pixels=int((support['alpha'] == 0).sum()),
                preclamp_scalar_below_zero_pixels=int(support['below']), preclamp_scalar_above_one_pixels=int(support['above'])))
            hashes[str(frame)] = hashlib.sha256(prediction.cpu().contiguous().numpy().tobytes()).hexdigest()
            if (position + 1) % 128 == 0 or position + 1 == len(indices):
                print(json.dumps(dict(stage='evaluation', arm=ARMS[int(field.delta is not None)],
                                      subset=subset, processed=position + 1, total=len(indices))), flush=True)
        result[subset] = dict(frames=len(rows), psnr=float(np.mean([r['psnr'] for r in rows])),
            ssim=float(np.mean([r['ssim'] for r in rows])), mae=float(np.mean([r['mae'] for r in rows])),
            mse=float(np.mean([r['mse'] for r in rows])), mean_alpha=float(np.mean([r['mean_alpha'] for r in rows])),
            zero_alpha_pixels=sum(r['zero_alpha_pixels'] for r in rows), frame_rows=rows)
    return result, hashes


def native_gradient_check(trainer, view, target, out, q_star):
    saved_rng = rng_state()
    field = ExternalIRField(trainer, private_opacity=True, q_star=q_star)
    with torch.no_grad():
        ids = torch.arange(len(field.coefficients), device=field.coefficients.device, dtype=torch.float32)
        field.coefficients[:, 0] += .3 * (ids * .013).sin()
        field.coefficients[:, 1] = .1 * (ids * .017).cos()
        field.coefficients[:, 2] = .07 * (ids * .019).sin()
    centered, _, direct = field.scalar_raster(view, diagnostic=True)
    centered_image, _, centered_palette = field.observation(centered, view, return_palette=True)
    direct_image, _, direct_palette = field.observation(direct, view, return_palette=True)
    desired = target.to(centered_image).double() / 255
    centered_grads = torch.autograd.grad((centered_image.double()-desired).square().mean(), field.parameters(), retain_graph=True)
    direct_grads = torch.autograd.grad((direct_image.double()-desired).square().mean(), field.parameters())
    equivalence = dict(max_scalar_difference=float((centered-direct).abs().max()),
        max_normalized_palette_rgb_difference=float((centered_palette-direct_palette).abs().max()),
        max_normalized_rgb_difference=float((centered_image-direct_image).abs().max()),
        relative_gradient_l2_difference={name: float((a-b).norm()/torch.maximum(a.norm(),b.norm()).clamp_min(1e-20))
            for name,a,b in zip(['appearance','private_opacity'],centered_grads,direct_grads)},
        method='Common native pass [q,1,centered_color]; direct and centered decoders see identical primitive order and weights.')
    equivalence['checks_passed'] = equivalence['max_scalar_difference'] <= 1e-5 and max(equivalence['max_normalized_palette_rgb_difference'], equivalence['max_normalized_rgb_difference']) <= 1e-4 and max(equivalence['relative_gradient_l2_difference'].values()) <= 1e-3
    write(out / 'native_centered_equivalence.json', equivalence)
    assert equivalence['checks_passed'], equivalence
    del centered, direct, centered_image, direct_image, centered_palette, direct_palette, centered_grads, direct_grads
    def objective():
        image, _ = field.render(view)
        return (image.double() - target.to(image).double() / 255).square().mean()
    loss = objective()
    grads = torch.autograd.grad(loss, field.parameters())
    tests = {}
    for name, parameter, gradient in zip(['appearance', 'private_opacity'], field.parameters(), grads):
        assert torch.isfinite(gradient).all() and float(gradient.norm()) > 0, name
        index = int(gradient.abs().flatten().argmax())
        analytic = float(gradient.flatten()[index])
        before = float(parameter.flatten()[index])
        results = []
        with torch.no_grad():
            for epsilon in [1e-2, 3e-3, 1e-3]:
                parameter.flatten()[index] = before + epsilon
                plus = float(objective())
                parameter.flatten()[index] = before - epsilon
                minus = float(objective())
                parameter.flatten()[index] = before
                numerical = (plus - minus) / (2 * epsilon)
                results.append(dict(epsilon=epsilon, analytic=analytic, numerical=numerical,
                    relative_error=abs(analytic - numerical) / max(abs(analytic), abs(numerical), 1e-12)))
        tests[name] = dict(gradient_norm=float(gradient.norm()), parameter_flat_index=index, finite_differences=results,
                          passed=any(r['relative_error'] < .05 for r in results))
    result = dict(frame=view.frame_idx, finite_differences=tests, objective='Double-reduced MSE on the train-only IR safe crop',
        criterion='At least one of the predeclared epsilons 0.01, 0.003, 0.001 has relative derivative error below 5% for each parameter family.',
        frozen_model_grads_all_none=all(p.grad is None for p in trainer.model.parameters()),
        optimizer_steps=0, disposable_nonconstant_external_instance=True,
        checks_passed=all(v['passed'] for v in tests.values()))
    del grads, loss, field
    gc.collect(); torch.cuda.empty_cache()
    restore_rng(saved_rng)
    result['rng_restored'] = digest(rng_state()) == digest(saved_rng)
    write(out / 'native_gradient_audit.json', result)
    assert result['checks_passed'] and result['frozen_model_grads_all_none'] and result['rng_restored'], result
    print(json.dumps(dict(stage='native_gradient', checks_passed=True,
        relative_errors={k: [r['relative_error'] for r in v['finite_differences']] for k, v in tests.items()})), flush=True)
    return result


def run(phase, reviewed_smoke):
    constant_report = read(CONSTANT_REPORT)
    verify_initialization_inputs(constant_report)
    q_star = constant_report['selected']['q']
    math_audit = cpu_math(q_star)
    if phase == 'math':
        return
    assert DESIGN.exists()
    free_mib = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).splitlines()[0])
    assert free_mib >= MIN_FREE_MIB, f'GPU headroom {free_mib} MiB < {MIN_FREE_MIB}'
    if phase == 'full':
        assert reviewed_smoke is not None, 'Full refit requires an explicitly selected reviewed smoke directory'
        smoke = read(reviewed_smoke / 'complete.json')
        smoke_protocol = read(reviewed_smoke / 'protocol.json')
        assert smoke['checks_passed'] and smoke['phase'] == 'smoke' and smoke['steps_per_arm'] == SMOKE_STEPS
        assert smoke['source_sha256'] == sha(Path(__file__)) and smoke['design_sha256'] == sha(DESIGN)
        assert smoke['checkpoint_sha256'] == sha(SOURCE / 'prefix.train')
    out = REPORTS / ('ir_private_warm_refit_v2_smoke_20261106' if phase == 'smoke' else 'ir_private_warm_refit_v2_2000_20261106')
    out.mkdir(exist_ok=False)
    steps = SMOKE_STEPS if phase == 'smoke' else FULL_STEPS
    source_protocol = read(SOURCE / 'protocol.json')
    assert not source_protocol['official_test_used']
    original_indices = source_protocol['training_indices']
    fit = [i for i in original_indices if i % 64 >= 8]
    check = [i for i in original_indices if i % 64 < 8]
    assert len(fit) == 544 and len(check) == 96 and set(fit).isdisjoint(check)
    assert set(fit + check) == set(original_indices) and not set(fit + check) & set(source_protocol['validation_indices'])
    assert constant_report['split']['fit_indices'] == fit and constant_report['split']['check_indices'] == check
    assert source_protocol['arguments']['ir_crop_x'] == 48 and source_protocol['arguments']['ir_crop_y'] == 40
    for path, expected in source_protocol['source_sha256'].items():
        assert sha(ROOT / path) == expected, path
    trace = replay(fit, steps)
    sources = {str(path.relative_to(ROOT)): sha(path) for path in [Path(__file__),
        ROOT / 'deployment/diagnose_round10_resume_rendering.py', ROOT / 'deployment/train_shared_features.py',
        ROOT / 'src/Methods/FasterGS4D/ResearchTemporalBasis.py', ROOT / 'src/Methods/FasterGS4D/Thermal.py',
        ROOT / 'src/Methods/FasterGS4D/Renderer.py', ROOT / 'src/Methods/FasterGS4D/utils.py',
        ROOT / 'src/Optim/Losses/DSSIM.py', DESIGN, CONSTANT_REPORT,
        ROOT / 'deployment/probe_ir_private_refit.py', ROOT / 'deployment/probe_ir_constant_initialization.py',
        COLD_RUN / 'protocol.json', COLD_RUN / 'complete.json']}
    if phase == 'full':
        assert sources == smoke_protocol['source_sha256'], 'Full probe dependencies differ from reviewed smoke'
        assert source_protocol['source_sha256'] == smoke_protocol['frozen_training_source_sha256']
        assert sha(SOURCE / 'prefix.train') == smoke_protocol['checkpoint_sha256']
        assert fit == smoke_protocol['fit_indices'] and check == smoke_protocol['check_indices']
        assert constant_report['input_file_sha256'] == smoke_protocol['input_file_sha256']
    protocol = dict(phase=phase, seed=SEED, steps_per_arm=steps, arms=ARMS, fit_indices=fit, check_indices=check,
        appearance_lr=.0025, private_opacity_lr_expected=.05, adam_betas=[.9, .999], adam_epsilon=1e-8,
        readout='single native pass [c,1,c], c=.5+.5*(q-q0); q0+2*(N-.5*A)/A for A>0, otherwise q0; palette then frozen affine warp',
        checkpoint_sha256=sha(SOURCE / 'prefix.train'), source_sha256=sources, design_sha256=sha(DESIGN),
        frozen_training_source_sha256=source_protocol['source_sha256'], launch_free_vram_mib=free_mib,
        expected_sampling_sha256=trace_hash(trace), fitted_q_star=q_star, theta0_float32=theta0_from_q(q_star),
        initialization_report_sha256=sha(CONSTANT_REPORT), input_file_sha256=constant_report['input_file_sha256'],
        initialization_source_sha256=constant_report['source_sha256'], input_manifest_sha256=constant_report['input_manifest_sha256'],
        zero_support_boundary_change='Fallback is q0 rather than cold-probe 0.5; no pixels are removed.',
        finite_difference_epsilons=[.01, .003, .001], finite_difference_relative_error_bound=.05,
        no_frozen_model_optimizer_steps=True, main_validation_used=False, official_test_used=False,
        check_scope='Holdout for the new external parameters only; the frozen source model previously saw all 640 optimization images.',
        inference_target='IR pseudocolor representation only; not physical temperature, radiance, or RGB reconstruction benefit.')
    write(out / 'protocol.json', protocol)
    write(out / 'cpu_math_audit.json', math_audit)
    sys.argv = [sys.argv[0]]
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml', require_custom_config=True)
    torch.set_num_threads(2)
    dataset = Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE, path=Framework.config.DATASET.PATH)
    views = {v.frame_idx: v for v in dataset.data['train']}
    targets = load_targets(dataset.dataset_path, 'dataset/dtg/HairDryerDark/thermal')
    trainer = torch.load(SOURCE / 'prefix.train', weights_only=False)
    assert trainer.model.num_iterations_trained == 30000
    trainer.model.eval()
    before = snapshot(trainer)
    assert all(p.grad is None for p in trainer.model.parameters())
    write(out / 'frozen_state_before.json', before)
    opacity_groups = [g for g in trainer.model.gaussians.optimizer.param_groups if g['name'] == 'opacities']
    assert len(opacity_groups) == 1
    opacity_lr = float(opacity_groups[0]['lr']); assert opacity_lr == .05
    protocol.update(private_opacity_lr_actual=opacity_lr, gaussians=len(trainer.model.gaussians.spatial_means),
                    appearance_parameters=4 * len(trainer.model.gaussians.spatial_means),
                    additional_opacity_parameters=len(trainer.model.gaussians.spatial_means))
    import FasterGS4DCudaBackend._C as native
    protocol['native_binary_sha256'] = sha(Path(native.__file__))
    protocol['runtime'] = dict(torch=torch.__version__, cuda=torch.version.cuda, numpy=np.__version__,
                               gpu=torch.cuda.get_device_name())
    if phase == 'full':
        assert protocol['native_binary_sha256'] == smoke['native_binary_sha256']
        assert protocol['native_binary_sha256'] == smoke_protocol['native_binary_sha256']
        assert protocol['runtime'] == smoke_protocol['runtime']
    write(out / 'protocol.json', protocol)
    if phase == 'smoke':
        native_gradient_check(trainer, views[fit[0]], targets[fit[0], :, 40:-40, 48:-48], out, q_star)
        assert snapshot(trainer) == before
    initial_hashes = None
    summary = {}
    for arm in ARMS:
        arm_out = out / arm; arm_out.mkdir()
        random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
        initial_rng_sha = digest(rng_state())
        field = ExternalIRField(trainer, arm == 'appearance_private_opacity', q_star)
        q0_record = dict(q_star=q_star, theta0_float32=field.theta0, q0_float32=float(field.q0),
            theta0_float32_bytes_sha256=hashlib.sha256(np.asarray(field.theta0,dtype='<f4').tobytes()).hexdigest(),
            q0_float32_bytes_sha256=hashlib.sha256(np.asarray(float(field.q0),dtype='<f4').tobytes()).hexdigest())
        if phase == 'full':
            assert q0_record == smoke['arms'][arm]['initialization'], 'Float32 initialization differs from reviewed smoke'
        initial_appearance_sha = digest(field.coefficients)
        groups = [dict(params=[field.coefficients], lr=.0025, name='appearance')]
        if field.delta is not None:
            groups.append(dict(params=[field.delta], lr=opacity_lr, name='private_opacity'))
        optimizer = torch.optim.Adam(groups, betas=(.9, .999), eps=1e-8, weight_decay=0)
        assert not optimizer.state and torch.count_nonzero(field.coefficients[:, 1:]) == 0
        assert torch.equal(field.coefficients[:, 0], torch.full_like(field.coefficients[:, 0], field.theta0))
        if field.delta is not None:
            assert torch.count_nonzero(field.delta) == 0
            assert torch.equal(field.original_opacity, field.original_opacity + field.delta.detach())
        field.initializing = True
        initial, hashes = evaluate(field, {'fit': fit, 'check': check}, views, targets)
        field.initializing = False
        assert field.initial_constant_audit['images'] == 640
        baseline_difference = {subset: dict(
            mean_frame_psnr=initial[subset]['psnr']-constant_report['evaluations']['fit_optimal'][subset]['mean_frame_psnr'],
            mae=initial[subset]['mae']-constant_report['evaluations']['fit_optimal'][subset]['pooled_mae'],
            mse=initial[subset]['mse']-constant_report['evaluations']['fit_optimal'][subset]['pooled_mse']) for subset in ['fit','check']}
        write(arm_out / 'initial_constant_audit.json', dict(**q0_record, **field.initial_constant_audit,
            differences_from_float64_cpu_q_star_baseline=baseline_difference,
            scope='Exact comparison uses representable GPU q0 through identical palette/warp; original CPU q* baseline is retained without replacement.'))
        write(arm_out / 'initial.json', initial)
        write(arm_out / 'initial_image_sha256.json', hashes)
        if initial_hashes is None:
            initial_hashes = hashes
        else:
            same = initial_hashes == hashes
            write(out / 'initial_equivalence.json', dict(strict_bitwise_equal=same, images=640,
                changed_frames=[k for k in hashes if initial_hashes[k] != hashes[k]],
                zero_delta_raw_opacity_equal=True, constant_q_per_gaussian=float(field.q0)))
            assert same, 'Preserve initial rendering mismatch; do not silently relax equality'
        actual_trace = []
        started = time.monotonic()
        for step, frame in enumerate(trace, 1):
            optimizer.zero_grad(set_to_none=True)
            image, _ = field.render(views[frame])
            target = targets[frame, :, 40:-40, 48:-48].to(image) / 255
            loss = .8 * (image - target).abs().mean() + .2 * fused_dssim(image, target)
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in field.parameters())
            optimizer.step()
            actual_trace.append(frame)
            if step <= 2 or step % 100 == 0 or step == steps:
                row = dict(step=step, frame=frame, loss=float(loss.detach()), elapsed=time.monotonic() - started,
                    appearance_gradient_norm=float(field.coefficients.grad.norm()),
                    private_opacity_gradient_norm=float(field.delta.grad.norm()) if field.delta is not None else None)
                with (arm_out / 'training.jsonl').open('a') as stream:
                    stream.write(json.dumps(row) + '\n')
                print(json.dumps(dict(arm=arm, **row)), flush=True)
            del image, target, loss
        optimizer.zero_grad(set_to_none=True)
        assert actual_trace == trace
        external_states = {}
        for group in optimizer.param_groups:
            for parameter in group['params']:
                state = optimizer.state[parameter]
                assert torch.isfinite(parameter).all() and int(state['step']) == steps
                assert all(torch.isfinite(state[k]).all() and state[k].shape == parameter.shape for k in ['exp_avg', 'exp_avg_sq'])
                external_states[group['name']] = int(state['step'])
        final, _ = evaluate(field, {'fit': fit, 'check': check}, views, targets)
        write(arm_out / 'final_metrics.json', final)
        sampling = dict(draws=len(actual_trace), trace_sha256=trace_hash(actual_trace), frames=actual_trace)
        write(arm_out / 'sampling_audit.json', sampling)
        delta_distribution = None
        if field.delta is not None:
            values = field.delta.detach().flatten()
            delta_distribution = dict(min=float(values.min()), max=float(values.max()),
                mean=float(values.mean()), absolute_mean=float(values.abs().mean()),
                quantiles_0_10_50_90_100=torch.quantile(values, values.new_tensor([0, .1, .5, .9, 1])).cpu().tolist())
        torch.save(dict(appearance=field.coefficients.detach(), private_opacity_delta=field.delta.detach() if field.delta is not None else None,
                        optimizer=optimizer.state_dict(), step=steps, q0=field.q0, theta0=field.theta0,
                        source_checkpoint_sha256=protocol['checkpoint_sha256']), arm_out / 'external_parameters.pt')
        assert all(p.grad is None for p in trainer.model.parameters())
        after = snapshot(trainer)
        write(arm_out / 'frozen_state_after.json', after)
        assert before == after, 'External optimization changed frozen model/optimizer/sampler state'
        record = dict(completed_steps=steps, optimizer_steps=external_states,
            initialization=q0_record, strict_initial_constant_audit=field.initial_constant_audit,
            initial_rng_sha256=initial_rng_sha, initial_appearance_sha256=initial_appearance_sha,
            actual_sampling_sha256=sampling['trace_sha256'],
            frozen_model_optimizer_sampler_state_unchanged=True, frozen_model_gradients_all_none=True,
            private_opacity_delta_distribution=delta_distribution,
            initial={subset: {k: v for k, v in value.items() if k != 'frame_rows'} for subset, value in initial.items()},
            final={subset: {k: v for k, v in value.items() if k != 'frame_rows'} for subset, value in final.items()})
        write(arm_out / 'complete.json', record)
        summary[arm] = record
        if field.delta is not None:
            del values
        del field, optimizer, groups, group, parameter, state
        gc.collect(); torch.cuda.empty_cache()
    assert summary[ARMS[0]]['initial_rng_sha256'] == summary[ARMS[1]]['initial_rng_sha256']
    assert summary[ARMS[0]]['initial_appearance_sha256'] == summary[ARMS[1]]['initial_appearance_sha256']
    assert summary[ARMS[0]]['initialization'] == summary[ARMS[1]]['initialization']
    assert summary[ARMS[0]]['actual_sampling_sha256'] == summary[ARMS[1]]['actual_sampling_sha256'] == trace_hash(trace)
    assert sha(SOURCE / 'prefix.train') == protocol['checkpoint_sha256']
    for path, expected in source_protocol['source_sha256'].items():
        assert sha(ROOT / path) == expected, path
    for path, expected in sources.items():
        assert sha(ROOT / path) == expected, path
    verify_initialization_inputs(constant_report)
    if phase == 'full':
        assert trace_hash(trace) == read(COLD_RUN / 'complete.json')['sampling_sha256']
    result = dict(checks_passed=True, phase=phase, steps_per_arm=steps, fit_frames=544, check_frames=96,
        strict_initial_image_equality=True, frozen_model_optimizer_sampler_state_unchanged=True,
        original_checkpoint_file_unchanged=True, source_sha256=sha(Path(__file__)), design_sha256=sha(DESIGN),
        checkpoint_sha256=protocol['checkpoint_sha256'], native_binary_sha256=protocol['native_binary_sha256'],
        initialization_report_sha256=sha(CONSTANT_REPORT), input_manifest_sha256=constant_report['input_manifest_sha256'],
        sampling_sha256=trace_hash(trace), peak_allocated_vram_mib=torch.cuda.max_memory_allocated() / 2**20,
        arms=summary, main_validation_used=False, official_test_used=False,
        scope='IR-only external representation probe; check frames were seen by the frozen source model. No RGB quality benefit is measured or claimed.')
    write(out / 'complete.json', result)
    print(json.dumps(result, indent=2), flush=True)
    Framework.teardown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['math', 'smoke', 'full'], default='math')
    parser.add_argument('--reviewed-smoke', type=Path)
    args = parser.parse_args()
    run(args.phase, args.reviewed_smoke)
