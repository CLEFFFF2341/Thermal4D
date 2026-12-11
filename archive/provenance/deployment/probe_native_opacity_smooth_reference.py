"""Independent tiny-scene opacity reference. CPU checks/prepare never import CUDA backend.

Only --run can allocate CUDA tensors. No optimizer, model, geometry differentiation,
extension compilation, training, or modification of prior experiment artifacts.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports/thermal_v2'
DESIGN = REPORTS / 'native_opacity_smooth_micro_reference_proposal_20261106.md'
DESIGN_SHA = '8a0b0b9e54c4bbf2ea20fd88d4559ab8bffbbed1df9d648782258c52aecfab9f'
OLD_MANIFEST = REPORTS / 'stable_backend_v1/source_manifest.json'
OLD_MANIFEST_SHA = 'b55497f5a42c574c8f643b0840d7476e2edbab125b53d6dadd9179ced24af818'
BACKEND = ROOT / 'src/Methods/FasterGS4D/FasterGS4DCudaBackend/FasterGS4DCudaBackend'
NATIVE = ROOT / '.conda/nerficg/Lib/site-packages/FasterGS4DCudaBackend/_C.cp311-win_amd64.pyd'
NATIVE_SHA = 'a6f3241896769cee804dcdcac7b87c08a7cd75f1e2410fd389e28ef8263ff042'
DEFAULT_CPU = REPORTS / 'native_opacity_smooth_reference_cpu_checks_v2_20261106.json'
DEFAULT_RUN = REPORTS / 'native_opacity_smooth_reference_20261106'
PROTECTED_EVIDENCE = {
    'reports/thermal_v2/ir_feature_conditioned_opacity_smoke_20261106/native_gradient_audit.json':
        '1390c3f37b9002aea86b851ee77676701f6da417a6f48ea80d026ead823f4aa7',
    'reports/thermal_v2/ir_feature_conditioned_opacity_smoke_20261106/execution_failure.json':
        'cc52496ba98bff46c14b6703902409b571135506b7a1dd548c9ec03729e921cd',
    'reports/thermal_v2/ir_feature_conditioned_opacity_smoke_failure_audit_20261106.json':
        '44038a90dd3bb1e735a3cf03d161ce9841494c9365c2aca5caf675475bf77d83',
}
EPSILONS = (.01, .003, .001)
LOSSES = ('linear', 'mse')
REPEATS = 5
F32, F64 = torch.float32, torch.float64
TOLERANCES = dict(explicit_atol=1e-12, explicit_rtol=1e-10,
    gradcheck_eps=1e-6, gradcheck_atol=1e-9, gradcheck_rtol=1e-6,
    forward_max_abs=2e-6, native_gradient_atol=2e-7, native_gradient_rtol=.002,
    same_graph_atol=1e-8, same_graph_weighted_rtol=2e-6,
    native_fd_atol=1e-6, native_fd_rtol=.005)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_new(path, obj):
    """Never replace any previous source, result, protocol, or failure record."""
    path = Path(path)
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(json_safe(obj), handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def json_safe(value):
    """Preserve nonfinite native numeric failures explicitly, without invalid JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    return value


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def tensor_record(tensor):
    value = tensor.detach().cpu().contiguous()
    assert torch.isfinite(value).all()
    return dict(shape=list(value.shape), dtype=str(value.dtype), values=value.tolist(),
        raw_bytes_sha256=hashlib.sha256(value.numpy().tobytes()).hexdigest())


def scene_record(scene):
    return {key: tensor_record(value) if torch.is_tensor(value) else value
            for key, value in scene.items()}


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        ensure_ascii=False, allow_nan=False).encode('utf-8')).hexdigest()


def f32_scalar(value):
    return float(torch.tensor(value, dtype=F32, device='cpu'))


def verify_sources():
    """File reads only: no native import and no CUDA runtime initialization."""
    assert sha(DESIGN) == DESIGN_SHA, 'Proposal changed'
    assert sha(OLD_MANIFEST) == OLD_MANIFEST_SHA, 'Original source manifest changed'
    result = {name.replace('\\', '/'): value for name, value in
              read(OLD_MANIFEST)['original_source_sha256'].items()}
    assert len(result) == 23
    for name, expected in result.items():
        assert sha(ROOT / name) == expected, name
    assert sha(NATIVE) == NATIVE_SHA, 'Installed original native binary changed'
    for path in (Path(__file__), DESIGN, OLD_MANIFEST, NATIVE):
        result[rel(path)] = sha(path)
    return result


def verify_manifest(values):
    for name, expected in values.items():
        assert sha(ROOT / name) == expected, name


def make_scene(n):
    assert n in (2, 3)
    cpu = dict(dtype=F64, device='cpu')
    means = torch.tensor([[0, 0, 2], [1/32, -1/32, 3], [-1/24, 1/24, 4]], **cpu)[:n]
    depths = means[:, 2]
    scales = torch.stack([depths/24, depths/24, depths/48], dim=1)
    colors = torch.tensor([[.8, .2, .1], [.1, .7, .3], [.2, .3, .9]], **cpu)[:n]
    p = torch.tensor([.25, .4, .55], **cpu)[:n]
    c0 = f32_scalar(.28209479177387814)
    return dict(n=n, spatial_means=means.float().contiguous(),
        temporal_means=torch.full((n, 1), .25, dtype=F32, device='cpu'),
        spatial_scales=scales.log().float().contiguous(),
        temporal_scales=torch.full((n, 1), math.log(.5), dtype=F64, device='cpu').float(),
        left_isoclinic_rotations=torch.tensor([[1., 0, 0, 0]]*n, dtype=F32, device='cpu'),
        right_isoclinic_rotations=torch.tensor([[1., 0, 0, 0]]*n, dtype=F32, device='cpu'),
        raw_opacities=(p/(1-p)).log().float().reshape(n, 1).contiguous(),
        sh_coefficients_0=((colors-.5)/c0).float()[:, None].contiguous(),
        sh_coefficients_rest=torch.empty((n, 0, 3), dtype=F32, device='cpu'),
        features=torch.tensor([[.25, .5, 1, 1.5, 2], [1.5, .25, .75, 2, .5],
            [.75, 1.5, .25, .5, 1]], dtype=F32, device='cpu')[:n].contiguous(),
        w2c=torch.eye(4, dtype=F32, device='cpu'),
        cam_position=torch.zeros(3, dtype=F32, device='cpu'),
        bg_color=torch.tensor([.05, .10, .15], dtype=F32, device='cpu'),
        camera=dict(active_sh_bases=1, width=48, height=48, focal_x=48., focal_y=48.,
            center_x=24., center_y=24., near_plane=f32_scalar(.1), far_plane=10., timestamp=.25),
        roi_xyxy=[22, 22, 26, 26],
        constants=dict(c0=c0, dilation=f32_scalar(.3), min_alpha=f32_scalar(1/255),
            min_cov_det=f32_scalar(1e-6), one_minus_alpha_eps=f32_scalar(1e-6),
            transmittance_threshold=f32_scalar(1e-4)))


def design_matrix(scene, dtype=F64):
    f = scene['features'].to(device='cpu', dtype=dtype)
    return torch.cat([torch.ones_like(f[:, :1]), f], dim=1)


def conditioned_raw(raw0, features, beta):
    """Shared CPU/GPU expression; no normalization, geometry gradients, or matmul/TF32."""
    return raw0.reshape(-1) + beta[0] + (features*beta[None, 1:]).sum(dim=1)


def geometry(scene, dtype):
    """Independent projection from stored inputs; identity/time-mean specialization only."""
    assert dtype in (F32, F64)
    n, camera = scene['n'], scene['camera']
    get = lambda name: scene[name].detach().to(device='cpu', dtype=dtype)
    identity = torch.tensor([[1., 0, 0, 0]]*n, dtype=dtype, device='cpu')
    assert torch.equal(get('left_isoclinic_rotations'), identity)
    assert torch.equal(get('right_isoclinic_rotations'), identity)
    assert torch.equal(get('w2c'), torch.eye(4, dtype=dtype, device='cpu'))
    assert bool((get('temporal_means') == camera['timestamp']).all())
    means, scales = get('spatial_means'), get('spatial_scales')
    cov3 = torch.diag_embed((2*scales).exp())
    temporal_variance = (2*get('temporal_scales').flatten()).exp()
    dt = camera['timestamp']-get('temporal_means').flatten()
    marginal = (-.5*dt.square()/temporal_variance).exp()
    xyz = means @ get('w2c')[:3, :3].T + get('w2c')[:3, 3]
    z = xyz[:, 2]
    normalized = xyz[:, :2]/z[:, None]
    x, y = normalized.unbind(1)
    clip_x = ((-.15*camera['width']-camera['center_x'])/camera['focal_x'],
              (1.15*camera['width']-camera['center_x'])/camera['focal_x'])
    clip_y = ((-.15*camera['height']-camera['center_y'])/camera['focal_y'],
              (1.15*camera['height']-camera['center_y'])/camera['focal_y'])
    xc, yc = x.clamp(*clip_x), y.clamp(*clip_y)
    j = torch.zeros((n, 2, 3), dtype=dtype, device='cpu')
    j[:, 0, 0] = camera['focal_x']/z
    j[:, 0, 2] = -j[:, 0, 0]*xc
    j[:, 1, 1] = camera['focal_y']/z
    j[:, 1, 2] = -j[:, 1, 1]*yc
    jw = j @ get('w2c')[:3, :3]
    cov2 = jw @ cov3 @ jw.transpose(-1, -2)
    cov2 = cov2 + scene['constants']['dilation']*torch.eye(2, dtype=dtype, device='cpu')
    determinant = cov2[:, 0, 0]*cov2[:, 1, 1]-cov2[:, 0, 1].square()
    # Mathematical inverse, independent of the CUDA preprocessing buffers.
    conic = torch.linalg.inv(cov2)
    mu = torch.stack([x*camera['focal_x']+camera['center_x'],
                      y*camera['focal_y']+camera['center_y']], dim=1)
    x0, y0, x1, y1 = scene['roi_xyxy']
    yy, xx = torch.meshgrid(torch.arange(y0, y1, dtype=dtype, device='cpu')+.5,
                           torch.arange(x0, x1, dtype=dtype, device='cpu')+.5, indexing='ij')
    pixels = torch.stack([xx, yy], dim=-1)
    delta = pixels[None]-mu[:, None, None]
    exponent = -.5*torch.einsum('nhwi,nij,nhwj->nhw', delta, conic, delta)
    gaussian = exponent.clamp_max(0).exp()
    colors = (.5+scene['constants']['c0']*get('sh_coefficients_0')[:, 0]).clamp_min(0)
    assert torch.equal(torch.argsort(z), torch.arange(n, device='cpu'))
    return dict(mu=mu, cov2=cov2, determinant=determinant, conic=conic, gaussian=gaussian,
        colors=colors, background=get('bg_color'), depth=z, marginal=marginal,
        unclipped_xy=normalized, clipped_xy=torch.stack([xc, yc], dim=1))


def composite(raw, geom):
    p = raw.reshape(-1).sigmoid()
    alpha = p[:, None, None]*geom['marginal'][:, None, None]*geom['gaussian']
    after = (1-alpha).cumprod(dim=0)
    before = torch.cat([torch.ones_like(after[:1]), after[:-1]], dim=0)
    image = ((before*alpha)[:, None]*geom['colors'][:, :, None, None]).sum(dim=0)
    image = image + after[-1][None]*geom['background'][:, None, None]
    return image, dict(p=p, alpha=alpha, before=before, after=after)


def objective(image, name):
    value = image.double()
    if name == 'linear':
        return (value[0]+.5*value[1]+.25*value[2]).mean()
    assert name == 'mse'
    return (value-value.new_tensor([.25, .35, .45])[:, None, None]).square().mean()


def explicit_gradient(raw, geom, loss_name):
    """Suffix composite avoids the native total-minus-prefix / (1-alpha) formula."""
    image, aux = composite(raw, geom)
    if loss_name == 'linear':
        cotangent = image.new_tensor([1., .5, .25])[:, None, None].expand_as(image)/image[0].numel()
    else:
        assert loss_name == 'mse'
        cotangent = 2*(image-image.new_tensor([.25, .35, .45])[:, None, None])/image.numel()
    suffix = geom['background'][:, None, None].expand_as(image)
    gradients = []
    for i in reversed(range(len(raw))):
        factor = (aux['before'][i]*geom['gaussian'][i]*geom['marginal'][i]
                  *aux['p'][i]*(1-aux['p'][i]))
        dc = factor[None]*(geom['colors'][i, :, None, None]-suffix)
        gradients.append((dc*cotangent).sum())
        a = aux['alpha'][i][None]
        suffix = a*geom['colors'][i, :, None, None]+(1-a)*suffix
    return torch.stack(gradients[::-1])


def compare(actual, expected, atol, rtol, relative_scale=None):
    a = torch.as_tensor(actual, dtype=F64, device='cpu').detach()
    e = torch.as_tensor(expected, dtype=F64, device='cpu').detach()
    assert a.shape == e.shape
    scale = e.abs() if relative_scale is None else torch.as_tensor(relative_scale, dtype=F64, device='cpu')
    error, budget = (a-e).abs(), atol+rtol*scale
    return dict(checks_passed=bool(torch.isfinite(a).all() and torch.isfinite(e).all() and (error<=budget).all()),
        actual=a.tolist(), expected=e.tolist(), max_abs_error=float(error.max()),
        max_budget_fraction=float((error/budget).max()), atol=atol, rtol=rtol)


def branch_margins(scene, raw32, geom32, geom64):
    records, signatures = {}, []
    for label, dtype, geom in [('float32', F32, geom32), ('float64', F64, geom64)]:
        raw = raw32.detach().cpu().to(dtype).flatten()
        _, aux = composite(raw, geom)
        p, a, t = aux['p'], aux['alpha'], aux['after']
        extent = ((2*(255*p*geom['marginal']).log())[:, None]
                  *geom['cov2'].diagonal(dim1=-2, dim2=-1)).sqrt().sub(.5).clamp_min(0)
        low, high = geom['mu']-extent, geom['mu']+extent
        lo_tile = (low/16).floor().clamp(0, 3).to(torch.int64)
        hi_tile = (high/16).ceil().clamp(0, 3).to(torch.int64)
        bounds = torch.stack([lo_tile[:, 0], hi_tile[:, 0], lo_tile[:, 1], hi_tile[:, 1]], dim=1)
        tile_margin = torch.minimum(low-16, 32-high).min()
        center_in_tile = ((geom['mu']-.5>=16)&(geom['mu']-.5<=31)).all(dim=1)
        const = scene['constants']
        signature = dict(p_active=(p>=const['min_alpha']).tolist(),
            marginal_active=(geom['marginal']>=.05).tolist(),
            product_active=(p*geom['marginal']>=const['min_alpha']).tolist(),
            roi_alpha_active=(a>=const['min_alpha']).tolist(),
            roi_transmittance_active=(t>=const['transmittance_threshold']).tolist(),
            denominator_guard_inactive=((1-a)>const['one_minus_alpha_eps']).tolist(),
            bounds=bounds.tolist(), tile_mean_inside=center_in_tile.tolist())
        checks = dict(p_margin=bool((p-const['min_alpha']>.24).all()),
            marginal_one=bool((geom['marginal']==1).all()), alpha_min=bool((a>.14).all()),
            one_minus_alpha_min=bool(((1-a)>.44).all()), transmittance_min=bool((t>.19).all()),
            determinant_min=bool((geom['determinant']>18).all()),
            single_tile=bool((bounds==bounds.new_tensor([1, 2, 1, 2])).all()),
            tile_margin=bool(tile_margin>1.4), tile_mean_inside=bool(center_in_tile.all()),
            no_projection_clip=torch.equal(geom['unclipped_xy'], geom['clipped_xy']),
            near_far=bool(((geom['depth']-scene['camera']['near_plane']>=1.89)&
                          (scene['camera']['far_plane']-geom['depth']>=1.89)).all()),
            unique_depth=bool((geom['depth'][1:]-geom['depth'][:-1]>=1).all()),
            colors_positive=bool((geom['colors']>0).all()))
        records[label] = dict(checks_passed=all(checks.values()), checks=checks,
            minimum_p=float(p.min()), minimum_alpha=float(a.min()), maximum_alpha=float(a.max()),
            minimum_alpha_threshold_distance=float((a-const['min_alpha']).min()),
            minimum_one_minus_alpha=float((1-a).min()), minimum_transmittance=float(t.min()),
            minimum_determinant=float(geom['determinant'].min()), minimum_tile_margin_pixels=float(tile_margin),
            minimum_near_distance=float((geom['depth']-scene['camera']['near_plane']).min()),
            minimum_far_distance=float((scene['camera']['far_plane']-geom['depth']).min()),
            bounds=bounds.tolist(), branch_signature_sha256=json_hash(signature))
        signatures.append(signature)
    raw_delta = float((raw32.detach().cpu().flatten().double()-scene['raw_opacities'].flatten().double()).abs().max())
    # IEEE input addition can exceed nominal .02 by an ulp. Do not clip/change eps.
    delta_budget = .02+4*torch.finfo(F32).eps*max(1., float(scene['raw_opacities'].abs().max()))
    passed = all(row['checks_passed'] for row in records.values()) and signatures[0]==signatures[1] and raw_delta<=delta_budget
    return dict(checks_passed=passed, dtypes=records,
        cpu_float32_float64_branch_classifications_equal=signatures[0]==signatures[1],
        actual_max_abs_raw_perturbation=raw_delta, nominal_max_abs_raw_perturbation=.02,
        float32_rounding_allowance=delta_budget-.02,
        near_far_rule='Actual distance >=1.89; float32(.1) makes ideal 1.9 slightly smaller. No geometry changes.',
        provenance='Independent CPU calculations from actual float32 inputs, not native buffer measurements.')


def directions(scene):
    n = scene['n']
    rows = []
    for i in range(n):
        v = torch.zeros(n, dtype=F32, device='cpu'); v[i] = 1
        rows.append(dict(name=f'raw_{i}', family='raw', vector=v))
    rows.append(dict(name='raw_global', family='raw', vector=torch.ones(n, dtype=F32, device='cpu')))
    for i in range(6):
        v = torch.zeros(6, dtype=F32, device='cpu'); v[i] = 1
        rows.append(dict(name=f'beta_{i}', family='beta', vector=v))
    rows.append(dict(name='beta_mixed', family='beta',
        vector=torch.tensor([0., 1., -1., 0, 0, 0], dtype=F32, device='cpu')))
    return rows


def input_state(scene, direction, amplitude):
    if direction['family'] == 'raw':
        parameter = scene['raw_opacities'].flatten()+amplitude*direction['vector']
        raw = parameter
    else:
        parameter = amplitude*direction['vector']
        raw = conditioned_raw(scene['raw_opacities'], scene['features'], parameter)
    return parameter.contiguous(), raw.contiguous()


def cpu_derivatives(scene, raw32, geom64, loss_name):
    raw = raw32.double().flatten().clone().requires_grad_()
    image, _ = composite(raw, geom64)
    loss = objective(image, loss_name)
    automatic = torch.autograd.grad(loss, raw)[0]
    explicit = explicit_gradient(raw.detach(), geom64, loss_name)
    x = design_matrix(scene)
    beta = torch.zeros(6, dtype=F64, device='cpu', requires_grad=True)
    chained_raw = raw.detach()+x@beta
    chained_loss = objective(composite(chained_raw, geom64)[0], loss_name)
    beta_grad, same_raw_grad = torch.autograd.grad(chained_loss, (beta, chained_raw))
    explicit_check = compare(automatic, explicit, TOLERANCES['explicit_atol'], TOLERANCES['explicit_rtol'])
    chain_check = compare(beta_grad, x.T@same_raw_grad, TOLERANCES['explicit_atol'], TOLERANCES['explicit_rtol'])
    expected_beta_check = compare(beta_grad, x.T@explicit, TOLERANCES['explicit_atol'], TOLERANCES['explicit_rtol'])
    return dict(checks_passed=explicit_check['checks_passed'] and chain_check['checks_passed'] and expected_beta_check['checks_passed'],
        scalar_loss=float(loss.detach()), raw_gradient=automatic.tolist(), beta_gradient=beta_grad.tolist(),
        explicit_suffix=explicit_check, same_graph_chain=chain_check, beta_vs_explicit=expected_beta_check)


def cpu_checks():
    assert not torch.cuda.is_initialized()
    sources = verify_sources()
    verify_manifest(PROTECTED_EVIDENCE)
    scenes, result_rows, derivative_rows, margin_rows, fd_rows = [], [], [], [], []
    for n in (2, 3):
        scene = make_scene(n)
        g32, g64 = geometry(scene, F32), geometry(scene, F64)
        scenes.append(scene_record(scene))
        x = design_matrix(scene)
        raw0 = scene['raw_opacities'].flatten()
        nominal = {}
        for name in LOSSES:
            raw = raw0.double().clone().requires_grad_()
            beta = torch.zeros(6, dtype=F64, device='cpu', requires_grad=True)
            kwargs = dict(eps=TOLERANCES['gradcheck_eps'], atol=TOLERANCES['gradcheck_atol'],
                          rtol=TOLERANCES['gradcheck_rtol'], raise_exception=False)
            raw_pass = torch.autograd.gradcheck(lambda r: objective(composite(r, g64)[0], name), (raw,), **kwargs)
            beta_pass = torch.autograd.gradcheck(lambda b: objective(composite(raw0.double()+x@b, g64)[0], name), (beta,), **kwargs)
            nominal[name] = cpu_derivatives(scene, raw0, g64, name)
            result_rows.append(dict(n=n, loss=name, raw_gradcheck=bool(raw_pass), beta_gradcheck=bool(beta_pass),
                x_rank=int(torch.linalg.matrix_rank(x)), x_columns=6,
                rank_is_not_six_parameter_identifiability=True))
        states = [('nominal', raw0, None)]
        for direction in directions(scene):
            induced = direction['vector'].double() if direction['family']=='raw' else x@direction['vector'].double()
            for epsilon in EPSILONS:
                pair = {}
                for sign in (1, -1):
                    parameter, raw32 = input_state(scene, direction, sign*epsilon)
                    tag = f"{direction['name']}_eps{epsilon}_{'plus' if sign>0 else 'minus'}"
                    states.append((tag, raw32, dict(parameter=parameter.tolist(), family=direction['family'], epsilon=epsilon, sign=sign)))
                    pair[sign] = (raw32, composite(raw32.double(), g64)[0])
                for name in LOSSES:
                    plus, minus = float(objective(pair[1][1], name)), float(objective(pair[-1][1], name))
                    numerical = (plus-minus)/(2*epsilon)
                    analytic = float(torch.tensor(nominal[name]['raw_gradient'], dtype=F64)@induced)
                    fd_rows.append(dict(n=n, loss=name, direction=direction['name'], family=direction['family'],
                        epsilon=epsilon, plus=plus, minus=minus, numerical=numerical, analytic=analytic,
                        absolute_difference=abs(numerical-analytic),
                        actual_raw_plus=pair[1][0].tolist(), actual_raw_minus=pair[-1][0].tolist(),
                        actual_raw_secant_direction=((pair[1][0].double()-pair[-1][0].double())/(2*epsilon)).tolist(),
                        interpretation='Reference finite-difference truncation plus actual float32 input quantization; no native result.'))
        for tag, raw32, state in states:
            margins = branch_margins(scene, raw32, g32, g64)
            margin_rows.append(dict(n=n, state=tag, raw=raw32.tolist(), parameter_state=state, **margins))
            for name in LOSSES:
                derivative_rows.append(dict(n=n, state=tag, loss=name, **cpu_derivatives(scene, raw32, g64, name)))
    checks = dict(all_raw_and_beta_gradchecks=all(r['raw_gradcheck'] and r['beta_gradcheck'] for r in result_rows),
        all_explicit_and_chain_checks=all(r['checks_passed'] for r in derivative_rows),
        all_perturbation_margins=all(r['checks_passed'] for r in margin_rows),
        cuda_not_initialized=not torch.cuda.is_initialized(),
        native_not_imported='FasterGS4DCudaBackend._C' not in sys.modules)
    verify_manifest(sources)
    verify_manifest(PROTECTED_EVIDENCE)
    return dict(status='cpu_reference_checks', created_utc=now(), checks_passed=all(checks.values()), checks=checks,
        source_sha256=sources, protected_evidence_sha256=PROTECTED_EVIDENCE,
        driver_sha256=sha(Path(__file__)), design_sha256=DESIGN_SHA,
        torch_version=torch.__version__, cpu_threads=torch.get_num_threads(), cuda_initialized=torch.cuda.is_initialized(),
        native_imported=False, native_calls=0, optimizer_steps=0, tolerances=TOLERANCES,
        scene_inputs=scenes, scene_inputs_sha256=json_hash(scenes), gradchecks=result_rows,
        derivative_checks=derivative_rows, branch_margins=margin_rows, reference_finite_differences=fd_rows,
        summary=dict(scenes=2, nominal_gradchecks=len(result_rows)*2, input_states=len(margin_rows),
            derivative_checks=len(derivative_rows), finite_difference_rows=len(fd_rows),
            minimum_alpha=min(r['dtypes']['float64']['minimum_alpha'] for r in margin_rows),
            minimum_one_minus_alpha=min(r['dtypes']['float64']['minimum_one_minus_alpha'] for r in margin_rows),
            minimum_transmittance=min(r['dtypes']['float64']['minimum_transmittance'] for r in margin_rows),
            minimum_tile_margin_pixels=min(r['dtypes']['float64']['minimum_tile_margin_pixels'] for r in margin_rows),
            max_explicit_absolute_error=max(r['explicit_suffix']['max_abs_error'] for r in derivative_rows),
            max_chain_absolute_error=max(r['same_graph_chain']['max_abs_error'] for r in derivative_rows)),
        limitations='CPU reference only; one tile/bucket, rank(X)<=3, m=1; no geometry derivative or real-R10 gate result.')


def prepare(out, cpu_report):
    assert not torch.cuda.is_initialized() and not out.exists(), 'No reuse of an existing run directory'
    report = read(cpu_report)
    assert report['checks_passed'] and report['native_calls']==0 and not report['cuda_initialized']
    assert report['driver_sha256']==sha(Path(__file__)) and report['design_sha256']==DESIGN_SHA
    verify_manifest(report['source_sha256'])
    assert report['protected_evidence_sha256']==PROTECTED_EVIDENCE
    verify_manifest(PROTECTED_EVIDENCE)
    inputs = [scene_record(make_scene(n)) for n in (2, 3)]
    assert json_hash(inputs)==report['scene_inputs_sha256']
    sources = verify_sources()
    sources[rel(cpu_report)] = sha(cpu_report)
    protocol = dict(status='prepared_only_no_native_calls', created_utc=now(), source_sha256=sources,
        protected_evidence_sha256=PROTECTED_EVIDENCE,
        driver_sha256=sha(Path(__file__)), design_sha256=DESIGN_SHA, cpu_report=rel(cpu_report),
        scene_inputs=inputs, scene_inputs_sha256=json_hash(inputs), tolerances=TOLERANCES,
        epsilons=list(EPSILONS), losses=list(LOSSES), repeats=REPEATS,
        call_order=['base', 'plus', 'minus'], native_binary_sha256=NATIVE_SHA,
        cuda_initialized=False, native_calls=0, optimizer_steps=0,
        interpretation='Independent smooth-region diagnostic. Never replaces the real R10 failed gate.')
    out.mkdir()
    write_new(out/'protocol.json', protocol)
    assert not torch.cuda.is_initialized()
    return dict(status='prepared', protocol=str(out/'protocol.json'), protocol_sha256=sha(out/'protocol.json'))


class NativeScene:
    """Constructed only inside --run; frozen GPU geometry and colors, opacity-only graph."""
    def __init__(self, scene, module):
        self.scene, self.module = scene, module
        self.g32, self.g64 = geometry(scene, F32), geometry(scene, F64)
        self.x = design_matrix(scene)
        self.frozen = {key: value.cuda() for key, value in scene.items() if torch.is_tensor(value)}
        for key, value in self.frozen.items():
            assert torch.equal(value.cpu(), scene[key]) and not value.requires_grad
        self.settings = module.RasterizerSettings(w2c=self.frozen['w2c'],
            cam_position=self.frozen['cam_position'], bg_color=self.frozen['bg_color'], **scene['camera'])
        self.calls = 0

    def evaluate(self, direction, amplitude, loss_name):
        expected_parameter, expected_raw = input_state(self.scene, direction, amplitude)
        parameter = expected_parameter.cuda().requires_grad_()
        if direction['family']=='raw':
            raw = parameter.reshape(-1, 1)
        else:
            raw = conditioned_raw(self.frozen['raw_opacities'], self.frozen['features'], parameter).reshape(-1, 1)
        actual_raw = raw.detach().cpu().flatten()
        margins = branch_margins(self.scene, actual_raw, self.g32, self.g64)
        assert margins['checks_passed'], 'Actual GPU-created raw input is not in the smooth test region'
        arguments = {key: self.frozen[key] for key in ('spatial_means', 'temporal_means',
            'spatial_scales', 'temporal_scales', 'left_isoclinic_rotations', 'right_isoclinic_rotations',
            'sh_coefficients_0', 'sh_coefficients_rest')}
        image = self.module.diff_rasterize(**arguments, opacities=raw,
            densification_info=torch.empty(0, dtype=F32, device='cpu'), rasterizer_settings=self.settings)
        self.calls += 1
        crop = image[:, 22:26, 22:26]
        loss = objective(crop, loss_name)
        grad_parameter, grad_raw = torch.autograd.grad(loss, (parameter, raw))
        native_crop = crop.detach().cpu().double()
        raw_grad = grad_raw.detach().cpu().double().flatten()
        param_grad = grad_parameter.detach().cpu().double()
        reference_crop, _ = composite(actual_raw.double(), self.g64)
        reference_raw = explicit_gradient(actual_raw.double(), self.g64, loss_name)
        reference_param = reference_raw if direction['family']=='raw' else self.x.T@reference_raw
        gradient_checks = dict(raw=compare(raw_grad, reference_raw,
            TOLERANCES['native_gradient_atol'], TOLERANCES['native_gradient_rtol']),
            parameter=compare(param_grad, reference_param,
            TOLERANCES['native_gradient_atol'], TOLERANCES['native_gradient_rtol']))
        d = direction['vector'].double()
        gradient_checks['directional'] = compare(param_grad@d, reference_param@d,
            TOLERANCES['native_gradient_atol'], TOLERANCES['native_gradient_rtol'])
        if direction['family']=='beta':
            chained = self.x.T@raw_grad
            scale = (self.x*raw_grad[:, None]).abs().sum(dim=0)
            gradient_checks['same_graph_chain'] = compare(param_grad, chained,
                TOLERANCES['same_graph_atol'], TOLERANCES['same_graph_weighted_rtol'], relative_scale=scale)
        forward_error = float((native_crop-reference_crop).abs().max())
        checks = dict(forward=forward_error<=TOLERANCES['forward_max_abs'],
            gradients=all(value['checks_passed'] for value in gradient_checks.values()),
            margins=margins['checks_passed'], frozen_gradients_none=all(value.grad is None for value in self.frozen.values()))
        return dict(checks_passed=all(checks.values()), checks=checks, loss=float(loss.detach().cpu()),
            reference_loss=float(objective(reference_crop, loss_name)),
            actual_parameter=parameter.detach().cpu().tolist(), actual_raw=actual_raw.tolist(),
            raw_matches_cpu_planned_input=torch.equal(actual_raw, expected_raw),
            native_raw_gradient=raw_grad.tolist(), native_parameter_gradient=param_grad.tolist(),
            reference_raw_gradient=reference_raw.tolist(), reference_parameter_gradient=reference_param.tolist(),
            directional_analytic=float(param_grad@d), reference_directional_analytic=float(reference_param@d),
            sum_abs_directional_contributions=float((param_grad*d).abs().sum()),
            forward_max_abs_error=forward_error, gradient_checks=gradient_checks,
            branch_margins=margins,
            nonfinite_counts=dict(image=int((~torch.isfinite(native_crop)).sum()),
                raw_gradient=int((~torch.isfinite(raw_grad)).sum()),
                parameter_gradient=int((~torch.isfinite(param_grad)).sum())),
            native_roi_image_sha256=hashlib.sha256(crop.detach().cpu().contiguous().numpy().tobytes()).hexdigest())


def spread(values):
    value = torch.tensor(values, dtype=F64, device='cpu')
    return dict(minimum=value.amin(dim=0).tolist(), maximum=value.amax(dim=0).tolist(),
        max_minus_min=(value.amax(dim=0)-value.amin(dim=0)).tolist(),
        all_repeats_equal=bool((value==value[0]).all()))


def execute_native(out):
    """Explicitly separate from CPU checks/prepare. Never auto-invoked."""
    plan = read(out/'protocol.json')
    assert plan['status']=='prepared_only_no_native_calls'
    assert plan['driver_sha256']==sha(Path(__file__)) and plan['tolerances']==TOLERANCES
    assert plan['epsilons']==list(EPSILONS) and plan['losses']==list(LOSSES) and plan['repeats']==REPEATS
    assert json_hash([scene_record(make_scene(n)) for n in (2, 3)])==plan['scene_inputs_sha256']
    verify_manifest(plan['source_sha256'])
    assert plan['protected_evidence_sha256']==PROTECTED_EVIDENCE
    verify_manifest(PROTECTED_EVIDENCE)
    assert not torch.cuda.is_initialized()
    assert sorted(path.name for path in out.iterdir())==['protocol.json'], 'No resume/overwrite of prior execution'
    write_new(out/'execution_started.json', dict(created_utc=now(), protocol_sha256=sha(out/'protocol.json'),
        optimizer_steps=0, call_order=plan['call_order']))
    stage, outputs, native_calls = 'native_import', [], 0
    failed_groups, pending_call = [], None
    try:
        spec = importlib.util.spec_from_file_location('_opacity_smooth_rasterization', BACKEND/'torch_bindings/rasterization.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert Path(module._C.__file__).resolve()==NATIVE.resolve() and sha(Path(module._C.__file__))==NATIVE_SHA
        assert torch.cuda.is_available()
        runtime = dict(torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
            native_binary_sha256=sha(Path(module._C.__file__)), cpu_threads=torch.get_num_threads(),
            free_total_bytes_before=list(torch.cuda.mem_get_info()),
            matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)
        write_new(out/'runtime.json', runtime)
        for n in (2, 3):
            scene = make_scene(n)
            renderer = NativeScene(scene, module)
            for loss_name in LOSSES:
                for direction in directions(scene):
                    for epsilon in EPSILONS:
                        stage = f"n{n}_{loss_name}_{direction['name']}_eps{epsilon}"
                        rows = []
                        for repeat in range(REPEATS):
                            evaluations = {}
                            for label, amplitude in [('base', 0.), ('plus', epsilon), ('minus', -epsilon)]:
                                pending_call = dict(group=stage, repeat=repeat, label=label, amplitude=amplitude)
                                evaluations[label] = renderer.evaluate(direction, amplitude, loss_name)
                                native_calls += 1
                            numerical = (evaluations['plus']['loss']-evaluations['minus']['loss'])/(2*epsilon)
                            reference_fd = (evaluations['plus']['reference_loss']-evaluations['minus']['reference_loss'])/(2*epsilon)
                            fd_check = compare(numerical, reference_fd, TOLERANCES['native_fd_atol'], TOLERANCES['native_fd_rtol'])
                            rows.append(dict(repeat=repeat, evaluations=evaluations, native_fd=numerical,
                                reference_fd_same_quantized_inputs=reference_fd, finite_difference_check=fd_check,
                                native_fd_minus_native_analytic=numerical-evaluations['base']['directional_analytic'],
                                reference_fd_minus_reference_analytic=reference_fd-evaluations['base']['reference_directional_analytic'],
                                checks_passed=all(row['checks_passed'] for row in evaluations.values()) and fd_check['checks_passed']))
                        summary = {label: dict(loss=spread([r['evaluations'][label]['loss'] for r in rows]),
                            raw_gradient=spread([r['evaluations'][label]['native_raw_gradient'] for r in rows]),
                            parameter_gradient=spread([r['evaluations'][label]['native_parameter_gradient'] for r in rows]))
                            for label in ('base', 'plus', 'minus')}
                        result = dict(n=n, loss=loss_name, direction=direction['name'], family=direction['family'],
                            vector=direction['vector'].tolist(), epsilon=epsilon, required_repeats=REPEATS,
                            checks_passed=len(rows)==REPEATS and all(row['checks_passed'] for row in rows),
                            rows=rows, repeat_spread=summary,
                            interpretation='All fixed repetitions/directions/epsilons run despite numeric comparison failures. No selection/averaging or tolerance inflation.')
                        path = out/(stage+'.json')
                        write_new(path, result)
                        outputs.append(dict(path=path.name, sha256=sha(path)))
                        print(json.dumps(dict(stage=stage, checks_passed=result['checks_passed'], native_calls=native_calls)), flush=True)
                        if not result['checks_passed']:
                            failed_groups.append(stage)
            for key, value in renderer.frozen.items():
                assert torch.equal(value.detach().cpu(), scene[key]) and value.grad is None, key
            del renderer
        stage = 'final_hashes'
        verify_manifest(plan['source_sha256'])
        verify_manifest(PROTECTED_EVIDENCE)
        assert len(outputs)==126 and native_calls==1890, 'Fixed test enumeration was incomplete'
        complete = dict(status='complete', checks_passed=not failed_groups, created_utc=now(), native_calls=native_calls,
            optimizer_steps=0, outputs=outputs, source_native_inputs_unchanged=True,
            total_groups=len(outputs), failed_groups=failed_groups, all_fixed_tests_completed=True,
            protected_evidence_sha256=PROTECTED_EVIDENCE, protected_evidence_before_after_identical=True,
            peak_allocated_vram_mib=torch.cuda.max_memory_allocated()/2**20,
            original_r10_failure_unchanged_and_not_replaced=True,
            limitations='Single tile/bucket, distinct depth, m=1, rank(X)<=3. No geometry or real-R10 gate conclusion.')
        write_new(out/'complete.json', complete)
        return complete
    except BaseException as error:
        unchanged = True
        try:
            verify_manifest(plan['source_sha256'])
            verify_manifest(PROTECTED_EVIDENCE)
        except Exception:
            unchanged = False
        write_new(out/'execution_failure.json', dict(status='failed', created_utc=now(), stage=stage,
            error_type=type(error).__name__, error=str(error), optimizer_steps=0, native_calls=native_calls,
            completed_outputs=outputs, source_native_inputs_unchanged=unchanged,
            pending_call=pending_call, automatic_retry=False))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--cpu-checks', action='store_true')
    group.add_argument('--prepare', action='store_true')
    group.add_argument('--run', action='store_true')
    parser.add_argument('--cpu-report', type=Path, default=DEFAULT_CPU)
    parser.add_argument('--out', type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    if args.cpu_checks:
        assert not args.cpu_report.exists(), 'Preserve previous CPU check reports'
        result = cpu_checks()
        write_new(args.cpu_report, result)
        print(json.dumps(dict(path=str(args.cpu_report), checks_passed=result['checks_passed'], **result['summary'])), flush=True)
        assert result['checks_passed'], 'CPU reference gate failed'
    elif args.prepare:
        print(json.dumps(prepare(args.out, args.cpu_report)), flush=True)
    else:
        result = execute_native(args.out)
        print(json.dumps({key: value for key, value in result.items() if key!='outputs'}), flush=True)
        if not result['checks_passed']:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
