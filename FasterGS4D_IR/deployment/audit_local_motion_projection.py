"""Compare the CPU motion probe with actual native CUDA conditional centers."""
import json
from pathlib import Path
import numpy as np
import torch

from probe_local_gaussian_motion import ROOT, Framework, WORLD, CAMERA, sha, projection, trajectory_parameters
from audit_rasterizer_depth_ties import array
from Cameras.utils import SharedCameraSettings
from Cameras.Perspective import PerspectiveCamera
from Datasets.utils import View
from Methods.FasterGS4D.Renderer import extract_settings
from FasterGS4DCudaBackend import _C


def main():
    out = ROOT / 'reports/thermal_v2/local_motion_teacher_v1'
    result_path = out / 'native_audit.json'
    assert not result_path.exists()
    protocol = json.loads((out / 'protocol.json').read_text())
    assert protocol['status'] == 'complete'
    assert sha(ROOT / 'deployment/probe_local_gaussian_motion.py') == protocol['source_sha256']
    run = ROOT / protocol['run']
    Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml', require_custom_config=True)
    torch.set_num_threads(2)
    trainer = torch.load(run / 'prefix.train', map_location='cpu', weights_only=False)
    gs = trainer.model.gaussians
    xyz, mu, alpha, velocity, sigma, _ = trajectory_parameters(gs)
    data = json.loads((ROOT / 'dataset/dtg_prepared/HairDryerDark/transforms_train.json').read_text())
    settings = SharedCameraSettings(background_color=torch.zeros(3, device='cuda'), near_plane=.001, far_plane=100.)
    camera = PerspectiveCamera(shared_settings=settings, width=data['w'], height=data['h'],
        focal_x=data['fl_x'], focal_y=data['fl_y'], center_x=data['cx'], center_y=data['cy'])
    rng = np.random.default_rng(7184)
    rows = []
    with torch.no_grad():
        for i in [4, 5, 324, 325, 708, 709]:
            assert i in protocol['anchors']
            frame = data['frames'][i]
            c2w = WORLD @ np.array(frame['transform_matrix']) @ CAMERA
            view = View(camera=camera, camera_index=0, frame_idx=i, global_frame_idx=i,
                c2w=c2w, timestamp=frame['time'])
            marginal = np.exp(-.5 * ((frame['time'] - mu) / sigma)**2)
            active = (marginal >= .05) & (marginal * alpha >= 1 / 255)
            candidate = np.flatnonzero(active)
            expected = xyz[candidate] + velocity[candidate] * (frame['time'] - mu[candidate])[:, None]
            _, _, inside = projection(expected, np.linalg.inv(c2w), data)
            candidate = candidate[inside]
            ids = rng.choice(candidate, min(4096, len(candidate)), replace=False)
            expected = xyz[ids] + velocity[ids] * (frame['time'] - mu[ids])[:, None]
            expected_xy, _, _ = projection(expected, np.linalg.inv(c2w), data)
            tensors = [p[ids].detach().cuda().contiguous() for p in [gs.spatial_means, gs.temporal_means,
                gs.raw_spatial_scales, gs.raw_temporal_scales, gs.raw_left_isoclinic_rotations,
                gs.raw_right_isoclinic_rotations, gs.raw_opacities, gs.sh_coefficients_0, gs.sh_coefficients_rest]]
            raw = _C.forward(*tensors, *extract_settings(view, 1, camera.background_color).as_tuple())
            blob = raw[1].cpu().numpy().tobytes()
            n = len(ids)
            visible = int(np.frombuffer(blob, dtype='<u4', count=1, offset=len(blob)-132)[0])
            parts = {}; offset = 0
            for name, count, dtype in [('depth0',n,'<u4'),('depth1',n,'<u4'),('index0',n,'<u4'),('index1',n,'<u4'),
                ('tiles',n,'<u4'),('offset',n,'<u4'),('bounds',4*n,'<u2'),('cov3d',6*n,'<f4'),
                ('mean3d',3*n,'<f4'),('mean2d',2*n,'<f4')]:
                parts[name], offset = array(blob, offset, count, dtype)
            valid = parts['index0'][:visible].astype(int)
            assert len(np.unique(valid)) == visible and 0 < visible <= n and valid.max() < n
            native_xyz = parts['mean3d'].reshape(3, n).T[valid]
            native_xy = parts['mean2d'].reshape(n, 2)[valid]
            world_error = np.abs(native_xyz - expected[valid])
            pixel_error = np.linalg.norm(native_xy - expected_xy[valid], axis=1)
            api_xy = view.project_points(torch.tensor(expected[valid], device='cuda', dtype=torch.float32))[0].cpu().numpy()
            api_error = np.linalg.norm(api_xy - expected_xy[valid], axis=1)
            rows.append(dict(frame=i, sampled_primitives=n, native_visible_primitives=visible,
                conditional_world_max_abs_error=float(world_error.max()),
                native_projection_max_px_error=float(pixel_error.max()),
                native_projection_median_px_error=float(np.median(pixel_error)),
                framework_projection_max_px_error=float(api_error.max())))
            del tensors, raw
    result = dict(checks_passed=all(r['conditional_world_max_abs_error'] < 1e-5
        and r['native_projection_max_px_error'] < .01 and r['framework_projection_max_px_error'] < .01 for r in rows),
        world_absolute_tolerance=1e-5, pixel_tolerance=.01, rows=rows,
        official_test_or_main_validation_images_used=False, image_targets_loaded=False,
        source_sha256=sha(Path(__file__)), probe_source_sha256=protocol['source_sha256'],
        native_binary_sha256=sha(Path(_C.__file__)), checkpoint_sha256=sha(run / 'prefix.train'),
        optimizer_steps=0, scope='Actual native conditional centers and screen projection on six optimization cameras. This checks coordinate/formula implementation, not learned motion/depth accuracy.')
    result_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    assert result['checks_passed'], 'Keep failed numerical audit; do not silently relax the threshold.'
    Framework.teardown()


if __name__ == '__main__':
    main()
