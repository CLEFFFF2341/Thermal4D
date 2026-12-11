"""Evaluate the captured forward conic's inverse-matrix VJP using NumPy float64."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def reference(view, call):
    matrix = np.asarray(view["viewmatrix"], dtype=np.float64)
    rotation = matrix[:3, :3]
    world = np.asarray(view["inputs"]["means3D"]["point_value"])
    camera = np.append(world, 1) @ matrix
    z = camera[2]
    tanfov = np.asarray(view["tan_fov"])
    height, width = view["image"]["shape"][1:]
    # The native caller materializes both camera constants in FP32 before the geometry kernel.
    fx, fy = (np.asarray([width, height]) / (2 * tanfov)).astype(np.float32).astype(np.float64)
    limit = (np.float32(1.3) * tanfov.astype(np.float32)).astype(np.float64)
    projected = camera[:2] / z
    clipped = np.clip(projected, -limit, limit) * z
    j = np.asarray([[fx / z, 0, -fx * clipped[0] / z**2], [0, fy / z, -fy * clipped[1] / z**2]])
    p = j @ rotation.T
    a, b, c, d, e, f = view["native_geometry"]["covariance3D"]
    v = np.array([[a, b, c], [b, d, e], [c, e, f]])
    u, w, y = view["native_geometry"]["conic_opacity"][:3]
    conic = np.array([[u, w], [w, y]])
    raw = np.asarray(call["conic_adjoint"]["point"])
    # The CUDA pixel kernel stores one of the two equal off-diagonal adjoints in slot [0, 1].
    gradient = raw + raw.T - np.diag(np.diag(raw))
    d_cov2 = -conic @ gradient @ conic
    d_cov3 = p.T @ d_cov2 @ p
    d_j = (2 * d_cov2 @ p @ v) @ rotation
    inside = np.abs(projected) < limit
    # Mirror the upstream CUDA clamp multipliers and its existing depth derivative convention.
    dx = inside[0] * -fx / z**2 * d_j[0, 2]
    dy = inside[1] * -fy / z**2 * d_j[1, 2]
    dz = (-fx * d_j[0, 0] - fy * d_j[1, 1]) / z**2 + (
        2 * fx * clipped[0] * d_j[0, 2] + 2 * fy * clipped[1] * d_j[1, 2]) / z**3
    packed = [d_cov3[0, 0], 2*d_cov3[0, 1], 2*d_cov3[0, 2], d_cov3[1, 1], 2*d_cov3[1, 2], d_cov3[2, 2]]
    q_from_rounded_v = p @ v @ p.T + 0.3 * np.eye(2)
    return dict(world=world.tolist(), camera=camera.tolist(), xy_clipped=(~inside).tolist(),
                forward_saved_conic=conic.tolist(), upstream_conic_adjoint=gradient.tolist(),
                covariance2_adjoint=d_cov2.tolist(), packed_covariance3_adjoint=packed,
                world_position_covariance_adjoint=(np.array([dx, dy, dz]) @ rotation.T).tolist(),
                eig_from_rounded_covariance3=np.linalg.eigvalsh(q_from_rounded_v).tolist(),
                inverse_recomputed_from_rounded_covariance3=np.linalg.inv(q_from_rounded_v).tolist())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    data = json.loads(gzip.decompress(args.evidence.read_bytes()))
    cases = []
    for call in data["raster_backward"]:
        if not call.get("isolated_position_paths"):
            continue
        view = data["forward"][call["call"]]
        cases.append(dict(call=call["call"], frame=view["frame"], phase=call["phase"],
                          cuda_path_gradients=call["isolated_position_paths"],
                          pixel_opacity_ablation=view["pixel_test"], reference=reference(view, call)))
    assert cases
    result = dict(step=data["iteration"], point=data["point"], frames=data["frames"],
                  captured_loss_components_exact=all(data["same_components"].values()),
                  nonfinite_model_gradient_elements=sum(g["nonfinite"] for g in data["final_parameter_gradients"].values()),
                  reference_scope="The stored forward conic is the expansion point. This is the inverse map's mathematical adjoint. The upstream small-determinant damping is negligible at this large scale. Projection derivatives use DTG's existing clamp convention.",
                  cases=cases)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
