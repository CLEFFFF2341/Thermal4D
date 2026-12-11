"""CPU reference for only the covariance-induced mean gradient on the recorded thermal row."""
import gzip
import hashlib
import json
from pathlib import Path
import struct

import mpmath as mp

HERE = Path(__file__).resolve().parent
mp.mp.dps = 90


def f32(x):
    return mp.mpf(struct.unpack("<f", struct.pack("<f", float(x)))[0])


def vector(values):
    return mp.matrix([mp.mpf(x) for x in values])


def encoded(value):
    if isinstance(value, mp.matrix):
        return [mp.nstr(v, 28) for v in value]
    return mp.nstr(value, 28)


def quaternion_rotation(q):
    r, x, y, z = q
    return mp.matrix([[1-2*(y*y+z*z), 2*(x*y-r*z), 2*(x*z+r*y)],
                      [2*(x*y+r*z), 1-2*(x*x+z*z), 2*(y*z-r*x)],
                      [2*(x*z-r*y), 2*(y*z+r*x), 1-2*(x*x+y*y)]])


def reference(row, adjoint, use_factor, native_clip, use_cached_conic=False, native_constants=True):
    mean = vector(row["inputs"]["means3D"]["point_value"])
    view = mp.matrix(row["viewmatrix"])
    world_to_camera = view[:3, :3].T
    translation = view[3, :3].T
    at = world_to_camera*mean + translation
    _, height, width = row["image"]["shape"]
    tangents = vector(row["tan_fov"])
    focal = vector([n/(2*t) for n,t in zip((width, height), tangents)])
    limit = tangents*mp.mpf("1.3")
    if native_constants:
        focal = vector([f32(x) for x in focal])
        limit = vector([f32(f32(1.3)*v) for v in tangents])
    live = [abs(at[k]/at[2]) < limit[k] for k in range(2)]
    clipped = [max(-limit[k], min(limit[k], at[k]/at[2])) for k in range(2)]
    rot = quaternion_rotation(vector(row["inputs"]["rotation"]["point_value"]))
    factor = world_to_camera*rot*mp.diag(vector(row["inputs"]["scales"]["point_value"]))
    xx, xy, xz, yy, yz, zz = row["native_geometry"]["covariance3D"]
    stored = world_to_camera*mp.matrix([[xx,xy,xz],[xy,yy,yz],[xz,yz,zz]])*world_to_camera.T
    covariance = factor*factor.T if use_factor else stored
    diagonal = f32(0.3)
    epsilon = f32(1.e-7)
    g0, g1, _, g2 = sum(adjoint, [])
    cotangent = mp.matrix([[g0, g1], [g1, g2]])

    def evaluate(position):
        p = world_to_camera*position + translation
        z = p[2]
        j = mp.matrix(2, 3)
        for k in range(2):
            # For native dL/dz at saturation, the clipped lateral coordinate is held fixed.
            lateral = p[k] if live[k] else clipped[k]*(at[2] if native_clip else z)
            j[k, k] = focal[k]/z
            j[k, 2] = -focal[k]*lateral/(z*z)
        c = j*covariance*j.T + diagonal*mp.eye(2)
        direct_det = mp.det(c)
        det = direct_det
        if use_factor:
            b = j*factor
            det = (diagonal*diagonal + diagonal*sum(v*v for v in b) +
                   sum((b[0,i]*b[1,k]-b[0,k]*b[1,i])**2 for i,k in ((0,1),(0,2),(1,2))))
            assert mp.almosteq(det, direct_det, rel_eps=mp.mpf("1e-65"))
        inverse = mp.matrix([[c[1,1], -c[0,1]], [-c[0,1], c[0,0]]])/det
        return j, inverse, det, c

    j, inverse, det, c = evaluate(mean)
    if use_cached_conic:
        xx, xy, yy = row["native_geometry"]["conic_opacity"][:3]
        inverse = mp.matrix([[xx, xy], [xy, yy]])
    attenuation = det*det/(det*det+epsilon)
    g_j = -2*attenuation*inverse*cotangent*inverse*j*covariance
    grad_camera = mp.matrix(3,1)
    z = at[2]
    for k in range(2):
        if live[k]:
            grad_camera[k] = -focal[k]*g_j[k,2]/(z*z)
        grad_camera[2] += -focal[k]*g_j[k,k]/(z*z)
        multiplier = 2 if live[k] or native_clip else 1
        grad_camera[2] += multiplier*focal[k]*clipped[k]*g_j[k,2]/(z*z)
    gradient = world_to_camera.T*grad_camera
    # Native epsilon attenuates a VJP; keep this scalar fixed for its local difference check.
    def objective(position):
        _, inv, _, next_c = evaluate(position)
        if use_cached_conic:
            # The linearization uses the inverse actually seen by rasterization.
            # The inverse of K0^-1 + (C(x) - C0) supplies an independent local scalar for differences.
            inv = (inverse**-1 + (next_c-c))**-1
        return attenuation * sum(a*b for a,b in zip(cotangent, inv))

    step = mp.mpf("1e-24")
    difference = mp.matrix(3,1)
    for k in range(3):
        delta = mp.eye(3)[:,k]*step
        difference[k] = (objective(mean+delta)-objective(mean-delta))/(2*step)
    error = max(abs(a-b) for a,b in zip(gradient, difference))
    assert error < max(abs(v) for v in gradient)*mp.mpf("1e-26"), (error, gradient)
    return dict(camera_xyz=encoded(at), unclipped_ratios=encoded(at[:2]/z), clipped_xy=[not v for v in live],
                focal=encoded(focal), clamp_limit=encoded(limit), conic=encoded(inverse), determinant_of_cov2D=encoded(det),
                covariance2D=encoded(c), damping_factor=encoded(attenuation), gradient_world=encoded(gradient),
                central_difference_world=encoded(difference), max_abs_difference=encoded(error))


def main():
    source = HERE/"covzero_17680_replay.json.gz"
    raw = gzip.decompress(source.read_bytes())
    recording = json.loads(raw)
    assert (recording["iteration"], recording["point"]) == (17680, 170630)
    row, = (r for r in recording["forward"] if r["frame"] == 605 and r["modality"] == "thermal")
    output = dict(source_sha256_uncompressed=hashlib.sha256(raw).hexdigest(), frame=605, point=recording["point"],
                  decimal_digits=mp.mp.dps, difference_step="1e-24", scale_modifier=1,
                  cuda_diagonal_floor=encoded(f32(0.3)), cuda_squared_determinant_epsilon=encoded(f32(1e-7)),
                  position=row["inputs"]["means3D"]["point_value"], quaternion=row["inputs"]["rotation"]["point_value"],
                  scales=row["inputs"]["scales"]["point_value"], view=row["viewmatrix"], tan_fov=row["tan_fov"],
                  cached_native_conic=row["native_geometry"]["conic_opacity"][:3], phases={})
    for backward in recording["raster_backward"]:
        if backward["call"] != row["call"]:
            continue
        adjoint = backward["conic_adjoint"]["point"]
        cases = dict(conic_adjoint=adjoint)
        for name, factor, cached in (("factor", True, False), ("stored_cov3d", False, False),
                                     ("cached_conic_factor", True, True), ("cached_conic_stored_cov3d", False, True)):
            for clip, native in (("native_vjp", True), ("forward_clamp", False)):
                cases[name+"_"+clip] = reference(row, adjoint, factor, native, cached)
        cases["cached_conic_stored_cov3d_promoted_constants"] = reference(row,adjoint,False,True,True,False)
        output["phases"][backward["phase"]] = cases
    assert set(output["phases"]) == {"modality_thermal","total"}
    (HERE/"reference_17680.json").write_text(json.dumps(output, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
