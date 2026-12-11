"""Compile the CUDA helper body as C++ and test its two branches against the 90-digit reference."""
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from build import HERE, RUNTIME, builder

DRIVER = r"""
#include <cmath>
#include <iomanip>
#include <iostream>
using std::isfinite;
using std::fmax;
using std::fmin;
struct float3 { float x,y,z; float operator[](int i) const {return i==0 ? x : i==1 ? y : z;} };
struct float4 { float x,y,z,w; };
namespace glm { using vec3=float3; using vec4=float4; }
float3 make_float3(float x,float y,float z) {return {x,y,z};}
#define __device__
#define __noinline__
#include "factorized.cuh"
int main() {
    float3 p, scale, g, position;
    float4 q, k;
    float view[16], v[6], grad[6], hx, hy, tanx, tany;
    std::cin >> p.x >> p.y >> p.z >> scale.x >> scale.y >> scale.z >> q.x >> q.y >> q.z >> q.w;
    for (auto& x : view) std::cin >> x;
    for (auto& x : v) std::cin >> x;
    std::cin >> hx >> hy >> tanx >> tany >> g.x >> g.y >> g.z >> k.x >> k.y >> k.z >> k.w;
    if (!std::cin) return 1;
    factorizedCovarianceAdjoint(p,scale,q,1.0f,hx,hy,tanx,tany,view,g,k,v,&position,grad);
    std::cout << std::setprecision(18) << position.x << ' ' << position.y << ' ' << position.z;
    for (auto x:grad) std::cout << ' ' << x;
}
"""


def main():
    numerics = HERE.parents[1] / "numerics"
    raw = json.loads(gzip.decompress((numerics / "covzero_17680_replay.json.gz").read_bytes()))
    reference = json.loads((numerics / "reference_17680.json").read_bytes())
    result = {}
    with tempfile.TemporaryDirectory(dir=RUNTIME) as directory:
        work = Path(directory)
        (work / "check.cpp").write_text(DRIVER)
        env = builder.toolchain(work)
        subprocess.run([shutil.which("cl.exe", path=env["PATH"]), "/nologo", "/O2", "/fp:precise", "/EHsc", "/I"+str(HERE), "check.cpp"],
                       env=env, cwd=work, check=True, stdout=subprocess.PIPE)
        for cal in raw["raster_backward"]:
            if not cal.get("isolated_position_paths"):
                continue
            frame = raw["forward"][cal["call"]]
            geo = frame["native_geometry"]
            inputs = frame["inputs"]
            up = cal["conic_adjoint"]["point"]
            tanfov = np.array(frame["tan_fov"], dtype=np.float32)
            focal = np.array([320., 240.], dtype=np.float32) / (2 * tanfov)
            phase = cal["phase"]
            for key, conic in [("cached_conic_stored_cov3d_native_vjp", geo["conic_opacity"]),
                               ("factor_native_vjp", [0,0,0,geo["conic_opacity"][3]])]:
                args = [*inputs["means3D"]["point_value"], *inputs["scales"]["point_value"],
                        *inputs["rotation"]["point_value"], *np.ravel(frame["viewmatrix"]),
                        *geo["covariance3D"], *map(float, focal), *map(float, tanfov),
                        up[0][0], up[0][1], up[1][1], *conic]
                out = subprocess.check_output([work / "check.exe"], input=" ".join(map(str,args)), text=True)
                observed = np.asarray(out.split(), dtype=np.float64)
                expected = np.asarray(reference["phases"][phase][key]["gradient_world"], dtype=np.float64)
                np.testing.assert_allclose(observed[:3], expected, rtol=3e-6, atol=3e-12)
                assert np.all(np.isfinite(observed))
                result[f"{phase}/{key}"] = dict(position=observed[:3].tolist(), packed_covariance=observed[3:].tolist(),
                    max_position_error=float(np.max(np.abs(observed[:3]-expected))))
    (HERE / "helper_check.json").write_text(json.dumps(result, indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
