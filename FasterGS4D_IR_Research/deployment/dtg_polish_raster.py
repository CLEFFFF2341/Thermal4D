"""Single-thread CPU DTG alpha compositor; the GN step uses the same forward pass."""
import ctypes
from functools import lru_cache
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
from build_gaussian_cpu_blend import ROOT, compiler_env, sha

SOURCE = Path(__file__).with_suffix(".cpp")
BUILD = ROOT/".runtime/dtg_polish_raster"
DLL = BUILD/"dtg_polish_raster.dll"
RECEIPT = BUILD/"build.json"


def build():
    BUILD.mkdir(parents=True, exist_ok=True)
    env = compiler_env()
    path = next(v for k,v in env.items() if k.upper()=="PATH")
    cl = shutil.which("cl.exe", path=path)
    cmd = [cl,"/nologo","/O2","/fp:precise","/std:c++17","/EHsc","/LD",str(SOURCE),f"/Fe:{DLL.name}"]
    subprocess.run(cmd, cwd=BUILD, env=env, check=True)
    RECEIPT.write_text(json.dumps(dict(command=cmd, source_sha256=sha(SOURCE), dll_sha256=sha(DLL)),indent=2))


@lru_cache(maxsize=1)
def function():
    receipt = json.loads(RECEIPT.read_bytes())
    if sha(SOURCE)!=receipt["source_sha256"] or sha(DLL)!=receipt["dll_sha256"]:
        raise ValueError("DTG compositor requires rebuilding")
    fn=ctypes.CDLL(str(DLL)).dtg_raster
    fn.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*6
    fn.restype=ctypes.c_int
    return fn


def evaluate(splats, colors, target=None, width=320, height=240):
    splats,colors=(np.ascontiguousarray(a,dtype=np.float32) for a in (splats,colors))
    n=len(splats)
    if splats.shape!=(n,10) or colors.shape!=(n,3) or not np.isfinite(splats).all() or not np.isfinite(colors).all():
        raise ValueError("Invalid DTG splat or color")
    tiles=splats[:,6:]
    if (np.any(tiles<0) or np.any(tiles!=np.floor(tiles)) or np.any(tiles[:,2:]<tiles[:,:2])
            or np.any(tiles[:,2:]>[(width+15)//16,(height+15)//16]) or np.any(splats[:,5]>1)):
        raise ValueError("Invalid native tile bounds or opacity")
    image=np.empty((height,width,3),np.float32)
    b=h=None
    if target is not None:
        target=np.ascontiguousarray(target,dtype=np.float32)
        if target.shape!=image.shape or not np.isfinite(target).all():
            raise ValueError("Invalid RGB target")
        b=np.zeros((n,1,2),np.float64)
        h=np.zeros((n,1,3),np.float64)
    arrays=(splats,colors,image,target,b,h)
    rc=function()(n,width,height,*(None if a is None else a.ctypes.data for a in arrays))
    if rc: raise ValueError(rc)
    return image,b,h


def render(splats, colors):
    return evaluate(splats,colors)[0]


def center_grad(splats, colors, image, target):
    actual,b,h=evaluate(splats,colors,target)
    if not np.array_equal(actual,image):
        raise ValueError("Supplied image came from a different forward pass")
    return b,h


if __name__=="__main__":
    build()
