"""Compare native and preallocated Open3D KNN outputs on every point of a real checkpoint."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys


def validate(checkpoint, dest, affinity):
    kernel = ctypes.WinDLL("kernel32",use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p,ctypes.c_size_t]
    if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), int(affinity,0)):
        raise ctypes.WinError(ctypes.get_last_error())
    local_dlls = os.add_dll_directory(str(Path(sys.prefix)/"Library/bin"))
    dtg = Path(__file__).resolve().parents[2]/"DTG"
    sys.path[:0] = [str(dtg),str(dtg/".runtime/packages")]
    import numpy as np
    import torch
    from utils.extra_utils import o3d, o3d_knn
    from dtg_knn_arrays import query_neighbors

    state, step = torch.load(checkpoint,weights_only=False,map_location="cpu")
    coordinates = state[1].detach().cpu().numpy()
    ties = np.vstack([[[0,0,0]]*3, np.eye(3), -np.eye(3)])
    cases = {}
    for case, pts, k in (("all_checkpoint_gaussians",coordinates,20),("duplicates_and_ties",ties,4)):
        original = o3d_knn(pts,k)
        actual = query_neighbors(o3d,pts,k)
        fields = {}
        for name, first, second in zip(("squared_distances","indices"),original,actual,strict=True):
            assert first.shape==second.shape and first.dtype==second.dtype and first.tobytes()==second.tobytes()
            fields[name]=dict(dtype=str(first.dtype),shape=first.shape,sha256=hashlib.sha256(first.tobytes()).hexdigest())
        cases[case]=fields
    with checkpoint.open("rb") as stream:
        signature = hashlib.file_digest(stream,"sha256").hexdigest()
    result = dict(source_checkpoint=str(checkpoint),step=step,source_sha256=signature,
                  cpu_affinity=affinity,full_equality=True,cases=cases)
    dest.write_text(json.dumps(result,indent=2),encoding="utf8")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--affinity",required=True)
    args=cli.parse_args()
    validate(args.checkpoint.resolve(),args.output,args.affinity)
