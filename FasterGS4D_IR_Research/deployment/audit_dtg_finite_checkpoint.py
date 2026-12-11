"""Audit all native full checkpoint floating tensors on CPU, including Adam and densification."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


NAMES = ("active_sh_degree","xyz","deformation","features_dc","features_rest","thermal_dc","thermal_rest",
         "scaling","rotation","opacity","thermal_opacity","modality_logits","embedding","thermal_embedding",
         "max_radii2D","xyz_gradient_accum","denom","xyz_gradient_accum_rgb","xyz_gradient_accum_th",
         "denom_rgb","denom_th","optimizer","spatial_lr_scale")


def collect(node, path, rows):
    if isinstance(node,torch.Tensor):
        a = node.detach().numpy()
        finite = np.isfinite(a)
        n = np.size(finite) - np.count_nonzero(finite)
        ok = a if n == 0 else a[finite]
        rows[path] = dict(shape=list(a.shape),dtype=str(a.dtype),nonfinite=int(n),
                          minimum=float(ok.min()) if ok.size else None,maximum=float(ok.max()) if ok.size else None)
        if n:
            rows[path].update(nan=int(np.isnan(a).sum()),positive_infinity=int(np.isposinf(a).sum()),
                              negative_infinity=int(np.isneginf(a).sum()))
    elif isinstance(node,dict):
        for key, value in node.items():
            collect(value,f"{path}/{key}",rows)
    elif isinstance(node,(list,tuple)):
        for key, value in enumerate(node):
            collect(value,f"{path}/{key}",rows)
    elif isinstance(node,float) and not np.isfinite(node):
        raise ValueError(f"Invalid checkpoint scalar at {path}")


def audit(path):
    native, step = torch.load(path,map_location="cpu",weights_only=False)
    rows={}
    for name, node in zip(NAMES,native,strict=True):
        collect(node,name,rows)
    with path.open("rb") as stream:
        signature = hashlib.file_digest(stream,"sha256").hexdigest()
    return dict(step=step,sha256=signature,points=len(native[1]),nonfinite=sum(v["nonfinite"] for v in rows.values()),
                elements=sum(int(np.prod(v["shape"])) for v in rows.values()),tensors=rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--save",type=Path,required=True)
    cli.add_argument("checkpoints",type=Path,nargs="+")
    args=cli.parse_args()
    records = [audit(path) for path in args.checkpoints]
    args.save.write_text(json.dumps(records,indent=2),encoding="utf8")
    print([(r["step"],r["nonfinite"],r["elements"]) for r in records])
