"""Write the original native Gaussian PLY schema with bounded temporary memory."""
from pathlib import Path
import os

import numpy as np


def save_ply(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".ply.tmp")
    count = model._xyz.shape[0]
    names = model.construct_list_of_attributes()
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {count}"]
    header.extend(f"property float {name}" for name in names)
    header.append("end_header")
    harmonics = (model._features_dc, model._features_rest, model._thermal_dc, model._thermal_rest)
    fields = (model._opacity, model._thermal_opacity, model._logit_modality, model._scaling,
              model._rotation, model._embedding, model._t_embedding)
    with temporary.open("wb") as output:
        output.write(("\n".join(header) + "\n").encode("ascii"))
        for first in range(0, count, 2048):
            rows = slice(first, first + 2048)
            xyz = model._xyz[rows].detach().cpu().numpy()
            columns = [xyz, np.zeros_like(xyz)]
            for tensor in harmonics:
                columns.append(tensor[rows].detach().transpose(1, 2).flatten(1).contiguous().cpu().numpy())
            columns.extend(tensor[rows].detach().cpu().numpy() for tensor in fields)
            block = np.concatenate(columns, axis=1).astype("<f4", copy=False)
            assert block.shape == (len(xyz), len(names))
            output.write(block.tobytes(order="C"))
    os.replace(temporary, path)
