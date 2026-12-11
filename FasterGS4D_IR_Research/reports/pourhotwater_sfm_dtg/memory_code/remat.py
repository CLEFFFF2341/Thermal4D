"""Optional DTG deformation activation checkpointing, with no change to the native train loop."""
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint


@contextmanager
def rematerialize(deform_type):
    original = deform_type.forward

    @wraps(original)
    def forward(module, *args, **kwargs):
        if not torch.is_grad_enabled():
            return original(module, *args, **kwargs)

        def pure(*values, **options):
            # DTG changes time_emb in place. Each original forward and each replay
            # must start from exactly the caller-supplied pre-offset timestamps.
            if len(values) > 5:
                values = (*values[:5], values[5].clone(), *values[6:])
            else:
                options["time_emb"] = options["time_emb"].clone()
            return original(module, *values, **options)

        return checkpoint(pure, *args, use_reentrant=False, preserve_rng_state=True, **kwargs)

    with patch.object(deform_type, "forward", forward):
        yield


def main():
    from scene.deformation import multiemb_thermal_deform_network
    entry = Path(sys.argv.pop(1)).resolve()
    if entry.name != "generalization_dtg_train.py":
        raise ValueError("Expected the native DTG training and RNG wrapper")
    sys.argv[0] = str(entry)
    with rematerialize(multiemb_thermal_deform_network):
        runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
