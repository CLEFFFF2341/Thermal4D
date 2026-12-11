"""Use a separately built raster adjoint with DTG's installed forward and Python bindings."""
from contextlib import contextmanager
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import runpy
import sys
from unittest.mock import patch


@contextmanager
def raster_backward(binary):
    from diff_gaussian_rasterization import _C as native

    binary = Path(binary).resolve(strict=True)
    if binary == Path(native.__file__).resolve() or not binary.name.startswith("_C."):
        raise ValueError(f"Expected a separate compiled raster extension, got {binary}")
    spec = spec_from_file_location("dtg_stable_adjoint._C", binary)
    if spec is None or spec.loader is None:
        raise ImportError(binary)
    extension = module_from_spec(spec)
    spec.loader.exec_module(extension)
    with patch.object(native, "rasterize_gaussians_backward", extension.rasterize_gaussians_backward):
        yield


if __name__ == "__main__":
    binary = Path(sys.argv.pop(1))
    entry = Path(sys.argv.pop(1)).resolve(strict=True)
    sys.argv[0] = str(entry)
    with raster_backward(binary):
        runpy.run_path(str(entry), run_name="__main__")
