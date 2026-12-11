"""Launch the standard trainer with two image-preload workers on the Windows workstation."""
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch


def main():
    entry = Path(__file__).resolve().parents[2] / "deployment/run.py"
    name, = sys.argv[1:]
    dll = Path(sys.prefix) / "Library/bin"
    with os.add_dll_directory(str(dll)):
        os.environ["PATH"] = str(dll) + os.pathsep + os.environ["PATH"]
        import torch.multiprocessing as mp
        native_pool = mp.Pool

        def preload_pool(processes=None, *args, **kwargs):
            return native_pool(min(2, processes or 2), *args, **kwargs)

        sys.argv = [str(entry), "train", name]
        with patch.object(mp, "Pool", preload_pool):
            runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
