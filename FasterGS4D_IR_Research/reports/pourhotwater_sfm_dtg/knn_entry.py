"""Keep the original Open3D KNN query in a short-lived CPU process during native DTG training."""
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1]/"deployment")]
import dtg_knn_arrays
import knn_isolated


if __name__ == "__main__":
    entry = Path(sys.argv.pop(1)).resolve()
    if entry.name not in {"remat.py", "generalization_dtg_train.py"}:
        raise ValueError("Unexpected training entry point")
    sys.argv[0] = str(entry)
    with patch.object(dtg_knn_arrays, "query_neighbors", knn_isolated.query_neighbors):
        runpy.run_path(str(entry), run_name="__main__")
