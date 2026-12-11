"""Store the original Open3D nearest-neighbor query results directly in owned NumPy rows."""
import numpy as np


def query_neighbors(o3d, points, count):
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.ascontiguousarray(points, np.float64))
    tree = o3d.geometry.KDTreeFlann(cloud)
    width = min(count, len(points) - 1)
    squared_distances = np.empty((len(points), width), dtype=np.float64)
    indices = np.empty((len(points), width), dtype=np.int32)
    for row, point in enumerate(cloud.points):
        found, idx, dist = tree.search_knn_vector_3d(point, count + 1)
        assert found == width + 1
        indices[row] = np.asarray(idx)[1:]
        squared_distances[row] = np.asarray(dist)[1:]
    return squared_distances, indices
