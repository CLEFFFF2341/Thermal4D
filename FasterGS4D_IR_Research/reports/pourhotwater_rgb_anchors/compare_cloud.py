"""Compare stereo depths with a depth estimate from nearby original COLMAP projections."""
import json
import numpy as np
from scipy.spatial import cKDTree
import prepare as p


def main():
    anchors = np.load(p.HERE/"anchors.npz")
    xyz, colors, uv = (anchors[k][anchors["stable"]] for k in ("xyz","rgb","uv"))
    frame_ids = anchors["index"][anchors["stable"]]
    nn = cKDTree(p.cloud).query(xyz)[0]
    errors = []
    in_radius = 0
    for frame in np.unique(frame_ids):
        mask = frame_ids == frame
        pixels, depths, ok = p.project(p.cloud, frame)
        dist, ids = cKDTree(pixels[ok]).query(uv[mask], k=5)
        # Depth of the closest projected seed. The spatial-distance filter avoids large image-space extrapolations.
        reliable = dist[:,0] < 5.
        in_radius += reliable.sum()
        stereo = xyz[mask][reliable]
        rgb = colors[mask][reliable]
        sparse = p.unproject(uv[mask][reliable], depths[ok][ids[reliable,0]], frame)
        k = int(frame+25 if frame+25<len(p.rows) else frame-25)
        inside = p.project(stereo,k)[2] & p.project(sparse,k)[2]
        errors.append(np.stack([p.photo(stereo,rgb,k)[inside], p.photo(sparse,rgb,k)[inside]],axis=1))
    errors = np.concatenate(errors)
    out = dict(stable_points=len(xyz), left_source=int((frame_ids%2==0).sum()),
               right_source=int((frame_ids%2!=0).sum()),
               nearest_original_distance_p10_p50_p90=np.quantile(nn, [.1,.5,.9]).tolist(),
               anchors_with_original_projected_point_within_5px=int(in_radius),jointly_in_frame=len(errors),
               median_rgb_mae_8bit=dict(stereo=float(np.median(errors[:,0])), nearest_projected_seed=float(np.median(errors[:,1]))),
               mean_rgb_mae_8bit=dict(stereo=float(errors[:,0].mean()), nearest_projected_seed=float(errors[:,1].mean())),
               validation="Original training image i+25 or i-25. Common visible coordinates, no occlusion mask.",
               input_npz_sha256=p.sha(p.HERE/"anchors.npz"))
    (p.HERE/"comparison.json").write_text(json.dumps(out,indent=2)+"\n", encoding="utf8")
    print(out)


if __name__=="__main__":
    main()
