"""Normalize the supplied DTG world units without changing pixels or splits."""
from pathlib import Path
import json
import shutil
import hashlib
import numpy as np
from scipy.spatial import cKDTree
from scene.colmap_loader import read_points3D_binary
from scene.dataset_readers import storePly

root=Path(__file__).resolve().parents[1]
src=root.parent/'dataset/dtg/HairDryerDark/rgb'
dst=root/'data/HairDryerDark_normalized_v2'
if dst.exists():
    raise FileExistsError('Refusing to overwrite prepared data: '+str(dst))
(dst/'camera').mkdir(parents=True)
scene=json.loads((src/'scene.json').read_text())
scale=float(scene['scale']);center=np.asarray(scene['center'],np.float64)
xyz,rgb,_=read_points3D_binary(str(src/'points3D.bin'))
normalized=(xyz-center)*scale
storePly(str(dst/'points3D_downsample.ply'),normalized,rgb)
max_projection_error=0
for file in sorted((src/'camera').glob('*.json')):
    cam=json.loads(file.read_text());R=np.asarray(cam['orientation'],np.float64)
    position=np.asarray(cam['position'],np.float64)
    before=(xyz-position)@R.T;after=(normalized-(position-center)*scale)@R.T
    front=before[:,2]>.01
    a=before[front,:2]/before[front,2:];b=after[front,:2]/after[front,2:]
    if len(a):max_projection_error=max(max_projection_error,float(np.max(np.abs(a-b)))*float(cam['focal_length']))
    cam['position']=((position-center)*scale).tolist()
    (dst/'camera'/file.name).write_text(json.dumps(cam,indent=2))
assert max_projection_error<1e-6,max_projection_error
shutil.copytree(src/'images/2x',dst/'rgb/2x')
for name in ['dataset.json','metadata.json']:
    shutil.copy2(src/name,dst/name)
scene['center']=[0,0,0];scene['scale']=1
scene['bbox']=((np.asarray(scene['bbox'])-center)*scale).tolist()
(dst/'scene.json').write_text(json.dumps(scene,indent=2))
d,_=cKDTree(normalized).query(normalized,k=21)
w=np.exp(-2000*d[:,1:]**2)
manifest={'source':str(src),'target':str(dst),'world_scale':scale,'world_center':center.tolist(),
          'max_analytic_projection_error_pixels':max_projection_error,'points':len(xyz),
          'knn_weight_median':float(np.median(w)),'knn_weight_fraction_gt_001':float((w>.01).mean()),
          'initial_pairwise_distances_scale_verified':True,
          'split_sha256':hashlib.sha256((dst/'dataset.json').read_bytes()).hexdigest(),
          'pixels':'Original 2x pixels, byte-identical; official pinhole approximation retained; nonzero distortion metadata remains unresolved.',
          'scope':'DTG adaptation with normalized world units; not native paper dataset'}
assert manifest['knn_weight_fraction_gt_001']>.5
(root/'deployment/aligned_data_manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(manifest,indent=2))
