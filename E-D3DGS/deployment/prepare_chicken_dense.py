"""Known-pose COLMAP dense initialization for the native HyperNeRF benchmark.

Uses the upstream every-second-image selection, but keeps each supplied camera's
intrinsics/distortion and matches database image IDs instead of fabricating IDs.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from utils.extra_utils import o3d
from scene.colmap_loader import read_extrinsics_binary

parser=argparse.ArgumentParser()
parser.add_argument('--scene',default='data/hypernerf/vrig-chicken')
parser.add_argument('--colmap',default=r'E:\4D_Gaussian\tools\colmap\bin\colmap.exe')
parser.add_argument('--stop-after-features',action='store_true')
parser.add_argument('--stop-before-dense',action='store_true')
parser.add_argument('--cpu-matching',action='store_true')
args=parser.parse_args()
scene=Path(args.scene).resolve(); work=scene/'colmap_aligned'
work.mkdir(exist_ok=True)
images=work/'input';images.mkdir(exist_ok=True)
ids=sorted(p.stem for p in (scene/'rgb/2x').glob('*.png'))
stride=2
while len(ids)//stride>200:stride+=1
selected=ids[stride-1::stride]
for identity in selected:shutil.copy2(scene/'rgb/2x'/f'{identity}.png',images/f'{identity}.png')
database=work/'database.db'
def run(stage,*arguments):
    stamp=work/(stage+'.complete')
    if stamp.exists():return
    with (work/(stage+'.log')).open('w') as log:
        command=[args.colmap,*map(str,arguments)]
        print(stage,flush=True);subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    stamp.write_text(json.dumps({'command':command,'status':'completed'},indent=2))
run('features','feature_extractor','--database_path',database,'--image_path',images,
    '--ImageReader.single_camera_per_image','1','--FeatureExtraction.use_gpu','0',
    '--FeatureExtraction.num_threads','8')
manual=work/'manual';manual.mkdir(exist_ok=True)
camera_lines=[];image_lines=[]
with sqlite3.connect(database) as db:
    for image_id,name,camera_id in db.execute('SELECT image_id,name,camera_id FROM images ORDER BY name').fetchall():
        cam=json.loads((scene/'camera'/f'{Path(name).stem}.json').read_text())
        width,height=Image.open(images/name).size
        sx=width/cam['image_size'][0];sy=height/cam['image_size'][1]
        assert abs(sx-sy)<.001
        radial=cam['radial_distortion'];tangent=cam['tangential_distortion']
        params=np.array([cam['focal_length']*sx,cam['focal_length']*cam['pixel_aspect_ratio']*sy,
                         cam['principal_point'][0]*sx,cam['principal_point'][1]*sy,
                         radial[0],radial[1],tangent[0],tangent[1],radial[2],0,0,0],np.float64)
        db.execute('UPDATE cameras SET model=6,width=?,height=?,params=? WHERE camera_id=?',
                   (width,height,params.tobytes(),camera_id))
        camera_lines.append(f'{camera_id} FULL_OPENCV {width} {height} '+' '.join(map(str,params)))
        R=np.asarray(cam['orientation']);t=-R@np.asarray(cam['position'])
        q=Rotation.from_matrix(R).as_quat()[[3,0,1,2]]
        image_lines.append(f'{image_id} '+' '.join(map(str,[*q,*t]))+f' {camera_id} {name}\n')
    db.commit()
(manual/'cameras.txt').write_text('\n'.join(camera_lines)+'\n')
(manual/'images.txt').write_text('\n'.join(image_lines)+'\n')
(manual/'points3D.txt').write_text('')
if args.stop_after_features:
    print('Known-pose model and CPU features ready; GPU stages deferred.',flush=True)
    raise SystemExit(0)
run('matching','exhaustive_matcher','--database_path',database,
    '--FeatureMatching.use_gpu','0' if args.cpu_matching else '1',
    '--SiftMatching.cpu_brute_force_matcher','1', '--FeatureMatching.num_threads','8')
sparse=work/'triangulated';sparse.mkdir(exist_ok=True)
run('triangulation','point_triangulator','--database_path',database,'--image_path',images,
    '--input_path',manual,'--output_path',sparse,
    '--Mapper.ba_refine_focal_length','0','--Mapper.ba_refine_principal_point','0',
    '--Mapper.ba_refine_extra_params','0','--Mapper.ba_refine_sensor_from_rig','0',
    '--Mapper.fix_existing_frames','1')
extrinsics=read_extrinsics_binary(str(sparse/'images.bin'))
pose_error=0.
for image in extrinsics.values():
    original=json.loads((scene/'camera'/f'{Path(image.name).stem}.json').read_text())
    R=np.asarray(original['orientation']);t=-R@np.asarray(original['position'])
    pose_error=max(pose_error,float(np.max(np.abs(image.qvec2rotmat()-R))),float(np.max(np.abs(image.tvec-t))))
assert pose_error<1e-5,pose_error
(work/'pose_validation.json').write_text(json.dumps({'maximum_pose_error':pose_error,'registered_images':len(extrinsics)},indent=2))
if args.stop_before_dense:
    print('Sparse triangulation and fixed-pose validation complete; dense GPU stage deferred.',flush=True)
    raise SystemExit(0)
dense=work/'dense'
run('undistortion','image_undistorter','--image_path',images,'--input_path',sparse,
    '--output_path',dense,'--output_type','COLMAP')
run('stereo','patch_match_stereo','--workspace_path',dense,'--workspace_format','COLMAP',
    '--PatchMatchStereo.geom_consistency','true','--PatchMatchStereo.cache_size','8')
run('fusion','stereo_fusion','--workspace_path',dense,'--workspace_format','COLMAP',
    '--input_type','geometric','--output_path',dense/'fused.ply')
pcd=o3d.io.read_point_cloud(str(dense/'fused.ply'));count=len(pcd.points)
assert count>1000,count
voxel=.001
while len(pcd.points)>100000:
    pcd=pcd.voxel_down_sample(voxel);voxel+=.005
output=scene/'points3D_downsample.ply'
assert not output.exists(),'Refusing to overwrite initialization'
o3d.io.write_point_cloud(str(output),pcd)
manifest={'scene':str(scene),'selected_images':selected,'selection_stride':stride,
          'dense_points':count,'downsampled_points':len(pcd.points),
          'known_pose_maximum_error':pose_error,
          'matching_command':json.loads((work/'matching.complete').read_text())['command'],
          'calibration':'Supplied individual known poses and FULL_OPENCV intrinsics; camera parameters fixed during triangulation',
          'differences_from_upstream_preprocessor':'Windows wrapper; correct database IDs and individual distortion-aware cameras',
          'scope':'Dense initialization uses whole-sequence cameras as in official preprocessing'}
Path('deployment/chicken_dense_manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps({k:v for k,v in manifest.items() if k!='selected_images'},indent=2))
