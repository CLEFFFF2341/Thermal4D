"""Read-only CPU audit of saved v1/v4 results; no training or checkpoint edits."""
from pathlib import Path
import ast, hashlib, json
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from plyfile import PlyData

ROOT=Path('E:/ThermalGS/E-D3DGS')
OUT=Path(__file__).parent
models={k:ROOT/'output'/v for k,v in {'v1':'hairdryer_dark_native_s6666','v4':'hairdryer_units30k_s0_v4'}.items()}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def config(p):
    node=ast.parse((p/'cfg_args').read_text(),mode='eval').body
    return {x.arg:ast.literal_eval(x.value) for x in node.keywords}
c1,c4=[config(p) for p in models.values()]
result={'config_changes':{k:[c1.get(k),c4.get(k)] for k in c1.keys()|c4.keys() if c1.get(k)!=c4.get(k)},'artifacts':{},'models':{}}
for name in ['input.ply','cameras.json']:
    result['artifacts'][name]={k:sha(p/name) for k,p in models.items()}
frames=[]
for f in sorted((models['v1']/'test/ours_30000/renders').glob('*.png')):
    row={'frame':f.name}
    g1=models['v1']/'test/ours_30000/gt'/f.name
    g4=models['v4']/'test/ours_30000/gt'/f.name
    a=np.asarray(Image.open(g1).convert('RGB'),dtype=np.float64)/255
    b=np.asarray(Image.open(g4).convert('RGB'),dtype=np.float64)/255
    row['gt_equal']=bool(np.array_equal(a,b))
    for k,p in models.items():
        pred=np.asarray(Image.open(p/'test/ours_30000/renders'/f.name).convert('RGB'),dtype=np.float64)/255
        row[k]=float(-10*np.log10(np.mean((a-pred)**2)))
    row['delta']=row['v4']-row['v1']; frames.append(row)
result['paired_images']={'count':len(frames),'gt_mismatches':sum(not f['gt_equal'] for f in frames),
    'mean_psnr':{k:float(np.mean([f[k] for f in frames])) for k in models},
    'v4_worse_frames':sum(f['delta']<0 for f in frames),
    'delta_percentiles':np.percentile([f['delta'] for f in frames],[0,10,50,90,100]).tolist()}
scale=.017548104550743772
for k,p in models.items():
    v=PlyData.read(p/'point_cloud/iteration_30000/point_cloud.ply')['vertex']
    xyz=np.stack([v[n] for n in ['x','y','z']],axis=1).astype(np.float64)
    emb=np.stack([v[f'embedding_{i}'] for i in range(32)],axis=1).astype(np.float64)
    d,ix=cKDTree(xyz).query(xyz,k=21);d=d[:,1:];ix=ix[:,1:]
    diff=np.empty_like(d)
    for start in range(0,len(xyz),1000):
        sl=slice(start,start+1000)
        diff[sl]=np.linalg.norm(emb[sl,None,:]-emb[ix[sl]],axis=-1)
    stats={'points':len(xyz),'embedding_centered_rms':float(np.sqrt(np.mean((emb-emb.mean(0))**2))),
           'neighbor_embedding_difference_median':float(np.median(diff)),'recomputed_final_graph':{}}
    for label,s,coef in [('old',1.,1.),('coefficient_only',1.,.1),('v4',scale,.1)]:
        w=np.exp(-2000*d*d*s*s).astype(np.float32).astype(np.float64)
        stats['recomputed_final_graph'][label]={'mean_effective_edge_coefficient':float(np.mean(coef*np.sqrt(w))),
            'median_weight':float(np.median(w)),'weighted_loss':float(np.mean(coef*np.sqrt(diff*diff*w+1e-20)))}
    result['models'][k]=stats
result['scope']='Final-geometry KNN recomputed with SciPy; not a replay of cached training neighborhoods. Embedding statistics alone do not prove causality.'
(OUT/'v4_diagnosis.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
(OUT/'v4_paired_psnr.json').write_text(json.dumps(frames,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
