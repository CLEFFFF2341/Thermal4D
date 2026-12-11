"""Check exact/near RGB repeats, temporal proximity, and native 30k camera sampler states on CPU."""
from collections import Counter
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="4"
import cv2
import numpy as np
from PIL import Image
import yaml

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"reports/pourhotwater_training_controls/verification"))
from sampling import snapshot


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def psnr(sse):
    return 10*math.log10(320*240*3*255**2 / sse)


def stats(values):
    return dict(mean=float(np.mean(values)),minimum=float(np.min(values)),
                median=float(np.median(values)),maximum=float(np.max(values)))


def main():
    data=ROOT/"data/generalization_20261124/PourHotWater"
    folders=[Path(yaml.safe_load((ROOT/"configs"/f"pourhotwater_{arm}_rgb_s0.yaml").read_bytes())["DATASET"]["PATH"])
             for arm in ("sfm","sfm_dense")]
    manifest=read(data/"alignment.json")
    known=read(ROOT/"reports/generalization_20261124/PourHotWater/data/aligned_png_sha256.json")
    images={}; encoded={}; decoded={}; blocks={}
    for split in ("train","test"):
        assert len(manifest[split])==808
        images[split]=[]; encoded[split]=set(); decoded[split]=set(); block=[]
        for i,row in enumerate(manifest[split]):
            selected="left" if (i%2==0)==(split=="train") else "right"
            assert f"_{selected}_" in row["rgb"] and row["timestamp"]==i/808
            rel="rgb/"+row["rgb"]; p=data/rel; raw=p.read_bytes(); signature=sha(raw)
            assert signature==known[rel]
            for folder in folders:
                assert os.path.samefile(p,folder/rel) or sha((folder/rel).read_bytes())==signature
            with Image.open(io.BytesIO(raw)) as im:
                assert im.size==(320,240)
                rgb=np.asarray(im.convert("RGB"))
            images[split].append(rgb)
            encoded[split].add(signature);decoded[split].add(sha(rgb.tobytes()))
            # Sum channels separately within 8x8 spatial blocks; all subsequent dot products fit exactly in float64.
            block.append(rgb.reshape(30,8,40,8,3).sum(axis=(1,3)).reshape(-1))
        blocks[split]=np.asarray(block,dtype=np.float64)
    assert encoded["train"].isdisjoint(encoded["test"]) and decoded["train"].isdisjoint(decoded["test"])
    train,test=blocks["train"],blocks["test"]
    block_dist=(np.square(test).sum(axis=1)[:,None]+np.square(train).sum(axis=1)[None,:]-2*test@train.T)
    # Jensen: each sum of 64 channel-wise squared errors is >= squared block-sum difference / 64.
    # Verify every candidate above the loose 30 dB gate using full-resolution uint8 RGB.
    threshold_sse=(320*240*3*255**2)/1000
    candidate=np.argwhere(block_dist <= 64*threshold_sse)
    high=[]
    for test_i,train_j in candidate:
        test_i,train_j=int(test_i),int(train_j)
        sse=cv2.norm(images["test"][test_i],images["train"][train_j],cv2.NORM_L2SQR)
        assert sse>0
        score=psnr(sse)
        if score>=30: high.append((test_i,train_j,score))
    peak=max(high,key=lambda x:x[2]) if high else None
    gates={}
    for d in (30,35,40):
        pairs=[(i,j) for i,j,p in high if p>=d]
        gates[str(d)]=dict(pairs=len(pairs),distinct_test_frames=len({i for i,j in pairs}),
                           same_side_pairs=sum((i-j)%2!=0 for i,j in pairs),
                           same_side_immediately_adjacent_pairs=sum(abs(i-j)==1 for i,j in pairs),
                           pairs_farther_than_four_timestamps=sum(abs(i-j)>4 for i,j in pairs))
    copy_scores=[]; average_scores=[]; quantized_average_scores=[]
    neighbor_counts=Counter(); offsets=Counter()
    for i,row in enumerate(manifest["test"]):
        side="_left_" if "_left_" in row["rgb"] else "_right_"
        eligible=[j for j,r in enumerate(manifest["train"]) if side in r["rgb"]]
        gap=min(abs(i-j) for j in eligible)
        near=[j for j in eligible if abs(i-j)==gap]
        neighbor_counts[len(near)]+=1; offsets[gap]+=1
        gt=images["test"][i]
        copy_scores.append(psnr(cv2.norm(gt,images["train"][min(near)],cv2.NORM_L2SQR)))
        avg=np.mean([images["train"][j] for j in near],axis=0)
        average_scores.append(psnr(float(np.square(gt-avg).sum())))
        averaged_rgb8 = np.floor(avg + 0.5).astype(np.uint8)
        quantized_average_scores.append(psnr(cv2.norm(gt, averaged_rgb8, cv2.NORM_L2SQR)))
    checks={}
    for name in ("sfm","sfm_dense"):
        run=read(ROOT/"reports"/f"pourhotwater_{name}_rgb_s0/run.json")
        ckpt=Path(run["model_path"])/"checkpoints"
        checks[name]={}
        for file,count in (("0010000.train",10001),("0020000.train",20001),("final.train",30000)):
            s=snapshot(ckpt/file,count)
            checks[name][str(count)]=dict(cursor=s["cursor"],permutation_sha256=s["permutation_sha256"])
    agreement={k:checks["sfm"][k]==checks["sfm_dense"][k] for k in checks["sfm"]}
    result=dict(scene="PourHotWater",official_manifest_sha256=sha((data/"alignment.json").read_bytes()),
                rgb_images_per_split={k:len(v) for k,v in images.items()},
                sparse_dense_rgb_verified_same_bytes=True,
                unique_encoded={k:len(v) for k,v in encoded.items()},unique_decoded={k:len(v) for k,v in decoded.items()},
                shared_encoded_sha256_count=len(encoded["test"]&encoded["train"]),
                shared_decoded_rgb_sha256_count=len(decoded["test"]&decoded["train"]),
                all_cross_split_pairs=len(test)*len(train),pairs_above_30db_bound_checked_at_full_resolution=len(candidate),
                image_similarity_threshold_counts=gates,
                most_similar_pair=dict(test_index=peak[0],train_index=peak[1],psnr_db=peak[2]) if peak else None,
                same_camera_nearest_time_separation_in_frame_intervals=dict(offsets),
                same_camera_nearest_training_neighbor_count=dict(neighbor_counts),
                copy_nearest_same_camera_rgb_psnr_db_ties_choose_earlier=stats(copy_scores),
                average_nearest_same_camera_rgb_psnr_db=stats(average_scores),
                average_nearest_same_camera_rgb_uint8_psnr_db=stats(quantized_average_scores),
                camera_sampler_snapshots=checks,identical_sampler_snapshot=agreement)
    output=HERE/"split_audit.json"
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(result,ensure_ascii=False))


if __name__=="__main__":
    main()
