"""Evaluate masked RGB residuals and preselected hair-dryer contours on held-out renders."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path)
test = parser.parse_args().run / "test_30000"
frames = json.loads(Path("dataset/dtg_prepared/HairDryerDark/transforms_test.json").read_text())["frames"]
# Boxes selected on reference images only, in 296 x 216 rectified pixels.
boxes = {0:(73,184,161,216),100:(103,95,143,178),200:(35,76,98,156),
         300:(62,104,113,185),400:(101,77,146,162),500:(65,91,111,172),
         600:(0,94, 50,151),735:(109,117,152,194)}
stats = {}
cases = []
panels = []
def add(label, mask):
    if not mask.any():
        return
    values = stats.setdefault(label,np.zeros(5))
    values += [mask.sum(), error[mask].sum(), sq[mask].sum(), bias[mask].sum(), (yp-yt)[mask].sum()]

for i,frame in enumerate(frames):
    gt = cv2.imread(str(test/"rgb_gt"/f"{i:05}.png"))
    pred = cv2.imread(str(test/"rgb"/f"{i:05}.png"))
    if gt is None or pred is None:
        raise RuntimeError(f"Missing render {i}")
    original = cv2.imread("dataset/dtg_prepared/HairDryerDark/"+frame["file_path"]+".png")
    if not np.array_equal(gt,original):
        raise RuntimeError(f"Ground truth order or encoding mismatch at {i}")
    diff = pred.astype(float)-gt
    error = np.abs(diff).mean(2)
    sq = (diff**2).mean(2)
    bias = diff.mean(2)
    yt = gt @ np.array([.0722,.7152,.2126])
    yp = pred @ np.array([.0722,.7152,.2126])
    edges = cv2.Canny(cv2.GaussianBlur(gt,(3,3),0),20,45)>0
    band = cv2.dilate(edges.astype('uint8'),np.ones((3,3),'uint8'))>0
    dark = yt<=16
    add("all",np.ones_like(dark))
    add("dark",dark)
    add("other",~dark)
    add("dark_edge",dark & band)
    add("dark_nonedge",dark & ~band)
    add("edges",band)
    t = round(frame["time"]*735)
    if t in boxes:
        x,y,r,b = boxes[t]
        region = np.zeros_like(dark)
        region[y:b,x:r]=True
        add("dryer_roi_edge",region & band)
        add("dryer_roi_nonedge",region & ~band)
        cases.append(dict(frame=t,id=frame["file_path"],box=[x,y,r,b],edge_mae=float(error[region & band].mean())))
        heat = cv2.applyColorMap(np.uint8(np.minimum(error*10,255)),cv2.COLORMAP_INFERNO)
        tiles = [np.uint8(255*(v/255)**.55) for v in (gt,pred)] + [heat]
        for tile in tiles:
            cv2.rectangle(tile,(x,y),(r-1,b-1),(60,220,60),1)
        cv2.putText(tiles[0],str(t),(4,18),0,.55,(255,255,255),1)
        panels.append(np.hstack(tiles))

summary = {k:dict(pixels=int(n),mae=a/n,rmse=np.sqrt(s/n),bias_Y=y/n) for k,(n,a,s,_,y) in stats.items()}
(test/"regions.json").write_text(json.dumps(dict(summary=summary,cases=cases),indent=2))
cv2.imwrite(str(test/"contours.jpg"),np.vstack(panels))

