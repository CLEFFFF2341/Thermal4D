"""Fit RGB channel gains and offsets on native training predictions, then freeze on test cameras."""
import hashlib
import io
from PIL import Image
import numpy as np
from render import HERE, JOB, OUTPUT, digest, read
from score import metrics, write_json

ARMS=("dtg","faster_refined")


def load(path, expected):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected:
        raise ValueError(f"Image changed since scoring: {path}")
    with Image.open(io.BytesIO(raw)) as image:
        assert image.mode=="RGB" and image.size==(320,240)
        return np.asarray(image,dtype=np.int32)


def coefficients(stats):
    count,sx,sy,sxx,sxy=stats.astype(np.float64)
    var=sxx-sx*(sx/count)
    assert np.all(var>0)
    a=(sxy-sx*(sy/count))/var
    b=(sy-a*sx)/count
    return dict(pixels=int(count[0]), gain=a.tolist(),bias_uint8=b.tolist())


def run():
    record=read(HERE/"result.json")
    assert digest(HERE/"per_view.json")==record["fit_frames_sha256"]
    previous=read(HERE/"per_view.json")
    train={"dtg":OUTPUT/"dtg/train/ours_30000/train_rgb/renders","faster_refined":OUTPUT/"faster_refined"}
    test={"dtg":JOB.output/"dtg/test/ours_30000/test_rgb/renders","faster_refined":JOB.output/"faster_native_refined/renders"}
    stats={arm:{s:np.zeros((5,3),dtype=np.int64) for s in ("left","right")} for arm in ARMS}
    for row in previous:
        if row["split"]!="train":
            continue
        gt=load(JOB.data/"rgb"/row["rgb"],row["gt_sha256"]).reshape(-1,3)
        for arm in ARMS:
            pred=load(train[arm]/f"{row['index']:05d}.png",row["prediction_sha256"][arm]).reshape(-1,3)
            accumulator=stats[arm][row["side"]]
            accumulator[0]+=len(gt)
            for k,value in enumerate((pred,gt,pred*pred,pred*gt),start=1):
                accumulator[k]+=value.sum(0,dtype=np.int64)
    fits={}
    for arm in ARMS:
        scoped=stats[arm]
        fits[arm]={g:coefficients(s) for g,s in {**scoped,"all":scoped["left"]+scoped["right"]}.items()}
    output=[]
    for row in previous:
        if row["split"]!="test":
            continue
        gt=load(JOB.data/"rgb"/row["rgb"],row["gt_sha256"]).astype(np.float32)/255
        item=dict(index=row["index"],side=row["side"],psnr={})
        for arm in ARMS:
            pred=load(test[arm]/f"{row['index']:05d}.png",row["prediction_sha256"][arm])
            values={"original":metrics.psnr(pred.astype(np.float32)/255,gt)}
            assert values["original"]==row["psnr"][arm]
            for group,key in (("one_fit","all"),("per_camera_fit",row["side"])):
                meta=fits[arm][key]
                transformed=np.clip(pred*np.asarray(meta["gain"])+np.asarray(meta["bias_uint8"]),0,255)
                values[group]=metrics.psnr(np.floor(transformed+.5).astype(np.float32)/255,gt)
            item["psnr"][arm]=values
        output.append(item)
    means={}
    for side in ("all","left","right"):
        subset=[r for r in output if side=="all" or r["side"]==side]
        means[side]={}
        for arm in ARMS:
            a={k:float(np.mean([r["psnr"][arm][k] for r in subset],dtype=np.float32))
               for k in ("original","one_fit","per_camera_fit")}
            a.update(global_delta=a["one_fit"]-a["original"],camera_delta=a["per_camera_fit"]-a["original"])
            means[side][arm]=a
    write_json(HERE/"color_per_view.json",output)
    write_json(HERE/"color.json",dict(scene=JOB.scene,train=808,test=808,channels=["R","G","B"],
          design="OLS on unweighted training pixels and individual RGB channels; apply fixed fit, clip and round to nearest PNG code before test PSNR.",
          fits=fits,test_psnr=means,source_per_view_sha256=digest(HERE/"per_view.json"),
          color_scores_sha256=digest(HERE/"color_per_view.json"),code_sha256=digest(HERE/"color.py")))


if __name__=="__main__":
    run()
