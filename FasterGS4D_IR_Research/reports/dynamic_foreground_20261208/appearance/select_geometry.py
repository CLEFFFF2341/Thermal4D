"""Choose the Bacon development geometry under the predeclared two-endpoint rule."""
import argparse
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"native"))
from seed_cloud import digest,save_json


def choose(candidates):
    always=("stereo_temporal","stereo_velocity")
    def dominates(a,b):
        return (a["psnr_db"]>=b["psnr_db"] and a["edge"]<=b["edge"] and
                (a["psnr_db"]>b["psnr_db"] or a["edge"]<b["edge"]))
    a,b=always
    if dominates(candidates[a],candidates[b]):
        return a,"dominates_on_full_psnr_and_edge"
    if dominates(candidates[b],candidates[a]):
        return b,"dominates_on_full_psnr_and_edge"
    if candidates[a]["edge"]==candidates[b]["edge"]:
        return a,"identical_endpoints_keep_zero_velocity"
    return min(always,key=lambda m:candidates[m]["edge"]),"tradeoff_lower_dark_thermal_edge_error"


def main(publish_render=False):
    candidates={}
    for method,group in (("stereo_temporal","native"),("stereo_velocity","motion")):
        path=HERE.parent/"results/Bacon"/method/"seed0/base/metrics.json"
        data=json.loads(path.read_bytes())
        assert (data["scene"],data["seed"],data["method"],data["stage"])==("Bacon",0,method,"base")
        target=data["groups"]["all"]
        assert target["frames"]==608
        metrics=target["models"]["candidate"]
        candidates[method]=dict(psnr_db=metrics["psnr_db"],edge=metrics["dark_thermal_edge_gradient_mae"],
              score_sha256=digest(path),training_sha256=digest(HERE.parent/group/"Bacon/seed0/train.json"))
    selected,why=choose(candidates)
    record=dict(scene="Bacon",seed=0,selection_data="declared development scene, complete official test",
          rule="Prefer joint dominance. For a tradeoff choose the lower dark-thermal edge error. Keep the simpler zero-velocity geometry in an exact tie.",
          candidates=candidates,selected_geometry=selected,use_motion=(selected=="stereo_velocity"),reason=why)
    save_json(HERE/"Bacon/selection.json",record)
    if publish_render:
        geometry="motion" if record["use_motion"] else "stereo"
        source=HERE/"Bacon"/geometry/"seed0/render_base.json"
        receipt=json.loads(source.read_bytes())
        scoring=HERE.parent/"results/Bacon"/(selected+"_timecolor")/"seed0/base/metrics.json"
        score=json.loads(scoring.read_bytes())
        assert receipt["status"]=="complete" and receipt["method"]==score["method"]==selected+"_timecolor"
        assert score["source"]["render_receipt_sha256"]==digest(source)
        final=HERE/"Bacon/render_base.json"
        temp=final.with_suffix(".tmp")
        temp.write_bytes(source.read_bytes())
        temp.replace(final)
    print(selected,why)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--publish-render",action="store_true",help="Publish the verified final render receipt at a fixed path")
    main(cli.parse_args().publish_render)
