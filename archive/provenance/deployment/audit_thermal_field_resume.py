"""Check real auxiliary optimizer continuation and standalone RGB export."""
import json
import sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import Framework
from Implementations import Datasets
from Methods.FasterGS4D.Model import FasterGS4DModel
from Methods.FasterGS4D.Renderer import FasterGS4DRenderer
Framework.setup(config_path='configs/fastergs4d_hairdryer_dark.yaml',require_custom_config=True)
run=ROOT/'reports/thermal_v2/round7_field_resume_smoke_s0'
trainer=torch.load(run/'prefix.train',weights_only=False)
steps=sorted(set(float(s['step']) for s in trainer.thermal_field_optimizer.state.values()))
assert steps==[750.] and trainer.model.num_iterations_trained==1250
assert trainer.renderer.field is trainer.thermal_field
model=FasterGS4DModel.load(str(run/'final.pt')).eval()
assert not hasattr(model,'thermal_field') and model.gaussians.thermal_dc is None
renderer=FasterGS4DRenderer(model)
dataset=Datasets.get_dataset(dataset_type=Framework.config.GLOBAL.DATASET_TYPE,path=Framework.config.DATASET.PATH)
view=dataset.data['train'][100]
with torch.no_grad():
    a=renderer.render_image_inference(view,to_chw=True)['rgb']
    b=trainer.renderer.render_image_inference(view,to_chw=True)['rgb']
error=float((a-b).abs().max())
assert error<1e-6
result=dict(resume_completed_steps=1250,field_optimizer_steps=steps,field_reference_preserved=True,
            standalone_rgb_model_has_no_auxiliary_field=True,rgb_export_max_error=error)
(run/'resume_audit.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
Framework.teardown()
