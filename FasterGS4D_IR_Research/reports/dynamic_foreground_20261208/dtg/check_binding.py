"""Exercise DTG's real safe_state + seed binding and sidecar save/restore without training a model."""
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parent/"native"))
from bind_seed import seed_all, validated_states
from seed_cloud import digest, save_json


def probe():
    from utils.general_utils import safe_state
    seed_all(6666)
    safe_state(False)
    captured=validated_states(1)
    dest=Path(sys.argv[sys.argv.index("--model_path")+1])/"probe.rng.pt"
    payload=dict(iteration=0,model_sha256="no optimization",python=random.getstate(),numpy=np.random.get_state(),
                 torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state_all())
    torch.save(payload,dest)
    reset=seed_all(71)
    assert all(reset[k]!=captured[k] for k in captured)
    saved=torch.load(dest,map_location="cpu",weights_only=False)
    assert saved["experiment_seed"]==1 and saved["seed_contract_sha256"]==digest(Path(os.environ["DTG_SEED_CONTRACT"]))
    random.setstate(saved["python"])
    np.random.set_state(saved["numpy"])
    torch.set_rng_state(saved["torch_cpu"])
    torch.cuda.set_rng_state_all(saved["torch_cuda"])
    assert validated_states(1)==captured


def check():
    base_contract=HERE/"Bacon/seed1/contract.json"
    with tempfile.TemporaryDirectory(dir=ROOT/".runtime") as tmp:
        root=Path(tmp)
        contract=json.loads(base_contract.read_bytes())
        # Use a private smoke directory so no files can appear in the real training directory.
        contract["training_directory"]=str(root.resolve())
        save_json(root/"contract.json",contract)
        env=dict(os.environ,DTG_SEED_CONTRACT=str(root/"contract.json"),DTG_SEED_RECEIPT=str(root/"seed.json"))
        argv=[sys.executable,"-X","utf8","-B",str(ROOT.parent/"DTG/deployment/run.py"),str(HERE/"bind_seed.py"),
              str(Path(__file__)), "--probe","--model_path",str(root)]
        subprocess.run(argv,cwd=ROOT,env=env,check=True)
        initial=json.loads((root/"seed.json").read_bytes())
        assert initial["seed"]==1 and initial["upstream_initial_seed"]==0
        result=dict(source_contract_sha256=digest(base_contract),test_mode="upstream safe_state only; no training, raster or real checkpoint",
              observed_seed=1,upstream_reset_seed=0,upstream_rng_sha256=initial["upstream_state_sha256"],
              bound_rng_sha256=initial["bound_state_sha256"],sidecar_seed_contract_bound=True,
              restored_all_rng_from_sidecar=True,torch=initial["torch"],gpu=initial["gpu"],
              binding_source_sha256=digest(HERE/"bind_seed.py"),probe_source_sha256=digest(Path(__file__)))
    save_json(HERE/"binding_check.json",result)
    print("Independent seed binding and four-state recovery passed")


if __name__=="__main__":
    if "--probe" in sys.argv:
        probe()
    else:
        check()
