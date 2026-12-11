"""Bind an independent DTG run after the upstream safe_state reset, including its RNG sidecars."""
import hashlib
import json
import os
from pathlib import Path
import random
import runpy
import sys
from unittest.mock import patch

import numpy as np
import torch


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def array_sha(tensor):
    return sha(tensor.detach().cpu().contiguous().numpy().tobytes())


def validated_states(seed, include_cuda=True):
    p=random.getstate()
    n=np.random.get_state()
    wanted=np.random.RandomState(seed).get_state()
    assert p==random.Random(seed).getstate() and n[0]==wanted[0]
    assert np.array_equal(n[1],wanted[1]) and n[2:]==wanted[2:]
    cpu=torch.get_rng_state()
    assert torch.equal(cpu,torch.Generator(device="cpu").manual_seed(seed).get_state())
    cuda=torch.cuda.get_rng_state_all() if include_cuda else []
    for i,state in enumerate(cuda):
        assert torch.equal(state,torch.Generator(device=f"cuda:{i}").manual_seed(seed).get_state())
    return dict(python=sha(json.dumps(p,separators=(",",":")).encode()),
                numpy=sha(json.dumps([n[0],n[1].tolist(),*n[2:]],separators=(",",":")).encode()),
                torch_cpu=array_sha(cpu), torch_cuda=[array_sha(state) for state in cuda])


def seed_all(seed, include_cuda=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if include_cuda:
        torch.cuda.manual_seed_all(seed)
    return validated_states(seed,include_cuda)


def main():
    from utils import general_utils
    contract_path=Path(os.environ["DTG_SEED_CONTRACT"])
    contract=json.loads(contract_path.read_bytes())
    signature=sha(contract_path.read_bytes())
    receipt=Path(os.environ["DTG_SEED_RECEIPT"])
    seed=contract["seed"]
    model=Path(sys.argv[sys.argv.index("--model_path")+1]).resolve()
    if seed!=1 or model!=Path(contract["training_directory"]).resolve():
        raise ValueError("Seed wrapper requires its own bound model directory")
    if sha(Path(general_utils.__file__).read_bytes())!=contract["upstream_seed_function_file_sha256"]:
        raise ValueError("The upstream RNG setup changed after preparation")
    next_entry=Path(sys.argv.pop(1)).resolve(strict=True)
    sys.argv[0]=str(next_entry)
    original=general_utils.safe_state
    native_save=torch.save
    observed=[]
    def seeded_safe_state(quiet):
        original(quiet)
        previous=validated_states(0)
        states=seed_all(seed)
        assert all(previous[k]!=states[k] for k in states)
        observed.append(states)
        assert len(observed)==1 and len(states["torch_cuda"])>0
        receipt.parent.mkdir(parents=True,exist_ok=True)
        with receipt.open("x",encoding="utf8",newline="\n") as stream:
            json.dump(dict(seed=seed,seed_contract_sha256=signature,upstream_initial_seed=0,
                      upstream_state_sha256=previous,bound_state_sha256=states,torch=torch.__version__,
                      gpu=torch.cuda.get_device_name(0),native_model_path=str(model)),stream,indent=2)
            stream.write("\n")
    def bound_save(payload, dest, *args, **kwargs):
        if (isinstance(payload,dict) and {"iteration","model_sha256","python","numpy","torch_cpu","torch_cuda"}<=payload.keys()):
            assert len(observed)==1
            payload=dict(payload,experiment_seed=seed,seed_contract_sha256=signature)
        return native_save(payload,dest,*args,**kwargs)
    with patch.object(general_utils,"safe_state",seeded_safe_state),patch.object(torch,"save",bound_save):
        runpy.run_path(str(next_entry),run_name="__main__")
    if len(observed)!=1:
        raise RuntimeError("The upstream training entry did not consume the independent seed binding")


if __name__=="__main__":
    main()
