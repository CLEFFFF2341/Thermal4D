"""Find actual DTG clone copies and wide split siblings in its archived post-event checkpoints."""
import os
from pathlib import Path
import sys

from run_density import BASE, HERE, RADIUS, digest, save

dll = Path(sys.prefix)/"Library/bin"
handle = os.add_dll_directory(str(dll))
os.environ["PATH"] = str(dll)+os.pathsep+os.environ["PATH"]
import numpy as np
import torch


def inspect(step):
    path = BASE.output/"dtg"/f"chkpnt{step}.pth"
    sidecar = path.with_suffix(".rng.pt")
    expected = torch.load(sidecar,map_location="cpu",weights_only=False)["model_sha256"]
    assert expected == digest(path)
    state, iteration = torch.load(path,map_location="cpu",mmap=True,weights_only=False)
    assert iteration == step and state[-1] == RADIUS
    optimizer = state[-2]
    key, = [g["params"][0] for g in optimizer["param_groups"] if g["name"] == "xyz"]
    moved = np.any(optimizer["state"][key]["exp_avg_sq"].numpy() != 0, axis=1)
    suffix = int(np.flatnonzero(moved)[-1] + 1)
    xyz = state[1].detach().numpy()
    assert not moved[suffix:].any()
    scale = state[7].detach().exp().amax(dim=1).numpy()
    threshold = .01 * RADIUS
    wide = np.flatnonzero(scale[suffix:] > threshold) + suffix
    keys = (3,4,5,6,7,8,9,10,11,12,13)
    # Exclude XYZ. Preserve all inherited appearance, scaling, rotations, opacities, routing and embeddings.
    inherited = np.concatenate([state[k].detach().numpy()[wide].reshape(len(wide),-1) for k in keys],axis=1)
    _, label, counts = np.unique(inherited,axis=0,return_inverse=True,return_counts=True)
    order = np.argsort(label,kind="stable")
    offsets = np.cumsum(counts) - counts
    examples = []
    for group in np.flatnonzero(counts == 2):
        a,b = wide[order[offsets[group]:offsets[group]+2]]
        if not np.array_equal(xyz[a],xyz[b]):
            examples.append([int(a),int(b)])
    # A new clone has the same XYZ and all inherited fields as its surviving original.
    # Requiring nonzero XYZ second moment for the original eliminates pairs of never-updated seeds.
    _, labels, freq = np.unique(xyz,axis=0,return_inverse=True,return_counts=True)
    moved_by_location = np.bincount(labels[moved],minlength=len(freq))
    candidates = [i for i in range(suffix,len(xyz)) if moved_by_location[labels[i]] and scale[i] <= threshold]
    old_by_location = {int(labels[i]):int(i) for i in np.flatnonzero(moved)}
    all_fields = [state[k].detach().numpy() for k in keys]
    clones = [[old_by_location[int(labels[i])],i] for i in candidates
              if all(np.array_equal(field[old_by_location[int(labels[i])]],field[i]) for field in all_fields)]
    assert examples and clones
    routing = np.bincount(state[11].detach().argmax(dim=1).numpy(), minlength=3)
    return dict(step=step, points=len(xyz), checkpoint_sha256=expected, rng_sidecar_sha256=digest(sidecar),
                learned_argmax_routing_counts=dict(zip(("shared","rgb","thermal"),routing.tolist())),
                zero_second_moment_suffix_first_row=suffix, wide_suffix_rows=len(wide),
                wide_distinct_xyz_identical_other_fields_pairs=len(examples), wide_sibling_example_ids=examples[:3],
                exact_copy_with_surviving_updated_parent=len(clones), exact_clone_example_ids=clones[:3])


if __name__=="__main__":
    torch.set_num_threads(2)
    steps=(2500,5000,10000,18800,18900,19000)
    results=[inspect(step) for step in steps]
    save(HERE/"upstream_topology.json",dict(radius=RADIUS,clone_scale_upper_bound=.01*RADIUS,checkpoints=results))
    print([(r["step"],r["wide_distinct_xyz_identical_other_fields_pairs"],r["exact_copy_with_surviving_updated_parent"]) for r in results])
