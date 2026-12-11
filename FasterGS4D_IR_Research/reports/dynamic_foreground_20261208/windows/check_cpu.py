"""Test the actual callback wrapper, window membership, routing and input configuration on CPU."""
import inspect
from pathlib import Path
import sys

import numpy as np
import yaml

from run import install_schedule
from windows import CAP, HERE, ROOT, STEPS, STORE, WINDOWS, config_for, digest, geom, global_time, local_time, prepare, read, require, routing, save


def callback_check(plan):
    class Stub:
        pass
    for name in plan:
        def observe(self, idx, data, key=name):
            data[key].append(idx)
        observe.active = True
        setattr(Stub, name, observe)
    model = Stub()
    fired = install_schedule(model, plan)
    data = {k: [] for k in plan}
    funcs = [fn for _, fn in inspect.getmembers(Stub, inspect.isfunction) if fn.active]
    for step in range(STEPS):
        for fn in funcs:
            if fn.start_iteration <= step <= fn.end_iteration and (step-fn.start_iteration) % fn.iteration_stride == 0:
                fn(model, step, data)
    require(fired == data == plan, "callback dispatch mismatch")
    return {key:len(times) for key,times in fired.items()}


def check():
    grid = np.linspace(0.,1.,1601)
    table = np.zeros((len(grid),3))
    for j,t in enumerate(grid):
        for i,w in routing(t):
            table[j,i] = w
            require(0 <= local_time(t,i) <= 1, "local time")
    np.testing.assert_allclose(table.sum(1), 1., atol=1e-12)
    require((table >= 0).all() and ((table > 0).sum(1) <= 2).all() and np.max(abs(np.diff(table,axis=0))) < .016,
            "noncontinuous routing")
    for a,b in ((5/16,6/16),(10/16,11/16)):
        require(len(routing(a)) == 1 and len(routing(b)) == 1, "overlap endpoints")
        np.testing.assert_allclose([w for _,w in routing((a+b)/2)], [.5,.5], atol=1e-12)
    summary = {}
    for scene in ("Bacon","HotPressMachine"):
        ready, original, full = geom(scene)
        prep = prepare(scene)
        counts = callback_check(prep["schedule"])
        for i, w in enumerate(prep["windows"]):
            cfg = config_for(scene, 0, i, prep)
            subset = read(Path(cfg["DATASET"]["PATH"])/"alignment.json")
            require(not subset["test"] and cfg["TRAINING"]["NUM_ITERATIONS"] == STEPS and
                    cfg["TRAINING"]["MAX_GAUSSIANS"] == CAP and cfg["TRAINING"]["OPTIMIZER"]["LEARNING_RATE_MEANS_MAX_STEPS"] == STEPS and
                    Path(cfg["TRAINING"]["THERMAL_ROOT"]) == original/"thermal", "native config")
            for row,j in zip(subset["train"],w["global_train_indices"],strict=True):
                before = full["train"][j]
                normalized = global_time(before["timestamp"], *prep["training_time_domain"])
                require(row == {**before, "timestamp": local_time(normalized,i)}, "local pose/time")
        summary[scene] = dict(expert_train_counts=[len(w["global_train_indices"]) for w in prep["windows"]],
                              native_test_forwards=prep["native_test_forwards"], official_test_frames=prep["test_frames"],
                              callbacks_per_expert=counts, geometry_sha256=prep["geometry_sha256"])
    save(HERE/"cpu_check.json", dict(status="passed", torch_imported="torch" in sys.modules,
                                   per_expert_steps=STEPS, per_expert_cap=CAP, windows=WINDOWS,
                                   checked_router_times=len(grid), scenes=summary, check_sha256=digest(__file__),
                                   entry_sha256=digest(HERE/"run.py"), formulation_sha256=digest(HERE/"windows.py")))


if __name__ == "__main__":
    check()
