"""How much does the recovery model gain from more recordings?

    python tools/learning_curve.py runs/full results/learning_curve.json

It takes the recordings that the programs made in the twin (all repeats together), trains recovery models on 100, 200, 400 ... of them,
and tests every model on the stuck starts of the robot world from the tests of the same run. Nobody has trained on those."""
import glob
import json
import os
import pickle
import sys
from functools import partial

import numpy as np

from recovery_loop import recording
from recovery_loop.loop import Brains, Job, Rulebook, Station
from recovery_loop.monitor import Verdict
from recovery_loop.policy import state, train
from recovery_loop.robot import Try
from recovery_loop.skills import read_plan
from recovery_loop.twin import robot_world
from recovery_loop.work import cores, each
from recovery_loop.world import Physics

SEEDS = (0, 1)


def one(moment, model, believed, ways):
    """one way out, at most 25 seconds. Is it really done, and is the scene workable?"""
    plan = read_plan()
    z = plan[moment["reason"]][0]
    st = Station(robot_world(believed), Brains(model, model, tuple(w for v in plan.values() for w in v), ways, person=False), Rulebook(), keep=False)
    y = Try(st.w, moment=moment)
    good = st._way_out(y, Job(0), Verdict(True, False, z, moment["reason"]), {})
    return dict(reason=moment["reason"], instruction=z, good=bool(good), seconds=y.n / 10)


def share(R):
    return round(100 * float(np.mean([r["good"] for r in R])), 1)


def main(folder, out):
    import torch
    torch.set_num_threads(cores())
    D = [d for d in sorted(glob.glob(os.path.join(folder, "repeat_*"))) if os.path.exists(os.path.join(d, "starts.pkl"))]
    believed = Physics(**json.load(open(os.path.join(D[0], "result.json")))["believed"])
    W = [r for d in D for r in recording.load(os.path.join(d, "twin_recovery.npz"))]
    plan = read_plan()
    T = [m for d in D for k, m in pickle.load(open(os.path.join(d, "starts.pkl"), "rb")) if k == "stuck" and m["reason"] in plan]
    J = json.load(open(out)) if os.path.exists(out) else dict(pool=len(W), tests=len(T), points=[])
    sizes = [n for n in (100, 200, 400, 800, 1600, 3200) if n < .75 * len(W)] + [len(W)]
    print(f"{len(W)} recordings, {len(T)} stuck starts from {len(D)} repeats", flush=True)

    def keep(**k):
        J["points"].append(k)
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        json.dump(J, open(out, "w"), indent=1)
        print({a: b for a, b in k.items() if a != "by_trouble"}, flush=True)

    def by_trouble(R):
        return {k: [sum(r["good"] for r in R if r["reason"] == k), sum(r["reason"] == k for r in R)] for k in plan}

    empty = state(train(W[:5], steps=1)[0])
    if not any(p["recordings"] == "programs" for p in J["points"]):
        R = each(partial(one, model=empty, believed=believed, ways="program"), T, 2)
        keep(recordings="programs", seed=None, minutes=None, worked=share(R), by_trouble=by_trouble(R))
    for seed in SEEDS:
        order = np.random.default_rng(seed).permutation(len(W))
        for n in sizes:
            if not any(p["recordings"] == n and p["seed"] == seed for p in J["points"]):
                S = [W[i] for i in order[:n]]
                R = each(partial(one, model=state(train(S, seed)[0]), believed=believed, ways="model"), T, 2)
                keep(recordings=n, seed=seed, minutes=round(recording.minutes(S), 1), worked=share(R), by_trouble=by_trouble(R))


if __name__ == "__main__":
    main(*sys.argv[1:3])
