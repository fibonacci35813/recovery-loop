"""Which recordings from the rounds helped the recovery model, and which did not?

    python tools/what_the_rounds_taught.py runs/full results/what_the_rounds_taught.json

For every repeat four recovery models: trained on the recordings from the twin alone, with the model's own successful ways out added,
with the person's ways out added, and with both (that is the model after the rounds). Every model gets one try on every stuck start of all repeats."""
import glob
import json
import os
import pickle
import sys
from functools import partial

import torch
from learning_curve import one, share

from recovery_loop import recording
from recovery_loop.policy import state, train
from recovery_loop.skills import read_plan
from recovery_loop.work import cores, each
from recovery_loop.world import Physics

KINDS = {"twin only": (), "twin + own successes": ("auto",), "twin + person": ("recover",), "twin + both": ("auto", "recover")}


def main(folder, out):
    torch.set_num_threads(cores())
    D = [d for d in sorted(glob.glob(os.path.join(folder, "repeat_*"))) if os.path.exists(os.path.join(d, "starts.pkl"))]
    plan = read_plan()
    T = [m for d in D for k, m in pickle.load(open(os.path.join(d, "starts.pkl"), "rb")) if k == "stuck" and m["reason"] in plan]
    J = json.load(open(out)) if os.path.exists(out) else []
    for d in D:
        n = int(d.rsplit("_", 1)[1])
        S = torch.load(os.path.join(d, "state.pt"), weights_only=True)
        believed = Physics(**S["result"]["believed"])
        W = recording.load(os.path.join(d, "twin_recovery.npz"))
        new = [r for f in sorted(glob.glob(os.path.join(d, "round_*.npz"))) for r in recording.load(f) if r.about["source"] in ("auto", "recover")]
        for name, kinds in KINDS.items():
            if any(j["repeat"] == n and j["learned_from"] == name for j in J):
                continue
            R = W + [r for r in new if r.about["source"] in kinds]
            sd = S["rec0"] if name == "twin only" else S["rec"] if name == "twin + both" else state(train(R, seed=n * 100 + 41)[0])
            G = each(partial(one, model=sd, believed=believed, ways="model"), T, 2)
            by = {i: [sum(g["good"] for g in G if g["instruction"] == i), sum(g["instruction"] == i for g in G)] for i in sorted({g["instruction"] for g in G})}
            J.append(dict(repeat=n, learned_from=name, recordings=len(R), worked=share(G), by_way_out=by))
            os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
            json.dump(J, open(out, "w"), indent=1)
            print({a: b for a, b in J[-1].items()}, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
