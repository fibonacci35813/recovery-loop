"""Change the world instead of the robot: what does a raised edge round the bench bring?

Every practice try in which the bulb broke is done once more, with the same start, the same bulb and the same trembling, but with an edge round the bench.

    python tools/raised_edge.py runs/penalty 20 21 22"""
import json
import os
import pickle
import sys
from dataclasses import replace
from functools import partial

import numpy as np
import torch

from recovery_loop import recording
from recovery_loop.campaign import Plan
from recovery_loop.cli import believed
from recovery_loop.collect import copied
from recovery_loop.policy import revive
from recovery_loop.practice import attempt, danger
from recovery_loop.work import each


def again(task, physics, model):
    (moment, k, seed), edge = task
    physics = replace(physics, edge=edge)
    return attempt((copied(moment, physics), k, seed), revive(model), physics)[0]


if __name__ == "__main__":
    folder, seeds = sys.argv[1], [int(x) for x in sys.argv[2:]]
    edges, out = (0., .01, .02, .03), {}
    for s in seeds:
        d = os.path.join(folder, f"repeat_{s}")
        S = torch.load(os.path.join(d, "state.pt"), weights_only=True)
        M = pickle.load(open(os.path.join(d, "moments.pkl"), "rb"))
        n, base = Plan(**S["result"]["plan"]).practice, 10_000_000 * (s + 1) + 700_000
        broke = [i for i, r in enumerate(recording.load(os.path.join(d, "practice.npz"))) if r.about.get("broken")]
        for e in edges:
            tasks = [((M[i % len(M)], i // len(M), base + i), e) for i in broke]
            out.setdefault(e, []).extend(each(partial(again, physics=believed(), model=S["copy"]), tasks, 4))
    print(f"{len(out[0.])} practice tries in which the bulb broke, done again\n\n| edge | bulbs broken | expected with average bulbs |\n|---|---|---|")
    for e, R in out.items():
        print(f"| {'none' if not e else f'{100 * e:.0f} cm'} | {sum(bool(r.about.get('broken')) for r in R)} | {np.sum([danger(r)[0] for r in R]):.1f} |")
    json.dump({str(e): [float(danger(r)[0]) for r in R] for e, R in out.items()}, open(os.path.join(folder, "raised_edge.json"), "w"))
