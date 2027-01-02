"""The second experiment: the four rounds once more, this time with homework between them.

    python tools/again_with_homework.py runs/full runs/homework

The first model and the first recovery model are taken over from the finished repeats in runs/full. All jobs in the rounds and all
tests are new: repeat 10 becomes repeat 110 with its own start numbers. After every round the tries of the recovery model that
failed on the robot are practised in the twin (collect.homework)."""
import glob
import os
import shutil
import sys
from functools import partial

import torch

from recovery_loop.campaign import Plan, run
from recovery_loop.loop import Rulebook
from recovery_loop.scores import save
from recovery_loop.work import each
from recovery_loop.world import Physics

COMPARED = ("first model + recovery model", "after the rounds + recovery model")


def take_over(old, out, homework):
    """a repeat that stands right before its first round"""
    S = torch.load(os.path.join(old, "state.pt"), weights_only=True)
    R = S["result"]
    plan = dict(R["plan"], rivals=False, homework=homework, only=COMPARED)
    new = os.path.join(out, f"repeat_{100 + R['seed']}")
    if not os.path.exists(os.path.join(new, "state.pt")):
        os.makedirs(new, exist_ok=True)
        for f in ("twin_task.npz", "twin_recovery.npz"):
            shutil.copy(os.path.join(old, f), new)
        torch.save(dict(stages=["twin"], seconds=0., first=S["first"], task=S["first"], rec0=S["rec0"], rec=S["rec0"], known0=S["known0"], known=S["known0"],
                        result=dict(seed=100 + R["seed"], plan=plan, book=R["book"], believed=R["believed"], twin=R["twin"], rounds=[], exam={})),
                   os.path.join(new, "state.pt"))
    return 100 + R["seed"], plan, R


def main(src, out, homework=160, only=None):
    T = [take_over(d, out, int(homework)) for d in sorted(glob.glob(os.path.join(src, "repeat_*"))) if not only or d.rsplit("_", 1)[1] in only.split(",")]
    _, plan, R = T[0]
    each(partial(run, believed=Physics(**R["believed"]), plan=Plan(**plan), book=Rulebook(**R["book"]), out=out), [n for n, *_ in T])
    print(open(save(out)).read())


if __name__ == "__main__":
    main(*sys.argv[1:])
