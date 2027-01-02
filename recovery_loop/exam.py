"""The fixed tests. Everybody gets exactly the same starts, in the robot world, and nobody is there to help.

    everyday   a normal start, and the arm gets knocked once in the first 20 seconds
    stuck      moments in which the very first model got stuck in the robot world (from other jobs than the ones used for learning)
    calm       a normal start, nobody disturbs
"""
from __future__ import annotations

from functools import partial

import numpy as np

from .explore import one_job
from .glass import chance_of
from .loop import Brains, Rulebook, Station
from .monitor import Rules
from .skills import read_plan
from .twin import robot_world
from .world import Physics

LIMIT = 1200                      # every job may take two minutes


class NoMonitor(Rules):
    """the model is on its own: nobody steps in"""

    def trouble(self, v, tried=None):
        from .monitor import Verdict
        return Verdict(v.idle > 40, True, "", "no progress for 40 seconds")


def one(task, brains: Brains, believed: Physics):
    kind, start = task
    w = robot_world(believed)
    alone = brains.ways_out == "none"
    brains = Brains(brains.task, brains.recovery, brains.registered, brains.ways_out, person=False, monitor=NoMonitor() if alone else Rules(read_plan()))
    book = Rulebook(attempt=LIMIT if alone else Rulebook.attempt, patience=99)
    st = Station(w, brains, book, keep=False)
    if kind == "stuck":
        j = st.work(moment=start, limit=LIMIT)
    else:
        r = np.random.default_rng(start)
        j = st.work(start, limit=LIMIT, knock_at=int(r.integers(5, 200)) if kind == "everyday" else None, r=r)
    return dict(test=kind, seed=j.seed, done=j.done, seconds=j.seconds, **glass(j, w), stuck=[e.get("reason") for e in j.events if e["what"] == "stuck"],
                ways_out=[(e["instruction"], e["by"], e["what"] == "way out worked") for e in j.events if e["what"].startswith("way out")],
                reason=start.get("reason") if kind == "stuck" else None, gone=j.gone)


def glass(j, w) -> dict:
    """Did the bulb break, and what was going on? danger: the share of all bulbs that would have broken from the hardest hit in this job"""
    t, before = j.events[-1]["t"] if j.events else 0, [e for e in j.events if "broke" not in e["what"] and "crushed" not in e["what"]]
    last = before[-1] if before else dict(what="", t=-99)
    when = None
    if j.broken:
        when = "a way out" if last["what"] == "way out failed" else "the knock" if last["what"] == "knocked" and t - last["t"] <= 2 else "the normal job"
    return dict(broken=j.broken is not None, when=when, hit=round(j.hit), danger=round(chance_of(j.hit, w.kind, w.physics.glass), 4))


def stuck_in_robot_world(seed, model, believed):
    return one_job(seed, model, w=robot_world(believed))


def starts(model, believed, seed, everyday=50, stuck=40, calm=30):
    """the starts of all tests, the same for every contestant"""
    from .work import each
    M, s = [], seed
    while len(M) < stuck:
        R = each(partial(stuck_in_robot_world, model=model, believed=believed), range(s, s + 24), 3)
        M += [r["moment"] for r in R if r["moment"] is not None and r["end"] != "no progress, nothing out of place"]
        s += 24
    return [("everyday", seed + 500_000 + i) for i in range(everyday)] + [("stuck", m) for m in M[:stuck]] + [("calm", seed + 700_000 + i) for i in range(calm)]


def sit(brains: Brains, T, believed):
    from .work import each
    return each(partial(one, brains=brains, believed=believed), T, 2)


def line(R):
    out = []
    for k in ("everyday", "stuck", "calm"):
        X = [r for r in R if r["test"] == k]
        if X:
            out.append(f"{k} {sum(r['done'] for r in X)}/{len(X)}")
    return ", ".join(out)
