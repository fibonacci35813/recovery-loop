"""Let a robot model work in the twin, knock it now and then, and keep every moment at which the monitor says: step in."""
from __future__ import annotations

from functools import partial

import numpy as np

from .demos import JOB
from .mishaps import knock
from .monitor import Rules, View
from .policy import Pilot, revive
from .robot import DECISION, Try
from .twin import twin
from .world import Physics


def one_job(seed, model, physics=Physics(), limit=600, w=None):
    """One job with one knock at a random moment in the first 20 seconds. Returns what happened and, if the robot got stuck, the moment."""
    w = w or twin(physics)
    r = np.random.default_rng(seed)
    y = Try(w, seed)
    pilot, v, mon = Pilot(revive(model), JOB), View(y), Rules()
    at = int(r.integers(5, 200))
    while y.n < limit and not y.done and not y.w.gone():
        if y.n == at:
            knock(y, r)
            pilot.fresh()
        y.go(*pilot.next(y))
        v.update(y)
        q = mon.trouble(v)
        if q.step_in:
            return dict(seed=seed, end=q.reason, seconds=y.n * DECISION, moment=dict(y.moment(), reason=q.reason, seed=seed))
    end = "done" if y.done else "the bulb broke" if y.w.broken else "the bulb lies on the floor" if y.w.gone() else "time over"
    return dict(seed=seed, end=end, seconds=y.n * DECISION, moment=None)


def explore(model, seeds, physics=Physics()):
    from .work import each
    return each(partial(one_job, model=model, physics=physics), seeds, 4)
