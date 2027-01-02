"""Step 3 of the loop: recordings of ways out, made by the programs in the twin.

Every stuck moment is used several times. The first time as it is, later with the hand moved a little, so that no two
recordings are the same. Only recordings that end in a workable scene are kept."""
from __future__ import annotations

import collections
from functools import partial

import numpy as np

from .mishaps import direction
from .monitor import Rules, View
from .person import Tremble
from .recording import Recording
from .robot import Try, rot
from .skills import library, read_plan
from .skills.moves import BulbGone, Hand, OutOfTime
from .twin import twin
from .world import Physics


def nudge(y: Try, r):
    """the same mistake, a little different: the hand moves by up to 6 mm, leans by up to 4 degrees and turns by up to 9 degrees"""
    n = int(r.integers(2, 5))
    lean = direction(r, 2) * r.uniform(0, .07) / n
    dR, dp = rot([lean[0], lean[1], r.uniform(-.15, .15) / n]), direction(r, 3) * r.uniform(0, .006) / n
    for _ in range(n):
        y.go(y.p + dp, dR @ y.R, y.closed)


def one(task, physics: Physics):
    moment, instruction, k, seed = task
    r = np.random.default_rng(seed)
    y = Try(twin(physics), moment=moment)
    if k:
        nudge(y, r)
    y.n = 0
    y.log = Recording(source="twin way out", instruction=instruction, by="program", reason=moment["reason"], moment=moment["seed"], copy=k)
    try:
        library()[instruction].way_out(Hand(y, 30., shake=Tremble(r, .7)))
    except (OutOfTime, BulbGone):
        pass
    except Exception:
        return None
    if y.w.gone() or not Rules().restored(View(y), instruction) or len(y.log) < 3:
        return None
    return y.log.close(y)


def ways_out(moments, physics=Physics(), first=100, second=20, most=6, seed=0, log=print, plan=None):
    """first: wanted recordings per kind of trouble with the best way out. second: the same with every other way out of the plan.
    most: a moment is used at most this often"""
    from .work import each
    plan = plan or read_plan()
    K = collections.defaultdict(list)
    for m in moments:
        K[m["reason"]].append(m)
    out = []
    for reason in sorted(K):
        for i, z in enumerate(plan.get(reason, [])):
            want, M = first if i == 0 else second, K[reason]
            tasks = [(M[j % len(M)], z, j // len(M), seed + 7919 * j + 31 * i) for j in range(min(most * len(M), int(want * 1.35)))]
            good = [x for x in each(partial(one, physics=physics), tasks, 4) if x][:want]
            out += good
            log(f"  {reason}: \"{z}\" {len(good)} recordings from {len(M)} moments")
    return out


def registered(recordings, enough):
    """the instructions with enough recordings to be learned"""
    C = collections.Counter(r.about["instruction"] for r in recordings)
    return tuple(sorted(z for z, n in C.items() if n >= enough))
