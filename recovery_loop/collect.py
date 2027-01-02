"""Step 3 of the loop: recordings of ways out, made by the programs in the twin.

Every stuck moment is used several times. The first time as it is, later with the hand moved a little, so that no two
recordings are the same. Only recordings that end in a workable scene are kept.

ways_out():  before the first round, from the moments in which the first model got stuck in the twin.
homework():  between two rounds, from the moments in which the recovery model failed on the robot."""
from __future__ import annotations

import collections
from dataclasses import asdict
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


def copied(moment, physics: Physics):
    """A moment of the robot, set up again in the twin: everything at the same place, but with our physics.
    Here the places are copied exactly. With a real robot they have to be read from the cameras."""
    s = moment["world"]
    return dict(moment, world=dict(s, physics=asdict(physics), memory=dict(s["memory"], _queue=[])))


def elsewhere(y: Try, r):
    """a bulb that lies on the table lies up to 3 cm further and is turned by up to 30 degrees, if nothing is in the way there"""
    v = y.read(exact=True)
    if v.held or v.lean < .6 or v.bulb[2] > .06:
        return
    for _ in range(20):
        Q = rot([0, 0, r.uniform(-.52, .52)])
        p, a = v.bulb + np.r_[r.uniform(-.03, .03, 2), .001], Q @ v.axis
        ends = [p, p + .045 * a, p + .09 * a]                      # tip, middle and glass of the bulb
        if all(np.linalg.norm((e - x)[:2]) > .06 for e in ends for x in (v.lamp, v.holder)) and all(np.linalg.norm(e - v.hand) > .06 for e in ends):
            y.w.set_bulb(p, Q @ y.w.bulb_R())
            return


def one(task, physics: Physics, source="twin way out"):
    moment, instruction, k, seed = task
    r = np.random.default_rng(seed)
    y = Try(twin(physics), moment=moment)
    if k:
        if source == "homework":
            elsewhere(y, r)
        nudge(y, r)
    y.n = 0
    y.log = Recording(source=source, instruction=instruction, by="program", reason=moment["reason"], moment=moment["seed"], copy=k)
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


def homework(failures, physics=Physics(), want=240, most=40, seed=0):
    """Practice between two rounds: every try of the recovery model that failed on the robot is set up in the twin, a little different
    every time, and the program shows how it goes. So the new recordings are about exactly what the recovery model cannot do yet.
    want: recordings for all failures together. most: for one failure. A failure that the program cannot solve either gets three chances"""
    from .work import each
    F, out = [copied(f, physics) for f in failures], []
    left = list(range(len(F)))
    for k in range(0, most * 2, 3):                                 # three variations of every failure, then look which ones are worth more time
        tasks = [(F[i], F[i]["instruction"], k + n, seed + 7919 * i + 104_729 * (k + n)) for n in (1, 2, 3) for i in left]
        R = each(partial(one, physics=physics, source="homework"), tasks, 4)
        out += [x for x in R if x]
        left = [i for m, i in enumerate(left) if any(R[m::len(left)])]
        if len(out) >= min(want, most * len(F)) or not left:
            break
    return out[:want]


def registered(recordings, enough):
    """the instructions with enough recordings to be learned"""
    C = collections.Counter(r.about["instruction"] for r in recordings)
    return tuple(sorted(z for z, n in C.items() if n >= enough))
