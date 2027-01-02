"""Test a way out on stuck moments: does the scene become workable again, and can the robot model then finish the job?"""
from __future__ import annotations

from dataclasses import replace
from functools import partial

import numpy as np

from .demos import JOB
from .monitor import View, workable
from .policy import Pilot, revive
from .recording import Recording
from .robot import DECISION, Try
from .skills import read_skill
from .skills.moves import BulbGone, Hand, OutOfTime
from .twin import TWIN_SIGHT, world
from .world import Physics

TIME = 30.                        # seconds a way out may take


def describe(y: Try) -> str:
    """the scene in one line, as the robot sees it"""
    r = y.read()
    mm, deg = (lambda v: " ".join(f"{1000 * a:.0f}" for a in v)), (lambda a: f"{np.degrees(a):.0f}")
    return (f"bulb tip at ({mm(r.bulb)}) mm, bulb axis ({', '.join(f'{a:.2f}' for a in r.axis)}), leans {deg(r.lean)} deg; lamp hole at ({mm(r.lamp)}), "
            f"tip is {1000 * r.aside:.1f} mm beside the middle and {1000 * r.depth:.1f} mm deep; holder at ({mm(r.holder)}); "
            f"fingertips at ({mm(r.hand)}), hand points ({', '.join(f'{a:.2f}' for a in r.hand_R[:, 2])}), fingers {1000 * r.gap:.0f} mm apart and told to be "
            f"{'closed' if y.closed else 'open'}, holding the bulb: {'yes' if r.held else 'no'}, bulb against hand {deg(r.askew)} deg, hand turned {deg(r.turn)} deg")


def run(y: Try, skill, seconds=TIME, log=None, **k):
    """run the program of a skill. Returns (workable afterwards, what happened)"""
    y.log = log
    h = Hand(y, seconds, **k)
    try:
        skill.way_out(h)
        end = "program ended"
    except OutOfTime:
        end = "time over"
    except BulbGone:
        end = f"the bulb {y.w.broken['story']} and broke" if y.w.broken else "the bulb lies on the floor"
    except Exception as e:                                          # a program written by somebody else may contain mistakes
        end = f"error: {type(e).__name__}: {e}"
    log, y.log = y.log, None
    v = View(y)
    good = workable(v) and (skill.finished is None or bool(skill.finished(v.now)))
    return good, end, log


def one(moment, file, physics=None, sight=None, model=None, after=400, keep=False, seconds=TIME):
    here = physics or Physics(**moment["world"]["physics"])
    w = world(here, sight or replace(TWIN_SIGHT, lamp_height=here.lamp_height))
    if physics is not None:
        moment = dict(moment, world=dict(moment["world"], physics=vars(physics)))
    y = Try(w, moment=moment)
    skill = read_skill(file)
    before, stage = describe(y), View(y).stage()
    log = Recording(source="twin way out", instruction=skill.instruction, by="program", reason=moment.get("reason"), seed=moment.get("seed")) if keep else None
    good, end, log = run(y, skill, seconds, log)
    out = dict(seed=moment.get("seed"), lost_work=max(0., stage - View(y).stage()), good=good, end=end, seconds=round(y.n * DECISION, 1), before=before, after=describe(y))
    if keep and good:
        out["recording"] = log.close(y)
    if model is not None and good:                                  # hand the job back to the robot model
        p, n0 = Pilot(revive(model), JOB), y.n
        y.best, y.best_at = y.progress(), y.n
        while y.n - n0 < after and not y.done and y.idle < 200:
            y.go(*p.next(y))
        out["finished"] = bool(y.done)
    return out


def test(file, moments, **k):
    from .work import each
    return each(partial(one, file=file, **k), moments, 2)


def summary(R) -> str:
    n = max(len(R), 1)
    g = sum(r["good"] for r in R)
    f = sum(r.get("finished", False) for r in R)
    return f"workable again {g} of {len(R)} ({100 * g / n:.0f}%), job then finished by the robot model {f} of {len(R)} ({100 * f / n:.0f}%), {np.mean([r['seconds'] for r in R]):.0f} s on average, lost {np.mean([r['lost_work'] for r in R]):.1f} steps of the job"
