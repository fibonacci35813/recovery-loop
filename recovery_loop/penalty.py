"""The third experiment: does the robot learn from broken bulbs?

Three recovery models with the same first model, the same twin and the same recordings of ways out. They differ in one thing each:

    copying only       has only seen how the programs do it
    practice           has practised (practice.py). A broken bulb costs 10
    practice, no fear  the same practice and the same number of second chances, but a broken bulb is just another try that did not work

Everybody then gets out of the same stuck moments in the robot world, each moment twice with two different bulbs. Nobody helps.
The first two also do complete jobs. Counted is how many bulbs break. Because that is partly luck (how strong is this bulb?), the main number is
the EXPECTED number of broken bulbs: for every try, the share of all bulbs that would break from the hardest hit in it."""
from __future__ import annotations

import glob
import json
import os
import pickle
from functools import partial

import numpy as np

from . import exam, recording
from .campaign import Plan, Repeat, worked_out
from .collect import nudge
from .glass import chance_of
from .loop import Brains, Rulebook
from .monitor import Rules, View
from .policy import Pilot, revive, state
from .practice import LIMIT, second_chances
from .robot import DECISION, Try
from .scores import spread, text
from .twin import robot_world
from .work import each

COPY, FEAR, FREE = "copying only", "practice", "practice, no fear"
PLAN = Plan(explore=270, rivals=False, everyday=40, stuck=130, calm=0)
AGAIN, COMPLETE = 2, 30                 # every stuck moment is used so often. So many of them also start a complete job


def one_try(task, model, believed):
    """one way out from one stuck moment in the robot world, 25 seconds at most"""
    i, moment, k, seed = task
    r = np.random.default_rng(seed)
    w = robot_world(believed)
    y = Try(w, moment=moment)
    w.strength = w.kind.strength(r) * w.physics.glass                       # every try has its own bulb
    if k:
        nudge(y, r)
    y.n, w.hardest = 0, 0.
    z = moment["instruction"]
    y.p, y.R = w.hand_pos(), w.hand_R()
    pilot, v, rules, good = Pilot(revive(model), z, fade=.9), View(y), Rules(), False
    for n in range(1, LIMIT + 1):
        y.go(*pilot.next(y))
        v.update(y)
        if w.gone():
            break
        if n % 5 == 0 and n >= 10 and rules.restored(v, z):
            good = True
            break
    return dict(moment=i, k=k, reason=moment["reason"], instruction=z, worked=good, broken=w.broken is not None, lost=w.gone() and w.broken is None,
                hit=round(w.hardest), danger=round(chance_of(w.hardest, w.kind, w.physics.glass), 4), seconds=round(y.n * DECISION, 1))


class Penalty(Repeat):
    """one repeat: everything up to the practice as in the full loop, then the tests. There are no rounds on the robot"""

    def practice(self):
        tries, judge = super().practice()
        S = self.S
        if not tries:
            raise SystemExit("The recovery model has not learned any way out, so there is nothing to compare. Use more jobs to explore")
        again = second_chances(tries, judge, self.believed, self.plan.again, seed=self.base + 2_000_000, price=0.)
        recording.save(self._file("second_chances_no_fear.npz"), again)
        W = recording.load(self._file("twin_recovery.npz")) + worked_out(again)
        S["free"] = state(self.fit(W, 1)[0])
        self.R["practice"]["second_chances_no_fear"] = dict(all=len(again), worked=len(worked_out(again)))

    def models(self):
        return {COPY: self.S["copy"], FEAR: self.S["rec"], FREE: self.S["free"]}

    def contestants(self):
        S = self.S
        who = {"first model": Brains(S["first"], ways_out="none")}
        who |= {f"first model + recovery model, {k}": Brains(S["first"], self.models()[k], S["known"], "model") for k in (COPY, FEAR)}
        who[f"first model + recovery model, {FEAR}, then programs"] = Brains(S["first"], S["rec"], S["known"], "model then program")
        return who

    def tries(self):
        """the main test"""
        from .skills import read_plan
        plan = read_plan()
        with open(self._file("starts.pkl"), "rb") as f:
            M = [m for kind, m in pickle.load(f) if kind == "stuck"]
        M = [dict(m, instruction=plan[m["reason"]][0]) for m in M if plan.get(m["reason"], [""])[0] in self.S["known"]]
        T = [(i, m, k, self.base + 3_000_000 + 10 * i + k) for i, m in enumerate(M) for k in range(AGAIN)]
        self.R["tries"] = {}
        for name, model in self.models().items():
            X = self.R["tries"][name] = each(partial(one_try, model=model, believed=self.believed), T, 4)
            self.say(f"{len(X)} tries, {name:18s}: {100 * np.mean([x['worked'] for x in X]):.0f} % worked, {sum(x['broken'] for x in X)} bulbs broke, expected {sum(x['danger'] for x in X):.1f}")

    def test(self, name):
        with open(self._file("starts.pkl"), "rb") as f:
            T = pickle.load(f)
        stuck = [t for t in T if t[0] == "stuck"][:COMPLETE]
        X = self.R["exam"][name] = exam.sit(self.contestants()[name], stuck + [t for t in T if t[0] == "everyday"], self.believed)
        self.say(f"{name:60s} {exam.line(X)}, {sum(x['broken'] for x in X)} bulbs broke, expected {sum(x['danger'] for x in X):.1f}")

    def go(self):
        for name, f in (("twin", self.twin), ("practice", self.practice), ("starts", self.starts), ("tries", self.tries)):
            if name not in self.S["stages"]:
                f()
                self.keep(name)
        for name in self.contestants():
            if "test " + name not in self.S["stages"]:
                self.test(name)
                self.keep("test " + name)
        self.R["took_minutes"] = round(self.S["seconds"] / 60, 1)
        if "end" not in self.S["stages"]:
            self.keep("end")
        return self.R


def one(seed, believed, plan=PLAN, book=None, out="runs/penalty"):
    return Penalty(seed, believed, plan, book or Rulebook(), out).go()


def run(seeds, believed, plan=PLAN, book=None, out="runs/penalty"):
    """several repeats at the same time, one per processor core"""
    each(partial(one, believed=believed, plan=plan, book=book, out=out), seeds)
    return save(out)


# ---------------------------------------------------------------- the result
def load(folder):
    R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(folder, "repeat_*", "result.json")))]
    return [r for r in R if r.get("took_minutes")]


def rate(r, who, what, test=None):
    """in percent of the tries, or of the complete jobs of one test"""
    X = r["tries"][who] if test is None else [x for x in r["exam"][who] if x["test"] == test]
    return 100 * float(np.mean([x[what] for x in X]))


def against(R, a, b, what):
    return spread([rate(r, a, what) - rate(r, b, what) for r in R])


def marks(R):
    """written down before the scored repeats were started, see docs/PASS_MARKS.md"""
    a, b = (np.mean([rate(r, w, "danger") for r in R]) for w in (FEAR, COPY))
    m, h = against(R, FEAR, COPY, "danger")
    out = [dict(mark="7. Broken bulbs after practice, against copying only", value=f"{100 * a / b:.0f} % as many ({m:+.1f} ± {h:.1f} per 100 tries)", passed=bool(a <= 2 / 3 * b and m + h < 0),
                rule="at most two thirds as many, and the 95 % range of the difference stays below zero")]
    m, h = against(R, FEAR, FREE, "danger")
    out.append(dict(mark="8. Is it the penalty, or just the practice? Practice with the penalty, against the same practice without it", value=f"{m:+.1f} ± {h:.1f} broken bulbs per 100 tries", passed=bool(m + h < 0),
                    rule="fewer broken bulbs, and the 95 % range of the difference stays below zero"))
    m, h = against(R, FEAR, COPY, "worked")
    out.append(dict(mark="9. The robot must not become timid: ways out that work, after practice against copying only", value=f"{m:+.1f} ± {h:.1f} points", passed=bool(m >= -3), rule="at most 3 points fewer"))
    return out


def markdown(R) -> str:
    n = len(next(iter(R[0]["tries"].values())))
    L = [f"{len(R)} independent repeats. ± is the 95 % range of the mean over the repeats.", "",
         f"**Ways out** ({n} tries per repeat and model, in the robot world, nobody helps)", "",
         "| recovery model | worked | bulbs broken, expected per 100 tries | bulbs that really broke | bulb whole on the floor |", "|---|---|---|---|---|"]
    for w in R[0]["tries"]:
        L.append(f"| {w} | {text(spread([rate(r, w, 'worked') for r in R]))} % | {text(spread([rate(r, w, 'danger') for r in R]), 1)} | "
                 f"{sum(x['broken'] for r in R for x in r['tries'][w])} of {sum(len(r['tries'][w]) for r in R):,} | {sum(x['lost'] for r in R for x in r['tries'][w])} |")
    E = R[0]["exam"]
    c = {t: sum(x["test"] == t for x in next(iter(E.values()))) for t in ("everyday", "stuck")}
    L += ["", f"**Complete jobs** ({c['everyday']} everyday jobs with one knock and {c['stuck']} stuck starts per repeat)", "",
          "| who | everyday: done | stuck starts: done | bulbs that really broke | of these: in a way out / right after the knock / in the normal job |", "|---|---|---|---|---|"]
    for w in E:
        X = [x for r in R for x in r["exam"][w]]
        when = [sum(x["when"] == k for x in X) for k in ("a way out", "the knock", "the normal job")]
        L.append(f"| {w} | {text(spread([rate(r, w, 'done', 'everyday') for r in R]))} % | {text(spread([rate(r, w, 'done', 'stuck') for r in R]))} % | "
                 f"{sum(x['broken'] for x in X)} of {len(X):,} | {' / '.join(map(str, when))} |")
    if len(R) > 1:
        L += ["", "| pass mark (fixed before the scored repeats) | needed | result | passed? |", "|---|---|---|---|"]
        L += [f"| {m['mark']} | {m['rule']} | {m['value']} | {'yes' if m['passed'] else '**no**'} |" for m in marks(R)]
    return "\n".join(L) + "\n"


def save(folder, out=None):
    R = load(folder)
    if not R:
        raise SystemExit(f"no finished repeat in {folder}")
    out = out or folder
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "penalty.json"), "w") as f:
        json.dump(dict(repeats=len(R), tries={w: {k: [round(rate(r, w, k), 2) for r in R] for k in ("worked", "danger", "broken", "lost")} for w in R[0]["tries"]},
                       jobs={w: {t: {k: [round(rate(r, w, k, t), 2) for r in R] for k in ("done", "danger", "broken")} for t in ("everyday", "stuck")} for w in R[0]["exam"]},
                       marks=marks(R) if len(R) > 1 else None), f, indent=1)
    f = os.path.join(out, "penalty.md")
    with open(f, "w") as g:
        g.write(markdown(R))
    return f
