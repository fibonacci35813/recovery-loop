"""One complete repeat: from nothing to a robot that gets itself out of trouble, and then the tests.

Everything that depends on luck (normal jobs, training, mistakes, tests) is new in every repeat. After every stage the
state is written to disk. Start the same command again after an interruption and it goes on from there."""
from __future__ import annotations

import collections
import copy
import json
import os
import pickle
import time
from dataclasses import asdict, dataclass
from functools import partial

import torch

from . import exam, recording
from .collect import homework, registered, ways_out
from .demos import JOB, normal_job, normal_jobs
from .explore import explore
from .loop import Brains, Rulebook, one_round, tally
from .policy import state, train
from .practice import practise, second_chances, train_judge
from .recording import minutes
from .skills import read_plan
from .work import each, threads
from .world import Physics


@dataclass
class Plan:
    """how much of everything"""
    normal: int = 40                  # normal jobs the first model learns from
    explore: int = 250                # jobs in the twin to find mistakes
    first: int = 100                  # recordings of the best way out per kind of trouble
    second: int = 20                  # recordings of every other way out per kind of trouble
    practice: int = 1500              # tries of the recovery model in the twin, with a bulb that breaks, before it goes on the robot
    again: int = 400                  # second chances, from just before a mistake
    homework: int = 160               # recordings in the twin after every round, of what the recovery model could not do on the robot
    steps: int = 6000                 # training steps of every model
    everyday: int = 40                # test starts
    stuck: int = 30
    calm: int = 20
    rivals: bool = True               # also train and test the two rivals
    only: tuple = ()                  # test only these contestants


SMALL = Plan(normal=16, explore=40, first=8, second=3, practice=60, again=20, homework=10, steps=1500, everyday=6, stuck=4, calm=4, rivals=False)
SMALL_BOOK = Rulebook(stations=2, jobs=3, rounds=2, enough=5)


def as_one(recs):
    """the same recordings, but all under the sentence of the job: for the rival that learns everything in one model"""
    out = []
    for r in recs:
        q = copy.copy(r)
        q.about = dict(r.about, instruction=JOB)
        q.__dict__.pop("_pairs", None)
        out.append(q)
    return out


def robot_normal_job(seed, believed):
    from .twin import robot_world
    return normal_job(seed, w=robot_world(believed), source="robot job")


def until(recs, wanted):
    """the first recordings that together last `wanted` minutes"""
    out = []
    for r in recs:
        if minutes(out) >= wanted:
            break
        out.append(r)
    return out


def how_it_ended(r):
    return "worked" if r.about["worked"] else "broken" if r.about.get("broken") else "failed"


def worked_out(recs):
    """the recovery model copies only what worked"""
    return [r for r in recs if r.about["worked"]]


class Repeat:
    def __init__(self, seed: int, believed: Physics, plan=None, book=None, out="runs/full", log=print):
        self.seed, self.believed, self.plan, self.book = seed, believed, plan or Plan(), book or Rulebook()
        self.d = os.path.join(out, f"repeat_{seed}")
        os.makedirs(self.d, exist_ok=True)
        self.base = 10_000_000 * (seed + 1)                          # every repeat has its own numbers for all random starts
        self.log, self.t = log, time.time()
        f = os.path.join(self.d, "state.pt")
        self.S = torch.load(f, weights_only=True) if os.path.exists(f) else dict(stages=[], seconds=0.)
        self.R = self.S.get("result") or dict(seed=seed, plan=asdict(self.plan), book=asdict(self.book), believed=asdict(believed), rounds=[], exam={})
        torch.set_num_threads(threads())

    # ---- small helpers
    def say(self, text):
        line = f"[{self.seed}] {(self.S['seconds'] + time.time() - self.t) / 60:5.1f} min  {text}"
        self.log(line, flush=True) if self.log is print else self.log(line)

    def keep(self, stage):
        """write everything down, so that an interruption costs one stage at most"""
        self.S["stages"].append(stage)
        self.S["seconds"] += time.time() - self.t
        self.t = time.time()
        self.S["result"] = self.R = json.loads(json.dumps(self.R, default=float))       # plain lists and numbers, so that the file opens without trusting it
        torch.save(self.S, self._file("state.pt.new"))
        os.replace(self._file("state.pt.new"), self._file("state.pt"))
        with open(self._file("result.json"), "w") as f:
            json.dump(self.R, f, indent=1, default=float)

    def _file(self, name):
        return os.path.join(self.d, name)

    def fit(self, recs, k=0):
        return train(recs, seed=self.seed * 100 + k, steps=self.plan.steps)

    def recordings(self, upto):
        """what the two models learn from after round `upto`"""
        T, W = recording.load(self._file("twin_task.npz")), recording.load(self._file("twin_recovery.npz"))
        if os.path.exists(self._file("second_chances.npz")):
            W += worked_out(recording.load(self._file("second_chances.npz")))
        for k in range(1, upto + 1):
            for r in recording.load(self._file(f"round_{k}.npz")):
                s = r.about["source"]
                T += [r] if s in ("success", "expand") else []
                W += [r] if s in ("recover", "auto") else []
            if os.path.exists(self._file(f"homework_{k}.npz")):
                W += recording.load(self._file(f"homework_{k}.npz"))
        return T, W

    # ---- the stages
    def twin(self):
        """normal jobs, first model, mistakes, ways out, first recovery model (it only copies). All in the twin"""
        p, b, S = self.plan, self.base, self.S
        T = normal_jobs(range(b, b + p.normal), self.believed)
        net, loss = self.fit(T)
        S["first"] = S["task"] = state(net)
        self.say(f"first model from {len(T)} normal jobs ({minutes(T):.1f} min), loss {loss:.3f}")
        E = explore(S["first"], range(b + 100_000, b + 100_000 + p.explore), self.believed)
        ends = collections.Counter(e["end"] for e in E)
        self.say("in the twin: " + ", ".join(f"{n} {k}" for k, n in ends.most_common()))
        M = [e["moment"] for e in E if e["moment"] is not None]
        W = ways_out(M, self.believed, p.first, p.second, seed=b, log=lambda *a: None)
        net, loss = self.fit(W, 1)
        S["rec0"] = S["rec"] = state(net)
        S["known0"] = S["known"] = registered(W, self.book.enough)
        self.say(f"recovery model from {len(W)} ways out ({minutes(W):.1f} min), loss {loss:.3f}, knows {len(S['known'])} instructions")
        self.R["twin"] = dict(ends=ends, robot_hours=round(sum(e["seconds"] for e in E) / 3600, 2), normal_minutes=minutes(T), way_out_minutes=minutes(W),
                              ways_out=collections.Counter(r.about["instruction"] for r in W), registered=S["known"])
        recording.save(self._file("twin_task.npz"), T)
        recording.save(self._file("twin_recovery.npz"), W)
        plan = read_plan()
        with open(self._file("moments.pkl"), "wb") as f:
            pickle.dump([dict(m, instruction=plan[m["reason"]][0]) for m in M if plan.get(m["reason"], [""])[0] in S["known"]], f)

    def practice(self):
        """the recovery model tries its ways out with bulbs that break, and learns most from the mistakes that cost most"""
        p, S = self.plan, self.S
        with open(self._file("moments.pkl"), "rb") as f:
            M = pickle.load(f)
        if not M:                                                    # only in very small runs
            S["copy"] = S["rec"]
            self.say("nothing to practise: the recovery model has not learned any way out yet")
            return [], None
        tries = practise(S["rec"], M, self.believed, p.practice, seed=self.base + 700_000)
        judge, _ = train_judge([r for r, _ in tries], seed=self.seed)
        again = second_chances(tries, judge, self.believed, p.again, seed=self.base + 2_000_000)
        recording.save(self._file("practice.npz"), [r for r, _ in tries])
        recording.save(self._file("second_chances.npz"), again)
        S["copy"], S["judge"] = S["rec"], state(judge)
        S["rec0"] = S["rec"] = state(self.fit(self.recordings(0)[1], 1)[0])
        a, b = (collections.Counter(how_it_ended(r) for r in R) for R in ([r for r, _ in tries], again))
        self.R["practice"] = dict(tries=a, second_chances=b, minutes=minutes([r for r, _ in tries]))
        self.say(f"practice in the twin: {len(tries)} tries, {a['worked']} worked, {a['broken']} broke the bulb. Second chances: {len(again)}, {b['worked']} worked")
        return tries, judge

    def round(self, k):
        """step 4: the stations work, then both models learn from everything that is new"""
        S = self.S
        J = one_round(Brains(S["task"], S["rec"], S["known"]), self.book, self.believed, self.base + 200_000 + 10_000 * k, k)
        got = [r for j in J for r in j.recordings]
        new = collections.defaultdict(list)
        for r in got:
            new[r.about["source"]].append(r)
        t = tally(J)
        t.update(round=k, recordings={s: len(v) for s, v in new.items()}, minutes={s: round(minutes(v), 1) for s, v in new.items()},
                 stuck=collections.Counter(e["reason"] for j in J for e in j.events if e["what"] == "stuck"))
        self.R["rounds"].append(t)
        self.say(f"round {k}: {t['done_without_person']} of {t['jobs']} done without help ({t['done_at_once']} at once), person needed in {t['person_needed']} "
                 f"({t['person_seconds_per_job']} s per job), ways out by the model {t['ways_out_by_model_worked']} of {t['ways_out_by_model']}")
        recording.save(self._file(f"round_{k}.npz"), got)
        failures = [f for j in J for f in j.failures]
        if self.plan.homework and failures:
            H = homework(failures, self.believed, self.plan.homework, seed=self.base + 500_000 + 10_000 * k)
            t["homework"] = dict(failures=len(failures), recordings=len(H), minutes=round(minutes(H), 1), ways_out=collections.Counter(r.about["instruction"] for r in H))
            self.say(f"homework in the twin: {len(H)} recordings ({minutes(H):.1f} min) of {len(failures)} failed tries")
            recording.save(self._file(f"homework_{k}.npz"), H)
        T, W = self.recordings(k)
        S["task"], S["rec"] = state(self.fit(T, 10 * k)[0]), state(self.fit(W, 10 * k + 1)[0])
        S["known"] = registered(W, self.book.enough)

    def rivals(self):
        """the same amount of data, used in another way: everything in one model, or only normal jobs"""
        T, W = self.recordings(self.book.rounds)
        in_twin = [r for r in W if r.about["source"] in ("twin way out", "homework")]
        on_robot = [r for r in T + W if r.about["source"] in ("success", "expand", "recover", "auto")]
        self.S["one"] = state(self.fit(T + as_one(W), 90)[0])
        a, b = minutes(in_twin), minutes(on_robot)
        n = [int(m * 60 / 25) + 6 for m in (a, b)]                   # a job takes 28 s, and a few do not work out
        more = until(normal_jobs(range(self.base + 300_000, self.base + 300_000 + n[0]), self.believed), a)
        more += until([r for r in each(partial(robot_normal_job, believed=self.believed), range(self.base + 400_000, self.base + 400_000 + n[1]), 4) if r], b)
        N = recording.load(self._file("twin_task.npz")) + more
        self.S["normal"] = state(self.fit(N, 91)[0])
        self.R["minutes"] = dict(task=minutes(T), recovery=minutes(W), twin_ways_out=a, robot=b, normal_rival=minutes(N))
        self.say(f"rivals trained: everything in one model, and {minutes(N):.0f} min of normal jobs only (ours: {minutes(T) + minutes(W):.0f} min)")

    def contestants(self):
        """everybody who can be tested with what has been trained so far"""
        S = self.S
        who = {"first model": Brains(S["first"], ways_out="none"), "first model + programs": Brains(S["first"], ways_out="program")}
        if "copy" in S:
            who["first model + recovery model, copying only"] = Brains(S["first"], S["copy"], S["known0"], "model")
        who |= {"first model + recovery model": Brains(S["first"], S["rec0"], S["known0"], "model"),
                "first model + recovery model, then programs": Brains(S["first"], S["rec0"], S["known0"], "model then program")}
        if "round 1" in S["stages"]:
            who |= {"after the rounds": Brains(S["task"], ways_out="none"),
                    "after the rounds + recovery model": Brains(S["task"], S["rec"], S["known"], "model"),
                    "after the rounds + recovery model, then programs": Brains(S["task"], S["rec"], S["known"], "model then program")}
        if "one" in S:
            who |= {"one model, same recordings": Brains(S["one"], ways_out="none"), "normal jobs only, same minutes": Brains(S["normal"], ways_out="none")}
        return who

    def starts(self):
        p = self.plan
        with open(self._file("starts.pkl"), "wb") as f:
            pickle.dump(exam.starts(self.S["first"], self.believed, self.base + 600_000, p.everyday, p.stuck, p.calm), f)

    def test(self, name):
        with open(self._file("starts.pkl"), "rb") as f:
            T = pickle.load(f)
        self.R["exam"][name] = exam.sit(self.contestants()[name], T, self.believed)
        self.say(f"{name:50s} {exam.line(self.R['exam'][name])}")

    def go(self):
        todo = [("twin", self.twin)] + ([("practice", self.practice)] if self.plan.practice else []) + [(f"round {k}", partial(self.round, k)) for k in range(1, self.book.rounds + 1)]
        todo += [("rivals", self.rivals)] if self.plan.rivals else []
        for name, f in todo + [("starts", self.starts)]:
            if name not in self.S["stages"]:
                f()
                self.keep(name)
        for name in self.contestants():
            if "test " + name not in self.S["stages"] and (not self.plan.only or name in self.plan.only):
                self.test(name)
                self.keep("test " + name)
        self.R["took_minutes"] = round(self.S["seconds"] / 60, 1)
        if "end" not in self.S["stages"]:
            self.keep("end")
        return self.R


def run(seed, believed, plan=None, book=None, out="runs/full", log=print):
    return Repeat(seed, believed, plan, book, out, log).go()


def models(folder, seed) -> dict[str, Brains]:
    """the trained models of a finished repeat"""
    S = torch.load(os.path.join(folder, f"repeat_{seed}", "state.pt"), weights_only=True)
    r = Repeat.__new__(Repeat)
    r.S, r.plan = S, Plan(**S["result"]["plan"])
    return r.contestants()


def spread_out(seeds, believed, plan, book, out):
    """several repeats at the same time, one per processor core"""
    return each(partial(run, believed=believed, plan=plan, book=book, out=out), seeds)


__all__ = ["Plan", "Rulebook", "Repeat", "run", "models", "spread_out", "SMALL", "SMALL_BOOK"]
