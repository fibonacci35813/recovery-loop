"""One complete repeat: from nothing to a robot that gets itself out of trouble, and then the tests.

Everything that depends on luck (normal jobs, training, mistakes, tests) is new in every repeat."""
from __future__ import annotations

import collections
import copy
import json
import os
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from . import exam, recording
from .collect import registered, ways_out
from .demos import JOB, normal_job, normal_jobs
from .explore import explore
from .loop import Brains, Rulebook, one_round, tally
from .policy import state, train
from .recording import minutes
from .work import cores, each
from .world import Physics


@dataclass
class Plan:
    """how much of everything"""
    normal: int = 40                  # normal jobs the first model learns from
    explore: int = 250                # jobs in the twin to find mistakes
    first: int = 60                   # recordings of the best way out per kind of trouble
    second: int = 20                  # recordings of every other way out per kind of trouble
    steps: int = 6000                 # training steps of every model
    everyday: int = 50                # test starts
    stuck: int = 40
    calm: int = 30
    rivals: bool = True               # also train and test the two rivals


SMALL = Plan(normal=16, explore=40, first=8, second=3, steps=1500, everyday=6, stuck=4, calm=4, rivals=False)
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


def run(seed: int, believed: Physics, plan=Plan(), book=Rulebook(), out="runs/full", log=print):
    from functools import partial
    d = os.path.join(out, f"repeat_{seed}")
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    base = 10_000_000 * (seed + 1)                                  # every repeat has its own numbers for all random starts
    say = lambda *a: log(f"[{seed}] {time.time() - t0:5.0f} s ", *a, flush=True) if log is print else log(*a)
    torch.set_num_threads(cores())
    fit = lambda recs, k=0: train(recs, seed=seed * 100 + k, steps=plan.steps)
    R = dict(seed=seed, plan=asdict(plan), book=asdict(book), believed=asdict(believed), rounds=[])

    # 1. normal jobs in the twin, first model
    D_task = normal_jobs(range(base, base + plan.normal), believed)
    net, loss = fit(D_task)
    first = task = state(net)
    say(f"first model from {len(D_task)} normal jobs ({minutes(D_task):.1f} min), loss {loss:.3f}")

    # 2. what goes wrong in the twin, 3. ways out made by the programs
    E = explore(first, range(base + 100_000, base + 100_000 + plan.explore), believed)
    ends = collections.Counter(e["end"] for e in E)
    M = [e["moment"] for e in E if e["moment"] is not None]
    say("twin:", dict(ends.most_common()))
    D_rec = ways_out(M, believed, plan.first, plan.second, seed=base, log=lambda *a: None)
    net, loss = fit(D_rec, 1)
    rec, known = state(net), registered(D_rec, book.enough)
    say(f"recovery model from {len(D_rec)} ways out ({minutes(D_rec):.1f} min), loss {loss:.3f}, knows {len(known)} ways out")
    R["twin"] = dict(ends=ends, robot_hours=round(sum(e["seconds"] for e in E) / 3600, 2), normal_minutes=minutes(D_task), way_out_minutes=minutes(D_rec),
                     ways_out=collections.Counter(r.about["instruction"] for r in D_rec), registered=known)
    rec0, known0, twin_minutes = rec, known, minutes(D_rec)
    recording.save(os.path.join(d, "twin_task.npz"), D_task)
    recording.save(os.path.join(d, "twin_recovery.npz"), D_rec)

    # 4. rounds in the robot world
    robot_recs = []
    for k in range(1, book.rounds + 1):
        J = one_round(Brains(task, rec, known), book, believed, base + 200_000 + 10_000 * k, k)
        got = [r for j in J for r in j.recordings]
        new = collections.defaultdict(list)
        for r in got:
            new[r.about["source"]].append(r)
        T = tally(J)
        T.update(round=k, recordings={s: len(v) for s, v in new.items()}, minutes={s: round(minutes(v), 1) for s, v in new.items()},
                 stuck=collections.Counter(e["reason"] for j in J for e in j.events if e["what"] == "stuck"))
        R["rounds"].append(T)
        say(f"round {k}: alone {T['done_without_person']}/{T['jobs']}, at once {T['done_at_once']}, person needed {T['person_needed']} "
            f"({T['person_seconds_per_job']} s per job), ways out by the model {T['ways_out_by_model_worked']}/{T['ways_out_by_model']}")
        D_task = D_task + new["success"] + new["expand"]
        D_rec = D_rec + new["recover"] + new["auto"]
        robot_recs += new["success"] + new["expand"] + new["recover"] + new["auto"]
        recording.save(os.path.join(d, f"round_{k}.npz"), got)
        task, rec = state(fit(D_task, 10 * k)[0]), state(fit(D_rec, 10 * k + 1)[0])
        known = registered(D_rec, book.enough)
    json.dump(R, open(os.path.join(d, "result.json"), "w"), indent=1, default=float)

    # 5. tests: the same starts for everybody, nobody helps
    who = {
        "first model": Brains(first, ways_out="none"),
        "first model + programs": Brains(first, None, (), "program"),
        "first model + recovery model": Brains(first, rec0, known0, "model"),
        "after the rounds": Brains(task, ways_out="none"),
        "after the rounds + recovery model": Brains(task, rec, known, "model"),
        "after the rounds + recovery model, then programs": Brains(task, rec, known, "model then program"),
    }
    R["minutes"] = dict(task=minutes(D_task), recovery=minutes(D_rec), robot=minutes(robot_recs), twin_ways_out=twin_minutes)
    if plan.rivals:
        one = state(fit(D_task + as_one(D_rec), 90)[0])
        who["one model, same recordings"] = Brains(one, ways_out="none")
        n = int((twin_minutes + minutes(robot_recs)) * 60 / 20)
        more_twin = until(normal_jobs(range(base + 300_000, base + 300_000 + n), believed), twin_minutes)
        more_robot = until([r for r in each(partial(robot_normal_job, believed=believed), range(base + 400_000, base + 400_000 + n), 4) if r], minutes(robot_recs))
        N = D_task[:0] + recording.load(os.path.join(d, "twin_task.npz")) + more_twin + more_robot
        R["minutes"]["normal_rival"] = minutes(N)
        who["normal jobs only, same minutes"] = Brains(state(fit(N, 91)[0]), ways_out="none")
        say(f"rivals trained: everything in one model, and {minutes(N):.0f} min of normal jobs only (ours: {minutes(D_task) + minutes(D_rec):.0f} min)")
    torch.save({k: dict(task=b.task, recovery=b.recovery, registered=b.registered, ways_out=b.ways_out) for k, b in who.items()}, os.path.join(d, "models.pt"))
    T = exam.starts(first, believed, base + 600_000, plan.everyday, plan.stuck, plan.calm)
    R["exam"] = {}
    for name, b in who.items():
        R["exam"][name] = exam.sit(b, T, believed)
        say(f"{name:50s} {exam.line(R['exam'][name])}")
        json.dump(R, open(os.path.join(d, "result.json"), "w"), indent=1, default=float)
    R["took_minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(R, open(os.path.join(d, "result.json"), "w"), indent=1, default=float)
    return R
