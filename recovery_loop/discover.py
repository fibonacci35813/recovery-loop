"""Step 2 of the loop: find out in the twin what goes wrong, and get a way out for every kind of trouble.

First the known ways out are tried. A known one is taken over if it works and does not throw away work that is already done.
Otherwise the agent (agent.py) is asked to write a new one. Ways out that work but start over are kept as the second choice."""
from __future__ import annotations

import collections
import json
import os
import shutil

import numpy as np

from . import agent, try_skill
from .explore import explore
from .skills import library, read_skill
from .world import Physics

REUSE = .9          # a known way out is taken over without asking for a new one if it works at least this often (and keeps the work)
KEEPS = .6          # a way out "keeps the work" if it loses less than this much of the job on average (0 nothing held ... 2 at the lamp ... 5.5 done)


def kinds(results):
    K = collections.defaultdict(list)
    for r in results:
        if r["moment"] is not None and r["end"] != "no progress, nothing out of place":
            K[r["end"]].append(r["moment"])
    return dict(sorted(K.items(), key=lambda kv: -len(kv[1])))


def short(reason):
    return "".join(c if c.isalnum() else "_" for c in reason.replace("the bulb ", "").replace("the robot ", ""))[:40].strip("_")


def measured(s, R):
    return s, float(np.mean([r["good"] for r in R])), float(np.mean([r["lost_work"] for r in R])), float(np.mean([r["seconds"] for r in R]))


def score(R):
    return dict(moments=len(R), workable=sum(r["good"] for r in R), then_finished=sum(r.get("finished", False) for r in R),
                seconds=round(float(np.mean([r["seconds"] for r in R])), 1), lost_work=round(float(np.mean([r["lost_work"] for r in R])), 2)) if R else {}


def discover(model, seeds, brain=None, physics=None, out="runs/skills", least=6, enough=.6, attempts=5, folder=None, log=print, results=None, known=None):
    """Writes plan.json (kind of trouble -> ways out, best first) and returns the full table with scores on moments kept back.
    folder: new programs go here. known: folder with programs that exist already. None: start with nothing"""
    os.makedirs(out, exist_ok=True)
    folder = folder or agent.found_folder()
    folders = ([known] if known else []) + [folder]
    results = results or explore(model, seeds, physics or Physics())
    n = len(results)
    good = sum(r["end"] == "done" for r in results)
    log(f"{n} jobs in the twin, one knock each: {good} finished ({100 * good / n:.0f}%)")
    groups, table, plan = kinds(results), [], {}
    for reason, M in groups.items():
        if len(M) < least:
            log(f"'{reason}' happened only {len(M)} times: left for later")
            continue
        cut = max(1, int(len(M) * .6))
        develop = M[:cut]
        tested = []
        for s in library(folders).values():
            R = try_skill.test(s.file, develop, model=model)
            tested.append(measured(s, R))
        good_ones = [t for t in tested if t[1] >= enough]
        order = lambda t: (t[2] >= KEEPS, -t[1] + t[3] / 100)        # noqa: E731  keeps the work first, then how often it helps, one second counts as one percent
        solved = sorted([t for t in good_ones if t[1] >= REUSE and t[2] < KEEPS], key=order)
        if solved:
            log(f"'{reason}' ({len(M)} times): already solved by \"{solved[0][0].instruction}\" ({100 * solved[0][1]:.0f}% of {len(develop)})")
        elif brain is None:
            log(f"'{reason}' ({len(M)} times): " + (f"best known way out: \"{min(good_ones, key=order)[0].instruction}\" ({100 * min(good_ones, key=order)[1]:.0f}% of {len(develop)})" if good_ones else "no way out known"))
        else:
            log(f"'{reason}' ({len(M)} times): no known way out that works and keeps the work done so far. Asking for a new one")
            b = brain(short(reason)) if callable(brain) else brain
            res, path = agent.write_skill(reason, develop, M[cut:], b, os.path.join(out, short(reason)), model=model, attempts=attempts, enough=enough, log=log)
            if res["kept"]:
                dst = os.path.join(folder, short(reason) + ".py")
                shutil.copy(path, dst)
                R = try_skill.test(dst, develop, model=model)
                good_ones.append(measured(read_skill(dst), R))
        good_ones.sort(key=order)
        plan[reason] = [t[0].instruction for t in good_ones]
        table.append(dict(reason=reason, seen=len(M), share_of_jobs=round(len(M) / n, 3), ways=[dict(instruction=s.instruction, file=os.path.basename(s.file)) for s, *_ in good_ones]))
    lib = library(folders)
    for row in table:                                               # the fair score: moments nobody developed on, every way out of the plan
        M = groups[row["reason"]]
        back = M[max(1, int(len(M) * .6)):]
        for way in row["ways"]:
            way["kept_back"] = score(try_skill.test(lib[way["instruction"]].file, back, model=model))
            log(f"'{row['reason']}' -> \"{way['instruction']}\" on moments kept back: {way['kept_back']}")
    with open(os.path.join(folder, "plan.json"), "w") as f:
        json.dump(plan, f, indent=1)
    with open(os.path.join(out, "table.json"), "w") as f:
        json.dump(dict(jobs=n, finished=good, kinds=table), f, indent=1)
    return table
