"""From the results of all repeats to tables with ranges, and the check against the pass marks that were fixed before.

One repeat is one independent experiment: own recordings, own training, own mistakes, own tests. So the ranges are
calculated over repeats, not over single jobs. "+-" is half the width of the 95 % confidence interval (Student's t)."""
from __future__ import annotations

import glob
import json
import os

import numpy as np

T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086]
TESTS = ("everyday", "stuck", "calm")
OURS, FIRST = "after the rounds + recovery model", "first model"


def spread(x):
    """mean and half width of the 95 % range"""
    x = np.asarray(x, float)
    n = len(x)
    return float(x.mean()), float(T95[min(n - 2, len(T95) - 1)] * x.std(ddof=1) / n ** .5) if n > 1 else float("nan")


def load(folder):
    R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(folder, "repeat_*", "result.json")))]
    return [r for r in R if r.get("took_minutes")]                       # finished ones only


def share(r, who, test):
    X = [x["done"] for x in r["exam"][who] if x["test"] == test]
    return 100 * float(np.mean(X))


def table(R):
    """{contestant: {test: [share in every repeat]}}"""
    return {w: {t: [share(r, w, t) for r in R] for t in TESTS} for w in R[0]["exam"]}


def gap(T, a, b, test):
    """a minus b in the same repeats"""
    d = np.subtract(T[a][test], T[b][test])
    m, h = spread(d)
    return dict(points=round(m, 1), half=round(h, 1), better_in=int((d > 0).sum()), of=len(d), every=[round(float(x), 1) for x in d])


def rounds(R):
    """what the rounds looked like, in percent of the jobs"""
    out = []
    for k in range(len(R[0]["rounds"])):
        row = dict(round=k + 1)
        for name in ("done_without_person", "done_at_once", "person_needed"):
            row[name] = spread([100 * r["rounds"][k][name] / r["rounds"][k]["jobs"] for r in R])
        row["person_seconds_per_job"] = spread([r["rounds"][k]["person_seconds_per_job"] for r in R])
        row["ways_out_by_model"] = sum(r["rounds"][k]["ways_out_by_model"] for r in R)
        row["ways_out_by_model_worked"] = sum(r["rounds"][k]["ways_out_by_model_worked"] for r in R)
        out.append(row)
    return out


def marks(R):
    """The pass marks. They were written down and pushed before the scored repeats were started, see docs/PASS_MARKS.md"""
    T, out = table(R), []
    n = len(R)

    def mark(name, value, half, passed, rule):
        out.append(dict(mark=name, value=round(value, 1), half=None if half != half else round(half, 1), passed=bool(passed), rule=rule))

    g = gap(T, OURS, FIRST, "everyday")
    mark("1. Everyday jobs with one knock: the full system against the first model", g["points"], g["half"], g["points"] >= 15 and g["points"] - g["half"] > 0,
         "at least 15 points better, and the 95 % range stays above zero")
    a, b = ([100 * r["rounds"][k]["person_needed"] / r["rounds"][k]["jobs"] for r in R] for k in (0, -1))
    m, h = spread(np.subtract(b, a))
    mark("2. Jobs in which the person had to help: last round against first round", 100 * np.mean(b) / max(np.mean(a), 1e-9), float("nan"), np.mean(b) <= .5 * np.mean(a),
         "in the last round at most half (50 %) of the first round")
    if "normal jobs only, same minutes" in T:
        g = gap(T, OURS, "normal jobs only, same minutes", "stuck")
        mark("3. Stuck starts: the full system against the same number of minutes of normal jobs", g["points"], g["half"], g["points"] >= 10 and g["points"] - g["half"] > 0,
             "at least 10 points better, and the 95 % range stays above zero")
    g = gap(T, OURS, FIRST, "calm")
    mark("4. Calm jobs: nothing may be lost", g["points"], g["half"], g["points"] >= -3, "at most 3 points worse than the first model")
    return out, n


def text(x, digits=0) -> str:
    """mean and range, or just the number if there is only one repeat"""
    m, h = x
    return f"{m:.{digits}f}" + ("" if h != h else f" ± {h:.{digits}f}")


def markdown(R) -> str:
    T = table(R)
    n = {t: sum(x["test"] == t for x in R[0]["exam"][FIRST]) for t in TESTS}
    L = ["One repeat only, so there are no ranges, and the pass marks are not checked. Numbers are percent of jobs finished without any help." if len(R) < 2 else
         f"{len(R)} independent repeats. Numbers are percent of jobs finished without any help, ± is the 95 % range of the mean over the repeats.", "",
         f"| who | everyday: one knock ({n['everyday']} jobs per repeat) | stuck starts ({n['stuck']}) | calm ({n['calm']}) |", "|---|---|---|---|"]
    for w, row in T.items():
        L.append(f"| {w} | " + " | ".join(text(spread(row[t])) for t in TESTS) + " |")
    L += ["", "| round | done without the person | done at once, never stuck | person needed | seconds of the person per job | ways out by the recovery model that worked |", "|---|---|---|---|---|---|"]
    for r in rounds(R):
        L.append(f"| {r['round']} | {text(r['done_without_person'])} % | {text(r['done_at_once'])} % | {text(r['person_needed'])} % | {text(r['person_seconds_per_job'], 1)} | "
                 f"{r['ways_out_by_model_worked']} of {r['ways_out_by_model']} |")
    if len(R) < 2:
        return "\n".join(L) + "\n"
    M, _ = marks(R)
    L += ["", "| pass mark (fixed before the scored repeats) | needed | result | passed? |", "|---|---|---|---|"]
    for m in M:
        L.append(f"| {m['mark']} | {m['rule']} | {m['value']}" + (f" ± {m['half']}" if m["half"] is not None else "") + f" | {'yes' if m['passed'] else '**no**'} |")
    return "\n".join(L) + "\n"


def save(folder, out=None):
    R = load(folder)
    if not R:
        raise SystemExit(f"no finished repeat in {folder}")
    T = table(R)
    out = out or folder
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "scores.json"), "w") as f:
        json.dump(dict(repeats=len(R), exam=T, rounds=rounds(R), marks=marks(R)[0] if len(R) > 1 else None,
                       gaps={w: {t: gap(T, OURS, w, t) for t in TESTS} for w in T if w != OURS}), f, indent=1)
    with open(os.path.join(out, "scores.md"), "w") as f:
        f.write(markdown(R))
    return os.path.join(out, "scores.md")
