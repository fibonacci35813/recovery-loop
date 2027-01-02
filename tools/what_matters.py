"""Which unknown hurts most? The robot world is changed in one thing at a time, and the same trained robot does the same jobs in it.

So we see what to measure first on a real robot. The twin and the models stay as they are, only the "real" world is different from what they expect.

    python tools/what_matters.py runs/penalty 20 --jobs 120"""
import argparse
import json
import os
from dataclasses import replace
from functools import partial

import numpy as np

from recovery_loop import exam
from recovery_loop.campaign import models
from recovery_loop.cli import believed
from recovery_loop.loop import Rulebook, Station
from recovery_loop.twin import robot_world
from recovery_loop.work import each

MM, DEG = .001, np.pi / 180
CHANGES = {
    "as it is": ({}, {}),
    "sees 2 mm wrong instead of 0.6": ({}, dict(place=2 * MM)),
    "sees 5 mm wrong": ({}, dict(place=5 * MM)),
    "sees the lean 3 degrees wrong instead of 0.6": ({}, dict(lean=3 * DEG)),
    "reacts after 120 ms instead of 40": (dict(delay=.12), {}),
    "fingers a third more slippery": (dict(finger_grip=.30), {}),
    "fingers a third less slippery": (dict(finger_grip=.60), {}),
    "lamp 3 mm higher than the robot thinks": (dict(lamp_height=.006), {}),
    "bulb twice as heavy": (dict(bulb_mass=.070), {}),
    "glass half as strong": (dict(glass=.425), {}),
    "steel bench instead of wood": (dict(table="steel"), {}),
    "a raised edge of 1 cm round the bench": (dict(edge=.010), {}),
}


def one(seed, brains, twin, physics, sight):
    w = robot_world(twin)
    w.set_physics(replace(w.physics, **physics))
    w.sight = replace(w.sight, **sight)
    r = np.random.default_rng(seed)
    st = Station(w, brains, Rulebook(patience=99), keep=False)
    j = st.work(seed, limit=exam.LIMIT, knock_at=int(r.integers(5, 200)), r=r)
    return dict(done=j.done, stuck=sum(e["what"] == "stuck" for e in j.events), **exam.glass(j, w))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("run")
    a.add_argument("repeat", type=int)
    a.add_argument("--who", default="first model + recovery model, then programs")
    a.add_argument("--jobs", type=int, default=120)
    a.add_argument("--out")
    a = a.parse_args()
    brains = models(a.run, a.repeat)[a.who]
    brains.person = False
    out = {}
    print("| the real world is different in this | jobs done | bulbs broken, expected per 100 jobs | stuck, per job |\n|---|---|---|---|", flush=True)
    for name, (physics, sight) in CHANGES.items():
        R = out[name] = each(partial(one, brains=brains, twin=believed(), physics=physics, sight=sight), range(990_000_000, 990_000_000 + a.jobs), 3)
        print(f"| {name} | {100 * np.mean([x['done'] for x in R]):.0f} % | {100 * np.mean([x['danger'] for x in R]):.1f} | {np.mean([x['stuck'] for x in R]):.1f} |", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(out, open(a.out, "w"))
