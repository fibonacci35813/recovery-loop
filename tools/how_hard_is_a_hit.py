"""How hard is a hit? The formula for a glass shell (glass.py) against what the physics engine itself reports.

A bulb falls on the wooden bench, glass first. Needs a few seconds:  python tools/how_hard_is_a_hit.py"""
import mujoco as mj
import numpy as np

from recovery_loop import glass
from recovery_loop.robot import rot
from recovery_loop.world import DT, World

w = World()
f = np.zeros(6)
bench = w._bouncy[0]


def contact():
    """force between glass and bench at this moment, in newtons"""
    m, d, F = w.m, w.d, 0.
    for i in range(d.ncon):
        a, b = d.contact[i].geom1, d.contact[i].geom2
        if bench in (a, b) and {a, b} & set(w.glass):
            mj.mj_contactForce(m, d, i, f)
            F = max(F, f[0])
    return F


def as_it_runs(height):
    """the world as the robot works in it: finer steps and a stiffer bench while the bulb flies. Returns the formula's force, the engine's force, and for how long"""
    w.reset(0)
    w.strength, w.hardest = 1e9, 0.
    w.set_bulb([.3, -.2, height + .105], rot([np.pi, 0, 0]))
    best, time, plain = 0., 0., w._hits

    def look():
        nonlocal best, time
        F = contact()
        best, time = max(best, F), time + w.m.opt.timestep * (F > .5)
        plain()

    w._hits = look
    while not (time and w.d.qvel[w.vb + 2] > .02):
        w._advance()
    w._hits = plain
    return w.hardest, best, time * 1000


def standard(height):
    """MuJoCo's own standard setting for contacts"""
    w.reset(0)
    m, d = w.m, w.d
    w.set_bulb([.3, -.2, height + .105], rot([np.pi, 0, 0]))
    m.geom_solref[bench], m.opt.timestep = [.02, 1], DT
    best = time = 0.
    while not (time and d.qvel[w.vb + 2] > -.02):
        mj.mj_step(m, d)
        F = contact()
        best, time = max(best, F), time + DT * (F > .5)
    w._fine = None                                          # the world sets its own values again
    return best, time * 1000


k = glass.shell_stiffness(w.kind.thickness, .030)
print(f"a hit of glass on wood lasts about {1000 * np.pi * (w.m.body_mass[w.bulb] / k) ** .5:.1f} ms. One step of the physics engine: {1000 * DT:.0f} ms\n")
print("| falls from | formula for glass | the engine, in our world | the engine, standard contacts | bulbs that break |\n|---|---|---|---|---|")
for h in (.05, .20, .50, .75):
    a, b, t = as_it_runs(h)
    c, t2 = standard(h)
    print(f"| {100 * h:.0f} cm | {a:.0f} N | {b:.0f} N in {t:.1f} ms | {c:.0f} N in {t2:.0f} ms | {100 * glass.chance(h):.0f} % |")
