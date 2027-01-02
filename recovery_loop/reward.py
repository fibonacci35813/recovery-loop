"""What a result is worth.

    the goal is reached (the lamp is on, or the way out worked)      +1
    the bulb breaks                                                 -10      one broken bulb costs as much as ten finished jobs are worth
    a hard hit that the bulb survives                               -10 x the chance that such a hit breaks a bulb. So luck does not count
    the bulb lies whole on the floor, out of reach                   -1
    every second                                                     -0.01

Every recording carries the reward of each decision, also the recordings in which the bulb breaks.
"""
from __future__ import annotations

import numpy as np

from .glass import KINDS, chance_of

GOAL, BROKEN, LOST, SECOND = 1., -10., -1., -.01


def rewards(broken, hit, seconds=.1, worked=False, lost=False, bulb="glass", strength=1.) -> np.ndarray:
    """One number per decision. broken, hit: one value per moment, so one more than there are decisions.
    The reward of a decision is what happens between this moment and the next one"""
    b, h = np.asarray(broken, float) > .5, np.asarray(hit, float)
    n = len(b) - 1
    r = np.full(n, SECOND * seconds)
    r[b[:-1]] = 0.                                                  # after the break nothing counts any more
    breaks = b[1:] & ~b[:-1]
    r += BROKEN * breaks
    near = np.array([chance_of(x, KINDS[bulb], strength) if x > 100 else 0. for x in h[1:]])
    r += BROKEN * near * ~b[1:]
    if n:
        r[-1] += GOAL * bool(worked) + LOST * bool(lost and not b.any())
    return r
