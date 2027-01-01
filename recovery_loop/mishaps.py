"""Things that go wrong during a job without the robot model being at fault: its hand gets knocked."""
from __future__ import annotations

import numpy as np

from .robot import Try, rot


def direction(r, k):
    v = r.normal(size=k)
    return v / np.linalg.norm(v)


def knock(y: Try, r: np.random.Generator):
    """Somebody bumps into the arm: the hand jumps 0.5 to 5 cm, leans up to 10 degrees and turns up to 45 degrees,
    within 0.3 to 0.8 seconds. One time in five the fingers open or close as well."""
    n = int(r.integers(3, 9))
    dp = direction(r, 3) * r.uniform(.005, .05) / n
    lean = direction(r, 2) * r.uniform(0, .18) / n
    dR = rot([lean[0], lean[1], r.uniform(-.8, .8) / n])
    closed = (not y.closed) if r.random() < .2 else y.closed
    for _ in range(n):
        y.go(y.p + dp, dR @ y.R, closed)
