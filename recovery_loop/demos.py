"""Recording normal jobs, and the basic job loop used everywhere."""
from __future__ import annotations

from functools import partial

import numpy as np

from .person import Person, Tremble
from .recording import Recording
from .robot import Try
from .twin import twin
from .world import Physics

JOB = "Screw the bulb into the lamp."


def normal_job(seed, physics: Physics = Physics(), limit=700, source="twin job", w=None):
    """the stand-in person does the whole job from a normal start. Returns the recording, or None if it did not work out"""
    w = w or twin(physics)
    y = Try(w, seed)
    who, hand = Person(y), Tremble(np.random.default_rng(seed))
    y.log = Recording(source=source, instruction=JOB, by="person", seed=seed)
    while y.n < limit and not y.done and y.idle < 200:
        p, R, closed = who.next()
        y.go(*hand.shake(y, p, R), closed, wanted=(p, R))
    return y.log.close(y) if y.done else None


def normal_jobs(seeds, physics=Physics(), **k):
    from .work import each
    return [r for r in each(partial(normal_job, physics=physics, **k), seeds, 4) if r]
