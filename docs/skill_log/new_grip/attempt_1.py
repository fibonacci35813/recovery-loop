import numpy as np

from recovery_loop.skills.moves import *  # noqa: F401,F403

INSTRUCTION = "Take a new grip on the bulb."


def way_out(h):
    r = h.look()
    in_lamp = r.aside < .015 and r.depth > -.01
    h.take(1.5 if in_lamp else 0.)
    if not h.look().held:                    # one more try
        h.take(1.5 if in_lamp else 0.)
    if not in_lamp:
        h.up(.235)
