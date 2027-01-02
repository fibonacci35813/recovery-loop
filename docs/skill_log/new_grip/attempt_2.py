import numpy as np

from recovery_loop.skills.moves import *  # noqa: F401,F403

INSTRUCTION = "Take a new grip on the bulb."


def way_out(h):
    for _ in range(3):
        r = h.look()
        in_lamp = r.aside < .015 and r.depth > -.01
        h.take(1.5 if in_lamp else 0.)
        if h.look().held:
            break
    if not in_lamp:
        h.up(.24)
        h.to(h.p, DOWN)                      # the bulb was gripped along its own axis, so a straight hand means a straight bulb
