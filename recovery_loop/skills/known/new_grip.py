"""The robot has lost the bulb, or its wrist is at the end of its range: take hold of it again, along the bulb's own axis.
Written by Claude (Opus 5.6) in the loop of agent.py. All attempts and their results: docs/skill_log
"""
import numpy as np

from recovery_loop.skills.moves import *  # noqa: F401,F403

INSTRUCTION = "Take a new grip on the bulb."


def way_out(h):
    for k in range(3):
        r = h.look()
        if r.lean > .8:                      # it fell over: another way out is needed now
            return
        in_lamp = r.aside < .015 and r.depth > -.01
        if k == 0 and not r.held and not in_lamp and np.linalg.norm(r.hand - r.grip) < .03 and r.gap > .062:
            h.to(lambda r: r.grip, speed=.06, close=False)   # the open fingers are already around it
            h.close()
        else:
            h.take(1.5 if in_lamp else 0.)
        if h.look().held:
            break
    if not in_lamp:
        h.up(.24)
        h.turn_to(0.)
        h.to(h.p, DOWN)                      # gripped along its own axis, so a straight hand means a straight bulb
