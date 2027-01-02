"""The bulb is at the lamp but does not go in, or it hangs askew in the fingers: lift it, line it up, set it into the hole and take a fresh grip for screwing.
Written by Claude (Opus 5.6) in the loop of agent.py. All attempts with their results: docs/skill_log
"""
import numpy as np

from recovery_loop.skills.moves import *  # noqa: F401,F403

INSTRUCTION = "Lift the bulb off the rim and line it up again."


def into_the_hole(h):
    """set the bulb straight into the hole, just short of the thread, and take a fresh grip there"""
    r = h.look()
    h.carry_upright(r.lamp + UP * .020)
    h.carry_upright(r.lamp + UP * .006)
    h.carry_upright(r.lamp - UP * .0055, speed=.05)
    h.take(1.5)


def way_out(h):
    r = h.look()
    if r.depth > .0045 and r.aside < .004 and r.lean < .05:  # it already sits straight in the hole: only the wrist is at its end
        h.take(1.5)
        return
    h.carry_upright(np.r_[r.bulb[:2], r.lamp[2] + .03])      # straight up first
    into_the_hole(h)


def finished(r):
    """the bulb stands straight in the hole, and the wrist is turned back and has room for screwing"""
    return r.held and r.depth > .004 and r.aside < .004 and r.lean < .07 and r.turn > .8
