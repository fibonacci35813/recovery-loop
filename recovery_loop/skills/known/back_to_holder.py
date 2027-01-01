"""The bulb hangs askew in the fingers: put it back into its holder, where it stands straight by itself.
Written by Claude (Opus 5.6) in the loop of agent.py. All attempts and their results: docs/skill_log
"""
import numpy as np

from recovery_loop.skills.moves import *  # noqa: F401,F403

INSTRUCTION = "Put the askew bulb back in its holder."


def comes_up(h):
    """pull gently. If the thread has caught, the bulb does not come up"""
    z = h.look().bulb[2]
    for _ in range(5):
        h.by([0, 0, .0016])
    return h.look().bulb[2] - z > .004


def way_out(h):
    r = h.look()
    if r.aside < .006 and r.depth > .004 and not comes_up(h):
        h.take(1.5)                                          # the thread holds it, so it cannot fall: let go and take it along its own axis
        return
    h.to(np.r_[h.p[:2], max(h.p[2], .24)], speed=.15)        # up and away from the lamp
    h.turn_to(0.)
    r = h.look()
    if not r.held:
        return
    h.carry_upright(np.r_[r.bulb[:2], .14])
    h.carry_upright(np.r_[r.holder[:2], .14], speed=.25)
    h.carry_upright(np.r_[r.holder[:2], .03])
    h.carry_upright(np.r_[r.holder[:2], .002], speed=.06)
    h.open()
    h.to(h.p - h.R[:, 2] * .09, speed=.15)
    h.up(.24)
    h.to(h.p, DOWN)
