import numpy as np

from recovery_loop.skills.moves import *  # noqa: F401,F403

INSTRUCTION = "Lift the bulb off the rim and line it up again."


def way_out(h):
    r = h.look()
    h.carry_upright(np.r_[r.bulb[:2], r.lamp[2] + .03])      # straight up first
    h.turn_to(1.5)                                           # a full wrist turn is needed for screwing
    r = h.look()
    h.carry_upright(r.lamp + UP * .02)
    h.carry_upright(r.lamp + UP * .010)
