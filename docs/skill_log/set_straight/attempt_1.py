import numpy as np

from recovery_loop.skills.moves import *  # noqa: F401,F403

INSTRUCTION = "Turn the crooked bulb back until it is free, then line it up again."


def way_out(h):
    # a fresh grip along the bulb's own axis, with room to turn back
    h.take(-.6)
    for _ in range(14):                                      # 14 x 0.12 rad = 96 degrees, about the bulb's axis
        r = h.look()
        q = rot(r.axis * .12)
        h.act(r.bulb + q @ (h.p - r.bulb), q @ h.R, True)
        if h.look().depth < .003:
            break
    r = h.look()
    h.carry_upright(np.r_[r.bulb[:2], r.lamp[2] + .03])
    h.turn_to(1.5)
    r = h.look()
    h.carry_upright(r.lamp + UP * .02)
    h.carry_upright(r.lamp + UP * .010)
