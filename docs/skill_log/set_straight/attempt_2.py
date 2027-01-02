import numpy as np

from recovery_loop.skills.moves import *  # noqa: F401,F403

INSTRUCTION = "Turn the crooked bulb back until it is free, then set it straight."


def into_the_hole(h):
    """set the bulb straight into the hole, just short of the thread, and take a fresh grip there"""
    r = h.look()
    h.carry_upright(r.lamp + UP * .020)
    h.carry_upright(r.lamp + UP * .006)
    h.carry_upright(r.lamp - UP * .0055, speed=.05)
    h.take(1.5)


def comes_up(h):
    """pull gently. A bulb that only leans in the hole comes up, a jammed one does not"""
    z = h.look().bulb[2]
    for _ in range(5):
        h.by([0, 0, .0016])
    return h.look().bulb[2] - z > .004


def way_out(h):
    if not h.look().held:
        h.take(-.6)
    for _ in range(3):
        if comes_up(h):
            break
        turn = -(h.look().wrist + .7853)
        if turn > .3:                                        # no room left to turn back: take a new grip lower down. It is jammed, it will not fall
            h.take(-.6)
        for _ in range(11):                                  # 11 x 0.12 rad = 76 degrees about the bulb's own axis
            r = h.look()
            q = rot(r.axis * .12)
            h.act(r.bulb + q @ (h.p - r.bulb), q @ h.R, True)
    r = h.look()
    h.carry_upright(np.r_[r.bulb[:2], r.lamp[2] + .03])
    into_the_hole(h)
