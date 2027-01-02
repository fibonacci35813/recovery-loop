import numpy as np

from recovery_loop.skills.moves import *  # noqa: F401,F403

INSTRUCTION = "Take a new grip on the bulb."


def put_back(h):
    """into the holder, where it stands straight by itself"""
    h.to(np.r_[h.p[:2], max(h.p[2], .24)], speed=.15)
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


def way_out(h):
    for k in range(3):
        r = h.look()
        if r.lean > .8:                      # it fell over: another way out is needed now
            return
        in_lamp = r.aside < .015 and r.depth > -.01
        if k == 0 and not r.held and not in_lamp and np.linalg.norm(r.hand - r.grip) < .03 and r.gap > .058:
            for _ in range(5):               # the fingers are already around it. Close at once: a leaning bulb falls within half a second
                h.act(toward(h.p, h.look().grip, .08), h.R, True)
        else:
            h.take(1.5 if in_lamp else 0.)
        if h.look().held:
            break
    r = h.look()
    if in_lamp or not r.held:
        return
    if r.askew > .08:                        # held, but askew: it has to be gripped again from its holder
        put_back(h)
        return
    h.up(.24)
    h.turn_to(0.)
    h.to(h.p, DOWN)                          # gripped along its own axis, so a straight hand means a straight bulb
