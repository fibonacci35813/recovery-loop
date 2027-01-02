"""The bulb sits crooked in the lamp, sometimes with the thread jammed: turn it back until it comes free, then set it in straight.
Written by Claude (Opus 5.6) in the loop of agent.py. All attempts with their results: docs/skill_log
"""
import numpy as np

from recovery_loop.skills.moves import *  # noqa: F401,F403

INSTRUCTION = "Set the crooked bulb straight in the lamp."


def hold_it(h, turn):
    """If the fingers are already around the glass, just close them: pulling the hand away would knock the bulb over.
    Otherwise take a new grip from above."""
    r = h.look()
    if r.held:
        return True
    if np.linalg.norm(r.hand - r.grip) < .040 and r.gap > .05:
        for _ in range(5):                                   # close at once and slide to the right place meanwhile: a leaning bulb falls within half a second
            h.act(toward(h.p, h.look().grip, .08), h.R, True)
        if h.look().held:
            return True
    h.take(turn)
    return h.look().held


def comes_up(h):
    """pull gently. A bulb that only leans in the hole comes up, a jammed one does not"""
    z = h.look().bulb[2]
    for _ in range(5):
        h.by([0, 0, .0016])
    return h.look().bulb[2] - z > .004


def way_out(h):
    hold_it(h, -.6)
    for _ in range(3):
        if h.look().lean > .8:                               # it fell over: another way out is needed now
            return
        if comes_up(h):
            break
        if h.look().turn > 2.2:                              # no room left to turn back: new grip lower down. It is jammed, it will not fall
            h.take(-.6)
        for _ in range(11):                                  # 11 x 0.12 rad = 76 degrees about the bulb's own axis
            r = h.look()
            q = rot(r.axis * .12)
            h.act(r.bulb + q @ (h.p - r.bulb), q @ h.R, True)
    r = h.look()
    if not h.carry_upright(np.r_[r.bulb[:2], r.lamp[2] + .03]) and not h.look().held:
        return
    h.carry_upright(r.lamp + UP * .020)
    h.carry_upright(r.lamp + UP * .006)
    h.carry_upright(r.lamp - UP * .0055, speed=.05)          # straight in the hole, just short of the thread
    for _ in range(2):
        h.take(1.5)                                          # a fresh grip along the bulb, wrist at its start
        if h.look().held:
            break


def finished(r):
    """the bulb stands straight in the hole, and the wrist is turned back and has room for screwing"""
    return r.held and r.depth > .004 and r.aside < .004 and r.lean < .07 and r.turn > .8
