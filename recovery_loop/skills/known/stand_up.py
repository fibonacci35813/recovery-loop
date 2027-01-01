"""The bulb lies on the table: pick it up with a leaning hand, stand it up in the air, set it into its holder.
Written by Claude (Opus 5.6) in the loop of agent.py. All attempts and their results: docs/skill_log
"""
import numpy as np

from recovery_loop.skills.moves import *  # noqa: F401,F403

INSTRUCTION = "Stand the fallen bulb up in its holder."


def plan(h, r, lean):
    """Grip the glass with the hand leaning towards the metal tip, so that the hand need not go level later. Try both ways round
    and several directions to come in, and take the one the arm can follow best."""
    flat = unit([r.axis[0], r.axis[1], 0])
    points = -np.cos(lean) * UP - np.sin(lean) * flat
    ax = np.cross(r.axis, UP)
    best = None
    for side in (1, -1):
        R1 = frame(points, side * np.cross(UP, flat))
        R2 = rot(unit(ax) * np.arccos(r.axis[2])) @ R1
        for yaw in np.linspace(-np.pi, np.pi, 13)[:-1]:
            H = r.holder
            path = [(r.grip - points * .09, R1), (r.grip, R1), (np.r_[r.grip[:2], .26], R1), (np.r_[(r.grip[:2] + H[:2]) / 2, .28], R2)]
            path += [(np.r_[H[:2], .26], Rz(yaw * t) @ R2) for t in (.25, .5, .75, 1)]
            path += [(np.r_[H[:2], .13], Rz(yaw) @ R2), (np.r_[H[:2], .072], Rz(yaw) @ R2)]
            e = h.reach(path) + abs(yaw) * .5
            if best is None or e < best[0]:
                best = (e, R1, R2, yaw, points)
    return best


def still(h):
    """wait until the bulb has stopped rolling"""
    a = h.look().bulb
    for _ in range(40):
        h.wait(.3)
        b = h.look().bulb
        if np.linalg.norm(a - b) < .0015:
            return
        a = b


def way_out(h):
    for _ in range(3):                                       # a round thing can slip away: look again and take another grip
        h.open()
        h.up(.26)
        h.to(h.p, DOWN)
        still(h)
        r = h.look()
        e, R1, R2, yaw, points = plan(h, r, np.deg2rad(30))
        h.to(r.grip - points * .09, R1)
        h.to(h.look().grip, R1, speed=.10)
        h.close()
        h.to(np.r_[h.p[:2], .26], R1)
        if h.look().held:
            break
    h.to(np.r_[(h.p[:2] + r.holder[:2]) / 2, .28], R2, spin=.15)
    for t in (.25, .5, .75, 1):
        h.to(np.r_[r.holder[:2], .26], Rz(yaw * t) @ R2, spin=.2)
    h.carry_upright(np.r_[r.holder[:2], .05])
    h.carry_upright(np.r_[r.holder[:2], .002], speed=.06)
    h.open()
    h.to(h.p - h.R[:, 2] * .11, speed=.15)
    h.up(.26)
    h.to(h.p, DOWN)
