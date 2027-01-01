"""The stand-in person.

In the Recova paper a person with a second pair of robot arms shows the job, or takes over when
the robot is lost. We have no person in the simulation, so a script plays that part. It sees the
TRUE state of the simulation (also whether the thread is jammed), which a robot model never does.

It has no memory. Every tenth of a second it looks at where things are and makes the next move,
so it can take over from any moment.
"""
from __future__ import annotations

import numpy as np

from .robot import TURN_MAX, TURN_MIN, Rz, Try, hand_rot, lean_and_turn, lean_rot, rot, toward
from .world import CATCH_DEPTH, GRIP_Z

HOVER = .235                 # height of the fingertips when carrying the bulb
EDGE = .06                   # wrist decisions are taken a little before the end of its range


def straighter(axis, lean, k=.35):
    """lean the hand so that the bulb in it stands a bit straighter"""
    return (rot(np.cross(axis, [0, 0, 1.]) * k) @ lean_rot(lean))[:2, 2]


class Person:
    def __init__(self, y: Try):
        self.y = y
        self.why = ""        # what it is doing right now, in words

    def next(self):
        """the next decision: where the hand should go, how it is turned, fingers closed or not"""
        p, lean, turn, closed = self._decide()
        return p, hand_rot(lean, np.clip(turn, TURN_MIN - .04, TURN_MAX + .04)), closed

    def _decide_grip(self):
        """only take hold of the bulb, whatever the job needs next"""
        y, w = self.y, self.y.w
        lean, turn = lean_and_turn(y.R)
        tip = w.bulb_pos()
        p, lean, turn, closed = self._get_a_grip(y.p.copy(), lean, turn, y.closed, w.bulb_R()[:, 2], w.grip_point(),
                                                 np.linalg.norm(tip[:2] - w.lamp), w.depth(), w.lean())
        return p, hand_rot(lean, np.clip(turn, TURN_MIN - .04, TURN_MAX + .04)), closed

    def _say(self, why, p, lean, turn, closed):
        self.why = why
        return np.asarray(p, float), lean, turn, closed

    def _decide(self):
        y, w = self.y, self.y.w
        p, closed = y.p.copy(), y.closed
        lean, turn = lean_and_turn(y.R)
        tip, axis, grip = w.bulb_pos(), w.bulb_R()[:, 2], w.grip_point()
        aside, depth, tilt = np.linalg.norm(tip[:2] - w.lamp), w.depth(), w.lean()
        if not w.held():
            return self._get_a_grip(p, lean, turn, closed, axis, grip, aside, depth, tilt)
        if w.thread == "crooked":
            if turn >= TURN_MAX - EDGE:
                return self._say("let go, to turn back further", p, lean, turn, False)
            da = min(.15, TURN_MAX + .04 - turn)
            r, mid = Rz(da), np.r_[w.lamp, 0]
            return self._say("turn back", mid + r @ (grip - mid), r[:2, :2] @ lean, turn + da, True)
        if w.thread == "straight":
            if turn <= TURN_MIN + EDGE:
                return self._say("let go, for a new grip", p, lean, turn, False)
            q = np.r_[toward(p[:2], grip[:2], .02), toward(p[2:], grip[2:] - .0004, .03)]
            return self._say("screw in", q, lean, turn - .18, True)
        if aside < .0032 and depth > .0045:                                  # in the hole, thread not caught yet
            to_mid = np.r_[w.lamp - tip[:2], 0]
            if tilt > np.deg2rad(1.5):
                return self._say("set it straight in the hole", p + to_mid * .3, straighter(axis, lean), turn, True)
            if depth < CATCH_DEPTH - .0008:
                return self._say("press in", p - [0, 0, .0022], lean, turn, True)
            if turn <= TURN_MIN + EDGE:
                return self._say("let go, for a new grip", p, lean, turn, False)
            push = w.hand_pos()[2] - p[2]
            return self._say("turn until the thread catches", p + to_mid * .2 - [0, 0, np.clip(.0012 - push, -.0015, .0015)], lean, turn - .18, True)
        return self._carry(p, lean, turn, tip, axis, aside, depth, tilt)

    def _get_a_grip(self, p, lean, turn, closed, axis, grip, aside, depth, tilt):
        w = self.y.w
        in_lamp = depth > -.012 and aside < .012
        near = np.linalg.norm(p - grip)
        if closed:
            if w.gap() > .0615 and near < .008:
                return self._say("closing", toward(p, grip, .05), lean, turn, True)
            return self._say("open: nothing in the fingers", p, lean, turn, False)
        want = (TURN_MIN + .6 if w.thread == "crooked" else TURN_MAX) if in_lamp else 0.
        away = np.linalg.norm(p[:2] - grip[:2])
        lean2 = lean + (np.clip(axis[:2], -.5, .5) - lean) * .5
        turn2 = turn + np.clip(want - turn, -.3, .3)
        if w.gap() < .074:
            q = np.r_[p[:2] + (grip[:2] - p[:2]) * .4, p[2]] if in_lamp else p
            return self._say("opening", q, lean, turn, False)
        if in_lamp and near < .016:
            q = toward(p, grip, .08)
            ready = abs(want - turn) < .2 and np.linalg.norm(q - grip) < .005 and np.linalg.norm(axis[:2] - lean) < .06
            return self._say("new grip", q, lean2, turn2, bool(ready))
        if away > .02 and p[2] < grip[2] + .07:
            return self._say("up", toward(p, [p[0], p[1], grip[2] + .09], .25), lean2, turn2, False)
        if away > .004:
            q = np.r_[toward(p[:2], grip[:2], .25), toward(p[2:], [max(grip[2] + .08, min(p[2], HOVER))], .2)]
            return self._say("over the bulb", q, lean2, turn2, False)
        return self._say("down to the bulb", toward(p, grip, .15), lean2, turn2, bool(near < .006 and abs(want - turn) < .3))

    def _carry(self, p, lean, turn, tip, axis, aside, depth, tilt):
        w = self.y.w
        to_lamp = np.r_[w.lamp - tip[:2], 0]
        turn2 = turn + np.clip(TURN_MAX - turn, -.3, .3)
        if aside > .03:
            if p[2] < HOVER - .03:
                return self._say("lift", toward(p, [p[0], p[1], HOVER], .25), straighter(axis, lean, .2), turn, True)
            q = np.r_[toward(p[:2], p[:2] + to_lamp[:2], .25), toward(p[2:], [HOVER], .1)]
            return self._say("carry", q, straighter(axis, lean, .2), turn2, True)
        above = max(0., -depth)                     # like a funnel: far above the hole the aim may be rough, at the rim it must be exact
        ready = aside < .0012 + .3 * above and tilt < np.deg2rad(1.5) + 2.5 * above and abs(TURN_MAX - turn) < .2 + 8 * above
        if not ready:
            up = np.clip(.010 - above, 0, .006)
            return self._say("back up, line up again" if above < .006 else "line up", p + to_lamp * .5 + [0, 0, up], straighter(axis, lean), turn2, True)
        down = np.clip(.3 * above + .003, .003, .02)
        return self._say("go in", p + to_lamp * .5 - [0, 0, down], straighter(axis, lean), turn2 if above > .004 else turn, True)


class Tremble:
    """A hand is never perfectly steady: smooth random error, about 2 mm, 0.7 degrees of lean and 2.5 degrees of turn in
    the open, and a fifth of that when working close to the bulb, the lamp or the holder."""
    SIZE = np.array([.002, .002, .002, .012, .012, .045])

    def __init__(self, r: np.random.Generator, k=1.):
        self.r, self.k, self.v = r, k, np.zeros(6)

    def shake(self, y: Try, p, R):
        w = y.w
        b = w.bulb_pos()
        d = min(np.linalg.norm(b[:2] - w.lamp), np.linalg.norm(b - [*w.holder, 0])) if w.held() else np.linalg.norm(y.p - w.grip_point())
        self.v = .75 * self.v + np.sqrt(1 - .75 ** 2) * self.r.normal(size=6)
        e = self.v * self.SIZE * self.k * np.clip(d / .06, .2, 1)
        return p + e[:3], rot(e[3:]) @ R
