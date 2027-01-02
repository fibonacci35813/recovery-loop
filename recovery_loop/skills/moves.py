"""The moves a recovery program may use. Every move looks at the scene while it runs, and takes as long as it needs.

    h.look()                          what the robot sees now: bulb, axis, grip, lamp, holder, hand, held, lean, askew, depth ...
    h.open()   h.close()              the fingers
    h.to(p, R, speed)                 bring the fingertips to p with rotation R
    h.by(dp, lean=, turn=)            a small step from where the hand is
    h.up(height)                      straight up to a height above the table
    h.wait(seconds)
    h.turn_to(turn)                   turn the hand to `turn` (+1.55 start of a grip, -1.75 end), the long way round if needed, so that the wrist
                                      never runs into its hard stop. The fingertips stay where they are
    h.take(turn)                      take the bulb: open, go up, line the hand up with the bulb's axis, come down along it, close. Works for a bulb
                                      that stands or leans, not for a lying one
    h.carry_upright(p)                move the held bulb so that its tip comes to p, keeping it upright. Returns False if that did not work,
                                      for example because the bulb was lost
    h.reach(path)                     can the arm follow this list of (p, R)? Gives the worst error in mm or degrees

A program ends by returning. It is stopped when its time is over (OutOfTime) or when somebody says stop.
"""
from __future__ import annotations

import mujoco as mj
import numpy as np

from ..robot import DECISION, DOWN, WALLS, Reading, Try, Rz, hand_rot, lean_and_turn, lean_rot, rot, toward, toward_rot, unrot  # noqa: F401 (programs use these)

UP = np.array([0., 0., 1.])


class OutOfTime(Exception):
    pass


class Stop(Exception):
    pass


class BulbGone(Exception):
    """the bulb broke or lies on the floor: nothing left to do"""


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-9)


def frame(points, fingers):
    """a hand rotation from two directions: where the hand points, and the line along which the fingers close"""
    z = unit(points)
    y = unit(np.asarray(fingers, float) - np.dot(fingers, z) * z)
    return np.c_[np.cross(y, z), y, z]


class Hand:
    def __init__(self, y: Try, seconds=30., exact=False, shake=None, each=None):
        """exact: see the truth (only the stand-in person may). shake: a Tremble. each: called after every decision, may raise Stop."""
        self.y, self.exact, self.shake, self.each = y, exact, shake, each
        self.last = y.n + int(seconds / DECISION)
        y.p, y.R = y.w.hand_pos(), y.w.hand_R()                     # start from where the hand really is, not from where it was told to be
        self._p, self._R = y.p.copy(), y.R.copy()                   # what is meant. A trembling hand (shake) is a little beside it

    def look(self) -> Reading:
        return self.y.read(self.exact)

    p = property(lambda s: s._p.copy())
    R = property(lambda s: s._R.copy())

    def act(self, p, R, closed):
        """one decision (0.1 s)"""
        y = self.y
        if y.n >= self.last:
            raise OutOfTime
        if y.w.gone():
            raise BulbGone
        p = np.asarray(p, float).copy()
        if self.shake:
            p = np.clip(p, WALLS[0], WALLS[1])
            y.go(*self.shake.shake(y, p, R), closed, wanted=(p, R))
            self._p, self._R = p, np.asarray(R, float).copy()
        else:
            y.go(p, R, closed)
            self._p, self._R = y.p.copy(), y.R.copy()
        if self.each:
            self.each(y)

    def wait(self, seconds):
        for _ in range(int(round(seconds / DECISION))):
            self.act(self.p, self.R, self.y.closed)

    def open(self, seconds=.5):
        if self.look().gap < .074 or self.y.closed:
            for _ in range(int(round(seconds / DECISION))):
                self.act(self.p, self.R, False)

    def close(self, seconds=.5):
        for _ in range(int(round(seconds / DECISION))):
            self.act(self.p, self.R, True)

    def to(self, p, R=None, speed=.25, spin=.3, near=.0015, close=None):
        """p may be a function of the current reading, for something that moves"""
        R = self.R if R is None else R
        for _ in range(300):
            goal = p(self.look()) if callable(p) else np.asarray(p, float)
            self.act(toward(self.p, goal, speed), toward_rot(self.R, R, spin), self.y.closed if close is None else close)
            if np.linalg.norm(self.p - goal) < near and np.linalg.norm(unrot(R @ self.R.T)) < .02:
                return

    def by(self, dp=(0, 0, 0), lean=(0, 0), turn=0.):
        """one small step: move by dp, lean by (x, y) radians, turn by `turn` radians around the vertical"""
        self.act(self.p + np.asarray(dp, float), rot([-lean[1], lean[0], turn]) @ self.R, self.y.closed)

    def up(self, height=.24, speed=.25):
        if self.p[2] < height:
            self.to(np.r_[self.p[:2], height], speed=speed)

    def turn_to(self, turn, step=.25, tries=40):
        for _ in range(tries):
            now, told = self.look().turn, lean_and_turn(self.R)[1]
            told += 2 * np.pi * np.round((now - told) / (2 * np.pi))         # the joint knows how far it really is turned
            left = turn - told
            if abs(left) < .01 and abs(turn - now) < .1:
                return
            self.act(self.p, Rz(float(np.clip(left, -step, step))) @ self.R, self.y.closed)

    def take(self, turn=0., above=.065, speed=.12):
        r = self.look()
        self.open()
        top = r.grip[2] + above
        if self.p[2] < top:                                     # leave along the hand's own direction first, so the fingers do not push the bulb over
            self.to(self.p - self.R[:, 2] * min(top - self.p[2], .07), speed=.2)
        self.up(top)
        self.turn_to(turn)
        lean = np.clip(self.look().axis[:2], -.6, .6)
        R = hand_rot(lean, turn)
        self.to(lambda r: r.grip + r.axis * above, R, near=.003)
        self.to(lambda r: r.grip, R, speed=speed)
        self.close()

    def carry_upright(self, tip, speed=.15, near=.0008, tries=60):
        """move the held bulb until its metal tip is at `tip`, and lean the hand so that the bulb stands upright.
        At the lamp and the holder it must be exact (`near`), in the open 1 mm per cm of distance is good enough"""
        lost, tip = 0, np.asarray(tip, float)
        r = self.look()
        free = float(np.clip(min(np.linalg.norm(tip - r.lamp), np.linalg.norm(tip - r.holder)) * .1, 0, .006))
        for _ in range(tries):
            r = self.look()
            lost = 0 if r.held else lost + 1
            if lost > 2:
                return False                                    # never chase a bulb that is no longer in the fingers
            fix = np.cross(r.axis, UP)
            err = tip - r.bulb
            if np.linalg.norm(err) < near + free and np.linalg.norm(fix) < .012 + 8 * free:
                return True
            self.act(toward(self.y.p, self.y.p + err, speed, last=.0003), rot(fix * .5) @ self.y.R, True)
        return False

    def reach(self, path) -> float:
        w = self.y.w
        m, k = w.m, w.k
        k.qpos[:] = w.d.qpos
        k.qpos[:7] = w.q_target
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        worst = 0.
        for p, R in path:
            for _ in range(60):
                mj.mj_kinematics(m, k)
                mj.mj_comPos(m, k)
                e = np.r_[p - k.site_xpos[w.tcp], unrot(R @ k.site_xmat[w.tcp].reshape(3, 3).T)]
                if np.abs(e).max() < 1e-3:
                    break
                mj.mj_jacSite(m, k, jp, jr, w.tcp)
                J = np.r_[jp[:, :7], jr[:, :7]]
                Ji = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
                q = k.qpos[:7]
                rest = w.HOME.copy()
                rest[6] = q[6]
                k.qpos[:7] = np.clip(q + np.clip(Ji @ np.clip(e, -.1, .1) + (np.eye(7) - Ji @ J) @ (.05 * (rest - q)), -.1, .1),
                                     m.jnt_range[:7, 0] + .02, m.jnt_range[:7, 1] - .02)
            worst = max(worst, np.abs(e[:3]).max() * 1000, np.degrees(np.abs(e[3:]).max()))
        return float(worst)
