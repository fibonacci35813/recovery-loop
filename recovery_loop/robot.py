"""One try at the job: what the robot is told to do, what it senses, and how far the job is.

One decision lasts 0.1 s. A decision is: where the fingertips should be (x, y, z), how the
hand is turned (a rotation), and whether the fingers are closed.
"""
from __future__ import annotations

import numpy as np

from .world import DT, GRIP_Z, LAMP_TOP, STEPS, World, wrap, yaw_of

SUB = 5                                   # motor commands per decision
DECISION = DT * STEPS * SUB               # seconds per decision: 0.1
DOWN = np.diag([1., -1., -1.])            # the hand pointing straight down
WALLS = np.array([[.25, -.42, .012], [.74, .42, .55]])      # the fingertips are never sent outside this box (metres). Beyond it the arm twists itself and does not come back
TURN_MAX, TURN_MIN = 1.55, -1.75          # from here to there a grip is turned, with the hand pointing down (radians). The joint stops at about +3.8 and -1.9


# ---------------------------------------------------------------- small rotation helpers
def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def rot(v):
    """rotation vector -> rotation matrix"""
    t = float(np.linalg.norm(v))
    if t < 1e-9:
        return np.eye(3)
    x, y, z = np.asarray(v) / t
    Q = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(t) * Q + (1 - np.cos(t)) * Q @ Q


def unrot(R):
    """rotation matrix -> rotation vector (fine for anything below 180 degrees)"""
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    t = np.arccos(c)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w / 2 if t < 1e-6 else w * t / (2 * max(np.sin(t), 1e-9))


def lean_rot(xy):
    """the smallest rotation that takes 'straight up' to the direction (x, y, up)"""
    x, y = float(np.clip(xy[0], -.8, .8)), float(np.clip(xy[1], -.8, .8))
    z = max(1e-6, 1 - x * x - y * y) ** .5
    k = 1 / (1 + z)
    return np.array([[1 - k * x * x, -k * x * y, x], [-k * x * y, 1 - k * y * y, y], [-x, -y, z]])


def hand_rot(lean, turn):
    """hand pointing down, leaned by (x, y), turned around the vertical by `turn`"""
    return lean_rot(lean) @ Rz(turn) @ DOWN


def lean_and_turn(R):
    """the other way round: (lean x, lean y), turn"""
    Q = R @ DOWN.T
    xy = Q[:2, 2].copy()
    return xy, yaw_of(lean_rot(xy).T @ Q)


def toward(a, b, speed, pull=.6, last=.0006):
    """one decision from a towards b: fast when far, slow when close, never faster than `speed` (m/s)"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    n = np.linalg.norm(d)
    return b.copy() if n < 1e-6 else a + d / n * min(n, max(pull * n, min(n, last)), speed * DECISION)


def toward_rot(R, Q, step=.3, pull=.6):
    """one decision from rotation R towards Q, at most `step` radians"""
    v = unrot(Q @ R.T)
    n = np.linalg.norm(v)
    return Q.copy() if n < 1e-4 else rot(v / n * min(n, max(pull * n, .02), step)) @ R


# ---------------------------------------------------------------- what the robot reads
class Reading:
    """What the robot's eyes and sensors say right now. With Sight errors it is slightly wrong, like a real camera."""

    def __init__(self, w: World, exact=False):
        e = np.zeros(8) if exact else w.sight_error
        f = (lambda: 0.) if exact or not w.sight.flicker else (lambda: w._flicker.normal(0, w.sight.flicker, 2))
        self.lamp = np.r_[w.lamp + e[:2] + f(), LAMP_TOP + w.sight.lamp_height]      # where the robot believes the hole is
        self.holder = np.r_[w.holder + e[2:4] + f(), 0.]
        self.bulb = w.bulb_pos() + np.r_[e[4:6] + f(), 0]
        z = w.bulb_R()[:, 2]
        z[:2] += e[6:8] * abs(z[2])
        self.axis = z / np.linalg.norm(z)                            # from the metal tip to the glass
        self.grip = self.bulb + self.axis * GRIP_Z                   # where the fingers should hold
        self.hand, self.hand_R, self.gap = w.hand_pos(), w.hand_R(), w.gap()
        self.wrist = float(w.d.qpos[6])
        self.torque = float(w.torque)
        self.spin = yaw_of(w.bulb_R())                               # the red dot shows how the bulb is turned
        self.light = w.finished()

    @property
    def turn(self) -> float:
        """How far the hand is turned, as in hand_rot(lean, turn). The same hand can be a full turn further, and only the wrist joint knows that"""
        t = lean_and_turn(self.hand_R)[1]
        about = np.pi / 2 - (self.wrist + .7853)
        return float(t + 2 * np.pi * np.round((about - t) / (2 * np.pi)))

    lean = property(lambda s: float(np.arccos(np.clip(s.axis[2], -1, 1))))
    held = property(lambda s: .052 < s.gap < .0625 and np.linalg.norm(s.hand - s.grip) < .022)
    aside = property(lambda s: float(np.linalg.norm(s.bulb[:2] - s.lamp[:2])))        # distance from the lamp's middle
    depth = property(lambda s: float(s.lamp[2] - s.bulb[2]))                          # how deep the tip is in the hole
    askew = property(lambda s: float(np.arccos(np.clip(-s.axis @ s.hand_R[:, 2], -1, 1))))   # bulb against hand


class Try:
    """One try. p, R, closed = the last command given to the hand."""

    def __init__(self, w: World, seed: int | None = None, moment: dict | None = None):
        self.w = w
        if moment is not None:
            w.load(moment["world"])
            self.p, self.R, self.closed = moment["p"].copy(), moment["R"].copy(), bool(moment["closed"])
        else:
            w.reset(seed)
            self.p, self.R, self.closed = w.hand_pos(), DOWN.copy(), False
        self.senses = Senses(self)
        self.n = 0                       # decisions taken
        self.best, self.best_at = self.progress(), 0
        self.log = None                  # a Recording, when somebody is recording

    def moment(self) -> dict:
        return dict(world=self.w.save(), p=self.p.copy(), R=self.R.copy(), closed=self.closed)

    def go(self, p, R, closed, wanted=None):
        """Carry out one decision. wanted: what was meant (p, R), if the hand trembled. Recordings keep what was meant."""
        p = np.clip(np.asarray(p, float), WALLS[0], WALLS[1])
        R = np.asarray(R, float)
        p0, R0 = self.p, self.R
        v = unrot(R @ R0.T)
        if self.log is not None:
            self.log.add(self, *(wanted or (p, R)), closed)
        self.closed = bool(closed)
        for i in range(1, SUB + 1):
            self.w.command(p0 + (p - p0) * i / SUB, rot(v * i / SUB) @ R0, self.closed)
            self.senses.tick()
        self.p, self.R = p, R.copy()
        self.n += 1
        now = self.progress()
        if now > self.best + .02:
            self.best, self.best_at = now, self.n

    def read(self, exact=False) -> Reading:
        return Reading(self.w, exact)

    def sense(self) -> np.ndarray:
        return self.senses.numbers()

    def progress(self) -> float:
        """how far the job is: 0 nothing, 1 holding the bulb, 2 above the lamp, 3 in the hole, then the turns screwed in (5.5 = done)"""
        w = self.w
        if w.thread == "straight":
            return 3.1 + max(0., w.turned)
        if w.thread == "crooked":
            return 2.
        aside = np.linalg.norm(w.bulb_pos()[:2] - w.lamp)
        if aside < .003 and w.depth() > .006 and w.lean() < np.deg2rad(3):
            return 3.
        return 1 + max(0., 1 - aside / .3) if w.held() else 0.

    done = property(lambda s: bool(s.w.finished()))
    idle = property(lambda s: s.n - s.best_at)          # decisions since the last progress


class Senses:
    """Everything a robot model is told, as plain numbers. It is NOT told whether the bulb is jammed or where the thread starts."""
    NAMES = (["hand from lamp x", "hand from lamp y", "hand from lamp z", "hand from grip x", "hand from grip y", "hand from grip z"]
             + ["bulb from lamp x", "bulb from lamp y", "bulb from lamp z", "bulb from lamp x fine", "bulb from lamp y fine", "bulb from lamp z fine"]
             + ["hand from grip x fine", "hand from grip y fine", "hand from grip z fine", "bulb axis x", "bulb axis y", "bulb axis z"]
             + ["hand points x", "hand points y", "hand points z", "fingers along x", "fingers along y", "fingers along z", "wrist angle"]
             + ["hand behind command x", "hand behind command y", "hand behind command z", "finger gap", "fingers told to close"]
             + ["bulb turned in 0.5 s", "hand turned in 0.5 s", "bulb rose in 0.5 s", "hand rose in 0.5 s", "wrist torque"]
             + ["holder from hand x", "holder from hand y", "bulb from holder x", "bulb from holder y", "bulb height"])
    N = len(NAMES)

    def __init__(self, y: Try):
        self.y, self.past = y, []
        self.bulb_yaw, self.bulb_turn = yaw_of(y.w.bulb_R()), 0.
        self.ticks, self._when, self._last = 0, None, None

    def tick(self):
        self.ticks += 1
        a = yaw_of(self.y.w.bulb_R())
        self.bulb_turn += wrap(a - self.bulb_yaw)
        self.bulb_yaw = a

    def numbers(self) -> np.ndarray:
        when = (self.ticks, *self.y.p, self.y.closed)
        if when != self._when:                                      # asked twice in the same moment (by a model and by a recording): the same answer
            self._when, self._last = when, self._read()
        return self._last.copy()

    def _read(self) -> np.ndarray:
        y, r = self.y, self.y.read()
        self.past = (self.past + [np.array([self.bulb_turn, -r.wrist, r.bulb[2] * 100, r.hand[2] * 100])])[-6:]
        change = self.past[-1] - self.past[0]
        a, b, c = y.p - r.lamp, y.p - r.grip, r.bulb - r.lamp
        h = r.hand_R
        return np.r_[a * 10, b * 20, c * 20, np.clip(c * 200, -4, 4), np.clip(b * 200, -4, 4), r.axis * [8, 8, 2],
                     h[:, 2] * [3, 3, 1], h[:, 1] * 2, r.wrist + .7853, (y.p - r.hand) * 200, (r.gap - .055) * 60, float(y.closed),
                     change, r.torque / 2, (r.holder - y.p)[:2] * 10, np.clip((r.bulb - r.holder)[:2] * 40, -4, 4), r.bulb[2] * 10].astype(np.float32)
