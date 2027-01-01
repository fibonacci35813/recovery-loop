"""Step 1 of the loop: make the copy behave like the robot.

The person moves the robot through three short tests, one for every thing we do not know. The same commands are then played
in the copy, and its physics is changed until both move alike. Only things a real robot can measure are used: the joint
angles of the arm, the torque of the wrist, and what the camera sees (with its errors).

    wave     move the empty hand, fast and then very slowly up and down
                                              -> how stiff the arm is, how late it reacts, how much its joints rub
    press    press the bulb on the lamp's rim  -> how high the lamp really stands
    pull     bulb fully in, pull the hand up   -> how well the fingers grip: the better the grip, the further the hand hangs
             behind its command before the fingers slip. The same movement is done with open fingers, and only the
             difference counts: that removes the resistance of the arm itself
"""
from __future__ import annotations

import json
from dataclasses import asdict, replace

import numpy as np

from .person import Person
from .robot import DOWN, Reading, Rz, Try, hand_rot, rot, toward, unrot
from .twin import robot_world, twin
from .world import GRIP_Z, LAMP_TOP, TURNS, Physics, World


class Test:
    """a short piece of robot time: the commands, and what was measured after each of them"""

    def __init__(self, name, y: Try):
        self.name, self.y = name, y
        r = y.read()
        self.start = dict(arm=y.w.d.qpos[:9].copy(), p=y.p.copy(), R=y.R.copy(), closed=y.closed, lamp=r.lamp[:2].copy(), holder=r.holder[:2].copy(),
                          bulb=r.bulb.copy(), axis=r.axis.copy(), spin=r.spin, held=r.held)
        self.commands, self.seen = [], []

    def go(self, p, R, closed):
        self.y.go(p, R, closed)
        self.commands.append((np.array(p, float), np.array(R, float), bool(closed)))
        self.seen.append(measure(self.y.read(), self.y))


def measure(r: Reading, y: Try):
    return dict(hand=r.hand, hand_R=r.hand_R, tip=r.bulb[2], behind=y.p[2] - r.hand[2])


def wave(seed=900) -> Test:
    y = Try(robot_world(), seed)
    for _ in range(10):
        y.go(toward(y.p, [.48, 0, .30], .25), DOWN, False)
    t, r = Test("wave", y), np.random.default_rng(seed)
    for k in range(8):
        goal, R = np.array([.48, 0, .30]) + r.uniform(-.09, .09, 3), hand_rot(r.uniform(-.25, .25, 2), r.uniform(-1, 1))
        for _ in range(6):
            v = unrot(R @ y.R.T)
            t.go(toward(y.p, goal, .45), rot(v * min(1, .35 / max(np.linalg.norm(v), 1e-9))) @ y.R, False)
    for k in range(40):
        t.go(y.p + [0, 0, .0006 if k // 10 % 2 else -.0006], y.R, False)
    return t


def press(seed=901) -> Test:
    y = Try(robot_world(), seed)
    who = Person(y)
    while not (y.w.held() and y.p[2] > .2 and np.linalg.norm(y.w.bulb_pos()[:2] - y.w.lamp) < .02):
        y.go(*who.next())
    w = y.w
    out = w.lamp - np.array([.5, .0])
    beside = np.r_[w.lamp + .013 * out / np.linalg.norm(out), LAMP_TOP + GRIP_Z + .020]
    for _ in range(12):
        y.go(toward(y.p, beside, .15), hand_rot((0, 0), 1.2), True)
    t = Test("press", y)
    for _ in range(26):
        t.go(y.p - [0, 0, .0012], y.R, True)
    return t


def pull(seed=902) -> Test:
    y = Try(robot_world(), seed)
    who = Person(y)
    while not y.done:
        y.go(*who.next())
    for _ in range(4):
        y.go(y.p, y.R, False)
    who = Person(y)
    for _ in range(60):                                      # a fresh grip with the wrist at its start
        y.go(*who._decide_grip())
        if y.w.held():
            break
    at, R = y.p.copy(), y.R.copy()

    def once(name, closed):
        """come down to the same place, wait, close the fingers or not, then go up slowly"""
        for _ in range(4):
            y.go(y.p, R, False)
        for h in np.linspace(.008, 0, 9):
            y.go(at + [0, 0, h], R, False)
        for _ in range(5):
            y.go(at, R, closed)
        t = Test(name, y)
        for _ in range(20):
            t.go(y.p + [0, 0, .0005], R, closed)
        return t

    air = once("open", False)
    t = once("pull", True)
    t.air = air
    return t


def replay(t: Test, physics: Physics, w: World | None = None):
    """play the same commands in the copy and measure the same things"""
    w = w or twin(physics)
    w.sight = replace(w.sight, place=0., lean=0., flicker=0.)
    w.set_physics(physics)
    s = t.start
    w.reset(0)
    w.lamp, w.holder = s["lamp"].copy(), s["holder"].copy()
    w._place_furniture()
    w.d.qpos[:9], w.q_target = s["arm"], s["arm"][:7].copy()
    w.d.ctrl[:7], w.d.ctrl[7] = w.q_target, 0 if s["closed"] else 255
    if t.name in ("pull", "open"):
        w.set_screwed_in(TURNS, s["spin"])
    elif s["held"]:
        R = frame_from(s["axis"]) @ Rz(s["spin"])
        w.set_bulb(s["bulb"], R)
    y = Try.__new__(Try)
    y.__init__(w, moment=dict(world=w.save(), p=s["p"], R=s["R"], closed=s["closed"]))
    for _ in range(3):
        y.go(y.p, y.R, y.closed)
    out = []
    for c in t.commands:
        y.go(*c)
        out.append(measure(y.read(True), y))
    return out


def frame_from(axis):
    v = np.cross([0, 0, 1.], axis)
    n = np.linalg.norm(v)
    return np.eye(3) if n < 1e-9 else rot(v / n * np.arctan2(n, axis[2]))


def hang(on_bulb, in_air):
    """How much the hand falls behind its command (in mm) from the start of the pull until the fingers slip, compared with open fingers.
    Only the change counts: closing the fingers already pushes the hand a little."""
    d = [1000 * (a["behind"] - b["behind"]) for a, b in zip(on_bulb, in_air)]
    return float(np.mean(d[10:]) - d[0])


def off_pull(t, physics):
    return abs(hang(replay(t, physics), replay(t.air, physics)) - hang(t.seen, t.air.seen))


def off(a, b, what):
    """how far two runs are apart: hand in mm (one degree counts as one mm), bulb tip in mm"""
    if what == "hand":                                        # the slow part counts as much as the fast part, its errors are only smaller
        e = np.array([1000 * np.linalg.norm(x["hand"] - y["hand"]) for x, y in zip(a, b)])
        slow = float(np.mean(e[-40:])) * 5 if len(e) > 60 else 0.
        return slow + float(np.mean([1000 * np.linalg.norm(x["hand"] - y["hand"]) + np.degrees(np.linalg.norm(unrot(x["hand_R"] @ y["hand_R"].T))) for x, y in zip(a, b)]))
    return float(np.mean([abs(x["tip"] - y["tip"]) * 1000 for x, y in zip(a, b)]))


def search(f, lo, hi, n=9, rounds=3):
    """the best number between lo and hi: look at n values, then closer around the best one"""
    for _ in range(rounds):
        x = np.linspace(lo, hi, n)
        e = [f(v) for v in x]
        i = int(np.argmin(e))
        lo, hi = x[max(i - 1, 0)], x[min(i + 1, n - 1)]
    return float(x[i]), float(e[i])


def fit(log=print, tests=None):
    """Returns the fitted physics and a report. bulb_mass is not fitted: it cannot be seen in movements, so it is weighed."""
    T = tests or [wave(), press(), pull()]
    wv, pr, tw = T
    p = Physics(bulb_mass=.075)                               # kitchen scale
    before = dict(wave=off(replay(wv, Physics()), wv.seen, "hand"), press=off(replay(pr, Physics()), pr.seen, "tip"), pull=off_pull(tw, Physics()))
    best = None
    for delay in (0., .02, .04, .06, .08):
        k, rub, e = .8, 0., None
        for _ in range(3):                                    # stiffness and friction in turns
            k, e = search(lambda v: off(replay(wv, replace(p, arm_stiffness=v, delay=delay, joint_friction=rub)), wv.seen, "hand"), .3, 1.5, 7, 3)
            rub, e = search(lambda v: off(replay(wv, replace(p, arm_stiffness=k, delay=delay, joint_friction=v)), wv.seen, "hand"), 0., .8, 7, 3)
        log(f"wave: delay {1000 * delay:.0f} ms -> stiffness {k:.2f}, joint friction {rub:.2f}, still off by {e:.2f}")
        if best is None or e < best[3]:
            best = (k, delay, rub, e)
    p = replace(p, arm_stiffness=round(best[0], 3), delay=best[1], joint_friction=round(best[2], 3))
    h, e = search(lambda v: off(replay(pr, replace(p, lamp_height=v)), pr.seen, "tip"), -.006, .010, 9, 3)
    p = replace(p, lamp_height=round(h, 5))
    log(f"press: the lamp stands {1000 * h:+.1f} mm, still off by {e:.2f} mm")
    g, e = search(lambda v: off_pull(tw, replace(p, finger_grip=v)), .15, 1.3, 9, 3)
    p = replace(p, finger_grip=round(g, 3))
    log(f"pull: finger grip {g:.2f}, still off by {e:.2f}")
    after = dict(wave=off(replay(wv, p), wv.seen, "hand"), press=off(replay(pr, p), pr.seen, "tip"), pull=off_pull(tw, p))
    report = dict(physics=asdict(p), before=before, after=after, units=dict(wave="mm + degrees of the hand, slow part five times", press="mm of the bulb's tip", pull="mm the hand hangs behind"))
    log(f"mean error before -> after:  " + ",  ".join(f"{k} {before[k]:.2f} -> {after[k]:.2f}" for k in before))
    return p, report


def save(p, report, path):
    with open(path, "w") as f:
        json.dump(report, f, indent=1, default=float)


def load(path) -> Physics:
    with open(path) as f:
        return Physics(**json.load(f)["physics"])
