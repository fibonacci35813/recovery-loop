"""The monitor watches the robot and answers four questions:

    need()       what must the scene look like when the job is done?
    done()       is the job done?
    trouble()    must somebody step in now? Is the scene still in order? Which way out fits?
    restored()   is the scene workable again after a way out?

This file holds the version with RULES. It uses only what a robot can see or feel (Reading), never the
hidden truth, for example not "the thread is jammed". A version that asks a vision-language model
with camera pictures is in eyes.py and answers the same four questions.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .robot import DECISION, Try, wrap
from .world import CATCH_DEPTH, PITCH

UNKNOWN = "Bring the scene back in order."          # said when something is wrong and no known way out fits


class View:
    """The current reading plus a short memory: for how long nothing has moved on, for how long the bulb has not been held, and so on."""

    def __init__(self, y: Try):
        self.start(y)

    def start(self, y: Try):
        self.t, self.best, self.best_t, self.held_t, self.fallen_t, self.askew_t = 0., -1., 0., 0., None, None
        self.turns = []
        self.now = None
        self.update(y)
        return self

    def update(self, y: Try):
        r, self.y = y.read(), y
        self.now = r
        self.t += DECISION
        self.closed = y.closed
        stage = self.stage()
        if stage > self.best + .03:
            self.best, self.best_t = stage, self.t
        if r.held:
            self.held_t = self.t
        self.fallen_t = (self.fallen_t or self.t) if self.fallen else None
        self.askew_t = (self.askew_t or self.t) if r.held and r.askew > np.deg2rad(12) else None
        self.turns = (self.turns + [(r.spin, r.wrist)])[-25:]
        return self

    def stage(self) -> float:
        """How far the job looks: 0 nothing, 1 holding, 2 above the lamp, 3 in the hole, then the turns, counted by how far the bulb has sunk."""
        r = self.now
        if r.aside < .005 and r.depth > .0055 and r.lean < np.deg2rad(4):
            return 3 + max(0., r.depth - CATCH_DEPTH) / PITCH
        return 1 + max(0., 1 - r.aside / .3) if r.held else 0.

    # ---- what can be seen ----
    fallen = property(lambda s: not s.now.held and s.now.lean > np.deg2rad(35) and s.now.bulb[2] < .06)
    off_the_table = property(lambda s: s.now.bulb[2] < -.03)                     # falling to the floor, or lying there. Nobody can help any more
    in_lamp = property(lambda s: s.now.aside < .012 and s.now.depth > -.004)
    in_holder = property(lambda s: np.linalg.norm(s.now.bulb[:2] - s.now.holder[:2]) < .012 and s.now.bulb[2] < .012 and s.now.lean < np.deg2rad(20))
    idle = property(lambda s: s.t - s.best_t)                                    # seconds without progress
    unheld = property(lambda s: s.t - s.held_t)                                  # seconds since the bulb was last held

    def fallen_for(self): return self.t - self.fallen_t if self.fallen_t else 0.
    def askew_for(self): return self.t - self.askew_t if self.askew_t else 0.

    def slips(self) -> bool:
        """in the last 2.5 seconds the hand turned by more than 40 degrees and the held bulb did not follow"""
        if len(self.turns) < 20 or not self.now.held:
            return False
        bulb = sum(wrap(b[0] - a[0]) for a, b in zip(self.turns, self.turns[1:]))
        hand = -(self.turns[-1][1] - self.turns[0][1])
        return abs(hand) > np.deg2rad(40) and abs(bulb) < .35 * abs(hand)


@dataclass
class Verdict:
    step_in: bool
    intact: bool = True             # nothing is out of place, the robot just does not get on
    instruction: str = ""
    reason: str = ""


class Rules:
    """The monitor with rules. `plan` says for every kind of trouble which ways out are known, the best one first."""
    # Measured on 40 normal jobs: longest time without holding the bulb 7.6 s, longest time without progress 7.6 s
    LOST = 8.5                      # seconds without holding the bulb
    IDLE = 9.0                      # seconds without progress at the lamp
    STALL = 14.0                    # seconds without progress anywhere

    def __init__(self, plan=None):
        from .skills import library
        self.plan = plan or {}
        self.finished = {z: s.finished for z, s in library().items() if s.finished}

    def need(self) -> str:
        return "The bulb sits straight in the lamp, screwed in all the way, and it is lit."

    def done(self, v: View) -> bool:
        return bool(v.now.light)

    def trouble(self, v: View, tried=None) -> Verdict:
        """tried: for every kind of trouble the ways out that were already used in this job. The next time another one gets its turn"""
        if v.off_the_table:
            return Verdict(False)
        why = self._wrong(v)
        if why is None:
            return Verdict(True, True, "", "no progress, nothing out of place") if v.idle > self.STALL else Verdict(False)
        ways = self.plan.get(why, [])
        left = [w for w in ways if w not in (tried or {}).get(why, ())] or ways
        return Verdict(True, False, left[0] if left else UNKNOWN, why)

    def _wrong(self, v: View):
        r = v.now
        if v.fallen_for() > .7:
            return "the bulb has fallen over"
        if v.askew_for() > 1.5:
            return "the bulb hangs askew in the fingers"
        if v.in_lamp and r.lean > np.deg2rad(3.5) and (v.slips() or v.idle > 6):
            return "the bulb sits crooked in the lamp and does not turn"
        if v.unheld > self.LOST:
            return "the robot has lost the bulb"
        if r.aside < .005 and r.depth > CATCH_DEPTH + .001 and v.idle > self.IDLE:
            return "the bulb is half screwed in and does not turn further"
        if r.held and r.aside < .03 and r.depth > -.02 and v.idle > self.IDLE:
            return "the bulb is at the lamp but does not go in"
        return None

    def restored(self, v: View, instruction: str = "") -> bool:
        """the scene is workable, and what this way out was meant to do is done"""
        done = self.finished.get(instruction)
        return workable(v) and (done is None or bool(done(v.now)))


TROUBLE = ["the bulb has fallen over", "the bulb hangs askew in the fingers", "the bulb sits crooked in the lamp and does not turn",
           "the robot has lost the bulb", "the bulb is half screwed in and does not turn further", "the bulb is at the lamp but does not go in"]


def workable(v: View) -> bool:
    """Can the job go on from here? The bulb need not be back at its first place. Any place that is normal during the job is fine."""
    r = v.now
    if r.light:
        return True
    if not r.held:                                          # the bulb stands by itself and the hand is open and not in its way
        clear = r.gap > .07 and (r.hand[2] > r.grip[2] + .03 or np.linalg.norm(r.hand - r.grip) > .06)
        return bool(v.in_holder and r.lean < np.deg2rad(8) and clear)
    if r.askew > np.deg2rad(6) or r.lean > np.deg2rad(4):
        return False
    if v.in_lamp and r.depth > .004:                        # in the hole, straight
        return True
    return bool(r.bulb[2] > r.lamp[2] + .004 and (r.aside < .006 or r.hand[2] > .20))
