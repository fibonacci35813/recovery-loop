"""Recordings: what was sensed, where the hand was, what was decided, what it was worth, and the full pose of the scene.

Because the pose of everything is kept, pictures can be drawn later from any camera.
Every recording also carries its history (where it comes from):

    source       "twin job", "twin way out", "success", "expand", "recover", "auto", "homework", "practice", "failed" or "broken"
    instruction  the sentence the robot was given
    by           who was moving the hand: "person", "program" or "model"
    worked       was the goal reached?
    broken       only if the bulb broke: what it hit, how hard, how strong this bulb was, and how it was moving (for the pictures of the pieces)
"""
from __future__ import annotations

import json

import numpy as np

from .reward import rewards
from .robot import DECISION, Try, unrot

ARRAYS = ["sense", "p", "R", "closed", "want_p", "want_R", "want_closed", "pose", "places", "light", "hit", "broken", "reward"]
AFTER = 12              # decisions that are still recorded after the bulb broke, so that the pictures show the pieces. Nobody learns from them


class Recording:
    def __init__(self, **about):
        self.about = about
        self.rows = {k: [] for k in ARRAYS}

    def add(self, y: Try, p, R, closed):
        w, a = y.w, self.rows
        a["sense"].append(y.sense())
        a["p"].append(y.p.copy())
        a["R"].append(y.R.copy())
        a["closed"].append(float(y.closed))
        a["want_p"].append(np.array(p, float))
        a["want_R"].append(np.array(R, float))
        a["want_closed"].append(float(closed))
        a["pose"].append(w.d.qpos.copy())
        a["places"].append(np.r_[w.lamp, w.holder, w.physics.lamp_height])
        a["light"].append(float(w.finished()))
        a["hit"].append(w.force if a["hit"] else 0.)                # the hardest hit on the glass since the last decision, in newtons
        a["broken"].append(float(w.broken is not None))
        w.force = 0.

    def close(self, y: Try, worked=None, **about) -> "Recording":
        """add the last moment (nothing is decided in it any more) and turn the lists into arrays. worked: was the goal reached? If not given: is the lamp on?"""
        w = y.w
        if w.broken is not None:
            self.about["broken"] = dict(w.broken, decision=len(self.rows["p"]), since=round(w.time - w.broken["time"], 3))
            y.log = self
            for _ in range(AFTER):
                y.go(y.p, y.R, y.closed)                            # the hand stays where it is
            y.log = None
        self.add(y, y.p, y.R, y.closed)
        worked = bool(w.finished() if worked is None else worked)
        lost = w.gone() and w.broken is None
        self.rows["reward"] = np.r_[rewards(self.rows["broken"], self.rows["hit"], DECISION, worked, lost, w.physics.bulb), 0.]
        for k, v in self.rows.items():
            setattr(self, k, np.asarray(v, np.float32))
        self.rows = None
        self.about.update(about, worked=worked, decisions=len(self.p) - 1, seconds=round((len(self.p) - 1) * DECISION, 1))
        return self

    def __len__(self):
        return len(self.p) - 1 if self.rows is None else len(self.rows["p"])

    @property
    def alive(self) -> int:
        """decisions until the bulb broke. All of them, if it did not"""
        b = np.nonzero(self.broken > .5)[0]
        return int(b[0]) if len(b) else len(self)


def minutes(recs) -> float:
    return sum(len(r) for r in recs) * DECISION / 60


def save(path, recs):
    """many recordings in one file"""
    data = {k: np.concatenate([getattr(r, k) for r in recs]) for k in ARRAYS}
    np.savez_compressed(path, **data, length=np.array([len(r.p) for r in recs]), about=json.dumps([r.about for r in recs], default=float))


def load(path) -> list[Recording]:
    z = np.load(path, allow_pickle=False)
    ends = np.cumsum(z["length"])
    data = {k: z[k] if k in z else np.zeros(ends[-1], np.float32) for k in ARRAYS}       # older files know nothing about glass and rewards
    out = []
    for a, b, about in zip(np.r_[0, ends[:-1]], ends, json.loads(str(z["about"]))):
        r = Recording(**about)
        r.rows = None
        for k in ARRAYS:
            setattr(r, k, data[k][a:b])
        out.append(r)
    return out


def early(r: Recording, turn=np.deg2rad(5), most=6):
    """When to close or open the fingers, as it should be learned. A program arrives, stops, and then closes the fingers. In the
    last moments before that everything looks the same, but the decision is still "open", so a model that looks only at the
    present learns to never close them. So the change is moved forward, to where the hand was already within 5 mm (closing) or
    1.5 mm (letting go, which has to be more exact) and 5 degrees."""
    c = r.want_closed.copy()
    for t in np.nonzero(np.diff(c))[0] + 1:
        near = .005 if c[t] > .5 else .0015
        for k in range(t - 1, max(-1, t - 1 - most), -1):
            if np.linalg.norm(r.p[k] - r.p[t]) > near or np.linalg.norm(unrot(r.R[k].astype(float) @ r.R[t].T)) > turn or c[k] == c[t]:
                break
            c[k] = c[t]
    return c


def lively(r: Recording, step=.0015, turn=np.deg2rad(1.5), fingers=.0008, soon=5) -> np.ndarray:
    """The decisions in which something happens: within the next half second the hand goes somewhere, or the fingers are moving.
    The others are pauses. A program stops at the end of every move until it is exact. Nothing in the scene says how long that
    should last, and a model that learns to wait waits for ever. So of every pause only the last half second is used for learning.
    (Cutting that as well was tried. It did not help.)"""
    n = len(r)
    at = np.minimum(np.arange(n)[:, None] + np.arange(1, soon + 1)[None], n)
    dp = np.linalg.norm(r.want_p[at] - r.want_p[:n, None], axis=2).max(1)
    trace = np.einsum("nkij,nij->nk", r.want_R[at], r.want_R[:n])
    dr = np.arccos(np.clip((trace - 1) / 2, -1, 1)).max(1)
    gap = r.pose[:, 7] + r.pose[:, 8]
    switch = np.r_[False, np.diff(r.want_closed[:n]) != 0]
    switch[1:] |= switch[:-1].copy()
    return np.nonzero((dp > step) | (dr > turn) | (np.abs(np.diff(gap[:n + 1])) > fingers) | switch)[0]


def targets(r: Recording, ahead: int):
    """for every decision: where the hand should be after the next 1, 2, ... `ahead` decisions in which something happens, seen from where it is now"""
    n = len(r)
    alive = np.r_[lively(r), n]
    at = alive[np.minimum(np.searchsorted(alive, np.arange(n))[:, None] + np.arange(ahead)[None], len(alive) - 1)]
    dp = r.want_p[at] - r.p[:n, None]
    Rt = np.transpose(r.R[:n], (0, 2, 1))
    dR = np.einsum("nhij,njk->nhik", r.want_R[at], Rt)
    dv = np.array([[unrot(q) for q in row] for row in dR]) if n else np.zeros((0, ahead, 3))
    return np.concatenate([dp, dv, early(r)[at][..., None]], 2)
