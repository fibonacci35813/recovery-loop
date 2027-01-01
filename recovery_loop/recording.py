"""Recordings: what was sensed, where the hand was, what was decided, and the full pose of the scene.

Because the pose of everything is kept, pictures can be drawn later from any camera.
Every recording also carries its history (where it comes from), as in the Recova paper:

    source       "twin job", "twin way out", "success", "expand", "recover", "auto" or "failed"
    instruction  the sentence the robot was given
    by           who was moving the hand: "person", "program" or "model"
"""
from __future__ import annotations

import json

import numpy as np

from .robot import DECISION, Try, unrot

ARRAYS = ["sense", "p", "R", "closed", "want_p", "want_R", "want_closed", "pose", "places", "light"]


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

    def close(self, y: Try, **about) -> "Recording":
        """add the last moment (nothing is decided in it any more) and turn the lists into arrays"""
        self.add(y, y.p, y.R, y.closed)
        for k, v in self.rows.items():
            setattr(self, k, np.asarray(v, np.float32))
        self.rows = None
        self.about.update(about, decisions=len(self.p) - 1, seconds=round((len(self.p) - 1) * DECISION, 1))
        return self

    def __len__(self):
        return len(self.p) - 1 if self.rows is None else len(self.rows["p"])


def minutes(recs) -> float:
    return sum(len(r) for r in recs) * DECISION / 60


def save(path, recs):
    """many recordings in one file"""
    data = {k: np.concatenate([getattr(r, k) for r in recs]) for k in ARRAYS}
    np.savez_compressed(path, **data, length=np.array([len(r.p) for r in recs]), about=json.dumps([r.about for r in recs], default=float))


def load(path) -> list[Recording]:
    z = np.load(path, allow_pickle=False)
    ends = np.cumsum(z["length"])
    data = {k: z[k] for k in ARRAYS}
    out = []
    for a, b, about in zip(np.r_[0, ends[:-1]], ends, json.loads(str(z["about"]))):
        r = Recording(**about)
        r.rows = None
        for k in ARRAYS:
            setattr(r, k, data[k][a:b])
        out.append(r)
    return out


def targets(r: Recording, ahead: int):
    """for every decision: where the hand should be 1, 2, ... `ahead` decisions later, seen from where it is now"""
    n = len(r)
    at = np.minimum(np.arange(n)[:, None] + np.arange(ahead)[None], n)
    dp = r.want_p[at] - r.p[:n, None]
    Rt = np.transpose(r.R[:n], (0, 2, 1))
    dR = np.einsum("nhij,njk->nhik", r.want_R[at], Rt)
    dv = np.array([[unrot(q) for q in row] for row in dR]) if n else np.zeros((0, ahead, 3))
    return np.concatenate([dp, dv, r.want_closed[at][..., None]], 2)
