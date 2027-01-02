"""The pieces of a broken bulb. Only needed for pictures: for the robot the story is over when the glass breaks (world.py).

The shell is cut into about 45 pieces, small ones where it was hit, large ones on the other side. Every piece is a body of its own:
half a millimetre thick, 2.5 grams per cubic centimetre. It leaves with the speed the bulb had at that moment, plus a little push
outwards, and from then on MuJoCo lets it fall, bounce, slide and lie on the other pieces. The metal cap keeps its glass stem and a
jagged collar, like a real broken bulb.

Our guesses: the number of pieces, the push outwards (0.1 to 0.6 m/s), and how well glass bounces (it comes back with about 40 % of its speed).
"""
from __future__ import annotations

import mujoco as mj
import numpy as np

from .world import BENCH, CAP_R, FLOOR, HOLE_R, LAMP_TOP, SHELL, _ring, envelope

THICK, DENSITY = .0005, 2500.           # metres, kilograms per cubic metre
COLLAR = .0330                          # glass below this height stays on the cap
DT = .00025
EVERY = 80                              # steps between two stored moments: 1/50 s


def _normal(x):
    """straight out of the shell at point x (bulb frame)"""
    r = np.hypot(x[0], x[1])
    if x[2] > .0745:
        n = x - np.array([0, 0, .075])
    else:
        i = int(np.clip(np.searchsorted(SHELL[:, 0], x[2]) - 1, 0, len(SHELL) - 2))
        dz, dr = SHELL[i + 1] - SHELL[i]
        n = np.array([x[0] / max(r, 1e-9) * dz, x[1] / max(r, 1e-9) * dz, -dr])
    return n / max(np.linalg.norm(n), 1e-9)


def _cut(polygon, s, others):
    """the part of a flat polygon that is closer to point s than to any of the others"""
    for o in others:
        n, m = s - o, (s + o) / 2
        d = [(p - m) @ n for p in polygon]
        out = []
        for i, p in enumerate(polygon):
            j = i - 1
            if (d[i] >= 0) != (d[j] >= 0):
                out.append(polygon[j] + (p - polygon[j]) * d[j] / (d[j] - d[i]))
            if d[i] >= 0:
                out.append(p)
        polygon = out
        if len(polygon) < 3:
            return []
    return polygon


def pieces(place, r: np.random.Generator, n=45):
    """Cut the shell. place: where it was hit, in the bulb's own frame. Returns [(points, triangles, belongs to the cap?)], closed thin solids"""
    V, F = envelope(48)
    T = V[F]
    area = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2
    hit = V[np.argmin(np.linalg.norm(V - np.asarray(place, float), axis=1))]
    S = [np.array([.0145 * np.cos(a), .0145 * np.sin(a), z]) for a, z in zip(np.arange(9) / 9 * 2 * np.pi + r.uniform(-.25, .25, 9), r.uniform(.026, .0325, 9))]      # the collar
    while len(S) < n + 9:                                           # the middles of the pieces: crowded near the hit
        t = T[r.choice(len(T), p=area / area.sum())]
        a, b = sorted(r.random(2))
        x = t[0] * a + t[1] * (b - a) + t[2] * (1 - b)
        d = np.linalg.norm(x - hit)
        if r.random() < (.004 / (.004 + d)) ** 1.8 + .01 and all(np.linalg.norm(x - s) > .0016 + .11 * d for s in S):
            S.append(x)
        elif len(S) > 30 and r.random() < .0015:                     # no more room
            break
    S = np.array(S)
    corner = np.argsort(np.linalg.norm(V[:, None] - S[None], axis=2), axis=1)
    out = [[] for _ in S]
    for f in F:
        near = np.unique(corner[f, :6])
        for i in np.unique(corner[f, :2]):
            p = _cut(list(V[f]), S[i], [S[j] for j in near if j != i])
            if p:
                out[i].append(p)
    done = []
    for s, polygons in zip(S, out):
        index, P, tri = {}, [], []
        for p in polygons:
            k = []
            for x in p:
                key = tuple(np.round(x * 2e5).astype(int))          # points closer than 0.005 mm are one point
                if key not in index:
                    index[key] = len(P)
                    P.append(x)
                k.append(index[key])
            tri += [(k[0], k[i], k[i + 1]) for i in range(1, len(k) - 1) if len({k[0], k[i], k[i + 1]}) == 3]
        if len(tri) < 1:
            continue
        P, tri = np.array(P), np.array(tri)
        inside = P - THICK * np.array([_normal(x) for x in P])
        m = len(P)
        edges = {}
        for t in tri:
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                edges[a, b] = edges.get((a, b), 0) + 1
        rim = [(a, b) for a, b in edges if (b, a) not in edges]
        walls = [q for a, b in rim for q in ((b, a, a + m), (b, a + m, b + m))]
        done.append((np.r_[P, inside], np.r_[tri, tri[:, ::-1] + m, np.array(walls).reshape(-1, 3)], bool(s[2] < COLLAR)))
    return done


def _area(P, F):
    n = len(F)
    T = P[F[:n]]
    return np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1).sum() / 2


class Shards:
    """everything after the break. broken: what world.py wrote down. places: lamp x, y, holder x, y, height of the lamp"""

    def __init__(self, broken: dict, places, seed=0, n=45):
        r = np.random.default_rng([seed, 5])
        q, v = np.array(broken["pose"], float), np.array(broken["velocity"], float)
        R = np.zeros(9)
        mj.mju_quat2Mat(R, q[3:])
        R = R.reshape(3, 3)
        turn = R @ v[3:]                                            # MuJoCo keeps the spin of a free body in its own frame
        self.parts = [(P, F) for P, F, cap in pieces(broken["place"], r, n) if not cap]
        self.collar = [(P, F) for P, F, cap in pieces(broken["place"], np.random.default_rng([seed, 5]), n) if cap]
        s, G = mj.MjSpec(), mj.mjtGeom
        s.option.timestep, s.option.cone = DT, mj.mjtCone.mjCONE_ELLIPTIC
        many = getattr(mj.mjtEnableBit, "mjENBL_MULTICCD", None)    # flat pieces should lie on more than one point. Newer versions always do that
        if many is not None:
            s.option.enableflags |= many
        s.option.integrator = mj.mjtIntegrator.mjINT_IMPLICIT       # small pieces spin fast
        s.option.density, s.option.viscosity = 1.2, 1.8e-5          # air
        w = s.worldbody
        glass = dict(friction=[.30, .0002, .00002], condim=4, solref=[.0010, .28], solimp=[.9, .98, .0003, .5, 2])
        x0, x1, y1 = BENCH
        w.add_geom(type=G.mjGEOM_BOX, size=[(x1 - x0) / 2, y1, .02], pos=[(x0 + x1) / 2, 0, -.02], **glass)
        w.add_geom(type=G.mjGEOM_PLANE, size=[3, 3, .1], pos=[0, 0, FLOOR], **glass)
        lx, ly, hx, hy, h = (float(x) for x in places)
        w.add_geom(type=G.mjGEOM_CYLINDER, size=[.05, .0075, 0], pos=[lx, ly, .0075 + h], **glass)
        w.add_geom(type=G.mjGEOM_CYLINDER, size=[.017, .02, 0], pos=[lx, ly, .034 + h], **glass)
        lamp, holder = w.add_body(pos=[lx, ly, h]), w.add_body(pos=[hx, hy, 0])
        _ring(lamp, HOLE_R, LAMP_TOP, .026, "s", [1] * 4)
        _ring(holder, .018, .022, .022, "h", [1] * 4, th=.006)
        for f, size in (("hand", [.10, .032, .033]), ("left", [.011, .008, .027]), ("right", [.011, .008, .027])):
            b = w.add_body(name=f, mocap=True, pos=[0, 0, 2])
            b.add_geom(type=G.mjGEOM_BOX, size=size, **glass)
        cap = w.add_body(name="cap", pos=q[:3], quat=q[3:])
        cap.add_freejoint()
        cap.add_geom(type=G.mjGEOM_CYLINDER, size=[CAP_R, .011, 0], pos=[0, 0, .014], mass=.0145, **glass)
        cap.add_geom(type=G.mjGEOM_CAPSULE, size=[.004, .030, 0], pos=[0, 0, .055], mass=.0045, **glass)
        for i, (P, F) in enumerate(self.parts):
            mid = P.mean(0)
            s.add_mesh(name=f"m{i}", uservert=(P - mid).ravel().tolist())
            b = w.add_body(name=f"p{i}", pos=q[:3] + R @ mid, quat=q[3:])
            b.add_freejoint()
            b.add_geom(type=G.mjGEOM_MESH, meshname=f"m{i}", mass=max(_area(P, F) / 2 * THICK * DENSITY, 2e-5), **glass)
        self.m = m = s.compile()
        self.d = d = mj.MjData(m)
        self.mids = [P.mean(0) for P, _ in self.parts]
        for name, mid in [("cap", np.zeros(3))] + [(f"p{i}", x) for i, x in enumerate(self.mids)]:
            b = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, name)
            a = m.jnt_dofadr[m.body_jntadr[b]]
            push = np.zeros(3) if name == "cap" else R @ _normal(mid) * r.uniform(.1, .6) + r.normal(0, .08, 3)
            d.qvel[a:a + 3] = v[:3] + np.cross(turn, R @ mid) + push
            d.qvel[a + 3:a + 6] = v[3:] + (0 if name == "cap" else r.normal(0, 12, 3))
        mj.mj_forward(m, d)
        self.hands = [m.body_mocapid[mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, x)] for x in ("hand", "left", "right")]
        self.ids = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, x) for x in ["cap"] + [f"p{i}" for i in range(len(self.parts))]]
        self.poses = [self._now()]

    def _now(self):
        return self.d.xpos[self.ids].copy(), self.d.xquat[self.ids].copy()

    def run(self, seconds, hand=None):
        """hand: for every 1/50 s the poses [(p, R) of hand, left and right finger], so that pieces bounce off the robot too"""
        for k in range(int(round(seconds * 50))):
            if hand is not None:
                for c, (p, R) in zip(self.hands, hand[min(k, len(hand) - 1)]):
                    q = np.zeros(4)
                    mj.mju_mat2Quat(q, np.asarray(R, float).ravel())
                    self.d.mocap_pos[c], self.d.mocap_quat[c] = p, q
            for _ in range(EVERY):
                mj.mj_step(self.m, self.d)
            self.poses.append(self._now())
        return self
