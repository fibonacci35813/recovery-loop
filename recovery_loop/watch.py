"""See a job: as a film, or live in a window."""
from __future__ import annotations

import glob
import os
import time

import numpy as np

from .loop import Rulebook, Station
from .world import DT, STEPS, Physics

COMMANDS = int(round(1 / (DT * STEPS)))              # motor commands per second: 50


def pieces(w, old):
    """after a break: the pieces of the glass, 1/50 s further"""
    from .picture import Pieces
    if w.broken is None:
        return None
    p = old or Pieces(w, w.broken)
    p.step(w, 1 / COMMANDS)
    p.place_cap(w)
    return p


class Camera:
    """called after every motor command. Draws a picture now and then, with one line of text below"""

    def __init__(self, station, path, camera="front", height=720, width=960, text=True, fps=25):
        from .picture import Artist, Film
        self.st, self.camera, self.text, self.k, self.fps = station, camera, text, 0, fps
        self.every = max(1, round(COMMANDS / fps))   # one picture per so many motor commands
        self.a = Artist(station.w, height, width, shadows=True)
        self.film = Film(path, COMMANDS / self.every, height, width, crf=21)

    def __call__(self, w):
        self.k += 1
        self.a.pieces = pieces(w, self.a.pieces)
        if self.k % self.every == 0:
            self.film.add(write(self.a.now(self.camera, w), self.st.doing) if self.text else self.a.now(self.camera, w))

    def hold(self, seconds=1.):
        for _ in range(int(seconds * self.fps)):
            self.film.add(write(self.a.now(self.camera), self.st.doing) if self.text else self.a.now(self.camera))

    def close(self):
        self.film.close()
        self.a.close()


def write(picture, line):
    """a line of text at the bottom, and where the pictures come from. Dark letters with a light edge, readable on everything"""
    import cv2
    p = np.ascontiguousarray(picture)
    k = p.shape[0] / 720
    for text, y, size in ((line, p.shape[0] - int(22 * k), .8), ("Simulated in MuJoCo", int(30 * k), .6)):
        for dx, dy in [(a, b) for a in (-2, -1, 0, 1, 2) for b in (-2, -1, 0, 1, 2)]:
            cv2.putText(p, text, (int(16 * k) + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, size * k, (250, 250, 250), 1, cv2.LINE_AA)
        cv2.putText(p, text, (int(16 * k), y), cv2.FONT_HERSHEY_SIMPLEX, size * k, (25, 25, 25), 1, cv2.LINE_AA)
    return p


class Window:
    """a live window, in real time"""

    def __init__(self, w):
        import mujoco.viewer
        self.v, self.t = mujoco.viewer.launch_passive(w.m, w.d, show_left_ui=False, show_right_ui=False), time.time()
        self.v.cam.azimuth, self.v.cam.elevation, self.v.cam.distance, self.v.cam.lookat[:] = 150, -20, 1.3, [.45, 0, .15]
        self.pieces = None

    def __call__(self, w):
        self.pieces = pieces(w, self.pieces)
        if self.pieces:
            with self.v.lock():
                self.v.user_scn.ngeom = 0
                self.pieces.draw(self.v.user_scn)
        self.v.sync()
        self.t += DT * STEPS
        time.sleep(max(0., self.t - time.time()))
        self.t = max(self.t, time.time() - .2)

    def close(self):
        self.v.close()


def watch(a):
    import torch

    from .campaign import models
    from .cli import TRAINED
    from .twin import robot_world
    folder = a.run or TRAINED
    n = a.repeat if a.repeat is not None else min(int(d.rsplit("_", 1)[1]) for d in glob.glob(os.path.join(folder, "repeat_*")))
    S = torch.load(os.path.join(folder, f"repeat_{n}", "state.pt"), weights_only=True)
    M = models(folder, n)
    if a.who not in M:
        raise SystemExit("--who must be one of:\n  " + "\n  ".join(M))
    brains = M[a.who]
    brains.person = a.person
    if a.eyes:
        from .agent import OpenAI
        from .eyes import Eyes
        from .skills import read_plan
        brains.monitor = Eyes(OpenAI(a.eyes, a.url or "http://localhost:11434/v1"), read_plan())
    w = robot_world(Physics(**S["result"]["believed"]))
    st = Station(w, brains, Rulebook() if a.person else Rulebook(patience=99), keep=False)
    st.tell = lambda e: print(f"{e['t']:6.1f} s  {e['what']}" + "".join(f", {k}: {e[k]}" for k in ("reason", "instruction", "by") if e.get(k)), flush=True)
    st.see = Window(w) if a.live else Camera(st, a.out, a.camera, a.height, a.height * 4 // 3, fps=a.fps)
    r = np.random.default_rng(a.seed)
    j = st.work(a.seed, knock_at=None if a.calm else int(r.integers(5, 200)), r=r, limit=1800)
    if j.broken:                                                     # let the pieces come to rest
        st.doing = f"The bulb {j.broken['story']} and broke: {j.broken['force']} N, this bulb could take {j.broken['strength']} N"
        for _ in range(2 * COMMANDS):
            w.step()
    print(f"{'done' if j.done else 'not done'} after {j.seconds:.0f} s" + (f", {j.person_seconds:.0f} s of them by the person" if j.person_seconds else ""))
    if not a.live:
        st.see.hold()
        print(f"film: {a.out}")
    if a.eyes:
        print(f"the monitor answered {len(brains.monitor.calls)} questions, {brains.monitor.seconds():.1f} s each")
    st.see.close()
