"""Camera pictures. The small robot models do not need them, but the exported data, the films and a vision-language monitor do.

Recordings keep the full pose of the scene at every decision, so pictures are drawn afterwards, from any camera and in any size.
"""
from __future__ import annotations

import base64
import os
import shutil
import subprocess
from dataclasses import replace

import mujoco as mj
import numpy as np

CAMERAS = ("front", "wrist")
NO_PICTURES = """Drawing is not possible on this machine ({}).
On a computer without a screen:  sudo apt install libegl1   then   export MUJOCO_GL=egl
With a screen it also works with  export MUJOCO_GL=glfw"""


class Pieces:
    """the pieces of a broken bulb in the picture. They are simulated on their own (shards.py), because the robot has nothing to do with them any more"""

    COLOUR = np.array([.80, .90, .95, .50], np.float32)

    def __init__(self, w, broken, seed=0):
        from .shards import Shards
        self.hands = [mj.mj_name2id(w.m, mj.mjtObj.mjOBJ_BODY, x) for x in ("hand", "left_finger", "right_finger")]
        self.s = Shards(broken, np.r_[w.lamp, w.holder, w.physics.lamp_height], seed)

    def step(self, w, seconds):
        self.s.run(seconds, [[(w.d.xpos[b].copy(), w.d.xmat[b].reshape(3, 3).copy()) for b in self.hands]])

    def place_cap(self, w):
        """the metal cap and what hangs on it lie where the simulation of the pieces has them"""
        p, q = self.s.poses[-1]
        w.d.qpos[w.qb:w.qb + 7], w.d.qvel[w.vb:w.vb + 6] = np.r_[p[0], q[0]], 0
        mj.mj_kinematics(w.m, w.d)

    def draw(self, scene):
        p, q = self.s.poses[-1]
        R = np.zeros(9)
        for i, (V, F) in enumerate(self.s.parts):
            mj.mju_quat2Mat(R, q[i + 1])
            self._triangles(scene, p[i + 1] + (V - self.s.mids[i]) @ R.reshape(3, 3).T, F)
        mj.mju_quat2Mat(R, q[0])
        for V, F in self.s.collar:                                  # what is left on the cap
            self._triangles(scene, p[0] + V @ R.reshape(3, 3).T, F)

    def _triangles(self, scene, X, F):
        F = F[(F < len(X) // 2).all(1)]                             # the outer side is enough, the glass is only half a millimetre thick
        for a, b, c in X[F]:
            e, f = b - a, c - a
            n, p, q = np.cross(e, f), np.linalg.norm(e), np.linalg.norm(f)
            k = np.linalg.norm(n)
            if k < 1e-12 or scene.ngeom >= scene.maxgeom:
                continue
            g = scene.geoms[scene.ngeom]                            # MuJoCo only knows triangles with a right angle, so the frame is skewed
            mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_TRIANGLE, np.array([p, q, 1]), a, np.c_[e / p, f / q, n / k].ravel(), self.COLOUR)
            g.category = mj.mjtCatBit.mjCAT_DECOR                   # clear glass throws no shadow
            scene.ngeom += 1


class Artist:
    def __init__(self, world=None, height=256, width=256, shadows=False):
        """shadows look nicer, but without a graphics card they cost ten times the drawing time"""
        from .world import World
        self.w = world or World()
        q = self.w.m.vis.quality
        q.shadowsize, q.offsamples = (2048, 4) if shadows else (1, 0)
        try:
            self.ren = mj.Renderer(self.w.m, height, width)
        except Exception as e:
            raise RuntimeError(NO_PICTURES.format(str(e)[:120])) from None
        self.ren.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = int(shadows)
        self.pieces = None

    def now(self, camera="front", world=None) -> np.ndarray:
        """the scene as it is at this moment"""
        w = world or self.w
        self.ren.update_scene(w.d, camera=camera)
        if self.pieces:
            self.pieces.draw(self.ren.scene)
        return self.ren.render().copy()

    def pose(self, rec, k):
        """put everything where it was at decision k of a recording"""
        w = self.w
        x, y, hx, hy, h = (float(a) for a in rec.places[k])
        w.d.qpos[:] = rec.pose[k]
        w.d.mocap_pos[w.m_lamp], w.d.mocap_pos[w.m_holder] = [x, y, h], [hx, hy, 0]
        broken = rec.broken[k] > .5
        w.broken = rec.about["broken"] if broken else None
        w._show_glass(not broken)
        w._light(rec.light[k] > .5 and not broken)
        mj.mj_kinematics(w.m, w.d)
        if not broken:
            self.pieces = None
        elif self.pieces is None or self._at != (id(rec), k - 1):   # from the moment of the break to this one
            w.lamp, w.holder, w.physics = np.array([x, y]), np.array([hx, hy]), replace(w.physics, lamp_height=h)
            self.pieces = Pieces(w, rec.about["broken"], rec.about.get("seed") or 0)
            self.pieces.step(w, rec.about["broken"].get("since", .05) + .1 * (k - rec.alive - 1))
        else:
            self.pieces.step(w, .1)
        self._at = id(rec), k
        if self.pieces:
            self.pieces.place_cap(w)
        mj.mj_camlight(w.m, w.d)

    def frames(self, rec, cameras=CAMERAS):
        """all pictures of a recording, one after the other: {camera: picture}"""
        for k in range(len(rec)):
            self.pose(rec, k)
            yield {c: self.now(c) for c in cameras}

    def close(self):
        self.ren.close()


def ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise RuntimeError("ffmpeg is missing:  pip install imageio-ffmpeg") from None


class Film:
    """writes pictures into an mp4 file, one by one"""

    def __init__(self, path, fps, height, width, crf=20, gop=None, preset="veryfast"):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        every = ["-g", str(gop)] if gop else []
        self.p = subprocess.Popen([ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                                   "-c:v", "libx264", "-preset", preset, "-crf", str(crf), *every, "-bf", "0", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path],
                                  stdin=subprocess.PIPE)
        self.n, self.path = 0, path

    def add(self, picture):
        self.p.stdin.write(np.ascontiguousarray(picture, np.uint8).tobytes())
        self.n += 1

    def close(self):
        self.p.stdin.close()
        if self.p.wait():
            raise RuntimeError(f"ffmpeg could not write {self.path}")


def jpeg(picture, quality=85) -> str:
    """a picture as text, the way vision-language models want it"""
    import cv2
    ok, b = cv2.imencode(".jpg", picture[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(b.tobytes()).decode()
