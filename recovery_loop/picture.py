"""Camera pictures. The small robot models do not need them, but the exported data, the films and a vision-language monitor do.

Recordings keep the full pose of the scene at every decision, so pictures are drawn afterwards, from any camera and in any size.
"""
from __future__ import annotations

import base64
import os
import shutil
import subprocess

import mujoco as mj
import numpy as np

CAMERAS = ("front", "wrist")
NO_PICTURES = """Drawing is not possible on this machine ({}).
On a computer without a screen:  sudo apt install libegl1   then   export MUJOCO_GL=egl
With a screen it also works with  export MUJOCO_GL=glfw"""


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

    def now(self, camera="front", world=None) -> np.ndarray:
        """the scene as it is at this moment"""
        self.ren.update_scene((world or self.w).d, camera=camera)
        return self.ren.render().copy()

    def pose(self, rec, k):
        """put everything where it was at decision k of a recording"""
        w = self.w
        x, y, hx, hy, h = rec.places[k]
        w.d.qpos[:] = rec.pose[k]
        w.d.mocap_pos[w.m_lamp], w.d.mocap_pos[w.m_holder] = [x, y, h], [hx, hy, 0]
        w._light(rec.light[k] > .5)
        mj.mj_kinematics(w.m, w.d)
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
