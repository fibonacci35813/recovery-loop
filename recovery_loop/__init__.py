"""A robot finds its own failures, learns the way out, and goes round again. Start with README.md and docs/HOW_IT_WORKS.md."""
import ctypes.util
import os
import sys

# Draw without a screen where that is possible. Must be set before MuJoCo is loaded. Your own choice of MUJOCO_GL wins.
if sys.platform.startswith("linux") and "MUJOCO_GL" not in os.environ and ctypes.util.find_library("EGL"):
    os.environ["MUJOCO_GL"] = "egl"

__version__ = "0.1.0"
