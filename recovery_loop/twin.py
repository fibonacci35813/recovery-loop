"""The two worlds.

ROBOT_WORLD stands in for the real robot, because we have none. Its physics is different from what we first assume, and
nothing in this project may look at these numbers, except this file and the tests. Everything else gets to know that world only
through recordings, as with a real robot.

The TWIN is our copy. It starts with textbook values (Physics()) and is then fitted to recordings of the robot world (fit.py).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .world import Physics, Sight, World

ROBOT_WORLD = Physics(finger_grip=.45, arm_stiffness=.60, delay=.04, lamp_height=.003, bulb_mass=.035, joint_friction=.3, squeeze=.85, glass=.85)
ROBOT_SIGHT = Sight(place=.0006, lean=np.deg2rad(.6), flicker=.0002)

TEXTBOOK = Physics()
TWIN_SIGHT = Sight(place=.0005, lean=np.deg2rad(.5), flicker=.0001)     # our guess of how badly the robot sees

_made = {}


def world(physics: Physics, sight: Sight) -> World:
    """one World per process is enough. Building it takes a second, changing its physics takes nothing"""
    w = _made.get("w")
    if w is None:
        w = _made["w"] = World()
    w.sight = sight
    w.set_physics(physics)
    return w


def robot_world(believed: Physics = TEXTBOOK) -> World:
    """believed: our fitted copy. The robot only knows the lamp height from there"""
    return world(ROBOT_WORLD, replace(ROBOT_SIGHT, lamp_height=believed.lamp_height))


def twin(physics: Physics = TEXTBOOK) -> World:
    return world(physics, replace(TWIN_SIGHT, lamp_height=physics.lamp_height))
