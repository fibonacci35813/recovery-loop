import numpy as np
import pytest

from recovery_loop.person import Person, Tremble
from recovery_loop.recording import Recording
from recovery_loop.robot import Try, rot
from recovery_loop.twin import twin


@pytest.fixture(scope="session")
def jobs():
    """two recorded normal jobs, made once for all tests"""
    from recovery_loop.demos import normal_job
    R = [normal_job(s) for s in (0, 1)]
    assert all(R)
    return R


def lying(seed=0):
    """a scene with the bulb lying on the table, the hand open above it"""
    y = Try(twin(), seed)
    w = y.w
    for _ in range(8):
        y.go(y.p + [0, 0, .01], y.R, False)
    w.set_bulb([.52, -.02, .012], rot([np.deg2rad(72), 0, 0]))       # the cap is thinner than the glass, so it lies a little inclined
    for _ in range(40):
        y.go(y.p, y.R, False)
    return y


def crooked(seed=0, lean=6):
    """the bulb sits crooked in the lamp and the thread is jammed, the open hand is above it"""
    y = Try(twin(), seed)
    w = y.w
    R = rot([np.deg2rad(lean), 0, 0])
    w.set_bulb([*w.lamp, w.hole - .0085], R)
    w._catch(w.bulb_pos(), float(np.arctan2(R[1, 0], R[0, 0])))
    for _ in range(25):
        y.go(y.p + np.clip(np.r_[w.lamp, .24] - y.p, -.02, .02), y.R, False)
    return y


__all__ = ["Person", "Tremble", "Recording", "lying", "crooked"]
