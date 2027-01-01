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
    w.set_bulb([.52, -.02, .03], rot([np.deg2rad(95), 0, 0]))
    for _ in range(40):
        y.go(y.p, y.R, False)
    return y


def crooked(seed=0, lean=6):
    """the person screws normally, but the bulb leans when the thread catches"""
    y = Try(twin(), seed)
    who = Person(y)
    while y.n < 400 and not (y.w.held() and y.w.depth() > .004):
        y.go(*who.next())
    w = y.w
    w.set_bulb(w.bulb_pos(), rot([np.deg2rad(lean), 0, 0]) @ w.bulb_R())
    w._catch(w.bulb_pos(), float(np.arctan2(*w.bulb_R()[[1, 0], 0])))
    for _ in range(3):
        y.go(y.p, y.R, True)
    return y


__all__ = ["Person", "Tremble", "Recording", "lying", "crooked"]
