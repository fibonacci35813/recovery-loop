"""The simulated place behaves as described, and jumping back to a moment is exact."""
import numpy as np
from conftest import crooked

from recovery_loop.person import Person
from recovery_loop.robot import Try, hand_rot, rot, unrot
from recovery_loop.skills.moves import Hand
from recovery_loop.twin import twin
from recovery_loop.world import PITCH, TURNS


def test_the_person_can_do_the_job():
    for s in range(3):
        y = Try(twin(), s)
        who = Person(y)
        while y.n < 600 and not y.done:
            y.go(*who.next())
        assert y.done, f"start {s}"
        assert y.w.thread == "straight"


def test_the_bulb_sinks_with_the_thread():
    w = twin().reset(3)
    w.set_screwed_in(1.)
    deep = w.depth()
    w.set_screwed_in(2.)
    assert abs(w.depth() - deep - PITCH) < 1e-4
    w.set_screwed_in(TURNS)
    assert w.finished()


def test_a_crooked_bulb_jams():
    y = crooked()
    assert y.w.thread == "crooked"
    h = Hand(y, 60)
    h.take(1.5)
    assert y.w.held()
    for _ in range(15):                                    # keep screwing with brute force
        h.by(turn=-.18)
    assert y.w.thread == "crooked" and y.w.turned < .2 and not y.done
    who = Person(y)
    while y.n < 900 and not y.done:                        # the person turns it back, sets it straight and finishes
        y.go(*who.next())
    assert y.done


def test_back_to_a_moment_is_exact():
    y = Try(twin(), 5)
    who = Person(y)
    for _ in range(120):
        y.go(*who.next())
    m = y.moment()

    def go_on():
        z = Try(twin(), moment=m)
        p = Person(z)
        for _ in range(40):
            z.go(*p.next())
        return z.w.d.qpos.copy()

    assert np.abs(go_on() - go_on()).max() == 0


def test_rotations():
    r = np.random.default_rng(0)
    for _ in range(50):
        v = r.normal(size=3)
        v *= r.uniform(0, 3) / np.linalg.norm(v)
        assert np.allclose(unrot(rot(v)), v, atol=1e-6)


def test_the_hand_knows_how_far_it_is_turned():
    """also beyond half a turn, where the picture alone cannot tell. And turning to a place makes no detour"""
    y = Try(twin(), 1)
    h = Hand(y, 60)
    h.to([.5, .1, .25], hand_rot([0, 0], 0.))
    for turn in (1.5, -1.7, 0., 3.4):
        seen = [h.look().turn]
        n = y.n
        h.turn_to(turn)
        seen.append(h.look().turn)
        assert abs(seen[1] - turn) < .12
        assert y.n - n < abs(seen[1] - seen[0]) / .25 + 8
