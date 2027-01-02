"""The bulb is made of glass, a broken bulb costs a lot, and the recovery model learns from it."""
import copy

import numpy as np
import pytest

from recovery_loop import glass, recording, reward
from recovery_loop.demos import JOB
from recovery_loop.policy import pairs, state, train
from recovery_loop.practice import Judge, answers, danger, mistake, practise, questions, second_chances, train_judge, worth
from recovery_loop.recording import Recording
from recovery_loop.robot import Try, rot
from recovery_loop.twin import twin


def dropped(height, edge=False, strength=None, seed=0):
    """the bulb is let go in the air, glass downwards. edge: beside the bench, so that it falls to the floor"""
    y = Try(twin(), seed)
    w = y.w
    for _ in range(12):
        y.go(y.p + [0, 0, .01], y.R, False)
    if strength:
        w.strength = strength
    w.set_bulb([.5, .55, .105] if edge else [.3, -.2, height + .105], rot([np.pi, 0, 0]))      # beside the arm, glass downwards
    w.hardest = 0.
    y.log = log = Recording(source="test", instruction=JOB, by="nobody", reason=None)
    for _ in range(15):
        y.go(y.p, y.R, False)
        if w.gone():
            break
    y.log = None
    return y, log


# ---------------------------------------------------------------- the glass
def test_a_higher_fall_breaks_more_bulbs():
    for material in ("wood", "tile"):
        c = [glass.chance(h, material) for h in (.05, .1, .3, .75, 1.5)]
        assert c == sorted(c) and c[0] < .05 and c[-1] > .9
    assert glass.chance(.3, "tile") > glass.chance(.3, "wood")                          # a harder floor
    assert glass.chance(.3, "wood", glass.Bulb(thickness=.0007)) < glass.chance(.3, "wood")      # thicker glass
    assert glass.chance(5., "tile", glass.KINDS["plastic"]) == 0


@pytest.mark.parametrize("height", [.05, .2, .5])
def test_the_hit_in_the_simulation_agrees_with_the_formula(height):
    """a bulb that falls straight onto its glass: the speed comes from the physics engine, and it has to give the force that energy allows"""
    y, _ = dropped(height, strength=1e9)
    w = y.w
    assert w.hardest == pytest.approx(glass.peak_force(w.m.body_mass[w.bulb] * 9.81 * height, w.physics.table, w.kind.thickness), rel=.03)
    assert w.broken is None


def test_it_breaks_only_if_the_hit_is_too_hard():
    y, log = dropped(.20, strength=50)
    assert y.w.broken and y.w.broken["force"] > 50 and y.w.gone()
    y, log = dropped(0., edge=True, strength=300)
    assert y.w.broken["story"] == "fell on the floor" and y.w.broken["height"] > .6


def test_every_bulb_has_its_own_strength_and_a_start_can_be_repeated():
    w = twin()
    S = []
    for seed in (1, 2, 3, 1):
        w.reset(seed)
        S.append(w.strength)
    assert S[0] == S[3] and len(set(S)) == 3


# ---------------------------------------------------------------- what it costs
def test_a_broken_bulb_costs_as_much_as_ten_jobs():
    y, log = dropped(.20, strength=50)
    log.close(y, worked=False)
    k = log.about["broken"]["decision"] - 1
    assert log.reward[k] == pytest.approx(reward.BROKEN, abs=.01) and reward.BROKEN <= -10 * reward.GOAL
    assert np.all(log.reward[k + 1:] == 0) and log.alive == k + 1                       # the pieces are recorded, but nothing counts any more
    assert len(log) > log.alive


def test_luck_does_not_hide_a_hard_hit():
    """the same hit on a strong bulb: it survives, but the decision costs nearly the same as the share of bulbs that would have broken"""
    y, log = dropped(.50, strength=1e9)
    log.close(y, worked=False)
    c = danger(log)
    assert .4 < c[0] < .9 and c[-1] <= c[0]
    assert log.reward.min() == pytest.approx(reward.BROKEN * c[0], abs=.02)


def test_a_finished_job_is_worth_one(jobs):
    for r in jobs:
        assert r.about["worked"] and .5 < r.reward.sum() <= 1


def test_broken_recordings_survive_saving(tmp_path):
    y, log = dropped(.20, strength=50)
    log.close(y, worked=False)
    recording.save(str(tmp_path / "x.npz"), [log])
    back = recording.load(str(tmp_path / "x.npz"))[0]
    assert back.about["broken"] == log.about["broken"] and np.array_equal(back.reward, log.reward) and back.alive == log.alive


def test_nothing_is_learned_from_after_the_break():
    y, log = dropped(.20, strength=50)
    log.close(y, worked=False)
    X, Y = pairs([log])
    assert len(X) == log.alive == len(questions(log)) == len(answers(log))


# ---------------------------------------------------------------- practice
def test_the_judge_finds_the_mistake(jobs):
    """Ten copies of a good job and ten in which the fingers open too early and the bulb breaks. The judge has to see the difference, and where it begins"""
    good = jobs[0]
    k = int(np.nonzero(good.want_closed > .5)[0][0]) + 25                                # the bulb is in the air
    bad = copy.copy(good)
    for name in recording.ARRAYS:
        setattr(bad, name, getattr(good, name)[:k + 6].copy())
    bad.want_closed[k:] = 0
    bad.broken[-1] = 1
    bad.hit[-1] = 2000
    bad.about = dict(good.about, worked=False, broken=dict(force=2000))
    bad.__dict__.pop("_pairs", None)
    judge, _ = train_judge([good] * 10 + [bad] * 10, steps=300)
    before, after = worth(judge.chances(questions(bad)))[[k - 1, k + 1]]
    assert before - after > 2
    assert abs(mistake(bad, judge) - k) <= 4


def test_practice_and_second_chances(jobs):
    """a model that has learned almost nothing practises: some tries go wrong, and get a second chance that starts before the mistake"""
    from recovery_loop.explore import one_job
    sd = state(train(jobs, steps=200)[0])
    m = next(x["moment"] for x in (one_job(s, sd) for s in range(20)) if x["moment"])
    m = dict(m, instruction="Lift the bulb off the rim and line it up again.")
    tries = practise(sd, [m], n=4, seed=3)
    assert len(tries) == 4
    for r, kept in tries:
        assert r.about["by"] == "model" and np.isfinite(r.reward).all()
        assert (kept is None) == bool(r.about["worked"])
    again = second_chances(tries, Judge().eval(), n=4)
    assert all(r.about["by"] == "program" and "second chance" in (r.about["source"], r.about.get("tried")) for r in again)
