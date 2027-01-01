"""Recordings, the small models, and the loop around them."""
import numpy as np

from recovery_loop import recording
from recovery_loop.demos import JOB
from recovery_loop.loop import Brains, Rulebook, Station, tally
from recovery_loop.policy import AHEAD, Pilot, revive, state, train, words
from recovery_loop.robot import Try
from recovery_loop.twin import robot_world, twin


def test_save_and_load(jobs, tmp_path):
    f = str(tmp_path / "x.npz")
    recording.save(f, jobs)
    back = recording.load(f)
    assert [r.about for r in back] == [r.about for r in jobs]
    assert all(np.array_equal(getattr(a, k), getattr(b, k)) for a, b in zip(jobs, back) for k in recording.ARRAYS)


def test_targets_are_the_next_decisions(jobs):
    r = jobs[0]
    t = recording.targets(r, AHEAD)
    assert t.shape == (len(r), AHEAD, 7)
    assert np.allclose(t[10, 3, :3], r.want_p[13] - r.p[10], atol=1e-6)


def test_sentences_become_different_numbers():
    a, b = words(JOB), words("Take a new grip on the bulb.")
    assert np.array_equal(a, words(JOB)) and np.linalg.norm(a - b) > 1


def test_a_model_learns_and_drives(jobs):
    net, loss = train(jobs, steps=300)
    _, before = train(jobs, steps=1)
    assert loss < .6 * before
    y = Try(twin(), 0)
    pilot = Pilot(revive(state(net)), JOB)
    for _ in range(20):
        p, R, closed = pilot.next(y)
        assert np.isfinite(p).all() and np.allclose(R @ R.T, np.eye(3), atol=1e-6)
        y.go(p, R, closed)


def test_a_station_gets_help_and_sorts_its_recordings(jobs):
    """a model that has learned almost nothing gets stuck, and the stand-in person has to help"""
    sd = state(train(jobs, steps=200)[0])
    st = Station(robot_world(), Brains(sd), Rulebook(attempt=150), tag=dict(round=1, station=1))
    J = [st.work(s, limit=1500, knock_at=20, r=np.random.default_rng(s)) for s in (3, 4)]
    t = tally(J)
    assert t["jobs"] == 2 and t["person_needed"] >= 1
    S = {r.about["source"] for j in J for r in j.recordings}
    assert S <= {"success", "expand", "recover", "auto", "failed"} and "failed" in S
    for j in J:
        for r in j.recordings:
            assert r.about["round"] == 1 and len(r) > 2
            if r.about["source"] == "recover":
                assert r.about["by"] == "person" and r.about["reason"]
