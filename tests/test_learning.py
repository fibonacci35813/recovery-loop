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
    t, alive = recording.targets(r, AHEAD), set(recording.lively(r))
    assert t.shape == (len(r), AHEAD, 7)
    k = next(k for k in range(len(r)) if all(k + i in alive for i in range(AHEAD)))       # a stretch without a pause
    assert np.allclose(t[k, 3, :3], r.want_p[k + 3] - r.p[k], atol=1e-6)


def test_long_pauses_are_cut_out(jobs):
    """the same job with two seconds of standing still in the middle teaches to wait half a second at most"""
    import copy
    r, k = jobs[0], 40
    q = copy.copy(r)
    for name in recording.ARRAYS:
        x = getattr(r, name)
        rest = np.repeat(x[k:k + 1], 20, 0)
        setattr(q, name, np.concatenate([x[:k], rest, x[k:]]))
    q.want_p[k:k + 20], q.want_R[k:k + 20], q.want_closed[k:k + 20] = r.p[k], r.R[k], r.closed[k]
    a, b = recording.targets(r, AHEAD), recording.targets(q, AHEAD)
    assert len(q) == len(r) + 20
    assert len(recording.lively(q)) <= len(recording.lively(r)) + 6
    assert np.allclose(b[k + 5][5:], a[k][:AHEAD - 5], atol=2e-3)                            # from inside the pause the lesson is to go on


def test_the_fingers_close_early_enough(jobs):
    """when the hand has arrived, the lesson is already to close"""
    r = jobs[0]
    t = int(np.nonzero(np.diff(r.want_closed) > .5)[0][0]) + 1
    c = recording.early(r)
    assert c[t] == 1 and c.sum() >= r.want_closed.sum()
    before = [k for k in range(t - 6, t) if np.linalg.norm(r.p[k] - r.p[t]) > .006]
    assert all(c[k] == 0 for k in before)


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


def test_homework(jobs):
    """a try that failed on the robot is set up in the twin at the same place, with our physics, and the program shows what to do"""
    from conftest import lying

    from recovery_loop.collect import copied, homework
    from recovery_loop.twin import ROBOT_WORLD
    from recovery_loop.world import Physics
    z, believed = "Stand the fallen bulb up in its holder.", Physics(arm_stiffness=.59, delay=.04, lamp_height=.0035)
    here = Try(robot_world(believed), moment=dict(lying().moment()))
    here.w.set_physics(ROBOT_WORLD)
    sd = state(train(jobs, steps=5)[0])                                 # this recovery model knows nothing, so its try fails
    st = Station(here.w, Brains(sd, sd, (z,), person=False), Rulebook(way_out=20, attempt=40))
    j = st.work(moment=dict(here.moment(), seed=3), limit=60)
    assert j.failures and j.failures[0]["instruction"] == z
    there = Try(twin(believed), moment=copied(j.failures[0], believed))
    assert there.w.physics == believed and abs(there.w.d.mocap_pos[there.w.m_lamp][2] - .0035) < 1e-9
    assert np.allclose(there.w.bulb_pos(), j.failures[0]["world"]["q"][there.w.qb:there.w.qb + 3])
    H = homework(j.failures[:1], believed, want=2)
    assert len(H) == 2 and all(r.about["source"] == "homework" and r.about["by"] == "program" and r.about["instruction"] == z for r in H)
