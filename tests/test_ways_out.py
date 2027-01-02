"""The monitor sees what is wrong, and the programs bring the scene back in order."""
import os

import numpy as np
import pytest
from conftest import crooked, lying

from recovery_loop import agent
from recovery_loop.monitor import Rules, View, workable
from recovery_loop.skills import HERE, library, read_plan
from recovery_loop.skills.moves import BulbGone, Hand, OutOfTime


def run(y, instruction, seconds=30):
    try:
        library()[instruction].way_out(Hand(y, seconds))
    except (OutOfTime, BulbGone):
        pass
    return workable(View(y))


def test_every_way_out_in_the_plan_exists():
    lib, plan = library(), read_plan()
    assert len(plan) >= 5
    assert all(w in lib for ways in plan.values() for w in ways)


def test_a_fallen_bulb():
    y = lying()
    v = View(y)
    for _ in range(12):
        y.go(y.p, y.R, False)
        v.update(y)
    q = Rules(read_plan()).trouble(v)
    assert q.step_in and not q.intact and q.reason == "the bulb has fallen over"
    assert not workable(v)
    assert run(y, q.instruction)
    assert y.w.lean() < np.deg2rad(5)


def test_a_crooked_bulb():
    y = crooked()
    assert run(y, "Set the crooked bulb straight in the lamp.")
    assert y.w.thread != "crooked"


def test_a_normal_start_is_in_order():
    from recovery_loop.robot import Try
    from recovery_loop.twin import twin
    y = Try(twin(), 2)
    v = View(y)
    assert workable(v) and not Rules(read_plan()).trouble(v).step_in


def test_nothing_done_is_not_a_success():
    """a robot that only has to take hold of the bulb stands in a scene that is workable all the time. Doing nothing must not count as a way out"""
    from recovery_loop.robot import Try
    from recovery_loop.twin import twin
    z = "Take a new grip on the bulb."
    y, rules = Try(twin(), 2), Rules(read_plan())
    assert workable(View(y)) and not rules.restored(View(y), z)
    assert run(y, z) and rules.restored(View(y), z)


def test_every_way_out_says_when_it_is_done():
    assert all(s.finished for s in library([os.path.join(HERE, "known")]).values())


def test_the_guard():
    for name in os.listdir(os.path.join(HERE, "known")):
        if name.endswith(".py"):
            agent.check(agent.code_in(open(os.path.join(HERE, "known", name)).read()))
    for bad in ("import os\nINSTRUCTION='x'\ndef way_out(h): pass", "INSTRUCTION='x'\ndef way_out(h): open('/etc/passwd')",
                "INSTRUCTION='x'\ndef way_out(h): h.__class__", "INSTRUCTION='x'"):
        with pytest.raises(ValueError):
            agent.check(bad)


def test_questions_and_answers_as_files(tmp_path):
    good = open(os.path.join(HERE, "known", "stand_up.py")).read()
    (tmp_path / "answer_1.md").write_text("Here it is:\n```python\n" + good + "\n```\n")
    brain = agent.Files(str(tmp_path), wait=1)
    code = agent.code_in(brain.ask("rules", "question"))
    agent.check(code)
    assert "def way_out(h)" in code and (tmp_path / "question_1.md").exists()
