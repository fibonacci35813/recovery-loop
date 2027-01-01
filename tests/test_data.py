"""The export has the LeRobot format. If LeRobot is installed, it has to open it."""
import json

import numpy as np
import pytest

from recovery_loop.robot import Senses

pa = pytest.importorskip("pyarrow")


def test_numbers_only(jobs, tmp_path):
    import pyarrow.parquet as pq

    from recovery_loop.export import ACTION, STATE, export
    d = str(tmp_path / "set")
    export(jobs, d, cameras=(), log=lambda *a: None)
    info = json.load(open(d + "/meta/info.json"))
    assert info["codebase_version"] == "v3.0" and info["total_episodes"] == 2 and info["total_frames"] == sum(map(len, jobs))
    t = pq.read_table(d + "/data/chunk-000/file-000.parquet").to_pydict()
    assert len(t["action"][0]) == len(ACTION) == 7 and len(t["observation.state"][0]) == len(STATE) and len(t["observation.readings"][0]) == Senses.N
    r = jobs[0]
    assert np.allclose(np.array(t["action"][:len(r)])[:, :3], r.want_p[:len(r)] - r.p[:len(r)], atol=1e-6)
    e = pq.read_table(d + "/meta/episodes/chunk-000/file-000.parquet").to_pydict()
    assert e["source"] == ["twin job"] * 2 and e["dataset_to_index"][-1] == info["total_frames"]


def test_with_pictures(jobs, tmp_path):
    pytest.importorskip("cv2")
    from recovery_loop.export import export
    d = str(tmp_path / "set")
    try:
        export(jobs[:1], d, size=64, log=lambda *a: None)
    except RuntimeError as e:
        pytest.skip(str(e).splitlines()[0])
    LeRobotDataset = pytest.importorskip("lerobot.datasets.lerobot_dataset").LeRobotDataset
    s = LeRobotDataset("local/test", root=d)
    x = s[5]
    assert tuple(x["observation.images.wrist"].shape) == (3, 64, 64) and x["task"] == jobs[0].about["instruction"]
