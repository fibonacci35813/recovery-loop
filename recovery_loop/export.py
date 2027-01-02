"""Writes recordings as a LeRobot dataset (format v3.0), with pictures from two cameras.

Three datasets come out. "task" and "recovery" hold what worked, for copying. "practice" holds every try of the recovery model with
bulbs that break, whether it worked or not, for learning from the reward. Every recording carries its history: where it comes from,
which sentence belongs to it, who was driving, what was wrong before, how it ended.

This file writes the format by itself, so LeRobot need not be installed. What it writes was opened with LeRobot 0.7.1
(tests/test_export.py does it again if you have LeRobot).

What is in every frame (10 per second):
    observation.state           7 joint angles, finger gap, then the last command given to the hand: place (3) and rotation as two axes (6)
    observation.readings        the 40 numbers our own small models get (robot.Senses.NAMES)
    action                      the decision: how far to move (3, metres), how to turn (3, rotation vector, radians), fingers closed (1)
    next.reward                 what the decision was worth: +1 the goal, -10 a broken bulb (reward.py)
    next.done                   the end: the goal is reached, the bulb broke, or the time is over. After a break 1.2 seconds more are
                                recorded, so that the pictures show the pieces. They are all "done", and nothing counts in them any more
    next.success                the goal is reached
    observation.images.front    a camera beside the table
    observation.images.wrist    a camera on the hand
"""
from __future__ import annotations

import json
import os
import shutil

import numpy as np

from .robot import DECISION, Senses, unrot

FPS = int(round(1 / DECISION))
STATE = [f"joint {i}" for i in range(1, 8)] + ["finger gap", "command x", "command y", "command z"] + [f"command axis {a}{b}" for a in "xy" for b in "xyz"]
ACTION = ["move x", "move y", "move z", "turn x", "turn y", "turn z", "fingers closed"]
ABOUT = ["source", "by", "reason", "round", "station", "tried", "ended"]           # the history of a recording
QS = {"q01": .01, "q10": .10, "q50": .50, "q90": .90, "q99": .99}


def columns(rec) -> dict:
    """the numbers of one recording"""
    n = len(rec)
    state = np.c_[rec.pose[:n, :7], rec.pose[:n, 7:9].sum(1), rec.p[:n], rec.R[:n, :, 0], rec.R[:n, :, 1]]
    turn = np.array([unrot(a @ b.T) for a, b in zip(rec.want_R[:n].astype(float), rec.R[:n].astype(float))]).reshape(n, 3)
    return {"observation.state": state.astype(np.float32), "observation.readings": rec.sense[:n].astype(np.float32),
            "action": np.c_[rec.want_p[:n] - rec.p[:n], turn, rec.want_closed[:n]].astype(np.float32),
            "next.reward": rec.reward[:n].astype(np.float32), "next.done": np.arange(n) >= rec.alive - 1,
            "next.success": (np.arange(n) == n - 1) & bool(rec.about.get("worked", True))}


def ended(rec) -> str:
    """how a recording ended, in words"""
    b = rec.about.get("broken")
    return f"the bulb {b['story']} and broke" if b else "it worked" if rec.about.get("worked", True) else "it did not work"


def numbers(x, count=None) -> dict:
    """the statistics LeRobot keeps for every column"""
    x = np.asarray(x, np.float64)
    out = dict(min=x.min(0), max=x.max(0), mean=x.mean(0), std=x.std(0), count=np.array([count or len(x)]))
    out.update({k: np.quantile(x, q, axis=0) for k, q in QS.items()})
    return out


def picture_numbers(P) -> dict:
    """the same for pictures: one number per colour"""
    x = np.concatenate([p[::4, ::4].reshape(-1, 3) for p in P]) / 255.
    return {k: (v if k == "count" else v.reshape(3, 1, 1)) for k, v in numbers(x, len(P)).items()}


def export(recs, folder, cameras=("front", "wrist"), size=256, robot="franka_panda_mujoco", shadows=False, log=print):
    """recs: a list of recordings. folder: where the dataset goes (an old one there is replaced)"""
    import pyarrow as pa
    import pyarrow.parquet as pq
    if os.path.exists(folder):
        if not os.path.exists(os.path.join(folder, "meta", "info.json")):
            raise ValueError(f"{folder} exists and is not a dataset")
        shutil.rmtree(folder)
    for d in ("meta/episodes/chunk-000", "data/chunk-000"):
        os.makedirs(os.path.join(folder, d))
    recs = [r for r in recs if len(r) > 2]
    tasks = list(dict.fromkeys(r.about["instruction"] for r in recs))
    artist, films = None, {}
    if cameras:
        from .picture import Artist, Film
        artist = Artist(height=size, width=size, shadows=shadows)
        films = {c: Film(os.path.join(folder, f"videos/observation.images.{c}/chunk-000/file-000.mp4"), FPS, size, size, crf=23, gop=2) for c in cameras}
    writer, rows, everything, pics, at = None, [], [], {c: [] for c in cameras}, 0
    data_path = os.path.join(folder, "data/chunk-000/file-000.parquet")
    for e, r in enumerate(recs):
        n, C = len(r), columns(r)
        C |= {"timestamp": np.arange(n, dtype=np.float32) / FPS, "frame_index": np.arange(n), "episode_index": np.full(n, e), "index": np.arange(at, at + n),
              "task_index": np.full(n, tasks.index(r.about["instruction"]))}
        everything.append(C)
        table = pa.table({k: pa.FixedSizeListArray.from_arrays(pa.array(v.ravel()), v.shape[1]) if v.ndim == 2 else pa.array(v) for k, v in C.items()})
        writer = writer or pq.ParquetWriter(data_path, table.schema, compression="snappy")
        writer.write_table(table, row_group_size=n)                                     # one row group per recording, as LeRobot does it
        st = {k: numbers(v if v.ndim == 2 else v[:, None]) for k, v in C.items()}
        row = {"episode_index": e, "tasks": [r.about["instruction"]], "length": n, "dataset_from_index": at, "dataset_to_index": at + n,
               "data/chunk_index": 0, "data/file_index": 0, "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0}
        if artist:
            some = {c: [] for c in cameras}
            for k, P in enumerate(artist.frames(r, cameras)):
                for c in cameras:
                    films[c].add(P[c])
                    if k % max(1, n // 12) == 0:
                        some[c].append(P[c])
            for c in cameras:
                key = f"observation.images.{c}"
                st[key] = picture_numbers(some[c])
                pics[c] += some[c][::4]
                row |= {f"videos/{key}/chunk_index": 0, f"videos/{key}/file_index": 0, f"videos/{key}/from_timestamp": at / FPS, f"videos/{key}/to_timestamp": (at + n) / FPS}
        row |= {k: None if v is None else str(v) for k, v in ((k, ended(r) if k == "ended" else r.about.get(k)) for k in ABOUT)}
        row |= {f"stats/{k}/{s}": v.tolist() for k, S in st.items() for s, v in S.items()}
        rows.append(row)
        at += n
        if (e + 1) % 25 == 0:
            log(f"  {e + 1} of {len(recs)} recordings written")
    writer.close()
    for f in films.values():
        f.close()
    text = {k: pa.array([row[k] for row in rows], pa.string()) for k in ABOUT}
    pq.write_table(pa.table({k: text.get(k) if k in text else pa.array([row[k] for row in rows]) for k in rows[0]}), os.path.join(folder, "meta/episodes/chunk-000/file-000.parquet"))
    # the sentences. LeRobot reads this with pandas and wants the sentence as the index
    t = pa.table({"task_index": pa.array(range(len(tasks)), pa.int64()), "task": pa.array(tasks)})
    about = dict(index_columns=["task"], column_indexes=[], pandas_version="2.2.0", creator=dict(library="pyarrow", version=pa.__version__),
                 columns=[dict(name="task_index", field_name="task_index", pandas_type="int64", numpy_type="int64", metadata=None),
                          dict(name="task", field_name="task", pandas_type="unicode", numpy_type="object", metadata=None)])
    pq.write_table(t.replace_schema_metadata({b"pandas": json.dumps(about).encode()}), os.path.join(folder, "meta/tasks.parquet"))
    al = {k: np.concatenate([C[k] for C in everything]) for k in everything[0]}
    stats = {k: numbers(v if v.ndim == 2 else v[:, None]) for k, v in al.items()} | {f"observation.images.{c}": picture_numbers(pics[c]) for c in cameras}
    save(os.path.join(folder, "meta/stats.json"), {k: {s: v.tolist() for s, v in S.items()} for k, S in stats.items()})

    def vector(names):
        return dict(dtype="float32", shape=[len(names)], names=names)

    feats = {"observation.state": vector(STATE), "observation.readings": vector(Senses.NAMES), "action": vector(ACTION)}
    feats |= {k: dict(dtype=t, shape=[1], names=None) for k, t in (("next.reward", "float32"), ("next.done", "bool"), ("next.success", "bool"))}
    for c in cameras:
        feats[f"observation.images.{c}"] = dict(dtype="video", shape=[size, size, 3], names=["height", "width", "channels"],
                                                info={"video.height": size, "video.width": size, "video.codec": "h264", "video.pix_fmt": "yuv420p", "video.fps": FPS,
                                                      "video.channels": 3, "has_audio": False, "is_depth_map": False})
    feats |= {k: dict(dtype="float32" if k == "timestamp" else "int64", shape=[1], names=None) for k in ("timestamp", "frame_index", "episode_index", "index", "task_index")}
    save(os.path.join(folder, "meta/info.json"), dict(
        codebase_version="v3.0", robot_type=robot, total_episodes=len(recs), total_frames=at, total_tasks=len(tasks), chunks_size=1000, data_files_size_in_mb=100,
        video_files_size_in_mb=200, fps=FPS, splits={"train": f"0:{len(recs)}"}, data_path="data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        video_path="videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4" if cameras else None, features=feats))
    log(f"{folder}: {len(recs)} recordings, {at / FPS / 60:.1f} minutes, {len(tasks)} sentences")
    return folder


def save(path, x):
    with open(path, "w") as f:
        json.dump(x, f, indent=1)
