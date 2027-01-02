# The recordings

## Look at some

A small sample is in this repository, in the LeRobot format with two cameras: `data/sample/recovery` (16 recordings: every way out once from every source) and `data/sample/task` (3 recordings of the job).

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset
d = LeRobotDataset("local/recovery", root="data/sample/recovery")
print(d.meta.episodes[0]["source"], d.meta.episodes[0]["tasks"], d[0]["observation.images.wrist"].shape)
```

## What came together in the two experiments

| | recordings | minutes |
|---|---|---|
| ways out, by programs in the twin, before the rounds | 1,957 | 251 |
| ways out, by programs in the twin, as homework | 2,435 | 416 |
| ways out, by the stand-in person in the robot world | 180 | 37 |
| ways out, by the recovery model itself in the robot world | 379 | 42 |
| jobs, by the person in the twin | 157 | 78 |
| jobs or ends of jobs, by the task model in the robot world | 1,899 | 515 |
| ends of jobs, by the person in the robot world | 136 | 62 |
| failed tries, kept for looking at | 1,975 | 405 |

Together 350 MB, too much for this repository. `recovery-loop run` makes new ones, with other start numbers if you like (`--first`).

## Where they come from

| `source` | who moves the hand | sentence | used to train |
|---|---|---|---|
| `twin job` | the stand-in person, in the twin | the job | task model |
| `twin way out` | a program, in the twin | the way out | recovery model |
| `success` | the task model, in the robot world. Only jobs (or the rest of a job after a way out) that ended with a lit lamp | the job | task model |
| `expand` | the stand-in person, after the robot was stuck twice or stalled | the job | task model |
| `recover` | the stand-in person, only the way out | the way out | recovery model |
| `auto` | the recovery model. Only if the monitor said that the scene is workable again | the way out | recovery model |
| `practice` | the recovery model, in the twin, before it goes on the robot. Only tries that worked | the way out | the judge |
| `second chance` | a program, in the twin, from just before a mistake the recovery model made in practice | the way out | recovery model |
| `homework` | a program, in the twin, from a moment in which the recovery model had failed on the robot | the way out | recovery model |
| `failed` | everybody, everything that did not work. `tried` says what it was meant to be | | the judge, if it was practice |
| `broken` | the same, but the bulb broke. `broken` says what it hit, how hard, and how strong this bulb was | | the judge, if it was practice |

Every recording also has `by` (person, program or model), `reason` (what was wrong before), `round` and `station`.

## What is in them

Ten decisions per second. Arrays in the `.npz` files, one row per decision, plus one last row in which nothing is decided any more:

| name | what |
|---|---|
| `sense` | the 40 numbers the small models get, see `Senses.NAMES` in `robot.py` |
| `p`, `R`, `closed` | the last command to the hand: place (metres), rotation, fingers closed |
| `want_p`, `want_R`, `want_closed` | the decision: what the command should be next. For the person this is what was meant, without the trembling |
| `pose` | the full pose of everything in the scene, so pictures can be drawn from any camera later |
| `places` | where lamp and holder stand |
| `light` | is the lamp lit |
| `hit` | the hardest hit on the glass since the last decision, in newtons |
| `broken` | is the bulb broken |
| `reward` | what the decision was worth: +1 the goal, -10 a broken bulb, see `reward.py` |

After a break twelve more decisions are recorded, so that the pictures show the pieces. Nothing is learned from them, and nothing counts in them any more (`alive` says how many decisions count).

```python
from recovery_loop.recording import load
recordings = load("runs/full/repeat_0/round_1.npz")
print(recordings[0].about)
```

## As LeRobot datasets

`recovery-loop export` writes three datasets in the LeRobot format v3.0, with pictures from a camera beside the table and a camera on the hand:

| dataset | what is in it | good for |
|---|---|---|
| `task` | the job, only what worked | copying |
| `recovery` | ways out, only what worked | copying |
| `practice` | every try of the recovery model in practice and every second chance: worked, failed, broken | learning from the reward: a judge, or any offline reinforcement learning |

Every decision has `next.reward`, `next.done` and `next.success`. In the episode table `ended` says in words how it ended, for example "the bulb fell on the floor and broke".

The history of every recording is in the episode table, so it can be used for choosing:

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset
d = LeRobotDataset("local/recovery", root="runs/full/lerobot/recovery")
by_the_robot_itself = d.meta.filter_episodes(lambda e: e["source"] == "auto")
```

## Training a larger model on them

With the two camera pictures the recordings can teach models that see. The way through LeRobot, tried here with LeRobot 0.7.1 (only two training steps on a processor, to see that it works. Nobody has trained such a model to the end yet):

```bash
pip install "lerobot[training]==0.7.1"
recovery-loop export --seed 0
lerobot-train --dataset.repo_id=local/task --dataset.root=runs/full/lerobot/task --policy.type=act --policy.push_to_hub=false \
    --policy.chunk_size=16 --policy.n_action_steps=8 --batch_size=8 --steps=50000 --trackio.enable=false --output_dir=runs/act_task
recovery-loop drive runs/act_task/checkpoints/last/pretrained_model --jobs 20
```

`act` has 52 million numbers and knows only one job. For the recovery dataset with its different sentences take a model that reads language, for example `--policy.type=smolvla` or `pi05`. Those need more memory, and we have not tried them.

## What to know before using them

- Everything is simulated. The pictures are drawn without shadows by default and do not look like a real camera.
- The person is a script. It knows the true positions.
- The grip is real physics, the screw thread is a rule (see `world.py`).
- One robot, one kind of bulb, one table. The places of lamp and holder change by up to 4 cm.
- The arm is the public MuJoCo model of the Franka Panda, with a stronger grip than in that model and with flat pads on the fingers.
