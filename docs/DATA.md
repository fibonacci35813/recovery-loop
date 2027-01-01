# The recordings

## Where they come from

| `source` | who moves the hand | sentence | used to train |
|---|---|---|---|
| `twin job` | the stand-in person, in the twin | the job | task model |
| `twin way out` | a program, in the twin | the way out | recovery model |
| `success` | the task model, in the robot world. Only jobs (or the rest of a job after a way out) that ended with a lit lamp | the job | task model |
| `expand` | the stand-in person, after the robot was stuck twice or stalled | the job | task model |
| `recover` | the stand-in person, only the way out | the way out | recovery model |
| `auto` | the recovery model. Only if the monitor said that the scene is workable again | the way out | recovery model |
| `failed` | everybody, everything that did not work. `tried` says what it was meant to be | | never |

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

```python
from recovery_loop.recording import load
recordings = load("runs/full/repeat_0/round_1.npz")
print(recordings[0].about)
```

## As LeRobot datasets

`recovery-loop export` writes two datasets in the LeRobot format v3.0, one for the task model and one for the recovery model, with pictures from a camera beside the table and a camera on the hand.
The history of every recording is in the episode table, so it can be used for choosing:

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset
d = LeRobotDataset("local/recovery", root="runs/full/lerobot/recovery")
by_the_robot_itself = d.meta.filter_episodes(lambda e: e["source"] == "auto")
```

## What to know before using them

- Everything is simulated. The pictures are drawn without shadows by default and do not look like a real camera.
- The person is a script. It knows the true positions.
- The grip is real physics, the screw thread is a rule (see `world.py`).
- One robot, one kind of bulb, one table. The places of lamp and holder change by up to 4 cm.
- The arm is the public MuJoCo model of the Franka Panda, with a stronger grip than in that model and with flat pads on the fingers.
