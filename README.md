# recovery-loop

A robot learns a job. It gets stuck. It learns the way out, tries again, and every time something new goes wrong, that becomes a new lesson.

This is a small version of the loop in NVIDIA's [Recova paper](https://arxiv.org/abs/2610.01178), made to run on a laptop. A simulated robot arm screws a light bulb into a lamp. Somebody bumps into the arm, the bulb falls over, hangs askew, jams in the thread. Two small neural networks deal with it: one does the job, the other one only knows ways out.

**Everything here is simulated.** A second simulation with different physics plays the part of the real robot. See [what is the same as in the paper and what is different](docs/SAME_AND_DIFFERENT.md).

![A robot arm carries a light bulb to a lamp. The arm is knocked and the bulb falls on the table. The arm picks it up, stands it in its holder, and then screws it into the lamp](docs/pictures/job.gif)

*One job, 2.2 times faster than it happened. After 15 seconds something bumps into the arm and the bulb falls. The recovery model stands it up again, the task model goes on, loses its grip, gets a new one, and the lamp is lit after 62 seconds.*

## Try it

Linux, macOS or Windows, Python 3.10 or newer. No graphics card needed. The download is large (PyTorch, 1 to 3 GB).

```bash
git clone https://github.com/fibonacci35813/recovery-loop
cd recovery-loop
./setup.sh                          # makes .venv, installs everything, checks the computer. On Windows use the lines below
source .venv/bin/activate
```

The same by hand:

```bash
python3 -m venv .venv && source .venv/bin/activate      # Windows: python -m venv .venv  and  .venv\Scripts\activate
pip install -e ".[data]"
```

Then:

```bash
recovery-loop doctor      # does this computer have what it needs?
recovery-loop watch       # the job from the film above, with the trained models that come with the project: runs/job.mp4   (--live: in a window)
recovery-loop quick       # the whole loop in small, about 10 minutes
```

The full experiment, about an hour and a half per repeat, one repeat per processor core at a time. Stop it whenever you like, the same command goes on from there:

```bash
recovery-loop run --repeats 4
```

## How the loop goes round

1. **Copy.** Three test movements are recorded on the "robot". The copy of the robot (the *twin*) is changed until it moves in the same way. `fit.py`
2. **Fail on purpose.** The first model works in the twin and gets knocked. Every moment in which it gets stuck is kept. `explore.py`
3. **Find ways out.** For every kind of trouble a language model writes a small program, sees how it did, and improves it. The programs make recordings, and the recovery model learns from those. `agent.py`, `discover.py`, `skills/`, `collect.py`
4. **Work.** Four robot stations work at the same time. A monitor watches. When something is wrong, the recovery model gets one chance. If that fails, a person shows the way out. `monitor.py`, `loop.py`
5. **Learn.** Everything that went well goes into the next training, sorted by what it teaches. Then back to step 4. `policy.py`, `campaign.py`

## What came out

![Bar chart: percent of jobs finished without help by seven systems, on normal jobs with a knock and on stuck starts](docs/pictures/results.png)

Four complete repeats, each with its own recordings, trainings and tests. In the tests nobody helps.

**What works**

- **Ways out written by a language model.** Four short programs, written in the twin, get the robot out of 95 % of the stuck starts in the other world.
- **Practice in the twin.** A recovery model that has only seen recordings of those programs lifts the normal jobs from 61 to 82 % and the stuck starts from 22 to 64 %.
- **Ways out teach something that more normal jobs do not teach.** The same number of minutes of normal jobs: 42 % of the stuck starts. Full system: 69 %.

**What does not work yet**

- **The four rounds on the robot brought almost nothing.** The person had to help in 22 % of the jobs in the first round, and in 22 % in the last one.
- **The recovery model stays behind the programs it learned from**, 80 against 98 % of the normal jobs. Whoever only wants this robot to work should keep the programs.

| pass mark, fixed before | result | |
|---|---|---|
| 15 points more normal jobs than the first model | 19.4 ± 8.8 more | passed |
| in the last round the person helps at most half as often as in the first | equally often | **missed** |
| 10 points more stuck starts than with the same minutes of normal jobs | 26.7 ± 17.3 more | passed |
| at most 3 points worse when nobody disturbs | 23.8 ± 21.9 better | passed |

All tables, and why the rounds bring so little: [docs/RESULTS.md](docs/RESULTS.md)

How it was measured, what was fixed before, and what went wrong on the way: [docs/PASS_MARKS.md](docs/PASS_MARKS.md)

## Use your own

| you want to | do this |
|---|---|
| let another language model write the ways out | `recovery-loop skills --brain openai --model qwen3-coder` (Ollama on your computer), `--brain anthropic`, or `--brain files`: it writes the question into a text file, you paste it into any chat and save the answer |
| let a vision-language model be the monitor | `recovery-loop watch --eyes qwen3-vl:4b` |
| train a large robot model on the recordings | `recovery-loop export` writes LeRobot datasets with two cameras, see [docs/DATA.md](docs/DATA.md) |
| fit the twin to another "robot" | change `ROBOT_WORLD` in `twin.py`, then `recovery-loop fit` |
| add your own way out | put a file with `INSTRUCTION` and `way_out(h)` into `recovery_loop/skills/found/` and name it in `plan.json` there |

## Files

```
recovery_loop/
  world.py      the table, the arm, the bulb and the lamp (MuJoCo)
  robot.py      one decision, what the robot sees and feels
  twin.py       the "robot world" and our copy of it
  fit.py        makes the copy match
  person.py     the stand-in person
  monitor.py    what is wrong? (rules)          eyes.py   the same with a vision-language model
  agent.py      a language model writes programs
  skills/       moves.py: what programs may use. known/: the ways out that came with the project
  policy.py     the two small networks
  loop.py       stations, monitor, models, person: one round
  campaign.py   one complete repeat             exam.py, scores.py   tests and tables
  export.py     LeRobot datasets                watch.py  films
  trained/      the models of one repeat, for watching
tests/          pytest
tools/          the chart in this file, and the learning curve
docs/           how it was done, results, data
```

## Thanks

The idea of the loop is from the Recova authors. The arm is the Franka Panda model of [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache 2.0, its licence is in the folder). The physics is [MuJoCo](https://mujoco.org).
The code and the recovery programs were written with Claude.
