# recovery-loop

A robot learns a job. It gets stuck, it drops things, and things break. It learns the way out, and it learns what must never happen.

Everything runs on a laptop. A simulated robot arm screws a light bulb into a lamp. The bulb is made of glass. Somebody bumps into the arm, the bulb hangs askew, jams in the thread, tips over, rolls off the bench and breaks. Two small neural networks deal with it: one does the job, the other one only knows ways out. A broken bulb costs ten times what a finished job brings.

![The robot opens its fingers too early, the bulb tips over, falls off the bench and breaks. Then the film runs back, and in the second chance the robot lifts the bulb into the lamp first](docs/pictures/second_chance.gif)

*How it learns from a broken bulb. The bulb stands on the rim of the lamp, not in the hole. The robot lets go, the bulb falls and breaks: minus ten. The simulation goes back to just before the mistake and shows what would have been right: lift it into the hole first, then let go. Simulated in MuJoCo, drawn with Blender.*

**Everything here is simulated.** A second simulation with different physics plays the part of the real robot. [How real is it, and what do we need next?](docs/REALITY.md)

## Try it

Python 3.10 or newer. No graphics card needed. It needs about 6 GB of disk space on Linux, nearly all of it for PyTorch. Made on Linux, and the small tests also run on Windows and macOS after every change.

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
recovery-loop watch       # one job with the trained models that come with the project, as a film: runs/job.mp4   (--live: in a window)
recovery-loop quick       # the whole loop in small, about 10 minutes
```

The large experiments. They run one repeat per processor core at a time. Stop them whenever you like, the same command goes on from there:

```bash
recovery-loop penalty     # does the robot learn from broken bulbs? About an hour per repeat
recovery-loop run         # the whole loop with four rounds on the "robot". About two hours per repeat
```

## How the loop goes round

1. **Copy.** Three test movements are recorded on the "robot". The copy of the robot (the *twin*) is changed until it moves in the same way. `fit.py`
2. **Fail on purpose.** The first model works in the twin and gets knocked. Every moment in which it gets stuck is kept. `explore.py`
3. **Find ways out.** For every kind of trouble a language model writes a small program, sees how it did, and improves it. The programs make recordings, and the recovery model learns from those. `agent.py`, `discover.py`, `skills/`, `collect.py`
4. **Practise, and break bulbs where it costs nothing.** In the twin the recovery model tries its ways out 1,500 times. Every mistake gets a second chance from just before it happened, and the mistakes that break the bulb come up most often. `practice.py`, `reward.py`, `glass.py`
5. **Work.** Four robot stations work at the same time. A monitor watches. When something is wrong, the recovery model gets one chance. If that fails, a person shows the way out. `monitor.py`, `loop.py`
6. **Homework.** Every try of the recovery model that failed is set up again in the twin and practised there. `collect.py`
7. **Learn.** Everything that went well goes into the next training, sorted by what it teaches. Then back to step 5. `policy.py`, `campaign.py`

## What came out

Three experiments on one day. What counts as passed was written down and pushed before each of them: [docs/PASS_MARKS.md](docs/PASS_MARKS.md). In the tests nobody helps.

### Does the robot learn from broken bulbs?

@@THIRD@@

### Do recordings of ways out teach more than recordings of normal jobs?

Yes. This was the first experiment, in an older and simpler world: the bulb was heavier and could not break.

![Bar chart: percent of jobs finished without help by seven systems, on normal jobs with a knock and on stuck starts](docs/pictures/results.png)

- **Ways out written by a language model.** Four short programs, written in the twin, solve 95 % of the stuck starts in the other world.
- **A recovery model that has only seen those programs in the twin** lifts the normal jobs from 61 to 82 % and the stuck starts from 22 to 64 %.
- **The same number of minutes of normal jobs** teaches less: 42 % of the stuck starts. Full system: 69 %.

### Do rounds of work on the robot make it better?

Not at first: 82 % of the normal jobs before, 80 % after. So we added **homework**: every failed try of the recovery model is set up again in the twin and practised there. In the second experiment, in the same older world, the four rounds then helped: normal jobs from 83 to 89 %, stuck starts from 67 to 81 %. (Two small repairs were made at the same time, so it is not proven that homework alone did it.)

### What still does not work

- The person is needed almost as often in the last round as in the first (22 % of the jobs).
- The recovery model stays behind the programs it learned from. Whoever only wants this robot to work should keep the programs.
@@STILL@@

| pass mark, fixed before | result | |
|---|---|---|
| 1. 15 points more normal jobs than the first model | 19.4 ± 8.8 more | passed |
| 2. In the last round the person helps at most half as often as in the first | equally often | **missed** |
| 3. 10 points more stuck starts than with the same minutes of normal jobs | 26.7 ± 17.3 more | passed |
| 4. At most 3 points worse when nobody disturbs | 23.8 ± 21.9 better | passed |
| 5. With homework: the person helps at most half as often | 24 % of the jobs, then 22 % | **missed** |
| 6. With homework: the rounds bring at least 5 points | 9.3 ± 6.0 more | passed |
@@MARKS@@

All tables, the reasons, and the limits: [docs/RESULTS.md](docs/RESULTS.md)

## Use your own

| you want to | do this |
|---|---|
| let another language model write the ways out | `recovery-loop skills --brain openai --model qwen3-coder` (Ollama on your computer), `--brain anthropic`, or `--brain files`: it writes the question into a text file, you paste it into any chat and save the answer |
| let a vision-language model be the monitor | `recovery-loop watch --eyes qwen3-vl:4b` |
| train a large robot model on the recordings | `recovery-loop export` writes LeRobot datasets with two cameras, see [docs/DATA.md](docs/DATA.md) |
| fit the twin to another "robot" | change `ROBOT_WORLD` in `twin.py`, then `recovery-loop fit` |
| try another bulb | `Bulb` in `glass.py`: weight, thickness and strength of the glass. `Physics(bulb="plastic")` never breaks |
| add your own way out | put a file with `INSTRUCTION` and `way_out(h)` into `recovery_loop/skills/found/` and name it in `plan.json` there |

## Files

```
recovery_loop/
  world.py      the bench, the arm, the bulb and the lamp (MuJoCo)
  glass.py      when does the bulb break?       shards.py   its pieces, for the pictures
  reward.py     what a result is worth          practice.py learning from broken bulbs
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
  penalty.py    the third experiment: broken bulbs with and without the penalty
  export.py     LeRobot datasets                watch.py  films
  trained/      the models of one repeat, for watching
tests/          pytest
tools/          the charts in this file, the second experiment, how hard is a hit, which unknown matters most
docs/           how it was done, results, data, how real it is
```

## Thanks

The arm is the Franka Panda model of [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache 2.0, its licence is in the folder). The physics is [MuJoCo](https://mujoco.org).
The code and the recovery programs were written with Claude.
