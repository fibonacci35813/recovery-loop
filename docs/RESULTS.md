# Results

Two experiments on one day, 2 January 2027. What counted as passed was written down before each of them: [PASS_MARKS.md](PASS_MARKS.md).

1. **The loop as it was first built.** Four complete repeats (numbers 10 to 13). Each one made its own recordings, trained its own models and had its own tests. Six were planned, the time was enough for four. All numbers: [results/scores.md](../results/scores.md)
2. **With homework between the rounds.** The four rounds once more, with new jobs and new tests (numbers 110 to 113). All numbers: [results/homework/scores.md](../results/homework/scores.md)

**Everything is simulated.** "Robot" means the second simulation with the different physics.

# First experiment

## The tests

Percent of jobs that end with a lit lamp. Nobody helps. ± is the 95 % range of the mean over the four repeats.

| who works | normal jobs, one knock | stuck starts | normal jobs, no knock |
|---|---|---|---|
| first model (20 minutes of normal jobs) | 61 ± 13 | 22 ± 13 | 71 ± 22 |
| first model + programs | **98 ± 5** | **95 ± 7** | **100 ± 0** |
| first model + recovery model that knows only the twin | 82 ± 13 | 64 ± 25 | 89 ± 4 |
| task model after the rounds, alone | 71 ± 5 | 39 ± 20 | 85 ± 18 |
| **full system**: task model + recovery model after the rounds | 80 ± 10 | 69 ± 18 | 95 ± 0 |
| full system, and the program if the recovery model fails | 89 ± 7 | 85 ± 13 | 95 ± 11 |
| rival: all the same recordings in one model, no monitor | 72 ± 27 | 52 ± 18 | 91 ± 18 |
| rival: the same number of minutes (160 to 171), but only normal jobs | 74 ± 16 | 42 ± 16 | 68 ± 59 |

![chart](pictures/results.png)

## The pass marks

| | needed | result | |
|---|---|---|---|
| 1. The full system finishes more normal jobs than the first model | 15 points more, range above zero | 19.4 ± 8.8 more | passed |
| 2. The person has to help less | in round 4 at most half as often as in round 1 | 22 % of the jobs in round 1, 22 % in round 4 | **missed** |
| 3. On stuck starts it beats the same minutes of normal jobs | 10 points more, range above zero | 26.7 ± 17.3 more | passed |
| 4. Nothing is lost when nobody disturbs | at most 3 points worse | 23.8 ± 21.9 better | passed |

## What that means

**The ways out from the twin do the work.** With the first model alone 61 % of the normal jobs are finished. Put a recovery model next to it that has only seen programs in the twin, and it is 82 %. Apart from the three test movements for the twin, the robot had not recorded anything for that.

**Ways out teach something that more normal jobs do not teach.** Same number of minutes, only normal jobs: 42 % of the stuck starts. Full system: 69 %.

**Two models with a monitor beat one model, at least when the robot is stuck.** Same recordings in one network: 52 against 69 % (a gap of 17.5 ± 9.1 points, in all four repeats). In normal jobs the gap is 8 ± 18 points, so that is open.

**The programs are still better than the model that learned from them.** 98 against 80 %. Whoever only wants this robot to work should keep the programs and the monitor and leave out everything else.

**The rounds on the robot did not do what they are meant to do.** Mark 1 is passed, but the full system after four rounds (80 %) is not better than the first model with the recovery model from the twin (82 %). The gain was there before the first round.

## Round by round

| round | finished without the person | person had to help | seconds of the person per job | tries of the recovery model that worked |
|---|---|---|---|---|
| 1 | 78 ± 15 % | 22 ± 15 % | 9.7 | 44 of 81 |
| 2 | 76 ± 14 % | 24 ± 14 % | 14.8 | 40 of 90 |
| 3 | 73 ± 16 % | 27 ± 16 % | 12.6 | 32 of 83 |
| 4 | 78 ± 9 % | 22 ± 9 % | 12.7 | 45 of 88 |

![chart](pictures/rounds.png)

## Why did the rounds bring so little?

We looked at the recordings after the tests were over. Three things stand out.

**1. The task model does learn from the rounds, mostly from its own successes.** On 100 other normal jobs:

| trained on | repeat 10 | repeat 11 |
|---|---|---|
| 20 minutes of normal jobs (the first model) | 72 | 56 |
| + what it did right itself in four rounds (68 and 64 minutes) + the person's endings (7 and 11 minutes) | 80 | 68 |
| + only the person's endings | 62 | 59 |

**2. The recovery model hardly gets anything new.** The twin had given it 490 recordings of ways out. All four rounds together add about 70. In repeat 10 that changed nothing: 66 % of its tries on 120 stuck starts worked before, and 66 % after.

**3. It needs more recordings, above all for one thing.** The right half of the chart above: with 100 recordings from the twin 47 % of the tries work, with 800 it is 73 %. Most of that comes from a single way out:

| recordings from the twin | 100 | 200 | 400 | 800 | 1,957 | the program itself |
|---|---|---|---|---|---|---|
| a fallen bulb is standing again | 10 % | 29 % | 50 % | 67 % | 74 % | 100 % |
| all troubles together | 47 % | 58 % | 65 % | 73 % | 75 % | 85 % |

And that is where it hurts: of the normal jobs that the full system did not finish, half ended with the bulb on the table.

# Second experiment: homework

After the first experiment three things were changed ([PASS_MARKS.md](PASS_MARKS.md) says why):

1. **Homework.** Every try of the recovery model that failed on the robot is set up again in the twin, in many small variations, and the program shows what to do. That gives up to 160 new recordings after every round, 2,435 in all four repeats, without any time on the robot.
2. Standing the bulb up counts as done only when the hand is upright again.
3. The fingertips are never sent outside a box around the table.

The first models and the first recovery models are those of repeats 10 to 13. All jobs in the rounds and all test starts are new.

| who works, both under the new rules | normal jobs, one knock | stuck starts | normal jobs, no knock |
|---|---|---|---|
| before the rounds: first model + first recovery model | 83 ± 7 | 67 ± 28 | 84 ± 10 |
| after four rounds with homework: both new models | **89 ± 9** | **81 ± 12** | **95 ± 6** |

![chart](pictures/homework.png)

| | needed | result | |
|---|---|---|---|
| 5. The person has to help less | in round 4 at most half as often as in round 1 | 24 % of the jobs in round 1, 22 % in round 4 | **missed** |
| 6. The rounds are worth it, normal jobs and stuck starts together | 5 points more than before the rounds, range above zero | 9.3 ± 6.0 more | passed |

**Now the rounds bring something.** The same calculation for the first experiment gives 1.1 ± 12.4 points. But this does not show which of the three changes did it, because all three came at once.

**The homework helped where it hurt most, but not everywhere.** The largest part of it was about fallen bulbs (1,018 of the 2,435 recordings), and the recovery model stands them up much more often now. Setting the crooked bulb straight got 811 recordings and did not improve. Here is how often the first try of the recovery model worked in the tests, before and after the rounds:

| first try | first experiment | second experiment |
|---|---|---|
| stand the fallen bulb up | 41 % → 40 % | 45 % → **65 %** |
| lift the bulb off the rim | 59 % → 41 % | 72 % → 48 % |
| take a new grip | 60 % → 64 % | 63 % → 54 % |
| set the crooked bulb straight | 53 % → 29 % | 31 % → 34 % |

(After the rounds the robot gets stuck less often, in a third of the jobs instead of half of them, and in other moments. So "before" and "after" are not the same moments.)

**The person is still needed.** During the rounds the recovery model has one single try, then the person steps in. That one try works in about 60 % of the cases, in the first round and in the last.

## What we would try next

- Let the program help on the robot before the person is called. In the tests the programs solve 95 % of the stuck starts.
- Find out why setting the crooked bulb straight does not get better with more recordings, and why lifting the bulb off the rim gets worse during the rounds.
- Train several networks and take the mean of their plans. A lot of luck is in every single training.

# What these numbers do not say

- Nothing about a real robot. The twin and the "robot" are both MuJoCo, and the gap between them is one that we chose.
- Four repeats are few. Single trainings differ a lot: the rival with only normal jobs finished 3 of 20 undisturbed jobs in repeat 12 and 20 of 20 in repeat 13.
- The stand-in person is a script with perfect eyes. The seconds of help are what the script needs, not what a person would need.
- The monitor is a set of rules that knows the true positions. With a camera and a vision-language model it will be worse.
- One job, one bulb, one table.
