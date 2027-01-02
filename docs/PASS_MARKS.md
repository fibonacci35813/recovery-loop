# Pass marks

Written down and pushed on 2 January 2027, before any full-size run of the loop. The git history shows the time.
They are not changed afterwards. A mark that is missed is reported as missed.

## What is tested

One repeat is one complete experiment: own normal jobs, own first model, own mistakes, own four rounds, own tests.
Six repeats are planned (numbers 0 to 5, later changed to 10 to 15, see the end). Trial runs for finding bugs use other numbers and do not count.

Everything is tested in the "robot world": a second simulation whose physics is different from our copy. Nobody is there to help.
A job counts only if the lamp is lit within two minutes. Every contestant of a repeat gets exactly the same starts:

| test | starts per repeat | what happens |
|---|---|---|
| everyday | 50 | normal start, and the arm gets one knock in the first 20 seconds |
| stuck | 40 | moments in which the first model got stuck in the robot world |
| calm | 30 | normal start, nobody disturbs |

## The marks

"Full system" = task model after the four rounds + monitor + recovery model (no programs, no person).

1. **It gets better.** Everyday jobs: the full system finishes at least 15 points more jobs than the first model (in percent of jobs), and the 95 % range of this gap stays above zero.
2. **It needs less help.** In round 4 the person has to help in at most half as many jobs as in round 1. This is counted before anything from the round is used for training.
3. **The recordings of ways out matter, not just more data.** Stuck starts: the full system finishes at least 10 points more jobs than a model that got the same number of minutes of normal jobs, and the 95 % range stays above zero.
4. **Nothing is lost.** Calm jobs: the full system is at most 3 points worse than the first model.

Also reported, without a mark: two models and a monitor against one single model that learned from the same recordings; programs instead of the recovery model; the recovery model that has seen only the twin.

The ranges are calculated over the six repeats (Student's t), not over single jobs.

## Added at 06:20 on the same morning, still before the first full-size run

Development went on with other start numbers (0 to 7,000 and 100,000 to 100,700, while the repeats use numbers from 10 million up). What was learned there and is now fixed:

- A model that copies a program also copies its pauses, and then stands still for ever. Of every pause only the last half second is now used for learning, and the moment for closing the fingers is moved forward a little (`recording.py`).
- The plans of the last 8 decisions are averaged, not only the last 3 (`policy.py`). On 52 stuck moments of the robot world the recovery model that had only seen the twin then helped in 32 instead of 15. The programs helped in 46. (Counted with the check that later turned out to be too kind, see the end.)
- Letting the recovery model practise in the twin, with the program taking over in the middle, did not help and was dropped.

Which repeats count: numbers 0 to 5. If a mistake in the code makes a change necessary after they have started, all of them are thrown away and run again with new numbers, and that is written down here.

## 07:46: the first start was thrown away

Two mistakes of ours came to light when the first two repeats (numbers 0 and 1) were in their tests. Both repeats were stopped and do not count.

1. **The check after a way out was too kind.** It only asked whether the scene is workable. But a robot that has lost its grip, or that stands in front of the lamp and does not get on, is in a scene that was workable all the time. So the recovery model was stopped after one second and praised for nothing. In one test the robot "got out" of the same trouble 146 times that way. Now every way out has its own test of whether it is really done (`finished` in `skills/known/`).
2. **The hand made a detour.** The function that turns the wrist back for a new grip was wrong by a quarter turn. It went too far and came back, which cost two seconds every time and taught the recovery model a strange movement (`turn_to` in `moves.py`).

What the stopped repeats had shown until then (percent of jobs finished; everyday / stuck / calm): first model 58 / 15 / 63 and 56 / 25 / 60, first model with programs 98 / 95 / 97 and 94 / 98 / 100, first model with recovery model 66 / 58 / 80 and 70 / 58 / 73, task model after the rounds 56 / 45 / 90 and 78 / 55 / 73. The person was needed in 11 and 24 of 40 jobs in round 1, and in 8 and 11 in round 4.

**From 08:05 on:** numbers 10 to 15. The pass marks stay as they are. To save time there are fewer starts per repeat: 40 everyday, 30 stuck, 20 calm. The recovery model gets up to 100 recordings per kind of trouble from the best program instead of 80, and its older plans fade by 10 % instead of 20 % (both chosen on the development moments).

## 09:55: four repeats instead of six

A repeat takes about 80 minutes, two run at the same time, and the night is nearly over. So we stop after four repeats (numbers 10 to 13). This was decided and written down before the tests of 12 and 13 had begun.
What could be seen by then: the results of 10 and 11, and the first three rounds of 12 and 13, in which the person did not have to help less and less. The remaining time goes into finding out why.

## 11:03: the outcome

Repeats 10 to 13 are finished. Marks 1, 3 and 4 are passed, mark 2 is missed. Everything about it is in [RESULTS.md](RESULTS.md).

## 12:10: a second experiment, with homework between the rounds

Why did the person not have to help less? We looked at the recordings of repeats 10 to 13 after their results were in:

- Of the normal jobs that the full system did not finish, half ended with the bulb on the table. The program stands it up in 86 of 90 first tries, the recovery model in 40 of 100.
- The recovery model gets better with more recordings from the twin, and most of all at standing the bulb up. But the rounds add only about 70 recordings of ways out to the 490 from the twin.
- 31 of 99 tries to take a new grip began with a hand that leaned by more than 30 degrees, often with a twisted arm far away from the bulb. All of those failed.

So three things are changed:

1. **Homework.** Every try of the recovery model that failed on the robot is set up again in the twin, in many small variations, and the program shows what to do. Up to 160 recordings after every round (`homework` in `collect.py`).
2. Standing the bulb up counts as done only when the hand is upright again. Before, the recovery model was stopped as soon as it had let go, with a leaning hand, and the task model did not know how to go on from there.
3. Virtual walls: the fingertips are never sent outside a box around the table.

**What is tested.** The four finished repeats keep their first model and their first recovery model. Everything after that is new: the jobs in the rounds and all test starts (numbers 110 to 113). Two contestants, both under the new rules: first model + first recovery model, and the full system after the four rounds.

**The marks**

5. In round 4 the person has to help in at most half as many jobs as in round 1. (Mark 2 again.)
6. The rounds are worth it: on normal jobs and stuck starts together (70 per repeat) the full system after the rounds finishes at least 5 points more than the first model with the first recovery model, and the 95 % range stays above zero.

Known before this was written: on 48 development jobs per repeat, homework from one batch of failures changed the finished jobs from 36 to 44 (repeat 11), from 38 to 43 (repeat 10) and from 41 to 40 (repeat 12).

## 13:08: the outcome of the second experiment

Mark 6 is passed (9.3 ± 6.0 points), mark 5 is missed (24 % of the jobs in round 1, 22 % in round 4). See [RESULTS.md](RESULTS.md). Homework is now the normal case in `recovery-loop run`. The loop of the first experiment: `recovery-loop run --homework 0`.
