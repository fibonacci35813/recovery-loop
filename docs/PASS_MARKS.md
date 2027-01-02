# Pass marks

Written down and pushed on 2 January 2027, before any full-size run of the loop. The git history shows the time.
They are not changed afterwards. A mark that is missed is reported as missed.

## What is tested

One repeat is one complete experiment: own normal jobs, own first model, own mistakes, own four rounds, own tests.
Six repeats are planned (numbers 0 to 5). Trial runs for finding bugs use other numbers and do not count.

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
- The plans of the last 8 decisions are averaged, not only the last 3 (`policy.py`). On 52 stuck moments of the robot world the recovery model that had only seen the twin then helped in 32 instead of 15. The programs helped in 46.
- Letting the recovery model practise in the twin, with the program taking over in the middle, did not help and was dropped.

Which repeats count: numbers 0 to 5. If a mistake in the code makes a change necessary after they have started, all of them are thrown away and run again with new numbers, and that is written down here.
