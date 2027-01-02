# How it works, step by step

Read it from top to bottom once, then open the files. Every step names its file.

## The job

A robot arm takes a light bulb out of a small holder, carries it to a lamp, sets it into the hole (1.5 mm of play) and screws it in: 2.5 turns, with a new grip after every half turn. About 28 seconds. `world.py`, `person.py`

Ten times a second the robot makes a **decision**: where the fingertips should be next, how the hand is turned, fingers open or closed. `robot.py`

## Two worlds

We have no real robot here. So there are two simulations:

- The **robot world** plays the real robot. Its arm is softer, its fingers are more slippery, commands arrive late, the lamp stands 3 mm higher than in the drawing, and its bulbs are 15 % weaker. The rest of the program is not allowed to look at these numbers.
- The **twin** is our copy. It starts with textbook values.

To make the twin match, three test movements are recorded in the robot world: wave the arm, press the bulb onto the lamp, pull the bulb upwards out of closed fingers. Then the same commands are played in the twin again and again with other values until it moves the same way. `twin.py`, `fit.py`

| | hidden truth | found by the fit |
|---|---|---|
| stiffness of the arm | 0.60 | 0.589 |
| delay of commands | 40 ms | 40 ms |
| dry friction in the joints | 0.30 | 0.281 |
| height of the lamp | +3.0 mm | +3.9 mm |
| grip of the fingers (friction x force) | 0.3825 | 0.384 |

## The bulb is made of glass

It weighs 33 g, its glass is half a millimetre thick, and it breaks. `glass.py`

When the glass hits something, three things count: how fast it is, what it hits, and how much of the bulb's weight is behind the hit. From that follows the force. A thin glass shell gives way like a stiff spring, so the force is highest when all the energy of the fall sits in that spring. A fall of 20 cm onto wood gives 360 newtons, for half a thousandth of a second.

Every bulb gets its own strength, because no two are the same. Half of all bulbs break at 506 newtons. That comes from published tests with steel balls falling on real bulbs.

| a bulb falls on its glass from | 5 cm | 10 cm | 20 cm | 30 cm | 50 cm | 75 cm | 1 m |
|---|---|---|---|---|---|---|---|
| on wood: so many of 100 break | 0 | 4 | 19 | 37 | 64 | 81 | 90 |
| on tiles | 1 | 8 | 31 | 51 | 75 | 88 | 94 |

The bench is 84 x 50 cm with a tiled floor 75 cm below. The lamp stands about 12 cm from the edge. So a bulb that is let go at the wrong moment tips over, rolls, falls and breaks. The robot does not know how strong its bulb is, and nobody tells it.

For pictures the glass then falls into about 45 pieces, which are simulated on their own. `shards.py`

## What a result is worth

| what happens | reward |
|---|---|
| the lamp is lit, or the way out worked | +1 |
| **the bulb breaks** | **-10** |
| a hard hit that this bulb survived | -10 x the share of bulbs that would have broken |
| the bulb lies whole on the floor, out of reach | -1 |
| every second | -0.01 |

One broken bulb costs as much as ten finished jobs bring. The third line takes luck out of it: a strong bulb may survive a stupid move, but the move was still stupid. Every recording carries its rewards, also the ones in which the bulb breaks. `reward.py`

## The two models

Both are the same kind of small neural network, about 350,000 numbers. Input: 40 readings (where the hand is compared with the lamp and the bulb, how the bulb leans, the force in the wrist ...) and one sentence. Output: the next 8 decisions. `policy.py`

- The **task model** always hears "Screw the bulb into the lamp."
- The **recovery model** hears a way out, for example "Stand the fallen bulb up in its holder."

They learn by copying recordings. Three small things decide whether that works, and we learned them the hard way:

1. **Shorten the pauses.** A program stops at the end of every move until it is exact. Nothing in the picture of the moment says how long to wait. A model that learns to wait waits for ever. So of every pause only the last half second is used for learning.
2. **Close the fingers in time.** In the recording the decision "close" comes when the hand has already arrived. One moment earlier everything looks the same, but the lesson says "open". So the lesson is moved forward by a few millimetres.
3. **Average the plans.** At every decision the model makes a new plan for 8 decisions. What is done is the average of all plans that say something about this moment.

## Finding out what goes wrong

The first model learns from 40 normal jobs. Then it works in the twin, and once per job something bumps into the arm. The **monitor** looks twice a second and says when somebody has to step in, and why. `explore.py`, `monitor.py`

In 700 jobs in the twin 387 were finished. The others got stuck like this:

| what was wrong | how often |
|---|---|
| the bulb is at the lamp but does not go in | 104 |
| the bulb sits crooked in the lamp and does not turn | 66 |
| the bulb has fallen over | 61 |
| the bulb hangs askew in the fingers | 50 |
| the robot has lost the bulb | 26 |
| the bulb is half screwed in and does not turn further | 6 |

### The same monitor with eyes

`eyes.py` asks a vision-language model instead of the rules. It gets two camera pictures of three seconds ago and two of now, plus what the robot feels, and answers the same four questions. It works with every server that speaks the OpenAI format, for example Ollama on a laptop: `recovery-loop watch --eyes qwen3-vl:4b`.

![what the monitor sees](pictures/what_the_monitor_sees.jpg)

*Three moments, one per row. Left pair: three seconds ago, right pair: now. First row: the bulb does not go in. Second row: a bad grip. Third row: the bulb has just fallen off the lamp.*

How good is that? So far there was one small test, with Claude as the vision-language model on 12 moments whose answers were hidden: it was right all 12 times about whether somebody has to step in, and chose the same way out as the rules in 10. **No model that fits on a laptop has been tested yet**, and all scores in this project were made with the rules.

## Getting the ways out written

For every kind of trouble a language model gets a description of the moments and a list of moves it may use. It writes a short program. The program runs on 60 % of the moments, the language model reads what happened, and improves it. In the end the program is tested on the other 40 %. `agent.py`, `discover.py`

Every program comes with a small test, `finished`, that says whether its way out is really done. We forgot that at first, and it was the biggest mistake of the night: a robot that has lost its grip stands in a scene that is in order all the time, so doing nothing counted as a success.

If an old program already solves a new kind of trouble, it is taken over. That happened: four programs are enough for six kinds of trouble. All attempts, also the bad ones, are in [skill_log](skill_log).

Here the language model was Claude, in a chat, through the text-file way (`--brain files`).

## From programs to the recovery model

Every program is run on many stuck moments, each time with the hand shifted a little. Runs that end in a workable scene become recordings with the sentence of the way out. The recovery model learns from them. `collect.py`

Why not simply keep the programs? A program does only what somebody thought of, and a model could go on learning from everything that happens on the robot. That is the idea. In our four rounds it did not happen: the programs stayed better to the end, see [RESULTS.md](RESULTS.md).

## Practice: learning from broken bulbs

Until here the recovery model has only seen how it is done right. It does not know what happens if it lets go too early. So before it goes on the robot it practises in the twin. There a broken bulb costs nothing but a minus ten. `practice.py`

1. **Try.** 1,500 tries from the stuck moments. Every try gets a new bulb. The hand trembles a little, and now and then the fingers open at a random moment, so that it also sees what a mistake does.
2. **Judge.** A second small network, the judge, learns from all tries: if the hand does this now, how likely is it that it works, and how likely is it that the bulb breaks? So every moment of a try has a worth: *chance that it works, minus ten times the chance that the bulb breaks*.
3. **Find the mistake.** In a try that went wrong, the mistake is where the worth dropped most.
4. **Second chance.** The twin goes back to just before the mistake, and the program shows what would have been right there. The recovery model learns from it. This is done 400 times, and **how often a mistake comes up depends on what it costs**: one that would break every bulb comes up eleven times as often as one that only does not work.

![The robot lets go too early and the bulb breaks. Back to just before the mistake: this time it lifts the bulb into the hole first](pictures/second_chance.gif)

*One practice try and its second chance. The bulb stands on the rim of the lamp, not in the hole. The fingers open, it tips over and breaks on the floor. In the second chance the bulb is lifted off the rim and set into the hole first.*

Does this work, and is it really the penalty? That was the third experiment: [RESULTS.md](RESULTS.md).

## The rounds

Now the robot world. Four stations work, ten jobs each per round. `loop.py`

```
the task model works
    lamp lit                      -> recording goes to "success"
    nothing out of place, but it
    does not get on               -> the person does the rest        -> "expand"
    something out of place        -> this attempt is put aside ("failed")
        known way out             -> the recovery model gets 25 s    -> "auto", if it worked
        otherwise, or if it failed-> the person shows the way out    -> "recover"
    stuck twice in one job        -> the person does the rest        -> "expand"
```

**Homework.** Every try of the recovery model that failed on the robot is set up again in the twin: everything stands where it stood, but with the physics of the twin. The program shows the way out from there, many times and each time a little different: the hand is shifted, a fallen bulb lies somewhere else. So the new recordings are about exactly what the recovery model could not do. This costs computer time, but no robot time and no person. `homework` in `collect.py`

After every round both models are trained again: the task model with success + expand, the recovery model with recover + auto + homework. `campaign.py`

## The tests

At the end everybody gets the same starts, in the robot world, and nobody helps. `exam.py`, `scores.py`. What counted as passed was written down before: [PASS_MARKS.md](PASS_MARKS.md).
