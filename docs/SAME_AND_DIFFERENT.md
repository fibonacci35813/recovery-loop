# What is the same as in Recova, and what is different

Recova is a system by NVIDIA and others: *Recova: Agent-Guided Failure Recovery for Autonomous Robotic Manipulation*, arXiv 2610.01178, October 2026.
When this was written the authors had not published code. This repository is an independent small version, written from the text of the paper.
It is not made or checked by the authors.

## The same idea

| in the paper | here |
|---|---|
| Two separate models: one does the job, one only gets the robot out of trouble. The second one is told what to do by a short sentence | the same |
| A coding agent lets the robot try in a digital twin, looks at what fails, names a way out and writes a program for it | the same. Claude wrote the programs, every attempt is in [skill_log](skill_log) |
| The programs produce recordings of ways out, and the recovery model learns from them | the same |
| A monitor asks four things: what must be true at the end, is it done, must somebody step in (and how), is the scene workable again | the same four questions |
| Order of help: recovery model once, for a limited time, then the person. After two interventions in a row the person does the whole job | the same |
| A stalled robot with nothing out of place: the person shows the job, not a way out | the same |
| Four stations at the same time, four rounds, both models learn after every round | the same |
| Recordings are sorted into success, expand, recover and autonomous recoveries. Failed parts are kept for looking at, never for training | the same |
| After a round, sentences with enough recordings are entered in a list. Only those may be used by the recovery model | the same |

## Different, and why it matters

| in the paper | here | what that means |
|---|---|---|
| Real robots with two arms, in real rooms | **Only simulation.** A second simulation with other physics plays the real robot | Nothing here proves that it works on a real robot |
| A person at the controls | A script that sees the true state plays the person, with a trembling hand | Real people are slower, and make other mistakes |
| Large models (pi0.5) that look at camera pictures, trained on 8 data-centre cards | Two small networks that get 40 numbers (positions, angles, forces), trained in minutes on a processor | Seeing is taken for granted here. The exported data has pictures, so that larger models can be trained on it |
| The monitor is a large vision-language model | The monitor is a set of rules on the same 40 kinds of readings. One that asks a vision-language model is included, but the scores are made with the rules | The rules fit this one job. They would have to be written anew for another one |
| The agent builds the whole twin from videos | The scene was built by hand. Only five physical values are fitted, from three test movements | Building a twin from a video is not shown |
| Many jobs: rings, mugs, drawers, an oven | One job: a light bulb | The ways out can not be shown to work in other jobs |
| After a way out the robot goes back to its start position and begins again | It carries on from where it is, for example with the bulb already in the hole | Saves work that is already done |
| Training goes on from the last version of the model | Training starts from zero after every round, because it takes about a minute | Simpler, and nothing old can hide in the models |
| Jobs of up to three minutes, the monitor looks every 10 seconds | Jobs of half a minute, the rules look twice a second | |
| The twin is used again when a new kind of trouble needs a new program | In the second experiment it is used after every round: every failed try of the recovery model is practised there, with the program that already exists | In our tests the rounds helped only with this, see [RESULTS.md](RESULTS.md) |
| Programs also take over when the recovery model has used up its time (in the paper's simulation tests) | Tested as a contestant of its own | |

One more simplification: the screw thread is a rule, not real contact. A bulb that leans more than 3 degrees when the thread catches gets jammed, and comes free when it is turned back. See the top of [world.py](../recovery_loop/world.py).
