# How real is this, and what do we need next?

We make the simulation as real as we can, for two reasons. The robot should learn what it would have to learn with real things. And only a simulation that tries to be real shows where our set of tools ends. This page is about the second reason.

All numbers were measured in this project, unless a source is named.

## How real is each part?

| part | how it works here | what that means |
|---|---|---|
| The glass | Weight and thickness from data sheets. The force of a hit from the physics of a thin glass shell. The strength from three published tests, different for every bulb. See [glass.py](../recovery_loop/glass.py) | As good as it gets without bulbs of our own. But three tests are few, and nobody has dropped *our* bulb |
| Falling, rolling, bouncing | The physics engine MuJoCo, with finer steps while the bulb flies | How well a bulb bounces and how far it rolls is our guess, and that decides whether it reaches the edge of the bench |
| The pieces | About 45, simulated, only for the pictures | Nobody learns from them. For the robot the story is over when the glass breaks |
| The grip | Real friction between two flat pads and the glass | Real rubber bends and sticks. Ours does not |
| The screw thread | A rule: a bulb that leans more than 3 degrees when the thread catches gets jammed, and comes free when it is turned back. See the top of [world.py](../recovery_loop/world.py) | A real thread can also be damaged, or catch badly for other reasons |
| The eyes | The robot gets 40 numbers: where things are, how they lean. They are about half a millimetre and half a degree wrong | **Seeing is taken for granted.** No camera picture is used. The exported data has pictures, so that models that see can be trained on it |
| Touch | The width of the fingers and the force in the wrist | The robot does not feel that the bulb starts to slip, or that it only stands on the rim |
| The robot | A second simulation with other physics plays the real robot | Nothing here proves that it works on a real one |
| The person | A script that sees the true state, with a trembling hand | Real people are slower and make other mistakes |
| The monitor | Rules, made for this one job | They would have to be written anew for another job. One that asks a vision-language model is included, but the scores are made with the rules |
| The job | One bulb, one lamp, one bench | The ways out can not be shown to work in other jobs |

## What the breaking bulb taught us about our tools

### 1. A physics engine does not know how hard a hit is

Glass that hits wood is stopped within half a thousandth of a second. MuJoCo looks at the world every two thousandths, and it lets things sink into each other a little and pushes them apart softly. For holding and pushing that is fine. For a hit it is not:

| a bulb falls on wood from | the force, from the physics of glass | what MuJoCo says with its standard contacts | what it says in our world, which is stiffer and has finer steps | so many of 100 bulbs break |
|---|---|---|---|---|
| 5 cm | 173 N | 3 N | 36 N | 0 |
| 20 cm | 360 N | 7 N | 98 N | 19 |
| 50 cm | 580 N | 11 N | 120 N | 64 |
| 75 cm | 717 N | 14 N | 155 N | 81 |

(`python tools/how_hard_is_a_hit.py`) With standard contacts the engine is wrong by a factor of fifty. So we take only the speed from it and calculate the force ourselves.

That matters beyond our bulb. If a robot shall learn not to break things, the simulation has to know when something breaks. [OopsieVerse](https://arxiv.org/abs/2606.31993), a benchmark from 2026 that adds damage to household simulations, compares the engine's contact forces with limits that the user sets for every object. That shows which of two robots is rougher. It does not tell at what height a real glass breaks.

### 2. It also does not know that things break

Breaking is something we had to add: a strength for every bulb, and a moment from which the bulb is gone. Cracks, stress in the glass and the way it splits are not simulated. For learning that is not needed. The robot has to know *that* it breaks and *what it did* before that.

### 3. Nearly all bulbs break on the floor

In the first 1,500 practice tries 51 bulbs broke, 50 of them on the floor: the bulb tips over, rolls to the edge and falls. On a real bench a raised edge of a centimetre would save most of them. It is worth asking that first, before teaching the robot anything.

@@MATTERS@@

### 5. Two processor cores are enough for this, and not for much more

One core simulates about 25 seconds of robot time per second. 1,500 tries took 4.6 minutes on two cores. That is enough because the robot does not search by itself: it copies programs, and practice only shows it where it goes wrong. Learning by trial and error from nothing takes millions of tries.

Graphics cards do that. In a [comparison from December 2026](https://arxiv.org/abs/2612.12431) the graphics-card version of MuJoCo made 27 million steps per second in a simple scene, and the normal one 3.6 million on 24 cores. (Both let the box sink 12 mm into the floor. Fast is not the same as real.) Our thread rule and our glass check are written in Python and would have to be rewritten for that.

## What we need next, in this order

| | what for | what it costs |
|---|---|---|
| 1. **Ten bulbs, a kitchen scale and a phone with slow motion.** Drop the bulbs one after the other into a box, with glasses and gloves on, 5 cm higher every time until each breaks. Film one rolling and one bouncing | The strength, the weight, the bounce and the rolling of our own bulb, instead of three old tests and two guesses. In the code: `Bulb` in `glass.py`, `BOUNCE` in `world.py` | an afternoon and ten bulbs |
| 2. **A real arm and a camera** | The first real "robot world". The loop stays as it is: three test movements for the twin, then the same rounds. Only `robot_world()` is replaced | a kit of the small SO-101 arm, about Rs 30,000. It has five joints instead of seven, so its first job has to be a simpler one |
| 3. **Eyes.** Where is the bulb, and how does it lean, from camera pictures, with the error measured | @@EYES@@ | work, and a graphics card for training |
| 4. **Touch.** Force in the fingers, or a soft sensor on the pads | To feel that the bulb stands on the rim or begins to slip, *before* the fingers open | a gripper with touch can be built for about $150 ([TF-Gripper](https://arxiv.org/abs/2602.10013), 2026) |
| 5. **A graphics card, or hours on one** | Models that see, and thousands of worlds at the same time | a grant, or a few dollars per training |
| 6. **Other things that break, spill or bend** | To see whether the loop works for more than one bulb | work |

What we do not need now: a more exact simulation of the cracks.
