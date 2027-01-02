# How the four programs were written

Claude (Opus 5.6) played the coding agent, through the text-file way of `agent.py` (`--brain files`). For every kind of trouble it got the question in `first_question.md`, wrote a program, read how it did on the moments it may work on, and wrote the next one.

- `attempt_*.py` are all versions that were tried in that run, `log.json` has the result of each.
- `table.json` is the result of the whole search: which trouble happened how often, and which programs help.

The table below was measured again with the final programs, on the 40 % of the moments that were kept back during the writing.

| trouble | way out | scene workable again | robot then finished the job | seconds |
|---|---|---|---|---|
| the bulb is at the lamp but does not go in | Lift the bulb off the rim and line it up again. | 42 of 42 | 42 of 42 | 5 |
| the bulb sits crooked in the lamp and does not turn | Set the crooked bulb straight in the lamp. | 24 of 27 | 24 of 27 | 7 |
| the bulb sits crooked in the lamp and does not turn | Lift the bulb off the rim and line it up again. | 21 of 27 | 21 of 27 | 6 |
| the bulb has fallen over | Stand the fallen bulb up in its holder. | 22 of 25 | 15 of 25 | 13 |
| the bulb hangs askew in the fingers | Lift the bulb off the rim and line it up again. | 13 of 20 | 13 of 20 | 6 |
| the bulb hangs askew in the fingers | Set the crooked bulb straight in the lamp. | 13 of 20 | 13 of 20 | 7 |
| the robot has lost the bulb | Take a new grip on the bulb. | 8 of 11 | 7 of 11 | 4 |
| the robot has lost the bulb | Stand the fallen bulb up in its holder. | 7 of 11 | 3 of 11 | 14 |
| the bulb is half screwed in and does not turn further | Take a new grip on the bulb. | 3 of 3 | 3 of 3 | 3 |
| the bulb is half screwed in and does not turn further | Lift the bulb off the rim and line it up again. | 3 of 3 | 3 of 3 | 3 |

Some things were changed after that run. The first two because the recovery model could not learn from the recordings of the programs, the other two because they were mistakes (see [PASS_MARKS](../PASS_MARKS.md)):

- `carry_upright`, one of the moves, no longer insists on tenths of a millimetre where nothing is near.
- The program that stands the bulb up can now be called when the bulb is already in the fingers, and of all ways the arm can go it takes the one with the least turning, so that similar scenes are solved in a similar way.
- Turning the wrist back for a new grip went a quarter turn too far and came back. Repaired in `turn_to`.
- Every program now has a test, `finished`, that says whether its way out is really done. "Workable again" in the table means: that test and the general one are both passed.

So the newest version of that program in `recovery_loop/skills/known/` is not among the attempts here.
