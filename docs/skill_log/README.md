# How the four programs were written

Claude (Opus 5.6) played the coding agent, through the text-file way of `agent.py` (`--brain files`). For every kind of trouble it got the question in `first_question.md`, wrote a program, read how it did on the moments it may work on, and wrote the next one.

- `attempt_*.py` are all versions that were tried in that run, `log.json` has the result of each.
- `table.json` is the result of the whole search: which trouble happened how often, and which programs help.

The table below was measured again with the final programs, on the 40 % of the moments that were kept back during the writing.

<!-- table -->

Two things were changed after that run, because the recovery model could not learn from the recordings of the programs:

- `carry_upright`, one of the moves, no longer insists on tenths of a millimetre where nothing is near.
- The program that stands the bulb up can now be called when the bulb is already in the fingers, and of all ways the arm can go it takes the one with the least turning, so that similar scenes are solved in a similar way.

So the newest version of that program in `recovery_loop/skills/known/` is not among the attempts here.
