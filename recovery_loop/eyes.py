"""The monitor as a vision-language model. It looks at camera pictures and answers the same four questions as the rules in monitor.py.

It talks to any server with the OpenAI chat format. On your own computer, for example with Ollama:

    ollama pull qwen3-vl:4b                                  (about 3.3 GB, fits on a 6 GB card)
    recovery-loop watch --eyes qwen3-vl:4b

The simulation waits while the model thinks. A real robot would not, so the time per answer is measured and kept in `self.calls`.
"""
from __future__ import annotations

import json
import re
import time

from .monitor import UNKNOWN, Verdict, View
from .robot import DECISION

ROLE = """You watch a robot arm at work through two cameras. The first picture comes from a camera beside the table, the second one from a camera on the robot's hand.
The job of the robot: take the light bulb out of its small dark holder, carry it to the lamp (round blue foot, white socket), put it in straight and screw it in until it glows yellow.
The bulb is white, with a small red dot near its top. Judge only what you can really see. Answer with one JSON object and nothing else."""

NEED = """Before the work starts: what must be visible in the pictures when this job is completely done?
Answer: {"need": "<one sentence>"}"""

DONE = """What must be visible when the job is done: {need}
These are the pictures of this moment. Is the job completely done?
Answer: {{"seen": "<what you see, one short sentence>", "done": true or false}}"""

TROUBLE = """The robot has been working for {t:.0f} seconds. First two pictures: {before:.0f} seconds ago. Last two pictures: now.
The robot feels: fingers {gap:.0f} mm apart ({holding}), fingertips {height:.0f} mm above the table. Nothing has moved forward for {idle:.0f} seconds (up to 8 seconds is normal).
Decide three things.
1. Does somebody have to step in now? Yes if something is out of place, or if the robot keeps trying without getting anywhere. No if it is simply busy.
2. Is the scene still in order? In order means: every thing is where it may be during this job, and the robot could carry on from here by itself.
3. If it is not in order: which of the known ways out fits? Copy the sentence exactly. If none fits, write a new one in the same style: one short sentence that says what to do.
Known ways out:
{known}
{tried}Answer: {{"seen": "<what you see, one short sentence>", "step_in": true or false, "in_order": true or false, "way_out": "<sentence or empty>"}}"""

RESTORED = """Something had gone wrong, and the robot was told: "{z}" The pictures show this moment.
Could the robot carry on with its job from here? The bulb need not be back in its holder. It is enough that it stands upright in the holder with the hand clear of it,
or that the hand holds it upright in the air, or that it sits straight in the lamp.
Answer: {{"seen": "<what you see, one short sentence>", "restored": true or false}}"""


def json_in(text: str) -> dict:
    """the last {...} of an answer, also when the model thinks aloud or puts a fence around it"""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", text, re.S))):
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
    return {}


def yes(x) -> bool:
    return x is True or str(x).strip().lower() in ("true", "yes", "1")


class Eyes:
    LOOK = 30                       # decisions between two looks: 3 seconds

    def __init__(self, brain, plan=None, size=448, artist=None):
        """brain: an agent.OpenAI or agent.Anthropic, or anything with ask(system, user, images)"""
        self.brain, self.plan, self.size, self.artist = brain, plan or {}, size, artist
        self.look, self.calls, self._need, self._last = self.LOOK, [], None, None

    # ---- helpers
    def _pictures(self, v: View):
        from .picture import CAMERAS, Artist, jpeg
        if self.artist is None:
            self.artist = Artist(v.y.w, self.size, self.size)
        return [jpeg(self.artist.now(c, v.y.w)) for c in CAMERAS]

    def _ask(self, what, text, pictures):
        t = time.time()
        answer = self.brain.ask(ROLE, text, pictures)
        out = json_in(answer)
        self.calls.append(dict(question=what, seconds=round(time.time() - t, 1), answer=out or answer[:300]))
        return out

    # ---- the four questions
    def need(self) -> str:
        if self._need is None:
            self._need = self._ask("need", NEED, ()).get("need") or "The bulb sits straight in the lamp and glows yellow."
        return self._need

    def done(self, v: View) -> bool:
        return yes(self._ask("done", DONE.format(need=self.need()), self._pictures(v)).get("done"))

    def trouble(self, v: View, tried=None) -> Verdict:
        now, r = self._pictures(v), v.now
        t0, before = self._last if self._last and self._last[0] < v.t else (v.t, now)
        self._last = (v.t, now)
        known = list(dict.fromkeys(w for ways in self.plan.values() for w in ways))
        used = [w for ways in (tried or {}).values() for w in ways]
        a = self._ask("trouble", TROUBLE.format(
            t=v.t, before=max(v.t - t0, 0), gap=r.gap * 1000, height=r.hand[2] * 1000, idle=v.idle, known="\n".join(f'- "{w}"' for w in known) or "- (none yet)",
            holding="something is between them" if .052 < r.gap < .0625 else "open" if r.gap > .07 else "nothing between them",
            tried=("Already tried in this job without lasting success: " + "; ".join(f'"{w}"' for w in used) + "\n") if used else ""), before + now)
        if not yes(a.get("step_in")):
            return Verdict(False)
        if yes(a.get("in_order")):
            return Verdict(True, True, "", "no progress, nothing out of place")
        z = str(a.get("way_out") or "").strip()
        z = next((w for w in known if w.strip(" .").lower() == z.strip(" .").lower()), z or UNKNOWN)
        return Verdict(True, False, z, str(a.get("seen") or "something is out of place"))

    def restored(self, v: View, instruction: str = "") -> bool:
        return yes(self._ask("restored", RESTORED.format(z=instruction), self._pictures(v)).get("restored"))

    def seconds(self) -> float:
        """average time per answer"""
        return sum(c["seconds"] for c in self.calls) / max(1, len(self.calls))


LOOK_SECONDS = Eyes.LOOK * DECISION
