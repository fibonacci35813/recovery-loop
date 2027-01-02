"""A language model writes the ways out.

The loop, as in the Recova paper: show the model a kind of failure, let it write a program, run that program in the twin on
many moments of this kind, tell it what happened, let it improve the program. A program is kept if it brings back a workable
scene often enough, also on moments it was not developed on.

Who answers the questions?
    files       writes the question to a file and waits for an answer file. Paste it into any chat, no key needed
    openai      any server that speaks the OpenAI chat format, for example Ollama on your own computer
    anthropic   the Anthropic API (needs ANTHROPIC_API_KEY)
"""
from __future__ import annotations

import ast
import json
import os
import re
import time
import urllib.request
from dataclasses import replace

import numpy as np

from . import try_skill
from .skills import HERE as SKILLS
from .skills import moves
from .skills.moves import Hand  # noqa: F401

RULES = """You write one recovery program for a robot arm in a simulation.

THE JOB. A Franka arm grips a light bulb (6 cm wide, 11 cm long) that stands in a holder, carries it to a lamp, sets its metal
cap into the hole (1.5 mm of play) and screws it in clockwise (seen from above), 2.5 turns. With the hand pointing down, `turn` in
hand_rot(lean, turn) goes from +1.55 (start of a grip) down to -1.75 (end): then a person lets go, turns the hand back to +1.55 and takes a new
grip. (The "wrist angle" in the reports is minus that, in degrees.) The motor has a hard stop at about turn = -3.6. If the bulb leans by more
than 3 degrees when the thread catches, it jams after 50 degrees of turning. Turned back by the same amount, it comes free.
Sizes: the bulb is gripped 70 mm above its metal tip. The glass is a ball of 30 mm radius around that point. The hole of the lamp is
80 mm above the table (z = 0.080), the holder ring is 22 mm high. Lengths in metres, angles in radians, z is up, the robot stands at (0, 0).
A lying bulb is not level: its glass lifts it, the axis points about 17 degrees up towards the glass.

THE FAILURE you have to deal with: {reason}.

YOUR PROGRAM is one Python file with these two things at the top level (small helper functions are fine):

INSTRUCTION = "one short sentence in the imperative that names the way out"

def way_out(h):     # the program. It must end with a workable scene: either the bulb stands upright in the holder and the open hand is
    ...             # clear of it, or the hand holds the bulb upright (bulb against hand below 6 degrees) above the lamp or high up
                    # (fingertips above 20 cm), or the hand holds it straight in the hole. Do not do the rest of the job.
                    # Keep what is already done if you can: do not carry the bulb back if it can be set right where it is.
                    # It may also be called in the middle of its own way, for example with the bulb already in the fingers:
                    # look first what is left to do.
                    # You have {seconds:.0f} seconds of robot time.

`np` and everything in the list below is already there. Do not import anything.

{moves}

h.look() returns a Reading: bulb (position of the metal tip), axis (unit vector from tip to glass), grip (where to hold the bulb),
lamp (middle of the hole), holder (its middle at table height), hand, hand_R (rotation matrix, third column = where the hand points,
second column = line along which the fingers close), gap (distance between the fingers, 0.08 = open, 0.06 = holding the bulb), wrist, torque,
held, lean, askew (angle between bulb and hand), aside (distance of the tip from the middle of the hole), depth (how deep the tip is in the hole).
Helpers: UP, DOWN (hand pointing straight down), unit(v), frame(points, fingers) -> rotation, Rz(angle), rot(vector), hand_rot(lean, turn),
lean_and_turn(R) -> (lean x, lean y), turn of a hand that points roughly down. h.p, h.R = last command, h.y.closed = fingers told to close.
The readings are slightly wrong, like a camera: about 0.5 mm and 0.5 degrees.
"""

FIRST = """
SOME MOMENTS at which this happened ({n} in total for development):
{moments}

Answer with the whole file in one ```python block.
"""

AGAIN = """
Your last program (attempt {k}): {summary}
{details}

Here it is again:
```python
{code}
```
Improve it. Answer with the whole file in one ```python block.
"""

ALLOWED = {"np"} | {n for n in dir(moves) if not n.startswith("_")}


def check(code: str):
    """A simple guard, not a prison: no imports, no files, no double-underscore tricks, only the expected names."""
    tree = ast.parse(code)
    names = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            names.add(node.name)
        elif isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) for t in node.targets):
            names |= {t.id for t in node.targets}
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            pass
        else:
            raise ValueError(f"line {node.lineno}: only INSTRUCTION, way_out and small helpers are allowed at the top level")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global)):
            raise ValueError(f"line {node.lineno}: imports are not allowed")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError(f"line {node.lineno}: names that start with _ are not allowed")
        if isinstance(node, ast.Name) and (node.id.startswith("__") or node.id in {"open", "exec", "eval", "compile", "input", "getattr", "setattr", "globals", "vars", "breakpoint"}):
            raise ValueError(f"line {node.lineno}: {node.id} is not allowed")
    missing = {"INSTRUCTION", "way_out"} - names
    if missing:
        raise ValueError(f"missing: {', '.join(sorted(missing))}")


def as_file(code: str, note="") -> str:
    """the answer, with the one import line every way out needs"""
    head = '"""' + note.strip() + '"""\n' if note else ""
    return f"{head}import numpy as np\n\nfrom recovery_loop.skills.moves import *  # noqa: F401,F403\n\n{code.strip()}\n"


def code_in(answer: str) -> str:
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", answer, re.S)
    code = max(m, key=len) if m else answer
    return "\n".join(x for x in code.splitlines() if not re.match(r"\s*(from recovery_loop\.skills\.moves import|import numpy as np)", x))


# ---------------------------------------------------------------- who answers
class Files:
    def __init__(self, folder, wait=24 * 3600):
        self.folder, self.wait, self.k = folder, wait, 0
        os.makedirs(folder, exist_ok=True)

    def ask(self, system, user):
        self.k += 1
        q, a = (os.path.join(self.folder, f"{x}_{self.k}.md") for x in ("question", "answer"))
        with open(q, "w") as f:
            f.write(system + "\n" + user)
        print(f"question: {q}\nwaiting for the answer in {a}", flush=True)
        t = time.time()
        while not os.path.exists(a):
            if time.time() - t > self.wait:
                raise TimeoutError("no answer file")
            time.sleep(1)
        time.sleep(.5)
        return open(a).read()


class OpenAI:
    """Ollama: url http://localhost:11434/v1 and the name of a model you have pulled"""

    def __init__(self, model, url="http://localhost:11434/v1", key=None):
        self.model, self.url, self.key = model, url.rstrip("/"), key or os.environ.get("OPENAI_API_KEY", "none")

    def ask(self, system, user, images=()):
        part = [{"type": "text", "text": user}] + [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{x}"}} for x in images]
        body = dict(model=self.model, temperature=0, messages=[dict(role="system", content=system), dict(role="user", content=part if images else user)])
        r = _post(self.url + "/chat/completions", body, {"Authorization": f"Bearer {self.key}"})
        return r["choices"][0]["message"]["content"]


class Anthropic:
    def __init__(self, model="claude-opus-5-6", key=None):
        self.model, self.key = model, key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.key:
            raise RuntimeError("set ANTHROPIC_API_KEY first")

    def ask(self, system, user, images=()):
        part = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": x}} for x in images] + [{"type": "text", "text": user}]
        body = dict(model=self.model, max_tokens=8000, system=system, messages=[dict(role="user", content=part)])
        r = _post("https://api.anthropic.com/v1/messages", body, {"x-api-key": self.key, "anthropic-version": "2023-06-01"})
        return "".join(x.get("text", "") for x in r["content"])


def _post(url, body, headers):
    q = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(q, timeout=600) as f:
        return json.loads(f.read())


def who(kind, model=None, url=None, folder="runs/agent"):
    if kind == "files":
        return Files(folder)
    if kind == "openai":
        return OpenAI(model or "qwen3-coder", url or "http://localhost:11434/v1")
    if kind == "anthropic":
        return Anthropic(model or "claude-opus-5-6")
    raise ValueError(kind)


# ---------------------------------------------------------------- the loop
def write_skill(reason, develop, check_on, brain, out, model=None, attempts=5, enough=.6, goal=.95, physics=None, log=print):
    """develop: moments to work on. check_on: moments kept back. out: folder for the program and the log of all attempts.
    goal: good enough to stop improving. enough: good enough to be kept after the last attempt"""
    os.makedirs(out, exist_ok=True)
    system = RULES.format(reason=reason, seconds=try_skill.TIME, moves=moves.__doc__.strip())
    from .robot import Try
    from .twin import TWIN_SIGHT, world
    from .world import Physics
    shown = []
    for m in develop[:6]:
        here = Physics(**m["world"]["physics"])
        shown.append("- " + try_skill.describe(Try(world(here, replace(TWIN_SIGHT, lamp_height=here.lamp_height)), moment=m)))
    user = FIRST.format(n=len(develop), moments="\n".join(shown))
    best, history = None, []
    for k in range(1, attempts + 1):
        try:
            code = code_in(brain.ask(system, user))
        except TimeoutError:
            if best is None:
                raise
            break                                                   # nobody has a better idea: the best one so far counts
        path = os.path.join(out, f"attempt_{k}.py")
        try:
            check(code)
            with open(path, "w") as f:
                f.write(as_file(code))
            R = try_skill.test(path, develop, model=model, physics=physics)
            line, good = try_skill.summary(R), float(np.mean([r["good"] for r in R]))
            rank = (good, float(np.mean([r.get("finished", False) for r in R])), -float(np.mean([r["seconds"] for r in R])))     # equally good: the quicker one
            bad = [r for r in R if not r["good"]][:6]
            details = "Moments where the scene was NOT workable afterwards:\n" + "\n".join(f"- {r['end']} after {r['seconds']} s. Before: {r['before']}\n  After: {r['after']}" for r in bad) if bad else "It worked every time."
        except (ValueError, SyntaxError) as e:
            line, good, details, rank = f"not accepted: {e}", 0., "", (0., 0., 0.)
        log(f"attempt {k}: {line}")
        history.append(dict(attempt=k, result=line, share=good))
        if best is None or rank > best[1]:
            best = (k, rank, code)
        if good >= goal:
            break
        user = AGAIN.format(k=k, summary=line, details=details, code=code)
    k, (good, *_), code = best
    kept = good >= enough
    result = dict(reason=reason, attempts=history, best=k, developed_on=len(develop), share=good, kept=kept)
    if os.path.exists(os.path.join(out, f"attempt_{k}.py")):
        R = try_skill.test(os.path.join(out, f"attempt_{k}.py"), check_on, model=model, physics=physics)
        result.update(checked_on=len(check_on), check=try_skill.summary(R), check_share=float(np.mean([r["good"] for r in R])) if R else None)
        log(f"on {len(check_on)} moments it was not developed on: {result['check']}")
    with open(os.path.join(out, "log.json"), "w") as f:
        json.dump(result, f, indent=1)
    return result, os.path.join(out, f"attempt_{k}.py")


def found_folder():
    return os.path.join(SKILLS, "found")
