"""The library of ways out.

One file per way out, with three things in it:
    INSTRUCTION    one short sentence. It is the name of the way out, and the recovery model is told this sentence
    way_out(h)     the program, written with the moves in moves.py (h is a moves.Hand)
    finished(r)    is this way out really done? (r is a robot.Reading). Without it, a scene that was never in disorder, for example
                   a robot that has only lost its grip, would count as repaired before anything was done

plan.json says which ways out to try for which kind of trouble, the best one first.

    known/    came with this project (written by Claude in the loop of agent.py, the log is in docs/skill_log)
    found/    written on your computer. Loaded in the same way
"""
from __future__ import annotations

import importlib.util
import json
import os
from dataclasses import dataclass
from typing import Callable

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDERS = [os.path.join(HERE, "known"), os.path.join(HERE, "found")]


@dataclass
class Skill:
    name: str
    instruction: str
    way_out: Callable
    file: str
    finished: Callable | None = None


def read_skill(path) -> Skill:
    name = os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location(f"_way_out_{name}", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return Skill(name, m.INSTRUCTION, m.way_out, path, getattr(m, "finished", None))


def library(folders=None) -> dict[str, Skill]:
    """instruction -> way out"""
    out = {}
    for d in folders or FOLDERS:
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.endswith(".py") and not f.startswith("_"):
                    s = read_skill(os.path.join(d, f))
                    out[s.instruction] = s
    return out


def read_plan(folders=None) -> dict[str, list[str]]:
    """kind of trouble -> instructions, the best one first"""
    out = {}
    for d in folders or FOLDERS:
        p = os.path.join(d, "plan.json")
        if os.path.exists(p):
            with open(p) as f:
                for reason, ways in json.load(f).items():
                    out[reason] = ways + [w for w in out.get(reason, []) if w not in ways]
    return out
