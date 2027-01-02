"""Step 4 of the loop: several robot stations work, get stuck, get out, and everything that was learned goes into the next round.

What happens in every job, and after every round:

    until the job is done:
        the task model works. The monitor looks twice a second.
        done?                      -> the recording goes into "success"
        something is wrong?        -> the recording of this attempt is put aside (never trained on)
            nothing out of place   -> the person finishes the job                       -> "expand"
            a known way out        -> the recovery model tries it once, 25 s at most    -> "auto", if it is done and the scene is workable
            not known, or failed   -> the person does only the way out                  -> "recover"
        stuck twice in one job?    -> the person does the rest of the job               -> "expand"

After the round: task model     <- old recordings + success + expand
                 recovery model <- old recordings + recover + auto
                                   + homework: every failed try of the recovery model is practised in the twin (collect.py)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

import numpy as np

from .demos import JOB
from .mishaps import knock
from .monitor import UNKNOWN, Rules, Verdict, View
from .person import Person, Tremble
from .policy import Pilot, revive
from .recording import Recording
from .robot import DECISION, DOWN, Try, toward, toward_rot
from .skills import library, read_plan
from .skills.moves import BulbGone, Hand, OutOfTime, Stop
from .twin import robot_world
from .world import Physics


@dataclass
class Rulebook:
    """the numbers of the loop"""
    look: int = 5                     # decisions between two looks of the monitor: 0.5 s
    attempt: int = 600                # longest attempt: 60 s
    way_out: int = 250                # longest way out: 25 s
    patience: int = 2                 # after so many interventions in one job the person does the rest
    stations: int = 4                 # robots working at the same time
    jobs: int = 10                    # jobs per station and round
    rounds: int = 4
    enough: int = 20                  # recordings of a way out before the recovery model may use it
    knocks: float = 1.0               # share of jobs in which the arm gets knocked once


@dataclass
class Brains:
    """who decides what"""
    task: dict                        # weights of the task model
    recovery: dict | None = None      # weights of the recovery model
    registered: tuple = ()            # instructions the recovery model has learned
    ways_out: str = "model"           # "model", "program", or "model then program"
    person: bool = True               # is somebody there to help?
    monitor: object = None            # None: the rules


@dataclass
class Job:
    """everything that happened in one job"""
    seed: int
    done: bool = False
    gone: bool = False                # the bulb broke, or lies on the floor
    broken: dict | None = None        # what broke it
    hit: float = 0.                   # the hardest hit on the glass in this job, in newtons
    seconds: float = 0.
    person_seconds: float = 0.
    events: list = field(default_factory=list)
    recordings: list = field(default_factory=list)
    failures: list = field(default_factory=list)            # the moments at which the recovery model tried and failed: homework for the twin

    tell: object = field(default=None, repr=False)      # called with every event, for watching

    def note(self, y, what, **k):
        self.events.append(dict(t=round(y.n * DECISION, 1), what=what, **k))
        if self.tell:
            self.tell(self.events[-1])


class Station:
    """one robot, one table, one job after the other"""

    def __init__(self, w, brains: Brains, book: Rulebook, keep=True, tag=None):
        self.w, self.b, self.book, self.keep, self.tag = w, brains, book, keep, tag or {}
        self.task = Pilot(revive(brains.task), JOB)
        self.rec = Pilot(revive(brains.recovery), UNKNOWN, fade=.9) if brains.recovery else None
        self.programs = library()
        self.rules = Rules(read_plan())
        self.monitor = brains.monitor or self.rules
        self.look = getattr(self.monitor, "look", None) or book.look      # a large model needs more time, so it looks less often
        self.see, self.tell, self.doing = None, None, ""                  # for films: what is going on, in words

    # ---------------------------------------------------------------- one job
    def work(self, seed=None, moment=None, limit=1800, knock_at=None, r=None) -> Job:
        """limit: the whole job may take this many decisions. knock_at: decision at which the arm gets bumped"""
        y = Try(self.w, seed, moment)
        self.w.on_step = self.see
        j = Job(seed if seed is not None else moment.get("seed", -1), tell=self.tell)
        self.hand = Tremble(np.random.default_rng((seed or 0) + 5))
        stuck, tried = 0, {}
        while not y.done and y.n < limit and not y.w.gone():
            if stuck >= self.book.patience and self.b.person:
                self._person_finishes(y, j)
                stuck = 0
                continue
            verdict = self._attempt(y, j, limit, knock_at, r, tried)
            if verdict is None:
                break                                              # done, or the bulb is gone, or the whole job ran out of time
            stuck += 1
            if stuck > 20:
                break
            if not verdict.intact:
                self._way_out(y, j, verdict, tried)
            elif self.b.person:
                self._person_finishes(y, j)
                stuck = 0
        j.done, j.gone, j.broken, j.hit, j.seconds = bool(y.done), y.w.gone(), y.w.broken, y.w.hardest, y.n * DECISION
        return j

    def _attempt(self, y, j, limit, knock_at, r, tried):
        """The task model works until the job is done or cannot go on (None), or until somebody has to step in (the verdict)."""
        parts = [self._record(y, "success", JOB, "model")]
        self.doing = f"Task model: {JOB}"
        v = View(y)
        self.task.fresh()
        y.best, y.best_at, start = y.progress(), y.n, y.n
        verdict = None
        while y.n - start < self.book.attempt and y.n < limit and not y.w.gone():
            if y.n == knock_at:                                    # nobody should learn to knock, so the recording is cut here
                self._finish(y, parts)
                self.doing = "Somebody bumps into the arm"
                knock(y, r)
                j.note(y, "knocked")
                self.doing = f"Task model: {JOB}"
                parts.append(self._record(y, "success", JOB, "model"))
                self.task.fresh()
            y.go(*self.task.next(y))
            v.update(y)
            if y.n % self.look == 0 or (y.done and self.look == self.book.look):
                if self.monitor.done(v):
                    self._finish(y, parts)
                    j.recordings += [p for p in parts if p and len(p) > 2]
                    j.note(y, "done")
                    return None
                q = self.monitor.trouble(v, tried)
                if q.step_in:
                    verdict = q
                    break
        self._finish(y, parts)
        if verdict is None and y.n < limit and not y.w.gone():
            verdict = Verdict(True, True, "", "time over")
        if self.keep:                                              # kept for looking at, never for training
            j.recordings += [self._as_failed(p, verdict) for p in parts if p and len(p) > 2]
        if verdict:
            j.note(y, "stuck", reason=verdict.reason, instruction=verdict.instruction)
        else:
            self._note_end(y, j) or j.note(y, "the job ran out of time")
        return verdict

    @staticmethod
    def _note_end(y, j) -> bool:
        b = y.w.broken
        if b:
            j.note(y, f"the bulb {b['story']} and broke" if b["story"] != "was crushed" else "the bulb was crushed", newton=b["force"])
        elif y.w.gone():
            j.note(y, "the bulb lies on the floor")
        return y.w.gone()

    # ---------------------------------------------------------------- ways out
    def _way_out(self, y, j, q, tried) -> bool:
        """Returns True when the scene is workable again."""
        z = q.instruction
        used = tried.setdefault(q.reason, [])
        used.append(z)
        ways = self.b.ways_out.split(" then ")
        if "model" in ways and self.rec and z in self.b.registered and self._by_model(y, j, z, q.reason):
            return True
        if "program" in ways and z in self.programs and self._by_program(y, j, z, q.reason):
            return True
        return self._by_person(y, j, z, q.reason) if self.b.person else False

    def _by_model(self, y, j, z, reason):
        log = self._record(y, "auto", z, "model", reason)
        self.rec.tell(z)
        self.doing = f"Recovery model: {z}"
        v, good, start = View(y), False, y.moment() if self.keep else None
        y.p, y.R = y.w.hand_pos(), y.w.hand_R()
        for k in range(1, self.book.way_out + 1):
            y.go(*self.rec.next(y))
            v.update(y)
            if y.w.gone():
                break
            if (k % self.look == 0 and k >= 10) and self.monitor.restored(v, z):
                good = True
                break
        self._close(y, log, j, good, z, "recovery model")
        if start and not good:
            j.failures.append(dict(start, reason=reason, instruction=z, seed=j.seed))
        return good

    def _by_program(self, y, j, z, reason):
        log = self._record(y, "auto", z, "program", reason)
        self.doing = f"Program: {z}"
        try:
            self.programs[z].way_out(Hand(y, self.book.way_out * DECISION))
        except (OutOfTime, BulbGone):
            pass
        except Exception as e:                                     # a program somebody wrote may contain mistakes
            j.note(y, "error in the program", text=str(e)[:200])
        good = not y.w.gone() and self.monitor.restored(View(y), z)
        self._close(y, log, j, good, z, "program")
        return good

    def _by_person(self, y, j, z, reason):
        """The person does only the way out, not the rest of the job. It uses the same programs, but sees exactly and has a human hand.
        If that fails twice, it puts the bulb back with its own fingers: no recording, but it costs time."""
        t0 = y.n
        again = [z] + [w for w in read_plan().get(reason, []) if w != z] + ["Stand the fallen bulb up in its holder."]
        good = False
        for w in again[:3]:
            if y.w.gone() or w not in self.programs:
                continue
            log = self._record(y, "recover", w, "person", reason)
            self.doing = f"Person: {w}"
            try:
                self.programs[w].way_out(Hand(y, 30., exact=True, shake=self.hand))
            except (OutOfTime, BulbGone, Stop):
                pass
            good = not y.w.gone() and self.rules.restored(View(y), w)
            self._close(y, log, j, good, w, "person")
            if good:
                break
        if not good and not y.w.gone():
            self._reset_by_hand(y)
            j.note(y, "the person puts the bulb back by hand")
        j.person_seconds += (y.n - t0) * DECISION + (0 if good else 10)
        return True

    def _reset_by_hand(self, y):
        w = y.w
        if w.thread != "loose":
            w._let_loose()
        for _ in range(40):                                        # the arm goes back to its normal posture first
            y.go(toward(y.p, [.48, 0, .30], .3), toward_rot(y.R, DOWN), False)
        w.set_bulb([*w.holder, .001], np.eye(3))
        for _ in range(5):
            y.go(y.p, y.R, False)

    def _person_finishes(self, y, j):
        """the person does the whole rest of the job"""
        t0, who = y.n, Person(y)
        self.doing = f"Person: {JOB}"
        if y.w.lean() > .6 and not y.w.held():
            self._by_person(y, j, "Stand the fallen bulb up in its holder.", "the bulb has fallen over")
        log = self._record(y, "expand", JOB, "person")
        y.best, y.best_at = y.progress(), y.n
        while not y.done and y.n - t0 < 900 and y.idle < 200 and not y.w.gone():
            p, R, closed = who.next()
            y.go(*self.hand.shake(y, p, R), closed, wanted=(p, R))
        self._close(y, log, j, y.done, JOB, "person", ("the person finished the job", "the person could not finish the job"))
        if not y.done and not y.w.gone():
            self._reset_by_hand(y)
        j.person_seconds += (y.n - t0) * DECISION

    # ---------------------------------------------------------------- recordings
    def _record(self, y, source, instruction, by, reason=None):
        y.log = Recording(source=source, instruction=instruction, by=by, reason=reason, **self.tag) if self.keep else None
        return y.log

    def _close(self, y, log, j, good, z, who, words=("way out worked", "way out failed")):
        y.log = None
        j.note(y, words[0] if good else words[1], instruction=z, by=who)
        self._note_end(y, j)
        if log is not None and len(log) > 2:
            log.close(y, worked=good)
            if not good:
                log.about["tried"], log.about["source"] = log.about["source"], "broken" if y.w.broken else "failed"
            j.recordings.append(log)

    def _finish(self, y, parts):
        y.log = None
        if parts[-1] is not None:
            if len(parts[-1]):
                parts[-1].close(y)
            else:
                parts.pop()

    @staticmethod
    def _as_failed(rec, verdict):
        rec.about.update(tried=rec.about["source"], source="broken" if rec.about.get("broken") else "failed", reason=verdict.reason if verdict else "time over")
        return rec


# ---------------------------------------------------------------- a round
def one_station(k, brains, book, believed, seed, round_no):
    """all jobs of one station in one round"""
    w = robot_world(believed)
    st = Station(w, brains, book, tag=dict(round=round_no, station=k))
    out = []
    for i in range(book.jobs):
        s = seed + 1000 * k + i
        r = np.random.default_rng(s)
        at = int(r.integers(5, 200)) if r.random() < book.knocks else None
        out.append(st.work(s, knock_at=at, r=r))
    return out


def one_round(brains: Brains, book: Rulebook, believed: Physics, seed: int, round_no: int) -> list[Job]:
    from .work import each
    J = each(partial(one_station, brains=brains, book=book, believed=believed, seed=seed, round_no=round_no), range(1, book.stations + 1))
    return [j for station in J for j in station]


def tally(jobs: list[Job]) -> dict:
    """What a round looked like. All outcomes are measured before anything from this round is used for training."""
    n = len(jobs)
    helped = [j for j in jobs if j.person_seconds > 0]
    alone = [j for j in jobs if j.done and not j.person_seconds]
    straight = [j for j in alone if not any(e["what"] == "stuck" for e in j.events)]
    tries = [e for j in jobs for e in j.events if e.get("by") == "recovery model"]
    return dict(jobs=n, done_without_person=len(alone), done_at_once=len(straight), person_needed=len(helped),
                person_seconds_per_job=round(sum(j.person_seconds for j in jobs) / n, 1), seconds_per_job=round(sum(j.seconds for j in jobs) / n, 1),
                ways_out_by_model=len(tries), ways_out_by_model_worked=sum(e["what"] == "way out worked" for e in tries),
                broken_bulbs=sum(j.broken is not None for j in jobs), lost_bulbs=sum(j.gone and j.broken is None for j in jobs))
