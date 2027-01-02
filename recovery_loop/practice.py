"""Practice: how the recovery model learns from broken bulbs, in the twin and before it touches the robot.

1. It tries its ways out from the stuck moments, 1,500 times, with a bulb of glass. Every try is recorded with its reward and ends
   in one of three ways: it worked, it did not work, or the bulb broke.
2. A second small network, the JUDGE, learns from all tries: how likely is it that this works out, and how likely is it that the
   bulb breaks, if the hand now does this? From that follows what a moment is worth:

       worth = chance that it works  -  PRICE x chance that the bulb breaks          PRICE = 10 (reward.py)

3. In every try that went wrong, the judge finds the mistake: the decision after which the worth dropped most. The twin goes back to
   just before it, and the program shows what would have been right there. That is a SECOND CHANCE, and the recovery model learns from it.
   How often a mistake gets a second chance depends on what it costs. One that breaks the bulb for sure comes up 11 times as often as one that only fails.
"""
from __future__ import annotations

from functools import partial

import numpy as np
import torch
from torch import nn

from .collect import copied, nudge
from .glass import chance_of
from .monitor import Rules, View
from .person import Tremble
from .policy import SCALE, WORDS, Pilot, revive, words
from .recording import Recording
from .reward import BROKEN
from .robot import Senses, Try, unrot
from .skills import library
from .skills.moves import BulbGone, Hand, OutOfTime
from .twin import twin
from .world import Physics

PRICE = -BROKEN
LIMIT = 250                                             # decisions: 25 seconds, as at work
STEP = 5                                                # every half second of a try the whole moment is kept, so that one can go back to it


# ---------------------------------------------------------------- the tries
def attempt(task, model, physics: Physics, curious=1.):
    """One try of the recovery model from one stuck moment. curious: how much it deviates from what it would normally do.
    Returns the recording, and for a try that went wrong also the moments on the way"""
    moment, k, seed = task
    r = np.random.default_rng(seed)
    w = twin(physics)
    y = Try(w, moment=moment)
    w.strength, w.force = w.kind.strength(r) * physics.glass, 0.             # every try gets a new bulb
    if k:
        nudge(y, r)
    y.n = 0
    z = moment["instruction"]
    y.p, y.R = w.hand_pos(), w.hand_R()
    pilot, v, rules = Pilot(model, z, fade=.9), View(y), _rules()
    shake = Tremble(r, curious * r.choice([0., .5, 1., 1.5]))
    y.log = log = Recording(source="practice", instruction=z, by="model", reason=moment["reason"], moment=moment["seed"], copy=k, seed=int(seed))
    kept, good, wait, press = [], False, 0, 0.
    slip = int(r.integers(5, 120)) if r.random() < .25 * curious else LIMIT  # one try in four: the fingers open at a random moment. So the judge learns what letting go means at any place
    for n in range(1, LIMIT + 1):
        if (n - 1) % STEP == 0:
            kept.append(y.moment())
        p, R, closed = pilot.next(y)
        if y.closed and not closed and curious:                              # before letting go: sometimes hold on for a while, and sometimes press a little
            if wait == 0 and r.random() < .35:
                wait, press = int(r.integers(3, 15)), r.choice([0., .0008, .0016])
            if wait > 1:
                wait, p, closed = wait - 1, y.p - np.r_[0, 0, press], True
            else:
                wait = 0
        if slip <= n < slip + 5:
            closed = False
        q = shake.shake(y, p, R)
        y.go(*q, closed)
        v.update(y)
        if w.gone():
            break
        if n % 5 == 0 and n >= 10 and rules.restored(v, z):
            good = True
            break
    y.log = None
    log.close(y, worked=good)
    log.about["source"] = "practice" if good else "broken" if w.broken else "failed"
    log.about["tried"] = "practice"
    return log, None if good else kept


_kept = {}


def _rules():
    return _kept.setdefault("rules", Rules())


def _attempts(tasks, model, physics, curious):
    net = revive(model)
    return [attempt(t, net, physics, curious) for t in tasks]


def practise(model, moments, physics=Physics(), n=1000, seed=0, curious=1., chunk=10):
    """n tries, spread evenly over the moments. Returns [(recording, moments on the way or None)]"""
    from .work import each
    M = [copied(m, physics) for m in moments]
    T = [(M[i % len(M)], i // len(M), seed + i) for i in range(n)]
    parts = [T[i:i + chunk] for i in range(0, n, chunk)]
    return [x for part in each(partial(_attempts, model=model, physics=physics, curious=curious), parts) for x in part]


# ---------------------------------------------------------------- the judge
class Judge(nn.Module):
    """reads the 40 numbers, the sentence and the next move. Answers with two chances: it works, the bulb breaks"""
    MOVE = 7

    def __init__(self, width=256):
        super().__init__()
        n = Senses.N + WORDS + self.MOVE
        self.f = nn.Sequential(nn.Linear(n, width), nn.LayerNorm(width), nn.GELU(), nn.Linear(width, width), nn.LayerNorm(width), nn.GELU(), nn.Linear(width, 2))
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("spread", torch.ones(n))

    def forward(self, x):
        return self.f(((x - self.mean) / self.spread).clamp(-8, 8))

    def chances(self, x) -> np.ndarray:
        with torch.no_grad():
            return torch.sigmoid(self(torch.as_tensor(x, dtype=torch.float32))).numpy()


def move(p, R, closed, p0, R0) -> np.ndarray:
    return np.r_[(p - p0) / SCALE[:3], unrot(R @ R0.T) / SCALE[3:6], float(closed)].astype(np.float32)


def questions(rec) -> np.ndarray:
    """what the judge is asked at every decision of a recording"""
    n = rec.alive
    M = np.array([move(rec.want_p[k], rec.want_R[k].astype(float), rec.want_closed[k] > .5, rec.p[k], rec.R[k].astype(float)) for k in range(n)], np.float32).reshape(n, 7)
    return np.c_[rec.sense[:n], np.tile(words(rec.about["instruction"]), (n, 1)), M].astype(np.float32)


def danger(rec) -> np.ndarray:
    """for every moment of a recording: how many bulbs out of all would break from here on? The hardest hit decides. Not just whether this
    one broke, because that is partly luck: a hit that breaks two bulbs out of three counts as two thirds, no matter how this bulb took it"""
    n = rec.alive
    h = np.array(rec.hit[1:n + 1], float)
    if rec.about.get("broken"):
        h[-1] = max(h[-1], rec.about["broken"]["force"])
    return np.array([chance_of(x) for x in np.maximum.accumulate(h[::-1])[::-1]])


def answers(rec) -> np.ndarray:
    """the right answers, known afterwards: did it work? how likely was it that the bulb breaks?"""
    return np.c_[np.full(rec.alive, float(rec.about["worked"])), danger(rec)].astype(np.float32)


def train_judge(recs, seed=0, steps=4000, batch=1024, lr=1e-3, keep_back=0.):
    """keep_back: this share of the tries is not used for training. Returns the judge and how well it does on them"""
    torch.manual_seed(seed)
    r = np.random.default_rng(seed)
    back = r.random(len(recs)) < keep_back
    X, Y = (torch.from_numpy(np.concatenate([f(x) for x, b in zip(recs, back) if not b])) for f in (questions, answers))
    net = Judge()
    net.mean[:], net.spread[:] = X.mean(0), X.std(0).clamp(min=.1)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-2)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, steps, pct_start=.05)
    loss = nn.BCEWithLogitsLoss()
    for _ in range(steps):
        i = torch.from_numpy(r.integers(len(X), size=batch))
        x = X[i]
        x = torch.cat([x[:, :Senses.N] + .05 * net.spread[:Senses.N] * torch.randn_like(x[:, :Senses.N]), x[:, Senses.N:]], 1)
        e = loss(net(x), Y[i])
        opt.zero_grad()
        e.backward()
        opt.step()
        plan.step()
    return net.eval(), [x for x, b in zip(recs, back) if b]


def worth(chances, price=PRICE):
    return chances[..., 0] - price * chances[..., 1]


# ---------------------------------------------------------------- back to the mistake
def mistake(rec, judge: Judge, price=PRICE, ahead=4) -> int:
    """the decision after which the try looked much worse: the largest drop of the worth within `ahead` decisions"""
    w = worth(judge.chances(questions(rec)), price)
    end = -price if rec.about.get("broken") else 0.
    w = np.r_[w, [end] * ahead]
    return int(np.argmax(w[:-ahead] - w[ahead:]))


def second_chance(task, physics: Physics):
    """from just before the mistake: the program shows what would have been right"""
    moment, k, seed = task
    r = np.random.default_rng(seed)
    w = twin(physics)
    y = Try(w, moment=moment)
    w.strength = w.kind.strength(r) * physics.glass
    if k:
        nudge(y, r)
    y.n = 0
    z = moment["instruction"]
    y.log = log = Recording(source="second chance", instruction=z, by="program", reason=moment["reason"], moment=moment["seed"], copy=k)
    try:
        library()[z].way_out(Hand(y, 30., shake=Tremble(r, .7)))
    except (OutOfTime, BulbGone):
        pass
    except Exception:
        return None
    good = not w.gone() and _rules().restored(View(y), z)
    if len(log) < 3:
        return None
    log.close(y, worked=good)
    if not good:
        log.about.update(source="broken" if w.broken else "failed", tried="second chance")
    return log


def second_chances(tries, judge, physics=Physics(), n=300, seed=0, before=3, price=PRICE):
    """tries: what practise() returned. before: so many decisions before the mistake the twin starts again (at the last kept moment before that).
    How often a mistake is practised depends on what it costs: one that breaks the bulb comes up `price` times as often as one that only fails"""
    from .work import each
    bad = [(rec, kept) for rec, kept in tries if kept]
    if not bad:
        return []
    cost = np.array([1 + price * danger(rec)[0] for rec, _ in bad])
    often = np.maximum(cost / cost.sum() * n, 0)
    often = np.floor(often + np.random.default_rng(seed).random(len(bad))).astype(int)
    T = []
    for i, ((rec, kept), m) in enumerate(zip(bad, often)):
        k = max(0, (mistake(rec, judge, price) - before) // STEP)
        start = dict(kept[min(k, len(kept) - 1)], instruction=rec.about["instruction"], reason=rec.about["reason"], seed=rec.about["moment"])
        T += [(start, j, seed + 1000 * i + j) for j in range(m)]
    return [x for x in each(partial(second_chance, physics=physics), T, 8) if x]
