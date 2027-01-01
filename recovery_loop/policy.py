"""The two robot models and how they are trained.

Both are the same small network. It gets the readings and an instruction, and answers with the
next 8 decisions. The TASK model is told "Screw the bulb into the lamp." The RECOVERY model is
told which way out to take, for example "Lift the bulb off the rim and line it up again."
The paper does the same with two copies of a large model (pi0.5).
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch
from torch import nn

from .recording import targets
from .robot import Senses, Try, rot, unrot

AHEAD = 8                                                   # decisions planned at once (0.8 s)
SCALE = np.array([.01, .01, .01, .04, .04, .15, 1.])        # typical size of a move: metres, radians, fingers
WORDS = 32


def words(instruction: str) -> np.ndarray:
    """A sentence as 32 numbers, without any language model: every group of three letters adds a fixed random direction.
    Sentences that differ get clearly different numbers, and a new sentence needs no change in the network."""
    t = f"  {instruction.lower().strip(' .')}  "
    v = np.zeros(WORDS)
    for i in range(len(t) - 2):
        seed = int.from_bytes(hashlib.sha1(t[i:i + 3].encode()).digest()[:4], "little")
        v += np.random.default_rng(seed).normal(size=WORDS)
    return (v / np.linalg.norm(v) * np.sqrt(WORDS) / 2).astype(np.float32)


class Net(nn.Module):
    def __init__(self, width=384, n_in=Senses.N + WORDS, n_out=AHEAD * 7):
        super().__init__()

        def block(a):
            return [nn.Linear(a, width), nn.LayerNorm(width), nn.GELU()]

        self.f = nn.Sequential(*block(n_in), *block(width), *block(width), nn.Linear(width, n_out))
        self.register_buffer("mean", torch.zeros(n_in))
        self.register_buffer("spread", torch.ones(n_in))

    def forward(self, x):
        return self.f(((x - self.mean) / self.spread).clamp(-8, 8))


def pairs(recs):
    X, Y = [], []
    for r in recs:
        n = len(r)
        if n < 1:
            continue
        if not hasattr(r, "_pairs"):                        # cutting a recording into lessons is slow, so it is done once
            r._pairs = (np.c_[r.sense[:n], np.tile(words(r.about["instruction"]), (n, 1))].astype(np.float32),
                        (targets(r, AHEAD) / SCALE).reshape(n, -1).astype(np.float32))
        X.append(r._pairs[0])
        Y.append(r._pairs[1])
    return torch.from_numpy(np.concatenate(X)), torch.from_numpy(np.concatenate(Y))


def train(recs, seed=0, steps=6000, batch=512, lr=1e-3, blur=.05, device="cpu", width=384, weights=None):
    """Plain copying: learn to answer what was decided in the recordings. Always from zero, because it takes a minute.
    blur: the readings are smeared a little, so the model does not hang on exact numbers.
    weights: how often a recording is used, for example 2 = twice as often."""
    torch.manual_seed(seed)
    r = np.random.default_rng(seed)
    X, Y = pairs(recs)
    net = Net(width).to(device)
    net.mean[:] = X.mean(0)
    net.spread[:] = X.std(0).clamp(min=.1)                  # the floor matters: a reading that never changed in training would otherwise blow up
    X, Y = X.to(device), Y.to(device)
    p = None
    if weights is not None:
        p = np.concatenate([np.full(len(x), w) for x, w in zip(recs, weights) if len(x)])
        p = np.cumsum(p / p.sum())
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, steps, pct_start=.05)
    tail = []
    for k in range(steps):
        i = r.integers(len(X), size=batch) if p is None else np.minimum(np.searchsorted(p, r.random(batch)), len(X) - 1)
        i = torch.from_numpy(i).to(device)
        x = X[i]
        x = torch.cat([x[:, :Senses.N] + blur * net.spread[:Senses.N] * torch.randn_like(x[:, :Senses.N]), x[:, Senses.N:]], 1)
        loss = (net(x) - Y[i]).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
        if k >= steps - 100:
            tail.append(loss.item())
    return net.cpu().eval(), float(np.mean(tail))


class Pilot:
    """Lets a model drive. It asks for a new plan at every decision and blends the last three plans, the newest counts most."""

    def __init__(self, net: Net, instruction: str):
        self.net, self.say = net, instruction
        self.w = words(instruction)
        self.fresh()

    def tell(self, instruction):
        self.say, self.w = instruction, words(instruction)
        return self.fresh()

    def fresh(self):
        self.plans = []
        return self

    def next(self, y: Try):
        with torch.no_grad():
            v = self.net(torch.from_numpy(np.r_[y.sense(), self.w])[None])[0].numpy().reshape(AHEAD, 7) * SCALE
        closed = v[0, 6] > .5
        if closed != y.closed:
            self.plans = []
        self.plans = [(k + 1, P, Q) for k, P, Q in self.plans if k < 2] + [(0, y.p + v[:, :3], [rot(q) @ y.R for q in v[:, 3:6]])]
        w = np.array([.5 ** k for k, _, _ in self.plans])
        w /= w.sum()
        p = sum(a * P[k] for a, (k, P, _) in zip(w, self.plans))
        q = sum(a * unrot(Q[k] @ y.R.T) for a, (k, _, Q) in zip(w, self.plans))
        return p, rot(q) @ y.R, bool(closed)


def state(net):
    return {k: v.clone() for k, v in net.state_dict().items()}


def revive(sd, width=384):
    n = Net(width)
    n.load_state_dict(sd)
    return n.eval()
