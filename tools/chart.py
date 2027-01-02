"""Draws the charts of the results (needs matplotlib).

    python tools/chart.py results docs/pictures

results.png: how many jobs everybody finishes. rounds.png: the person's help round by round, and the learning curve of the recovery model.
homework.png: the second experiment, before and after the four rounds. penalty.png: the third one, broken bulbs with and without the penalty."""
import json
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, ".")
from recovery_loop.scores import spread  # noqa: E402

BLUE, GRAY, INK, SOFT, LINE = "#257de0", "#b9bcc2", "#191919", "#666666", "#e3e3e3"
ROWS = [("first model", "First model alone"), ("normal jobs only, same minutes", "Same minutes, only normal jobs"), ("one model, same recordings", "Same recordings, one model"),
        ("after the rounds", "Task model after the rounds, alone"), ("first model + recovery model", "First model + recovery model"),
        ("after the rounds + recovery model", "Full system, after the rounds"), ("first model + programs", "First model + programs")]
FOCUS = "after the rounds + recovery model"


def look():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11.5, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK})


def bare(*axes):
    for x in axes:
        x.set_axisbelow(True)
        x.tick_params(length=0)
        for s in x.spines.values():
            s.set_visible(False)


def finished(S, dst):
    T = S["exam"]
    rows = [(k, t) for k, t in ROWS if k in T]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5), sharey=True, constrained_layout=True)
    for ax, test, title in zip(axes, ("everyday", "stuck"), ("Normal jobs, the arm is bumped once", "Starts in which the robot is already stuck")):
        for i, (k, _) in enumerate(rows):
            y, x = len(rows) - 1 - i, T[k][test]
            m, h = spread(x)
            ax.barh(y, m, .5, color=BLUE if k == FOCUS else GRAY, zorder=2)
            if h == h:
                ax.plot([max(m - h, 0), min(m + h, 100)], [y, y], color=INK, lw=1.2, zorder=3)
            ax.scatter(x, [y] * len(x), s=24, color="white", edgecolor=INK, lw=1., zorder=4)
            ax.text(120, y, f"{m:.0f} %", va="center", ha="right", color=INK, fontweight="bold" if k == FOCUS else "normal")
        ax.set_yticks(range(len(rows)), [t for _, t in rows][::-1])
        ax.set_xlim(0, 120)
        ax.set_ylim(-.6, len(rows) - .4)
        ax.set_xticks([0, 50, 100], ["0", "50", "100 %"])
        ax.grid(axis="x", color=LINE, lw=1)
        ax.set_title(title, loc="left", fontsize=12.5, color=INK, pad=10)
    bare(*axes)
    n = S["repeats"]
    fig.text(.005, -.05, f"Jobs finished without help, in simulation. {n} independent repeats: every circle is one of them (equal ones lie on top of each other), the black line is the 95 % range.", color=SOFT, fontsize=10)
    fig.savefig(dst, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=.15)


def rounds(S, curve, dst):
    fig, (b, c) = plt.subplots(1, 2, figsize=(11.2, 4.2), constrained_layout=True)
    R = S["rounds"]
    k = np.array([r["round"] for r in R])
    m, h = (np.array([r["person_needed"][i] for r in R], float) for i in (0, 1))
    if (h == h).all():
        b.fill_between(k, np.maximum(m - h, 0), np.minimum(m + h, 100), color=BLUE, alpha=.1, lw=0)
    b.plot(k, m, color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=2, zorder=3)
    for i in (0, -1):
        b.annotate(f"{m[i]:.0f} %", (k[i], m[i]), textcoords="offset points", xytext=(0, 12), ha="center", color=INK)
    b.set_ylim(0, 60)
    b.set_xlim(k[0] - .3, k[-1] + .3)
    b.set_xticks(k, [f"round {i}" for i in k])
    b.set_yticks([0, 20, 40, 60])
    b.set_title("Jobs in which the person had to help", loc="left", fontsize=12.5, color=INK, pad=10)
    P = [p for p in curve["points"] if p["seed"] is not None]
    sizes = sorted({p["recordings"] for p in P})
    c.plot(sizes, [np.mean([p["worked"] for p in P if p["recordings"] == n]) for n in sizes], color=BLUE, lw=2, zorder=2)
    c.scatter([p["recordings"] for p in P], [p["worked"] for p in P], s=34, color="white", edgecolor=BLUE, lw=1.6, zorder=3)
    top = next(p["worked"] for p in curve["points"] if p["recordings"] == "programs")
    c.axhline(top, color=INK, lw=1.2)
    c.text(sizes[0], top + 2, f"the programs themselves: {top:.0f} %", color=INK, fontsize=10.5)
    c.set_xscale("log")
    c.set_xticks(sizes, [f"{n:,}" for n in sizes])
    c.minorticks_off()
    c.set_ylim(0, 104)
    c.set_yticks([0, 25, 50, 75, 100])
    c.set_xlabel("recordings of ways out, all from the twin")
    c.set_title("One try of the recovery model in the robot world: does it work?", loc="left", fontsize=12.5, color=INK, pad=10)
    for x in (b, c):
        x.yaxis.set_major_formatter(lambda v, _: f"{v:.0f} %")
        x.grid(axis="y", color=LINE, lw=1)
    bare(b, c)
    fig.text(.005, -.05, f"Left: mean of {S['repeats']} repeats, 40 jobs each, and its 95 % range. Right: {curve['tests']} stuck starts, every circle is one training.", color=SOFT, fontsize=10)
    fig.savefig(dst, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=.15)


def homework(S, dst):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.9), constrained_layout=True)
    before, after = S["exam"]["first model + recovery model"], S["exam"]["after the rounds + recovery model"]
    for ax, test, title in zip(axes, ("everyday", "stuck"), ("Normal jobs, the arm is bumped once", "Starts in which the robot is already stuck")):
        a, b = before[test], after[test]
        for x, y in zip(a, b):
            ax.plot([0, 1], [x, y], color=GRAY, lw=1.6, marker="o", ms=6, mec="white", mew=1.2, zorder=2)
        m = [float(np.mean(a)), float(np.mean(b))]
        ax.plot([0, 1], m, color=BLUE, lw=3, marker="o", ms=10, mec="white", mew=1.8, zorder=3)
        for x, y, side, dx in ((0, m[0], "right", -14), (1, m[1], "left", 14)):
            ax.annotate(f"{y:.0f} %", (x, y), textcoords="offset points", xytext=(dx, 0), ha=side, va="center", color=INK, fontweight="bold")
        ax.set_xlim(-.45, 1.45)
        ax.set_ylim(40, 103)
        ax.set_yticks([40, 60, 80, 100])
        ax.set_xticks([0, 1], ["before the rounds", "after four rounds with homework"])
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f} %")
        ax.grid(axis="y", color=LINE, lw=1)
        ax.set_title(title, loc="left", fontsize=12.5, color=INK, pad=10)
    bare(*axes)
    fig.text(.005, -.05, f"Jobs finished without help, in simulation. Blue: mean of {S['repeats']} repeats. Gray: the single repeats. The scale starts at 40 %.", color=SOFT, fontsize=10)
    fig.savefig(dst, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=.15)


def penalty(S, dst):
    rows = [("copying only", "Copying only"), ("practice, no fear", "Practice, a broken bulb\nis just a failed try"), ("practice", "Practice, a broken bulb\ncosts ten")]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.5), sharey=True, constrained_layout=True, width_ratios=[1.25, 1])
    top = max(1.25 * max(max(S["tries"][k]["danger"]) for k, _ in rows), 1)
    for ax, what, title, full, digits in zip(axes, ("danger", "worked"), ("Broken bulbs in 100 tries to get out of trouble", "Tries that work"), (top, 100), (1, 0)):
        for i, (k, _) in enumerate(rows):
            y, x = len(rows) - 1 - i, S["tries"][k][what]
            m, h = spread(x)
            ax.barh(y, m, .5, color=BLUE if k == "practice" else GRAY, zorder=2)
            if h == h:
                ax.plot([max(m - h, 0), min(m + h, full if what == "worked" else m + h)], [y, y], color=INK, lw=1.2, zorder=3)
            ax.scatter(x, [y] * len(x), s=24, color="white", edgecolor=INK, lw=1., zorder=4)
            ax.text(full * 1.2, y, f"{m:.{digits}f}" + (" %" if what == "worked" else ""), va="center", ha="right", color=INK, fontweight="bold" if k == "practice" else "normal")
        ax.set_yticks(range(len(rows)), [t for _, t in rows][::-1])
        ax.set_xlim(0, full * 1.2)
        ax.set_ylim(-.6, len(rows) - .4)
        ax.grid(axis="x", color=LINE, lw=1)
        ax.set_title(title, loc="left", fontsize=12.5, color=INK, pad=10)
    axes[0].set_xticks(range(0, int(top) + 1, 1 if top < 7 else 2))
    axes[1].set_xticks([0, 50, 100], ["0", "50", "100 %"])
    bare(*axes)
    fig.text(.005, -.07, f"In simulation. {S['repeats']} independent repeats: every circle is one of them, the black line is the 95 % range. Left: the number to expect with average bulbs.", color=SOFT, fontsize=10)
    fig.savefig(dst, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=.15)


if __name__ == "__main__":
    src, dst = sys.argv[1:3]
    look()
    S = json.load(open(os.path.join(src, "scores.json")))
    finished(S, os.path.join(dst, "results.png"))
    f = os.path.join(src, "learning_curve.json")
    if os.path.exists(f):
        rounds(S, json.load(open(f)), os.path.join(dst, "rounds.png"))
    f = os.path.join(src, "homework", "scores.json")
    if os.path.exists(f):
        homework(json.load(open(f)), os.path.join(dst, "homework.png"))
    f = os.path.join(src, "penalty", "penalty.json")
    if os.path.exists(f):
        penalty(json.load(open(f)), os.path.join(dst, "penalty.png"))
