"""Draws docs/pictures/results.png from a scores.json.   python tools/chart.py results/scores.json docs/pictures/results.png   (needs matplotlib)"""
import json
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, ".")
from recovery_loop.scores import spread  # noqa: E402

BLUE, GRAY, INK, SOFT, LINE = "#257de0", "#b9bcc2", "#191919", "#666666", "#e3e3e3"
ROWS = [("first model", "First model alone"), ("normal jobs only, same minutes", "Same minutes, but only normal jobs"), ("one model, same recordings", "Same recordings, all in one model"),
        ("after the rounds", "Task model after the rounds, alone"), ("after the rounds + recovery model", "Full system: task model + monitor + recovery model"),
        ("first model + programs", "First model + monitor + programs")]
FOCUS = "after the rounds + recovery model"


def main(src, dst):
    S = json.load(open(src))
    T = S["exam"]
    rows = [(k, t) for k, t in ROWS if k in T]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK})
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.4, 4.3), width_ratios=[1.75, 1], constrained_layout=True)
    for i, (k, t) in enumerate(rows):
        y, x = len(rows) - 1 - i, T[k]["everyday"]
        m, h = spread(x)
        a.barh(y, m, .5, color=BLUE if k == FOCUS else GRAY, zorder=2)
        if h == h:
            a.plot([max(m - h, 0), min(m + h, 100)], [y, y], color=INK, lw=1.2, zorder=3)
        a.scatter(x, [y] * len(x), s=26, color="white", edgecolor=INK, lw=1., zorder=4)
        a.text(106, y, f"{m:.0f} %", va="center", ha="left", color=INK, fontweight="bold" if k == FOCUS else "normal")
    a.set_yticks(range(len(rows)), [t for _, t in rows][::-1])
    a.set_xlim(0, 104)
    a.set_ylim(-.6, len(rows) - .4)
    a.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100 %"])
    a.grid(axis="x", color=LINE, lw=1)
    a.set_title("Jobs finished without help when something bumps into the arm once", loc="left", fontsize=12, color=INK, pad=12)
    R = S["rounds"]
    k = np.array([r["round"] for r in R])
    m, h = (np.array([r["person_needed"][i] for r in R], float) for i in (0, 1))
    if (h == h).all():
        b.fill_between(k, np.maximum(m - h, 0), np.minimum(m + h, 100), color=BLUE, alpha=.1, lw=0)
    b.plot(k, m, color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=2, zorder=3)
    for i in (0, -1):
        b.annotate(f"{m[i]:.0f} %", (k[i], m[i]), textcoords="offset points", xytext=(0, 12), ha="center", color=INK)
    b.set_ylim(0, max(60, np.nanmax(np.nan_to_num(m + h)) + 8))
    b.set_xlim(k[0] - .25, k[-1] + .25)
    b.set_xticks(k, [f"round {i}" for i in k])
    b.yaxis.set_major_formatter(lambda v, _: f"{v:.0f} %")
    b.grid(axis="y", color=LINE, lw=1)
    b.set_title("Jobs in which the person had to help", loc="left", fontsize=12, color=INK, pad=12)
    for x in (a, b):
        x.set_axisbelow(True)
        x.tick_params(length=0)
        for s in x.spines.values():
            s.set_visible(False)
    n = S["repeats"]
    fig.text(.005, -.045, f"Simulation. {n} independent repeat{'s' if n > 1 else ''}: every circle is one of them, black line and blue band are the 95 % range of the mean.", color=SOFT, fontsize=10)
    fig.savefig(dst, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=.15)


if __name__ == "__main__":
    main(*sys.argv[1:3])
