"""Draws assets/progress.png from results/progress.csv. Needs matplotlib."""
import csv
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
INK, SOFT, GRID, AXIS, BLUE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"
plt.rcParams["font.family"] = ["Arial", "Liberation Sans", "DejaVu Sans"]
R = [r for r in csv.DictReader(open(ROOT / "results/progress.csv")) if r["all_43_of_1075"]]          # versions with an official run on all tasks
D = [datetime.fromisoformat(r["official_run_start_pst"]) for r in R]
X = [(d - D[0]).total_seconds() / 3600 for d in D]          # hours, so the distances are true to time
full = [(x, 100 * int(r["all_43_of_1075"]) / 1075) for x, r in zip(X, R)]

fig, ax = plt.subplots(figsize=(13, 6.5), dpi=160)
fig.subplots_adjust(left=.08, right=.97, top=.82, bottom=.21)
ax.plot(*zip(*full), color=BLUE, lw=2, solid_joinstyle="round", solid_capstyle="round", marker="o", ms=9, mec="white", mew=2, clip_on=False, zorder=3)
for x, y in full:
    ax.annotate(f"{y:.1f}%", (x, y), (-7, 11), textcoords="offset points", ha="center", color=INK, fontsize=10.5)
ax.set(ylim=(0, 100), xlim=(-.9, X[-1] + .9), xticks=list(X), yticks=range(0, 101, 20))
ax.set_yticklabels([f"{y}%" for y in range(0, 101, 20)], color=SOFT, fontsize=10)
ax.set_xticklabels([])
ax.tick_params(length=0)
ax.grid(axis="y", color=GRID, lw=1)
ax.set_axisbelow(True)
for s in ax.spines:
    ax.spines[s].set_visible(s == "bottom")
ax.spines["bottom"].set_color(AXIS)
T = ax.get_xaxis_transform()
for i, (x, d) in enumerate(zip(X, D)):
    ax.text(x, -.04, f"{d.hour % 12 or 12}:{d:%M} {d:%p}".lower(), transform=T, ha="center", va="top", color=INK, fontsize=9.5)
    if i == 0 or d.date() != D[i - 1].date():
        ax.text(x, -.095, f"{d:%b} {d.day}", transform=T, ha="center", va="top", color=SOFT, fontsize=9.5)
fig.text(.03, .945, f"General program: {full[0][1]:.0f}% to {full[-1][1]:.0f}% of all episodes solved", color=INK, fontsize=16, fontweight="semibold")
fig.text(.03, .898, "Official runs that set a new best (RoboDojo seed 0, 25 layouts per task), by the time the run started (PST).", color=SOFT, fontsize=10.5)
fig.text(.03, .03, "All 43 tasks were used for development (ten of them only after 5 am on Dec 31), so this does not measure unseen tasks.\nFor comparison, the separate programs written for one task each solve 1028 of 1075 episodes (95.6%).", color=SOFT, fontsize=9, linespacing=1.5)
fig.savefig(ROOT / "assets/progress.png", facecolor="white")
