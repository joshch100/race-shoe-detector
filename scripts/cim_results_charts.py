"""Aggregate charts from the CIM results alone (no footage, no shoes yet).

    python scripts/cim_results_charts.py data/cim2026/results.csv data/cim2026/charts

Needs matplotlib. Charts show counts and shares only, never a runner. Output
goes to data/ (gitignored); copy a chart into docs/images/ only once it's cleared
for publishing.

1. finishers_per_minute.png  how crowded the line is, with the four test windows
2. finish_time_uniqueness.png  how often a finish time names exactly one runner
3. finish_times_by_gender.png  where men and women finish, with the report's time bands
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1 and 2 (validated default palette)
INK, INK2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#f0f0f0"
START = 7 * 3600  # gun at 07:00:00

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def sec(t: str) -> int:
    h, m, s = map(int, t.split(":"))
    return h * 3600 + m * 60 + s


def clock_label(s: float) -> str:
    return f"{int(s // 3600)}:{int(s % 3600 // 60):02d}"


def windows():
    cfg = json.loads((ROOT / "configs" / "cim2026_windows.json").read_text())
    return [(w["name"].split("_", 1)[1], sec(w["start"]), sec(w["end"])) for w in cfg["windows"]]


def style(ax, ylabel):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel)


def shade_windows(ax, top):
    for name, a, b in windows():
        ax.axvspan(a / 3600, b / 3600, color=BAND, zorder=0)
        ax.text((a + b) / 7200, top, name, ha="center", va="bottom", color=INK2, fontsize=8)


def per_minute(clocks, out):
    counts = Counter(c // 60 for c in clocks)
    mins = range(min(counts), max(counts) + 1)
    x = [m / 60 for m in mins]
    y = [counts.get(m, 0) for m in mins]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.bar(x, y, width=1 / 60 * 0.8, color=BLUE, linewidth=0)
    top = max(y) * 1.05
    shade_windows(ax, top)
    ax.set_ylim(0, top * 1.1)
    peak = max(mins, key=lambda m: counts.get(m, 0))
    ax.annotate(f"peak: {counts[peak]} in one minute ({clock_label(peak * 60)})", (peak / 60, counts[peak]),
                xytext=(peak / 60 + 0.35, counts[peak] * 0.98), color=INK, fontsize=9,
                arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8})
    ax.set_xticks(range(9, 14))
    ax.set_xticklabels([f"{h}:00" for h in range(9, 14)])
    ax.set_xlabel("Finish clock time (race started 7:00)")
    style(ax, "Finishers per minute")
    ax.set_title(f"CIM 2026: {len(clocks):,} finishers; shaded = the four test windows", loc="left", color=INK, fontsize=11)
    fig.savefig(out / "finishers_per_minute.png")
    plt.close(fig)


def uniqueness(clocks, out):
    per_sec = Counter(clocks)
    block = 600
    blocks = sorted({c // block for c in clocks})
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for tol, color, label in [(0, BLUE, "alone in its second"), (1, ORANGE, "alone within ±1 s")]:
        xs, ys = [], []
        for b in blocks:
            inside = [c for c in clocks if c // block == b]
            if len(inside) < 20:
                continue
            alone = sum(sum(per_sec.get(c + d, 0) for d in range(-tol, tol + 1)) == 1 for c in inside)
            xs.append((b * block + block / 2) / 3600)
            ys.append(100 * alone / len(inside))
        ax.plot(xs, ys, color=color, linewidth=2)
        ax.plot(xs, ys, "o", color=color, markersize=4, markeredgecolor="white", markeredgewidth=1)
        ax.text(xs[-1] + 0.06, ys[-1], label, color=INK, va="center", fontsize=9)
    shade_windows(ax, 101)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 25))
    ax.set_yticklabels([f"{v}%" for v in range(0, 101, 25)])
    ax.set_xticks(range(9, 14))
    ax.set_xticklabels([f"{h}:00" for h in range(9, 14)])
    ax.set_xlim(right=14.1)
    ax.set_xlabel("Finish clock time, 10-minute blocks with 20+ finishers")
    style(ax, "Finishers identifiable\nby time alone")
    ax.set_title("Finish times are whole seconds, so in the busy middle a time rarely names one runner",
                 loc="left", color=INK, fontsize=11)
    fig.savefig(out / "finish_time_uniqueness.png")
    plt.close(fig)


def by_gender(rows, out):
    fig, ax = plt.subplots(figsize=(9, 3.4))
    bin_s = 300
    ends = {}
    for g, color, label in [("M", BLUE, "men"), ("F", ORANGE, "women")]:
        times = [sec(r["finish_time"]) for r in rows if r["gender"] == g and r["finish_time"]]
        c = Counter(t // bin_s for t in times)
        xs = list(range(min(c), max(c) + 1))
        x = [(k * bin_s + bin_s / 2) / 3600 for k in xs]
        y = [c.get(k, 0) for k in xs]
        ax.step(x, y, where="mid", color=color, linewidth=2)
        peak = max(range(len(y)), key=y.__getitem__)
        ends[g] = (x[peak], y[peak], f"{label} ({len(times):,})", color)
    for g, (x, y, text, _) in ends.items():
        ax.text(x + 0.08, y + 4, text, color=INK, fontsize=9)
    for edge in (3, 3.5, 4, 4.5, 5):
        ax.axvline(edge, color=INK2, linewidth=0.8, linestyle=(0, (2, 3)))
    ax.set_xticks([2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5])
    ax.set_xticklabels(["2:30", "3:00", "3:30", "4:00", "4:30", "5:00", "5:30", "6:00", "6:30"])
    ax.set_xlabel("Gun finish time (dashed: the report's finish-time bands)")
    style(ax, "Finishers per 5 minutes")
    nb = sum(r["gender"] == "NB" for r in rows)
    ax.set_title(f"Finish times by gender ({nb} non-binary finishers not drawn separately)", loc="left", color=INK, fontsize=11)
    fig.savefig(out / "finish_times_by_gender.png")
    plt.close(fig)


def main(results_csv: str, out_dir: str) -> None:
    rows = list(csv.DictReader(open(results_csv)))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clocks = sorted(sec(r["finish_clock"]) for r in rows if r["finish_clock"])
    per_minute(clocks, out)
    uniqueness(clocks, out)
    by_gender(rows, out)
    print(f"wrote 3 charts to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
