"""Exploratory analysis of official race results, before any footage. Aggregates only.

    python -m shoedet.eda data/cim2026/results.csv data/cim2026/eda   # charts + summary.md

Reads the results.csv written by shoedet.results. Needs matplotlib
(pip install -e ".[charts]"). Every table and chart here is a count or share;
groups under MIN_SHOWN runners are shown as "<10", never as an exact count.
Used by notebooks/02_cim_results_eda.ipynb; the catalog and photo sections
(catalog_table, fig_catalog, photo_stats, fig_shoe_sizes) by
notebooks/03_catalog_and_photos_eda.ipynb.
"""

from __future__ import annotations

import csv
import json
import statistics as st
import sys
from collections import Counter
from math import comb
from pathlib import Path

from .report import time_bucket
from .sample import parse_time

ROOT = Path(__file__).resolve().parents[2]
WINDOWS_FILE = ROOT / "configs" / "cim2026_windows.json"
BQ_FILE = ROOT / "configs" / "bq_standards.json"
OTQ_FILE = ROOT / "configs" / "otq_standards.json"

GUN_CLOCK = 7 * 3600  # CIM 2026 start, 07:00:00
MIN_SHOWN = 10  # docs/DECISIONS.md: smaller groups are never shown
MIN_NAMED = 30  # docs/DECISIONS.md: a group needs 30 named shoes to publish its brand shares
BANDS = ["sub 3:00", "3:00 to 3:30", "3:30 to 4:00", "4:00 to 4:30", "4:30 to 5:00", "5:00+"]
AGES = ["under 20", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"]

# Validated default palette (dataviz skill): categorical slots 1-2, text inks, light surface.
BLUE, ORANGE = "#257de0", "#f47230"
# super > plated > trainer is an order (how race-focused), so one hue, dark to light
CATEGORY_COLORS = {"super": "#0b4a99", "plated": "#257de0", "trainer": "#a9cdf5"}
IGNORE_SIDE = 12  # testset.py: boxes with a shorter side are ignored in scoring
INK, INK2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#f0f0f0"


def _plt():
    import matplotlib

    if "ipykernel" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight"})
    return plt


def _style(ax, ylabel: str) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel)


def _hours(ax) -> None:
    ax.set_xticks(range(9, 14))
    ax.set_xticklabels([f"{h}:00" for h in range(9, 14)])


def sec(t: str) -> int:
    return int(parse_time(t))


def shown(n: int) -> str:
    return f"{n:,}" if n >= MIN_SHOWN else f"<{MIN_SHOWN}"


# --- data ---------------------------------------------------------------------------

def load_results(path: str | Path) -> list[dict]:
    """results.csv rows with gun_s, clock_s and age as numbers."""
    rows = []
    for r in csv.DictReader(open(path, newline="")):
        rows.append({**r, "gun_s": sec(r["finish_time"]), "clock_s": sec(r["finish_clock"]) if r["finish_clock"] else None,
                     "age": int(r["age"]) if r["age"] else None})
    return rows


def windows() -> list[tuple[str, int, int]]:
    cfg = json.loads(WINDOWS_FILE.read_text())
    return [(w["name"].split("_", 1)[1], sec(w["start"]), sec(w["end"])) for w in cfg["windows"]]


def data_quality(rows: list[dict]) -> dict:
    gap = Counter(r["clock_s"] - GUN_CLOCK - r["gun_s"] for r in rows if r["clock_s"] is not None)
    ages = [r["age"] for r in rows if r["age"] is not None]
    return {
        "finishers": len(rows),
        "missing_gender": sum(not r["gender"] for r in rows),
        "missing_age": sum(r["age"] is None for r in rows),
        "duplicate_bibs": len(rows) - len({r["bib"] for r in rows}),
        "clock_matches_gun": sum(v for k, v in gap.items() if abs(k) <= 1),
        "clock_off_by_more": sum(v for k, v in gap.items() if abs(k) > 1),
        # No min or max age: each describes one person.
        "under_18": sum(a < 18 for a in ages),
    }


def who_finished(rows: list[dict]) -> list[dict]:
    out = []
    for g, name in (("M", "Men"), ("F", "Women"), ("NB", "Non-binary"), ("", "Blank")):
        grp = [r for r in rows if r["gender"] == g]
        if len(grp) < MIN_SHOWN:
            out.append({"group": name, "finishers": shown(len(grp))})
            continue
        t = [r["gun_s"] for r in grp]
        med = st.median(t)
        out.append({"group": name, "finishers": shown(len(grp)), "median_gun_time": f"{int(med // 3600)}:{int(med % 3600 // 60):02d}",
                    "median_age": int(st.median(r["age"] for r in grp if r["age"] is not None)),
                    "sub_3": shown(sum(x < 3 * 3600 for x in t))})
    return out


def group_sizes(rows: list[dict], by: str = "finish_time") -> tuple[list[str], dict[str, list[str]]]:
    """Runners per gender x group, and the share whose shoes must be read to reach MIN_NAMED."""
    cols = BANDS if by == "finish_time" else AGES
    key = (lambda r: time_bucket(r["gun_s"])) if by == "finish_time" else (lambda r: r["age_group"])
    c = Counter((r["gender"], key(r)) for r in rows)

    def cell(n: int) -> str:
        if n < MIN_SHOWN:
            return f"<{MIN_SHOWN}: not shown"
        need = MIN_NAMED / n
        return f"{n:,}: never" if need > 1 else f"{n:,}: read {need:.0%}"

    return cols, {g: [cell(c[(g, k)]) for k in cols] for g in ("M", "F", "NB")}


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def uniqueness_by_window(rows: list[dict], tols=(0, 1, 2)) -> list[dict]:
    """Share of finishers alone within ±tol whole seconds, whole race and per test window."""
    per_sec = Counter(r["clock_s"] for r in rows if r["clock_s"] is not None)
    spans = [("whole race", None, None)] + windows()
    out = []
    for name, a, b in spans:
        inside = [s for s in per_sec.elements() if (a is None or s >= a) and (b is None or s < b)]
        row = {"span": name, "finishers": shown(len(inside))}
        for tol in tols:
            alone = sum(sum(per_sec.get(s + d, 0) for d in range(-tol, tol + 1)) == 1 for s in inside)
            row[f"alone_pm{tol}s"] = f"{alone / len(inside):.0%}" if inside else "n/a"
        out.append(row)
    return out


def binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial test against p = 0.5."""
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(max(k, n - k), n + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def bq_standard(gender: str, age: int | None, cfg: dict) -> int | None:
    if age is None or age < 18 or gender not in ("M", "F", "NB"):
        return None
    for lo, hi, t in cfg["men"]:
        if lo <= age <= hi:
            return sec(t) + (cfg["women_offset_s"] if gender in ("F", "NB") else 0)
    return None


def bq_margins(rows: list[dict]) -> list[int]:
    cfg = json.loads(BQ_FILE.read_text())
    return [r["gun_s"] - s for r in rows if (s := bq_standard(r["gender"], r["age"], cfg)) is not None]


def otq_stats(rows: list[dict]) -> list[dict]:
    cfg = json.loads(OTQ_FILE.read_text())
    out = []
    for g, name in (("M", "Men"), ("F", "Women")):
        std = sec(cfg[g])
        t = [r["gun_s"] for r in rows if r["gender"] == g]
        before = sum(std - 120 <= x < std for x in t)
        after = sum(std <= x < std + 120 for x in t)
        out.append({"group": name, "standard": cfg[g], "under": sum(x < std for x in t), "two_min_under": before,
                    "two_min_over": after, "p": round(binom_two_sided(before, before + after), 3)})
    return out


def hm(seconds: float) -> str:
    return f"{int(seconds // 3600)}:{int(seconds % 3600 // 60):02d}"


def age_gender_medians(rows: list[dict]) -> list[dict]:
    """Median gun time per age group for men and women; groups under MIN_SHOWN masked."""
    out = []
    for age in AGES:
        row, meds = {"age_group": age}, {}
        for g in ("M", "F"):
            t = [r["gun_s"] for r in rows if r["gender"] == g and r["age_group"] == age]
            row[f"{g}_n"] = shown(len(t))
            if len(t) >= MIN_SHOWN:
                meds[g] = st.median(t)
            row[f"{g}_median"] = hm(meds[g]) if g in meds else ""
        row["gap_min"] = f"{(meds['F'] - meds['M']) / 60:+.0f}" if len(meds) == 2 else ""
        out.append(row)
    return out


def catalog_table(catalog: dict) -> list[dict]:
    """Models per brand by category, with how many have researched features."""
    out = []
    for brand, models in catalog.items():
        c = Counter(m["category"] for m in models)
        out.append({"brand": brand, **{k: c.get(k, 0) for k in CATEGORY_COLORS}, "total": len(models),
                    "researched": sum("looks" in m for m in models)})
    return sorted(out, key=lambda r: (-r["total"], r["brand"]))


def credits_summary(path: str | Path) -> dict:
    """License mix and photo decade (from a year in the file name, 1990 to 2029) of a credits.csv."""
    import re

    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8-sig")))
    decades = Counter()
    for r in rows:
        years = [int(y) for y in re.findall(r"(?<!\d)(?:199\d|20[0-2]\d)(?!\d)", r["source_url"])]
        decades[f"{years[0] // 10 * 10}s" if years else "no year"] += 1
    return {"photos": len(rows), "licenses": dict(Counter(r["license"] for r in rows).most_common()),
            "decades": dict(sorted(decades.items())), "named_model": sum(r.get("confident") == "yes" for r in rows),
            "missing_author": sum(not r["author"].strip() for r in rows)}


def _sides(drafts: dict, min_score: float) -> list[float]:
    return [min(b[2] - b[0], b[3] - b[1]) for d in drafts.values() for b in d["boxes"] if b[4] >= min_score]


def photo_stats(drafts: dict, min_score: float = 0.3) -> dict:
    """Unreviewed detector drafts per photo -> how many photos show shoes, and how big shoes are."""
    sides = _sides(drafts, min_score)
    per = [sum(b[4] >= min_score for b in d["boxes"]) for d in drafts.values()]
    q = st.quantiles(sides, n=4) if len(sides) >= 4 else [0, 0, 0]
    return {"photos": len(drafts), "photos_with_no_shoe_found": sum(n == 0 for n in per), "shoes_found": len(sides),
            "median_shoes_per_photo": st.median(per) if per else 0,
            "short_side_px_p25": round(q[0]), "short_side_px_median": round(q[1]), "short_side_px_p75": round(q[2]),
            f"under_{IGNORE_SIDE}px": sum(x < IGNORE_SIDE for x in sides),
            "median_seconds_per_photo": st.median(d["sec"] for d in drafts.values()) if drafts else 0}


# --- charts ---------------------------------------------------------------------------

def _shade_windows(ax, top: float) -> None:
    for name, a, b in windows():
        ax.axvspan(a / 3600, b / 3600, color=BAND, zorder=0)
        # Right-aligned at the band's end, so a marker line just after a band doesn't cross its name.
        ax.text(b / 3600, top, name, ha="right", va="bottom", color=INK2, fontsize=8)


def fig_finishers_per_minute(rows: list[dict]):
    plt = _plt()
    counts = Counter(r["clock_s"] // 60 for r in rows if r["clock_s"] is not None)
    mins = range(min(counts), max(counts) + 1)
    y = [counts.get(m, 0) for m in mins]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.bar([m / 60 for m in mins], y, width=1 / 60 * 0.8, color=BLUE, linewidth=0)
    top = max(y) * 1.05
    _shade_windows(ax, top)
    # Goal times people race for, drawn where a runner hitting them exactly crosses the line (gun time).
    otq = json.loads(OTQ_FILE.read_text())
    # Staggered rows, each line stopping at its own label, so no line runs through a later label.
    marks = [(sec(otq["M"]), f"OTQ men {otq['M'][:4]}", 1.36), (sec(otq["F"]), f"OTQ women {otq['F'][:4]}", 1.25),
             (3 * 3600, "sub-3:00", 1.14)]
    for gun_s, label, row in marks:
        x = (GUN_CLOCK + gun_s) / 3600
        ax.vlines(x, 0, top * row, color=INK, linewidth=0.9, linestyle=(0, (3, 3)), zorder=3)
        ax.text(x + 0.015, top * row, label, ha="left", va="top", color=INK, fontsize=8)
    ax.set_ylim(0, top * 1.38)
    ax.set_yticks([t for t in ax.get_yticks() if t <= top])
    peak = max(mins, key=lambda m: counts.get(m, 0))
    ax.annotate(f"peak: {counts[peak]} in one minute ({peak // 60}:{peak % 60:02d})", (peak / 60, counts[peak]),
                xytext=(peak / 60 + 0.35, counts[peak] * 0.98), color=INK, fontsize=9,
                arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8})
    _hours(ax)
    ax.set_xlabel("Finish clock time (race started 7:00)")
    _style(ax, "Finishers per minute")
    ax.set_title(f"{len(rows):,} finishers; shaded = the four test windows, dashed = goal times (gun time)",
                 loc="left", color=INK, fontsize=11)
    return fig


def fig_uniqueness(rows: list[dict]):
    plt = _plt()
    clocks = [r["clock_s"] for r in rows if r["clock_s"] is not None]
    per_sec = Counter(clocks)
    block = 600
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for tol, color, label in [(0, BLUE, "alone in its second"), (1, ORANGE, "alone within ±1 s")]:
        xs, ys = [], []
        for b in sorted({c // block for c in clocks}):
            inside = [c for c in clocks if c // block == b]
            if len(inside) < 20:
                continue
            alone = sum(sum(per_sec.get(c + d, 0) for d in range(-tol, tol + 1)) == 1 for c in inside)
            xs.append((b * block + block / 2) / 3600)
            ys.append(100 * alone / len(inside))
        ax.plot(xs, ys, color=color, linewidth=2)
        ax.plot(xs, ys, "o", color=color, markersize=4, markeredgecolor="white", markeredgewidth=1)
        ax.text(xs[-1] + 0.06, ys[-1], label, color=INK, va="center", fontsize=9)
    _shade_windows(ax, 101)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 25))
    ax.set_yticklabels([f"{v}%" for v in range(0, 101, 25)])
    _hours(ax)
    ax.set_xlim(right=14.1)
    ax.set_xlabel("Finish clock time, 10-minute blocks with 20+ finishers")
    _style(ax, "Finishers identifiable\nby time alone")
    ax.set_title("Finish times are whole seconds, so in the busy middle a time rarely names one runner",
                 loc="left", color=INK, fontsize=11)
    return fig


def fig_finish_times_by_gender(rows: list[dict]):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9, 3.4))
    bin_s = 300
    for g, color, label in [("M", BLUE, "men"), ("F", ORANGE, "women")]:
        times = [r["gun_s"] for r in rows if r["gender"] == g]
        c = Counter(t // bin_s for t in times)
        ks = list(range(min(c), max(c) + 1))
        x = [(k * bin_s + bin_s / 2) / 3600 for k in ks]
        y = [c.get(k, 0) for k in ks]
        ax.step(x, y, where="mid", color=color, linewidth=2)
        peak = max(range(len(y)), key=y.__getitem__)
        ax.text(x[peak] + 0.08, y[peak] + 4, f"{label} ({len(times):,})", color=INK, fontsize=9)
    for edge in (3, 3.5, 4, 4.5, 5):
        ax.axvline(edge, color=INK2, linewidth=0.8, linestyle=(0, (2, 3)))
    ticks = [2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{int(t)}:{int(t % 1 * 60):02d}" for t in ticks])
    ax.set_xlabel("Gun finish time (dashed: the report's finish-time bands)")
    _style(ax, "Finishers per 5 minutes")
    ax.set_title("Finish times by gender (non-binary finishers, under 20 in all, not drawn separately)",
                 loc="left", color=INK, fontsize=11)
    return fig


def fig_bq_margin(rows: list[dict]):
    plt = _plt()
    margins = bq_margins(rows)
    c = Counter(m // 60 for m in margins if -15 * 60 <= m < 15 * 60)
    ks = list(range(-15, 15))
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.bar([k + 0.5 for k in ks], [c.get(k, 0) for k in ks], width=0.8, color=BLUE, linewidth=0)
    ax.axvline(0, color=INK2, linewidth=0.8, linestyle=(0, (2, 3)))
    peak = max(ks, key=lambda k: c.get(k, 0))
    ax.annotate(f"{c[peak]} runners {peak} to {peak + 1} min over by gun time", (peak + 0.5, c[peak]),
                xytext=(peak + 2.5, c[peak] * 0.97), color=INK, fontsize=9,
                arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8})
    ax.text(-0.3, max(c.values()) * 1.05, "BQ standard", ha="right", color=INK2, fontsize=9)
    ax.set_ylim(0, max(c.values()) * 1.15)
    ax.set_xlabel("Gun time minus the runner's Boston standard, minutes (negative = under)")
    _style(ax, "Finishers per minute")
    ax.set_title("No pile-up just under the Boston standard by gun time; a bump about 3 min over",
                 loc="left", color=INK, fontsize=11)
    return fig


def fig_otq_margin(rows: list[dict]):
    plt = _plt()
    cfg = json.loads(OTQ_FILE.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, (g, name) in zip(axes, (("M", "Men"), ("F", "Women"))):
        std = sec(cfg[g])
        t = [r["gun_s"] for r in rows if r["gender"] == g]
        bins = list(range(-300, 300, 30))
        counts = [sum(std + b <= x < std + b + 30 for x in t) for b in bins]
        ax.bar([(b + 15) / 60 for b in bins], counts, width=0.4, color=BLUE, linewidth=0)
        ax.axvline(0, color=INK2, linewidth=0.8, linestyle=(0, (2, 3)))
        ax.set_title(f"{name}: standard {cfg[g]}", loc="left", color=INK, fontsize=10)
        ax.set_xlabel("Minutes from the standard")
        _style(ax, "Finishers per 30 s" if g == "M" else "")
    fig.suptitle("Runners pile up just under the Olympic Trials standard", x=0.07, ha="left", color=INK, fontsize=11)
    return fig


def fig_age_gender(rows: list[dict]):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 3.6))
    med = age_gender_medians(rows)
    for g, color, label in [("M", BLUE, "men"), ("F", ORANGE, "women")]:
        pts = [(i, sec(r[f"{g}_median"] + ":00") / 3600) for i, r in enumerate(med) if r[f"{g}_median"]]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linewidth=2, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=2, zorder=3)
        ax.text(pts[0][0] - 0.15, pts[0][1], label, color=INK, fontsize=9, va="center", ha="right")
    ax.set_xticks(range(len(AGES)))
    ax.set_xticklabels([f"{r['age_group']}\n{r['M_n']} M / {r['F_n']} F" for r in med], fontsize=8)
    lo, hi = ax.get_ylim()
    ticks = [h / 4 for h in range(int(lo * 4), int(hi * 4) + 2)]
    ax.set_yticks(ticks)
    ax.set_yticklabels([hm(t * 3600) for t in ticks])
    ax.set_xlim(-0.9, len(AGES) - 0.6)
    _style(ax, "Median gun time")
    ax.set_title("Median finish time by age group (groups under 10 runners not drawn)", loc="left", color=INK, fontsize=11)
    return fig


def fig_catalog(catalog: dict):
    plt = _plt()
    table = catalog_table(catalog)[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(table) + 1.2))
    left = [0] * len(table)
    for cat, color in CATEGORY_COLORS.items():
        vals = [r[cat] for r in table]
        ax.barh(range(len(table)), vals, left=left, color=color, edgecolor="white", linewidth=2, height=0.7, label=cat)
        left = [a + b for a, b in zip(left, vals)]
    for i, r in enumerate(table):
        ax.text(left[i] + 0.15, i, str(r["total"]), va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(table)))
    ax.set_yticklabels([r["brand"] for r in table])
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Models in the catalog")
    ax.legend(frameon=False, loc="lower right", ncol=3)
    ax.set_title("Catalog models by brand and category", loc="left", color=INK, fontsize=11)
    return fig


def fig_shoe_sizes(drafts: dict, min_score: float = 0.3):
    plt = _plt()
    sides = _sides(drafts, min_score)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    edges = [2 ** (k / 4) for k in range(12, 37)]  # 8 px to 512 px, quarter-octave bins
    ax.hist(sides, bins=edges, color=BLUE, edgecolor="white", linewidth=1)
    ax.set_xscale("log")
    ticks = [8, 16, 32, 64, 128, 256, 512]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.axvline(IGNORE_SIDE, color=INK2, linewidth=0.8, linestyle=(0, (2, 3)))
    ax.text(IGNORE_SIDE * 1.04, ax.get_ylim()[1] * 0.92, "ignored when scoring", fontsize=8, color=INK2)
    ax.set_xlabel("Shorter side of the shoe box, pixels (log scale)")
    _style(ax, "Shoes")
    ax.set_title(f"Shoe size in {len(drafts)} race photos (unreviewed detector drafts, score {min_score} or higher)",
                 loc="left", color=INK, fontsize=11)
    return fig


FIGURES = {
    "finishers_per_minute": fig_finishers_per_minute,
    "finish_time_uniqueness": fig_uniqueness,
    "finish_times_by_gender": fig_finish_times_by_gender,
    "bq_margin": fig_bq_margin,
    "otq_margin": fig_otq_margin,
    "age_gender_medians": fig_age_gender,
}


def main(argv: list[str] | None = None) -> None:
    import argparse

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results_csv")
    p.add_argument("out_dir", help="keep it under data/ until the charts are cleared for publishing")
    a = p.parse_args(argv)
    rows = load_results(a.results_csv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plt = _plt()
    for name, make in FIGURES.items():
        fig = make(rows)
        fig.savefig(out / f"{name}.png")
        plt.close(fig)
    q = data_quality(rows)
    md = ["# Results EDA summary", "", markdown_table(list(q), [list(q.values())]), "",
          markdown_table(["Span", "Finishers", "alone ±0 s", "±1 s", "±2 s"],
                         [list(r.values()) for r in uniqueness_by_window(rows)]), "",
          markdown_table(list(otq_stats(rows)[0]), [list(r.values()) for r in otq_stats(rows)])]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print(f"wrote {len(FIGURES)} charts and summary.md to {out}")


if __name__ == "__main__":
    main()
