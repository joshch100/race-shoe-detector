"""Link shoe tracks to runners by finish time, and measure how often that is unambiguous.

    # link: shoes.csv from shoedet.predict + results.csv from shoedet.results
    python -m shoedet.link match runs/predict/shoes.csv data/cim2026/results.csv data/cim2026/linked \\
        --video-start-clock 09:05:11 --tol 1.5

    # before any footage: how often does a finish time point to exactly one runner?
    python -m shoedet.link uniqueness data/cim2026/results.csv --windows configs/cim2026_windows.json

A shoe track crosses the line at video time t, which is clock time
video_start_clock + t + offset. Every runner whose official Finish ToD is within
--tol seconds of that is a candidate. One candidate: linked. More than one: left
ambiguous (a bib reader can settle those later). None: unmatched.

A runner's two shoes are two tracks. Tracks linked to the same bib are merged into
one row, by summed confidence per brand. If the shoes disagree and neither brand
has --min-share of the confidence, the runner's brand is Unclear.

match writes runner_shoes.csv (bib, brand, confidence, n_crops, n_tracks) for
shoedet.report, and links.csv (one row per track, with its candidates) for
checking. Both are per-runner data: keep them under data/, never in git.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .classify import UNCLEAR
from .sample import parse_time, resolve_windows


@dataclass(frozen=True)
class Finisher:
    bib: str
    clock_s: float


@dataclass
class Link:
    track: str
    crossing_clock_s: float
    brand: str
    confidence: float
    n_crops: int
    candidates: list[str]

    @property
    def status(self) -> str:
        return {0: "unmatched", 1: "linked"}.get(len(self.candidates), "ambiguous")


class FinishIndex:
    """Finishers sorted by clock time, for fast window lookups."""

    def __init__(self, finishers: list[Finisher]):
        self.finishers = sorted(finishers, key=lambda f: f.clock_s)
        self.times = [f.clock_s for f in self.finishers]

    def near(self, clock_s: float, tol: float) -> list[Finisher]:
        lo = bisect.bisect_left(self.times, clock_s - tol)
        hi = bisect.bisect_right(self.times, clock_s + tol)
        return self.finishers[lo:hi]


def load_finishers(results_csv: str | Path) -> list[Finisher]:
    with open(results_csv, newline="") as f:
        return [Finisher(r["bib"].strip(), parse_time(r["finish_clock"]))
                for r in csv.DictReader(f) if r.get("bib", "").strip() and r.get("finish_clock", "").strip()]


def crossing_time(row: dict, at: str = "mid") -> float:
    """Video time a track crosses the line: its first, middle or last sighting, or the best box's time."""
    first = float(row.get("first_s") or row["time_s"])
    last = float(row.get("last_s") or row["time_s"])
    return {"first": first, "last": last, "mid": (first + last) / 2, "best": float(row["time_s"])}[at]


def match(shoe_rows: list[dict], index: FinishIndex, video_start_clock_s: float, tol: float = 1.5,
          offset: float = 0.0, at: str = "mid") -> list[Link]:
    links = []
    for i, r in enumerate(shoe_rows):
        clock = video_start_clock_s + crossing_time(r, at) + offset
        cands = [f.bib for f in index.near(clock, tol)]
        links.append(Link(str(r.get("track") or i), clock, r["brand"], float(r.get("confidence") or 0.0),
                          int(r.get("n_crops") or 1), cands))
    return links


def merge_runner_shoes(links: list[Link], min_share: float = 0.6) -> list[dict]:
    """One row per linked bib, combining that runner's tracks."""
    by_bib: dict[str, list[Link]] = defaultdict(list)
    for l in links:
        if l.status == "linked":
            by_bib[l.candidates[0]].append(l)
    rows = []
    for bib, ls in by_bib.items():
        weight: Counter = Counter()
        for l in ls:
            if l.brand != UNCLEAR:
                weight[l.brand] += max(l.confidence, 1e-6)
        total = sum(weight.values())
        if total:
            brand, w = weight.most_common(1)[0]
            share = w / total
            brand = brand if share >= min_share else UNCLEAR
        else:
            brand, share = UNCLEAR, 0.0
        rows.append({"bib": bib, "brand": brand, "confidence": round(share, 3),
                     "n_crops": sum(l.n_crops for l in ls), "n_tracks": len(ls)})
    return rows


def uniqueness(finishers: list[Finisher], tol: float, start_s: float | None = None, end_s: float | None = None) -> dict:
    """Share of finishers (in a clock window) with no other finisher within tol seconds."""
    index = FinishIndex(finishers)
    inside = [f for f in index.finishers
              if (start_s is None or f.clock_s >= start_s) and (end_s is None or f.clock_s < end_s)]
    alone = sum(len(index.near(f.clock_s, tol)) == 1 for f in inside)
    sizes = [len(index.near(f.clock_s, tol)) for f in inside]
    return {"finishers": len(inside), "unique": alone,
            "unique_share": alone / len(inside) if inside else float("nan"),
            "mean_candidates": sum(sizes) / len(sizes) if sizes else float("nan")}


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _fmt(x: float) -> str:
    return "n/a" if x != x else f"{x:.0%}"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("match", help="link shoe tracks to bibs")
    m.add_argument("shoes_csv", help="shoes.csv from shoedet.predict")
    m.add_argument("results_csv", help="results.csv from shoedet.results")
    m.add_argument("out_dir")
    m.add_argument("--video-start-clock", required=True, help="clock time at 0:00 of the video, hh:mm:ss")
    m.add_argument("--tol", type=float, default=1.5, help="seconds either side of the crossing (default 1.5)")
    m.add_argument("--offset", type=float, default=0.0, help="seconds from the camera's crossing to the timing mat")
    m.add_argument("--at", choices=["first", "mid", "last", "best"], default="mid", help="which sighting is the crossing")
    m.add_argument("--min-share", type=float, default=0.6)
    u = sub.add_parser("uniqueness", help="how often a finish time names exactly one runner (aggregates only)")
    u.add_argument("results_csv")
    u.add_argument("--windows", help="windows config JSON with clock-time windows")
    u.add_argument("--tol", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0])
    a = p.parse_args(argv)

    finishers = load_finishers(a.results_csv)
    if a.cmd == "uniqueness":
        spans = [("whole race", None, None)]
        if a.windows:
            cfg = json.loads(Path(a.windows).read_text())
            if cfg.get("time_base") != "clock":
                p.error("uniqueness needs clock-time windows")
            spans += [(w.name, w.start_s, w.end_s) for w in resolve_windows(cfg["windows"], "clock", "00:00:00")]
        print("| Span | Finishers | " + " | ".join(f"unique at ±{t:g}s" for t in a.tol) + " |")
        print("| --- | --- | " + " | ".join("---" for _ in a.tol) + " |")
        for name, lo, hi in spans:
            stats = [uniqueness(finishers, t, lo, hi) for t in a.tol]
            print(f"| {name} | {stats[0]['finishers']} | " + " | ".join(_fmt(s["unique_share"]) for s in stats) + " |")
        return

    with open(a.shoes_csv, newline="") as f:
        shoe_rows = [r for r in csv.DictReader(f) if r.get("time_s") not in (None, "")]
    links = match(shoe_rows, FinishIndex(finishers), parse_time(a.video_start_clock), a.tol, a.offset, a.at)
    runners = merge_runner_shoes(links, a.min_share)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "runner_shoes.csv", runners, ["bib", "brand", "confidence", "n_crops", "n_tracks"])
    _write_csv(out / "links.csv",
               [{"track": l.track, "crossing_clock_s": round(l.crossing_clock_s, 2), "brand": l.brand,
                 "status": l.status, "candidates": " ".join(l.candidates)} for l in links],
               ["track", "crossing_clock_s", "brand", "status", "candidates"])
    c = Counter(l.status for l in links)
    print(f"{len(links)} tracks: {c['linked']} linked, {c['ambiguous']} ambiguous, {c['unmatched']} unmatched; "
          f"{len(runners)} runners written to {out / 'runner_shoes.csv'}")


if __name__ == "__main__":
    main()
