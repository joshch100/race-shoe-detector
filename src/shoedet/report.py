"""Join per-runner shoe brands to official results and report the most popular brands.

    python -m shoedet.report data/runner_shoes.csv data/results.csv data/report --top 5

runner_shoes.csv  one row per tracked runner: bib, brand, confidence, n_crops
results.csv       official results: bib, gender, age_group, finish_time (h:mm:ss)

Writes brand_stats.csv and report.md with aggregate counts only, never a list of
named runners and their shoes. Groups smaller than --min-group are left out so a
single runner can't be picked out of a small group.

Only named brands are ranked. "Unclear" and "Other" are left out of the ranking and
show up as lower coverage, so read the share next to the coverage.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from shoedet.classify import UNCLEAR

OTHER = "Other"
# Finish-time edges in seconds: sub 3:00, 3:00-3:30, and so on.
DEFAULT_EDGES = (3 * 3600, 3 * 3600 + 30 * 60, 4 * 3600, 4 * 3600 + 30 * 60, 5 * 3600)


@dataclass(frozen=True)
class Runner:
    bib: str
    brand: str
    gender: str
    age_group: str
    finish_s: int


def norm_bib(bib: str) -> str:
    return bib.strip().lstrip("0").upper()


def parse_time(text: str) -> int:
    """'3:05:09' is h:mm:ss. Two parts are read as m:ss, never as h:mm."""
    parts = [int(float(p)) for p in text.strip().split(":")]
    if len(parts) == 2:
        parts = [0, *parts]
    if len(parts) != 3:
        raise ValueError(f"can't read finish time: {text!r}")
    h, m, s = parts
    return h * 3600 + m * 60 + s


def _hm(seconds: int) -> str:
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}"


def time_bucket(finish_s: int, edges: tuple[int, ...] = DEFAULT_EDGES) -> str:
    if finish_s < edges[0]:
        return f"sub {_hm(edges[0])}"
    for lo, hi in zip(edges, edges[1:]):
        if finish_s < hi:
            return f"{_hm(lo)} to {_hm(hi)}"
    return f"{_hm(edges[-1])}+"


def join_results(shoes_csv: str | Path, results_csv: str | Path) -> tuple[list[Runner], int, int]:
    """Match runners to results by bib. Returns (runners, unmatched_shoes, results_without_shoes)."""
    with open(results_csv, newline="") as f:
        results = {norm_bib(r["bib"]): r for r in csv.DictReader(f) if r["bib"].strip()}
    with open(shoes_csv, newline="") as f:
        shoes = list(csv.DictReader(f))

    runners: list[Runner] = []
    seen: set[str] = set()
    unmatched = 0
    for row in shoes:
        bib = norm_bib(row["bib"])
        res = results.get(bib)
        if res is None or bib in seen:  # unknown bib, or the same runner tracked twice
            unmatched += res is None
            continue
        seen.add(bib)
        runners.append(Runner(bib, row["brand"].strip(), res["gender"].strip(), res["age_group"].strip(), parse_time(res["finish_time"])))
    return runners, unmatched, len(results) - len(seen)


def groupings(runners: list[Runner]) -> dict[str, dict[str, list[Runner]]]:
    out: dict[str, dict[str, list[Runner]]] = {"all": {"all": list(runners)}, "gender": defaultdict(list), "age_group": defaultdict(list), "finish_time": defaultdict(list)}
    for r in runners:
        out["gender"][r.gender].append(r)
        out["age_group"][r.age_group].append(r)
        out["finish_time"][time_bucket(r.finish_s)].append(r)
    return out


def brand_stats(runners: list[Runner], top: int = 5, min_group: int = 10) -> list[dict]:
    """One row per (group type, group, brand) for the top brands in each group."""
    rows: list[dict] = []
    for kind, groups in groupings(runners).items():
        for name, members in sorted(groups.items()):
            if len(members) < min_group:
                continue
            counts = Counter(m.brand for m in members if m.brand not in (UNCLEAR, OTHER))
            named = sum(counts.values())
            for rank, (brand, n) in enumerate(counts.most_common(top), 1):
                rows.append({"group_type": kind, "group": name, "rank": rank, "brand": brand, "runners": n,
                             "share_of_named": round(n / named, 3), "group_runners": len(members),
                             "coverage": round(named / len(members), 3)})
    return rows


def write_report(rows: list[dict], out_dir: str | Path, matched: int, unmatched: int, no_shoes: int, min_group: int) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = ["group_type", "group", "rank", "brand", "runners", "share_of_named", "group_runners", "coverage"]
    with open(out_dir / "brand_stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    lines = ["# Shoe brands by group", "",
             f"{matched} runners matched to results; {unmatched} shoe rows had no matching bib; "
             f"{no_shoes} finishers had no shoe row. Groups under {min_group} runners are left out.", "",
             "Share is of runners with a named brand. Coverage is the share of the group with a named brand.", ""]
    last = None
    for r in rows:
        key = (r["group_type"], r["group"])
        if key != last:
            lines += ["", f"## {r['group_type']}: {r['group']} ({r['group_runners']} runners, coverage {r['coverage']:.0%})", "",
                      "| Rank | Brand | Runners | Share |", "| --- | --- | --- | --- |"]
            last = key
        lines.append(f"| {r['rank']} | {r['brand']} | {r['runners']} | {r['share_of_named']:.0%} |")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("shoes_csv")
    p.add_argument("results_csv")
    p.add_argument("out_dir")
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--min-group", type=int, default=10, help="leave out groups smaller than this")
    a = p.parse_args(argv)
    runners, unmatched, no_shoes = join_results(a.shoes_csv, a.results_csv)
    rows = brand_stats(runners, a.top, a.min_group)
    write_report(rows, a.out_dir, len(runners), unmatched, no_shoes, a.min_group)
    print(f"{len(runners)} runners matched ({unmatched} unmatched bibs); wrote {len(rows)} rows to {a.out_dir}")


if __name__ == "__main__":
    main()
