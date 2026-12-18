"""Turn an official results file into the results.csv that shoedet.report and shoedet.link read.

    python -m shoedet.results "data/raw/cim2026/Shoe Research Project.xlsx" data/cim2026/results.csv

Reads .xlsx (needs openpyxl: pip install -e ".[xlsx]") or .csv. Default column
names match the CIM 2026 file (Bib, Age, Gender, Gun finish time, Finish ToD);
pass --col to map others, e.g. --col finish_time="Chip Time".

Writes: bib, gender, age, age_group, finish_time (h:mm:ss), finish_clock (hh:mm:ss).
Gender values are tidied to M, F, NB, or "" when blank. The output stays in
data/ (gitignored): it is per-runner data.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from datetime import datetime, time, timedelta
from pathlib import Path

DEFAULT_COLUMNS = {"bib": "Bib", "age": "Age", "gender": "Gender",
                   "finish_time": "Gun finish time", "finish_clock": "Finish ToD"}
GENDERS = {"m": "M", "male": "M", "man": "M", "f": "F", "female": "F", "woman": "F",
           "nb": "NB", "x": "NB", "non-binary": "NB", "nonbinary": "NB"}


def age_group(age: int | None, width: int = 10, top: int = 70) -> str:
    """10-year groups by default: under 20, 20-29, ..., 70+. Blank age -> ''."""
    if age is None:
        return ""
    if age < 20:
        return "under 20"
    if age >= top:
        return f"{top}+"
    lo = 20 + (age - 20) // width * width
    return f"{lo}-{lo + width - 1}"


def _hms(value) -> str:
    """Excel times arrive as time, timedelta, datetime or text; return h:mm:ss."""
    if value is None or value == "":
        return ""
    if isinstance(value, timedelta):
        s = int(round(value.total_seconds()))
    elif isinstance(value, (time, datetime)):
        s = value.hour * 3600 + value.minute * 60 + value.second
    else:
        parts = [int(float(p)) for p in str(value).strip().split(":")]
        if len(parts) == 2:
            parts = [0, *parts]
        if len(parts) != 3:
            raise ValueError(f"can't read time {value!r}")
        s = parts[0] * 3600 + parts[1] * 60 + parts[2]
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def _clock(value) -> str:
    t = _hms(value)
    if not t:
        return ""
    h, m, s = t.split(":")
    return f"{int(h):02d}:{m}:{s}"


def read_table(path: str | Path) -> list[dict]:
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        try:
            import openpyxl
        except ImportError as e:
            raise ImportError('reading .xlsx needs openpyxl: pip install -e ".[xlsx]"') from e
        ws = openpyxl.load_workbook(path, read_only=True, data_only=True).active
        ws.reset_dimensions()  # some exporters write a wrong sheet size, which hides every row
        rows = ws.iter_rows(values_only=True)
        header = [str(h).strip() if h is not None else "" for h in next(rows)]
        return [dict(zip(header, r)) for r in rows if any(v not in (None, "") for v in r)]
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def convert(rows: list[dict], columns: dict[str, str] | None = None, age_width: int = 10) -> list[dict]:
    cols = {**DEFAULT_COLUMNS, **(columns or {})}
    missing = [v for v in cols.values() if rows and v not in rows[0]]
    if missing:
        raise KeyError(f"columns not found: {missing}; found {list(rows[0])}. Map them with --col")
    out, seen = [], set()
    for r in rows:
        bib = str(r[cols["bib"]] or "").strip()
        if not bib or bib in seen:
            continue
        seen.add(bib)
        raw_age = r.get(cols["age"])
        age = int(float(raw_age)) if raw_age not in (None, "") else None
        gender = GENDERS.get(str(r.get(cols["gender"]) or "").strip().lower(), "")
        out.append({"bib": bib, "gender": gender, "age": "" if age is None else age,
                    "age_group": age_group(age, age_width), "finish_time": _hms(r.get(cols["finish_time"])),
                    "finish_clock": _clock(r.get(cols["finish_clock"]))})
    return out


def write_results(rows: list[dict], out: str | Path) -> None:
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["bib", "gender", "age", "age_group", "finish_time", "finish_clock"])
        w.writeheader()
        w.writerows(rows)


def summary(rows: list[dict]) -> str:
    """Aggregate counts only."""
    g = Counter(r["gender"] or "blank" for r in rows)
    a = Counter(r["age_group"] or "blank" for r in rows)
    order = sorted(a, key=lambda k: (k == "blank", k != "under 20", k))
    return (f"{len(rows)} runners. Gender: " + ", ".join(f"{k} {v}" for k, v in g.most_common())
            + ". Age groups: " + ", ".join(f"{k} {a[k]}" for k in order))


def _col(text: str) -> tuple[str, str]:
    key, _, name = text.partition("=")
    if key not in DEFAULT_COLUMNS or not name:
        raise argparse.ArgumentTypeError(f"--col must be one of {list(DEFAULT_COLUMNS)}=<column name>")
    return key, name


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="official results, .xlsx or .csv")
    p.add_argument("out", help="results.csv to write (keep it under data/)")
    p.add_argument("--col", action="append", type=_col, default=[], help="field=column name; repeatable")
    p.add_argument("--age-width", type=int, default=10, help="years per age group (default 10)")
    a = p.parse_args(argv)
    rows = convert(read_table(a.source), dict(a.col), a.age_width)
    write_results(rows, a.out)
    print(summary(rows))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
