"""Results conversion, on made-up rows only."""

import csv
from datetime import time, timedelta

import pytest

from shoedet.report import parse_time
from shoedet.results import age_group, convert, main, write_results

ROWS = [
    {"Bib": 101, "Age": 34, "Gender": "M", "Gun finish time": "2:58:07", "Finish ToD": "09:58:07"},
    {"Bib": 102, "Age": 19, "Gender": "F", "Gun finish time": timedelta(hours=3, minutes=1, seconds=2), "Finish ToD": time(10, 1, 2)},
    {"Bib": 103, "Age": None, "Gender": "", "Gun finish time": "4:10:00", "Finish ToD": "11:10:00"},
    {"Bib": 101, "Age": 34, "Gender": "M", "Gun finish time": "2:58:07", "Finish ToD": "09:58:07"},  # duplicate
    {"Bib": 104, "Age": 72, "Gender": "Non-Binary", "Gun finish time": "5:00:00", "Finish ToD": "12:00:00"},
]


def test_age_group():
    assert [age_group(a) for a in (12, 20, 29, 34, 69, 70, 84)] == ["under 20", "20-29", "20-29", "30-39", "60-69", "70+", "70+"]
    assert age_group(34, width=5) == "30-34" and age_group(None) == ""


def test_convert_tidies_and_dedupes():
    out = convert(ROWS)
    assert [r["bib"] for r in out] == ["101", "102", "103", "104"]
    assert out[1] == {"bib": "102", "gender": "F", "age": 19, "age_group": "under 20",
                      "finish_time": "3:01:02", "finish_clock": "10:01:02"}
    assert out[2]["gender"] == "" and out[2]["age_group"] == ""
    assert out[3]["gender"] == "NB" and out[3]["age_group"] == "70+"
    assert parse_time(out[0]["finish_time"]) == 2 * 3600 + 58 * 60 + 7  # report.py can read it


def test_missing_column_is_a_clear_error():
    with pytest.raises(KeyError, match="--col"):
        convert([{"Bib": 1}])


def test_cli_on_csv(tmp_path):
    src = tmp_path / "in.csv"
    with open(src, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["Bib", "Years", "Gender", "Gun finish time", "Finish ToD"])
        w.writeheader()
        w.writerow({"Bib": "7", "Years": "41", "Gender": "female", "Gun finish time": "3:30:00", "Finish ToD": "10:30:00"})
    out = tmp_path / "results.csv"
    main([str(src), str(out), "--col", "age=Years"])
    row = next(csv.DictReader(open(out)))
    assert row["age_group"] == "40-49" and row["gender"] == "F"


def test_reads_xlsx(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Bib", "Age", "Gender", "Gun finish time", "Finish ToD"])
    ws.append([5, 30, "M", "2:59:59", time(9, 59, 59)])
    path = tmp_path / "r.xlsx"
    wb.save(path)
    from shoedet.results import read_table

    out = convert(read_table(path))
    assert out[0]["finish_clock"] == "09:59:59" and out[0]["age_group"] == "30-39"
