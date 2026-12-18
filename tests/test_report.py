"""Shoe-to-results join and brand stats, on made-up runners."""

import csv

import pytest

from shoedet.report import brand_stats, join_results, main, parse_time, time_bucket


def write(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return path


def test_parse_time_and_buckets():
    assert parse_time("2:59:59") == 10799
    assert parse_time("45:30") == 2730
    assert time_bucket(parse_time("2:59:59")) == "sub 3:00"
    assert time_bucket(parse_time("3:00:00")) == "3:00 to 3:30"
    assert time_bucket(parse_time("5:30:00")) == "5:00+"
    with pytest.raises(ValueError):
        parse_time("1:2:3:4")


@pytest.fixture
def files(tmp_path):
    results = [[str(i), "M" if i % 2 else "F", "M30-34", f"2:{50 + i % 5}:00"] for i in range(1, 41)]
    results.append(["99", "F", "F40-44", "4:10:00"])  # finisher nobody saw
    shoes = [[f"{i:04d}", "Nike" if i <= 24 else "Adidas" if i <= 32 else "Unclear", 0.9, 5] for i in range(1, 41)]
    shoes += [["0007", "Hoka", 0.9, 5], ["555", "Nike", 0.9, 5]]  # same runner twice; bib not in results
    return (write(tmp_path / "shoes.csv", ["bib", "brand", "confidence", "n_crops"], shoes),
            write(tmp_path / "results.csv", ["bib", "gender", "age_group", "finish_time"], results))


def test_join_matches_bibs_ignoring_leading_zeros(files):
    runners, unmatched, no_shoes = join_results(*files)
    assert len(runners) == 40  # the repeat of bib 7 is dropped
    assert unmatched == 1 and no_shoes == 1
    assert next(r for r in runners if r.bib == "7").brand == "Nike"  # first sighting wins


def test_stats_rank_named_brands_and_report_coverage(files):
    runners, _, _ = join_results(*files)
    rows = brand_stats(runners, top=2, min_group=10)
    top_all = [r for r in rows if r["group_type"] == "all"]
    assert [(r["brand"], r["runners"]) for r in top_all] == [("Nike", 24), ("Adidas", 8)]
    assert top_all[0]["coverage"] == pytest.approx(32 / 40)
    assert top_all[0]["share_of_named"] == pytest.approx(24 / 32)


def test_small_groups_are_left_out(files):
    runners, _, _ = join_results(*files)
    assert not any(r["group"] == "F40-44" for r in brand_stats(runners, min_group=10))
    assert all(r["group_runners"] >= 10 for r in brand_stats(runners, min_group=10))


def test_cli_writes_aggregate_files_only(files, tmp_path):
    main([str(files[0]), str(files[1]), str(tmp_path / "out"), "--top", "3"])
    text = (tmp_path / "out" / "report.md").read_text()
    assert "Nike" in text and "| Rank |" in text
    assert "0007" not in text  # no per-runner rows
    assert (tmp_path / "out" / "brand_stats.csv").exists()
