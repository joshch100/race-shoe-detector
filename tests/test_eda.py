"""EDA helpers on made-up results: aggregates only, small groups masked."""

import pytest

pytest.importorskip("matplotlib")

from shoedet import eda  # noqa: E402


def row(bib, g, age, gun):
    return {"bib": str(bib), "gender": g, "age": age, "age_group": "30-39", "gun_s": gun,
            "clock_s": gun + eda.GUN_CLOCK, "finish_time": "", "finish_clock": ""}


ROWS = ([row(i, "M", 30, 3 * 3600 + i) for i in range(40)] + [row(100 + i, "F", 35, 4 * 3600 + 2 * i) for i in range(12)]
        + [row(200, "NB", 30, 4 * 3600), row(201, "", 40, 5 * 3600)])


def test_small_groups_are_masked():
    who = {w["group"]: w for w in eda.who_finished(ROWS)}
    assert who["Non-binary"] == {"group": "Non-binary", "finishers": "<10"}
    assert who["Men"]["finishers"] == "40"
    cols, cells = eda.group_sizes(ROWS)
    assert cells["NB"][cols.index("4:00 to 4:30")] == "<10: not shown"
    assert cells["M"][cols.index("3:00 to 3:30")] == "40: read 75%"
    assert cells["F"][cols.index("4:00 to 4:30")] == "12: never"


def test_quality_and_binomial():
    q = eda.data_quality(ROWS)
    assert q["clock_matches_gun"] == len(ROWS) and q["missing_gender"] == 1
    assert eda.binom_two_sided(48, 68) < 0.01 and eda.binom_two_sided(5, 10) == 1.0


def test_figures_build():
    for make in (eda.fig_finishers_per_minute, eda.fig_finish_times_by_gender):
        make(ROWS)
