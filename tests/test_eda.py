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


def test_age_gender_medians_masks_small_groups():
    from shoedet.eda import age_gender_medians

    rows = [{"gender": "M", "age_group": "30-39", "gun_s": 3 * 3600 + i * 60} for i in range(11)]
    rows += [{"gender": "F", "age_group": "30-39", "gun_s": 4 * 3600} for _ in range(5)]
    r = next(x for x in age_gender_medians(rows) if x["age_group"] == "30-39")
    assert r["M_n"] == "11" and r["M_median"] == "3:05"
    assert r["F_n"] == "<10" and r["F_median"] == "" and r["gap_min"] == ""


def test_catalog_table_and_photo_stats():
    from shoedet.eda import catalog_table, photo_stats

    cat = {"Nike": [{"name": "A", "category": "super", "looks": {}}, {"name": "B", "category": "trainer"}],
           "On": [{"name": "C", "category": "plated"}]}
    t = catalog_table(cat)
    assert t[0] == {"brand": "Nike", "super": 1, "plated": 0, "trainer": 1, "total": 2, "researched": 1}
    drafts = {"a.jpg": {"sec": 10, "boxes": [[0, 0, 40, 20, 0.6], [0, 0, 10, 8, 0.5], [0, 0, 99, 99, 0.1]]},
              "b.jpg": {"sec": 12, "boxes": []}}
    s = photo_stats(drafts)
    assert s["photos_with_no_shoe_found"] == 1 and s["shoes_found"] == 2 and s["under_12px"] == 1


def test_credits_summary(tmp_path):
    from shoedet.eda import credits_summary

    p = tmp_path / "credits.csv"
    p.write_text("file,source_url,author,license,confident\n"
                 "a.jpg,https://x/File:Berlin_Marathon_2019_img1234.jpg,Ann,by-sa,no\n"
                 "b.jpg,https://x/File:Race.jpg,,cc0,yes\n")
    s = credits_summary(p)
    assert s["decades"] == {"2010s": 1, "no year": 1} and s["licenses"] == {"by-sa": 1, "cc0": 1}
    assert s["named_model"] == 1 and s["missing_author"] == 1
