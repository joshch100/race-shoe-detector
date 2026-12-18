"""Finish-time linking, on made-up finishers and the synthetic clip's predictions."""

import csv

import pytest

from shoedet.link import Finisher, FinishIndex, Link, crossing_time, main, match, merge_runner_shoes, uniqueness
from shoedet.predict import ShoeDetector, write_rows
from make_synthetic_clip import make_clip

START = 9 * 3600  # video 0:00 = 09:00:00


def shoe(track, first, last, brand="Nike", conf=0.9):
    return {"track": track, "time_s": first, "first_s": first, "last_s": last, "brand": brand,
            "confidence": conf, "n_crops": 4}


def test_crossing_time_choices():
    r = shoe(1, 10.0, 12.0)
    r["time_s"] = 11.5
    assert [crossing_time(r, a) for a in ("first", "mid", "last", "best")] == [10.0, 11.0, 12.0, 11.5]


def test_linked_ambiguous_unmatched():
    idx = FinishIndex([Finisher("1", START + 11), Finisher("2", START + 30), Finisher("3", START + 30.8)])
    links = match([shoe("a", 10, 12), shoe("b", 29, 31), shoe("c", 100, 101)], idx, START, tol=1.5)
    assert [(l.status, l.candidates) for l in links] == [("linked", ["1"]), ("ambiguous", ["2", "3"]), ("unmatched", [])]
    shifted = match([shoe("a", 13, 15)], idx, START, tol=1.0, offset=-3)
    assert shifted[0].candidates == ["1"]


def test_two_shoes_of_one_runner_merge():
    agree = [Link("1", 0, "Nike", 0.9, 3, ["7"]), Link("2", 0, "Nike", 0.8, 2, ["7"])]
    assert merge_runner_shoes(agree) == [{"bib": "7", "brand": "Nike", "confidence": 1.0, "n_crops": 5, "n_tracks": 2}]
    split = [Link("1", 0, "Nike", 0.6, 3, ["7"]), Link("2", 0, "Hoka", 0.6, 3, ["7"])]
    assert merge_runner_shoes(split)[0]["brand"] == "Unclear"
    one_unclear = [Link("1", 0, "Nike", 0.7, 3, ["7"]), Link("2", 0, "Unclear", 0.0, 3, ["7"])]
    assert merge_runner_shoes(one_unclear)[0]["brand"] == "Nike"
    assert merge_runner_shoes([Link("1", 0, "Nike", 0.9, 3, ["7", "8"])]) == []  # ambiguous: no row


def test_uniqueness():
    fs = [Finisher("1", 0), Finisher("2", 10), Finisher("3", 10.5), Finisher("4", 50)]
    u = uniqueness(fs, tol=1.0)
    assert u["finishers"] == 4 and u["unique"] == 2 and u["unique_share"] == 0.5
    assert uniqueness(fs, 1.0, start_s=40, end_s=60)["unique_share"] == 1.0


def test_end_to_end_on_synthetic_clip(tmp_path):
    clip = tmp_path / "clip.mp4"
    make_clip(clip, seconds=3, fps=30)
    det = ShoeDetector.load("synthetic")
    result = det.predict_video(clip, fps=15)
    write_rows(result.shoes, tmp_path)
    # Both synthetic runners are on screen the whole clip, so all four tracks cross at about 1.5 s
    # and land on the one finisher there: linking alone can't separate runners who cross together.
    results = tmp_path / "results.csv"
    with open(results, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["bib", "finish_clock"])
        w.writeheader()
        w.writerow({"bib": "11", "finish_clock": "09:00:01"})
    out = tmp_path / "linked"
    main(["match", str(tmp_path / "shoes.csv"), str(results), str(out), "--video-start-clock", "09:00:00"])
    rows = list(csv.DictReader(open(out / "runner_shoes.csv")))
    assert len(rows) == 1 and rows[0]["bib"] == "11" and rows[0]["n_tracks"] == "4"
    assert rows[0]["brand"] == "Unclear"  # Nike and Adidas tracks all landed on one bib and split the vote
    links = list(csv.DictReader(open(out / "links.csv")))
    assert {l["status"] for l in links} == {"linked"}
