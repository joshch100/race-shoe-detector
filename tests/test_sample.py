"""Windowed frame sampling, on the synthetic clip only."""

import csv
import json

import pytest

from make_synthetic_clip import make_clip
from shoedet.extract import time_from_name
from shoedet.sample import Window, main, parse_time, resolve_windows, sample_windows


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("raw") / "finish.mp4"
    make_clip(path, seconds=3, fps=30)
    return path


def test_parse_time():
    assert parse_time("1:02:03.5") == 3723.5
    assert parse_time("2:03") == 123
    assert parse_time("75") == 75 and parse_time(4) == 4.0
    with pytest.raises(ValueError):
        parse_time("1::2")


def test_clock_windows_shift_by_video_start():
    ws = resolve_windows([{"name": "a", "start": "09:08:00", "end": "09:13:00"}], "clock", "09:05:11")
    assert ws == [Window("a", 169.0, 469.0)]


@pytest.mark.parametrize("raw,base,start,msg", [
    ([{"name": "a", "start": "09:00:00", "end": "09:01:00"}], "clock", None, "start clock"),
    ([{"name": "a", "start": "09:00:00", "end": "09:01:00"}], "clock", "09:05:00", "before the video"),
    ([{"name": "a", "start": "10", "end": "5"}], "video", None, "after start"),
    ([{"name": "a", "start": "0", "end": "10"}, {"name": "b", "start": "5", "end": "15"}], "video", None, "overlap"),
    ([{"name": "a", "start": "0", "end": "1"}, {"name": "a", "start": "2", "end": "3"}], "video", None, "unique"),
    ([{"name": "a/b", "start": "0", "end": "1"}], "video", None, "letters"),
])
def test_bad_windows_are_rejected(raw, base, start, msg):
    with pytest.raises(ValueError, match=msg):
        resolve_windows(raw, base, start)


def test_samples_each_window_at_the_requested_rate(clip, tmp_path):
    ws = [Window("early", 0.0, 1.0), Window("late", 2.0, 2.9)]
    rows = sample_windows(clip, tmp_path, ws, fps=2, clock_offset=parse_time("09:00:00"))
    early = [r for r in rows if r["window"] == "early"]
    late = [r for r in rows if r["window"] == "late"]
    assert [float(r["video_s"]) for r in early] == pytest.approx([0.0, 0.5, 1.0], abs=0.04)
    assert len(late) == 2 and all(2.0 - 0.05 <= float(r["video_s"]) <= 2.9 for r in late)
    assert early[1]["clock"] == "09:00:00" or early[1]["clock"] == "09:00:01"
    for r in rows:
        path = tmp_path / r["frame"]
        assert path.exists() and r["frame"].startswith(r["window"] + "/")
        assert time_from_name(path.name) == pytest.approx(float(r["video_s"]), abs=1e-3)  # shoedet.split can read it
    assert len(list(csv.DictReader(open(tmp_path / "manifest.csv")))) == len(rows)


def test_window_past_the_end_is_an_error(clip, tmp_path):
    with pytest.raises(ValueError, match="video is"):
        sample_windows(clip, tmp_path, [Window("x", 1.0, 10.0)])


def test_cli_with_clock_config(clip, tmp_path):
    cfg = tmp_path / "windows.json"
    cfg.write_text(json.dumps({"time_base": "clock", "video_start_clock": None, "fps": 1,
                               "windows": [{"name": "w1", "start": "09:00:00", "end": "09:00:01"},
                                           {"name": "w2", "start": "09:00:02", "end": "09:00:02.9"}]}))
    out = tmp_path / "frames"
    main([str(clip), str(out), "--windows", str(cfg), "--video-start-clock", "09:00:00"])
    rows = list(csv.DictReader(open(out / "manifest.csv")))
    assert {r["window"] for r in rows} == {"w1", "w2"}
    assert [r["clock"] for r in rows if r["window"] == "w1"] == ["09:00:00", "09:00:01"]


def test_cli_inline_windows(clip, tmp_path):
    out = tmp_path / "f"
    main([str(clip), str(out), "--window", "a=0-1", "--window", "b=0:02-0:02.9", "--fps", "1"])
    assert len(list(csv.DictReader(open(out / "manifest.csv")))) == 3
    with pytest.raises(SystemExit):
        main([str(clip), str(out)])


def test_cim_config_is_valid():
    from pathlib import Path

    cfg = json.loads((Path(__file__).resolve().parents[1] / "configs" / "cim2026_windows.json").read_text())
    ws = resolve_windows(cfg["windows"], cfg["time_base"], "09:05:11")
    assert [w.name for w in ws] == ["w1_elite", "w2_sub3", "w3_peak", "w4_late"]
    assert all(w.end_s - w.start_s == 300 for w in ws)
    assert int(300 * cfg["fps"]) == 75  # 75 frames per window, 300 in all


def test_cli_count_spreads_frames_over_the_video(clip, tmp_path):
    out = tmp_path / "c"
    main([str(clip), str(out), "--count", "5"])
    rows = list(csv.DictReader(open(out / "manifest.csv")))
    times = [float(r["video_s"]) for r in rows]
    assert len(rows) == 5 and times[0] == 0.0 and times[-1] > 2.5
    assert all(r["frame"].startswith("all/") for r in rows)
    with pytest.raises(SystemExit):
        main([str(clip), str(out), "--count", "5", "--window", "a=0-1"])


def test_cim_cohort_config_is_valid_and_covers_the_elite_test_window():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    cohort = json.loads((root / "configs" / "cim2026_cohorts.json").read_text())
    [w] = resolve_windows(cohort["windows"], cohort["time_base"], "09:05:11")
    tests = json.loads((root / "configs" / "cim2026_windows.json").read_text())
    elite = resolve_windows(tests["windows"], tests["time_base"], "09:05:11")[0]
    assert w.name == "elite_otq" and w.end_s - w.start_s == 32 * 60
    assert w.start_s <= elite.start_s and elite.end_s <= w.end_s  # documented overlap: test frames never trained on
