"""Extract frames from named time windows of a local video file, for labeling.

    # windows from a config file, given in finish-clock time
    python -m shoedet.sample data/raw/cim2026/finish_stream.mp4 data/frames/cim2026_test \\
        --windows configs/cim2026_windows.json --video-start-clock 09:05:11

    # or windows straight on the command line, in video time
    python -m shoedet.sample clip.mp4 data/frames/x --window a=0:10-0:40 --window b=1:00-1:30 --fps 0.25

Writes <out>/<window>/<video>_<window>_t<video seconds>.jpg and <out>/manifest.csv
(frame, window, video_s, clock). The _t<seconds> suffix is what shoedet.split
reads to split by time. Local files only: this never downloads anything.

Windows config (see configs/cim2026_windows.json):
    {"time_base": "clock" | "video", "video_start_clock": "09:05:11" | null, "fps": 0.25,
     "windows": [{"name": "w1_elite", "start": "09:08:00", "end": "09:13:00"}, ...]}
With time_base "clock", video time = clock time - video_start_clock.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

import cv2

from .extract import iter_frames

NAME_OK = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass(frozen=True)
class Window:
    name: str
    start_s: float  # video seconds
    end_s: float


def parse_time(text: str | float | int) -> float:
    """'1:02:03.5', '2:03', '75' or 75 -> seconds."""
    if isinstance(text, (int, float)):
        return float(text)
    parts = text.strip().split(":")
    if not 1 <= len(parts) <= 3 or not all(parts):
        raise ValueError(f"can't read time {text!r}; use h:mm:ss, m:ss or seconds")
    total = 0.0
    for p in parts:
        total = total * 60 + float(p)
    return total


def fmt_clock(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def video_duration(video: str | Path) -> float:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"can't open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    cap.release()
    return n / fps if fps > 0 else 0.0


def resolve_windows(raw: list[dict], time_base: str = "video", video_start_clock: str | None = None) -> list[Window]:
    """Turn config windows into video-time windows, checking names and overlaps."""
    if time_base not in ("video", "clock"):
        raise ValueError("time_base must be 'video' or 'clock'")
    offset = 0.0
    if time_base == "clock":
        if not video_start_clock:
            raise ValueError("clock-time windows need the video's start clock: --video-start-clock hh:mm:ss")
        offset = parse_time(video_start_clock)
    windows = []
    for w in raw:
        name = str(w["name"])
        if not NAME_OK.match(name):
            raise ValueError(f"window name {name!r}: use letters, digits, - and _ only")
        start, end = parse_time(w["start"]) - offset, parse_time(w["end"]) - offset
        if end <= start:
            raise ValueError(f"window {name}: end must be after start")
        if start < 0:
            raise ValueError(f"window {name} starts before the video does (check video_start_clock)")
        windows.append(Window(name, start, end))
    if len({w.name for w in windows}) != len(windows):
        raise ValueError("window names must be unique")
    ordered = sorted(windows, key=lambda w: w.start_s)
    for a, b in zip(ordered, ordered[1:]):
        if b.start_s < a.end_s:
            raise ValueError(f"windows {a.name} and {b.name} overlap; frames would be labeled twice")
    return windows


def sample_windows(video: str | Path, out_dir: str | Path, windows: list[Window], fps: float = 0.25,
                   clock_offset: float | None = None, jpeg_quality: int = 95) -> list[dict]:
    """Save frames for each window; return the manifest rows."""
    video, out_dir = Path(video), Path(out_dir)
    duration = video_duration(video)
    for w in windows:
        if w.end_s > duration + 0.5:
            raise ValueError(f"window {w.name} ends at {w.end_s:.1f}s but the video is {duration:.1f}s long")
    rows = []
    for w in windows:
        folder = out_dir / w.name
        folder.mkdir(parents=True, exist_ok=True)
        for t, img in iter_frames(video, fps, w.start_s, w.end_s):
            if t < w.start_s - 0.05:  # a coarse seek can land just before the window
                continue
            name = f"{video.stem}_{w.name}_t{t:09.3f}.jpg"
            cv2.imwrite(str(folder / name), img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            rows.append({"frame": f"{w.name}/{name}", "window": w.name, "video_s": f"{t:.3f}",
                         "clock": fmt_clock(t + clock_offset) if clock_offset is not None else ""})
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frame", "window", "video_s", "clock"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def _cli_window(text: str) -> dict:
    name, _, span = text.partition("=")
    start, _, end = span.partition("-")
    if not (name and start and end):
        raise argparse.ArgumentTypeError(f"--window must look like name=start-end, got {text!r}")
    return {"name": name, "start": start, "end": end}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", help="local video file")
    p.add_argument("out_dir", help="folder for the frames and manifest.csv")
    p.add_argument("--windows", help="windows config JSON (see configs/cim2026_windows.json)")
    p.add_argument("--window", action="append", type=_cli_window, default=[],
                   help="name=start-end in video time (h:mm:ss, m:ss or seconds); repeatable")
    p.add_argument("--video-start-clock", help="clock time at 0:00 of the video (for clock-time windows)")
    p.add_argument("--fps", type=float, default=None, help="frames per second to keep (default 0.25 = one per 4 s)")
    p.add_argument("--count", type=int, help="instead of windows: N frames spread evenly over the whole video")
    a = p.parse_args(argv)

    if sum(map(bool, (a.windows, a.window, a.count))) != 1:
        p.error("give one of: --windows FILE, --window name=start-end (repeatable), or --count N")
    start_clock = None
    if a.count:
        if a.count < 2:
            p.error("--count needs at least 2")
        end = max(video_duration(a.video) - 0.1, 0.1)  # stay clear of the last, often unreadable, frame
        windows = [Window("all", 0.0, end)]
        fps = (a.count - 1) / end * (1 + 1e-6)
    elif a.windows:
        cfg = json.loads(Path(a.windows).read_text())
        time_base = cfg.get("time_base", "video")
        start_clock = a.video_start_clock or cfg.get("video_start_clock")
        windows = resolve_windows(cfg["windows"], time_base, start_clock)
        fps = a.fps or cfg.get("fps", 0.25)
    else:
        time_base, start_clock = ("clock", a.video_start_clock) if a.video_start_clock else ("video", None)
        windows = resolve_windows(a.window, "video")
        fps = a.fps or 0.25
    offset = parse_time(start_clock) if start_clock else None
    rows = sample_windows(a.video, a.out_dir, windows, fps, offset)
    if a.count and len(rows) != a.count:
        print(f"note: got {len(rows)} frames, not {a.count} (rounding at the clip's ends)")
    per = {w.name: sum(r["window"] == w.name for r in rows) for w in windows}
    print(f"saved {len(rows)} frames to {a.out_dir}: " + ", ".join(f"{k} {v}" for k, v in per.items()))


if __name__ == "__main__":
    main()
