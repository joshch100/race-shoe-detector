"""Sample frames from a local video file at a fixed rate.

    python -m shoedet.extract data/raw/finish_cam.mp4 data/frames --fps 5 --start 3600 --end 5400

Frames are saved as <video>_t<seconds>.jpg so the timestamp travels with the file;
`shoedet.split` uses it to split train and test by time window. A manifest.csv
with frame, time_s and source is written next to them.
"""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

FRAME_NAME = re.compile(r"_t(\d+\.\d+)\.jpg$")


@dataclass(frozen=True)
class Frame:
    path: Path
    time_s: float


def frame_name(stem: str, time_s: float) -> str:
    return f"{stem}_t{time_s:09.3f}.jpg"


def time_from_name(name: str) -> float:
    match = FRAME_NAME.search(name)
    if not match:
        raise ValueError(f"no timestamp in frame name: {name}")
    return float(match.group(1))


def iter_frames(
    video: str | Path,
    fps: float = 5.0,
    start_s: float = 0.0,
    end_s: float | None = None,
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (time_s, BGR image) once every 1/fps seconds between start_s and end_s.

    Reads the video in order rather than seeking, which is slower but exact
    for the variable frame rates that streamed video often has.
    """
    if fps <= 0:
        raise ValueError("fps must be positive")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"can't open video: {video}")
    if start_s > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)

    step = 1.0 / fps
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tol = 0.5 / native_fps  # half a source frame, so 30 fps sampled at 5 fps keeps every 6th frame
    next_t = start_s
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if end_s is not None and t > end_s:
                break
            if t < next_t - tol:
                continue
            yield t, img
            next_t += step
            while next_t <= t:  # skip ahead if the source dropped frames
                next_t += step
    finally:
        cap.release()


def extract_frames(
    video: str | Path,
    out_dir: str | Path,
    fps: float = 5.0,
    start_s: float = 0.0,
    end_s: float | None = None,
    jpeg_quality: int = 95,
) -> list[Frame]:
    """Save one frame every 1/fps seconds between start_s and end_s (see iter_frames)."""
    video, out_dir = Path(video), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames: list[Frame] = []
    for t, img in iter_frames(video, fps, start_s, end_s):
        path = out_dir / frame_name(video.stem, t)
        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        frames.append(Frame(path, t))

    with open(out_dir / "manifest.csv", "a", newline="") as f:
        writer = csv.writer(f)
        if f.tell() == 0:
            writer.writerow(["frame", "time_s", "source"])
        for fr in frames:
            writer.writerow([fr.path.name, f"{fr.time_s:.3f}", video.name])
    return frames


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", help="local video file")
    p.add_argument("out_dir", help="folder for the frames")
    p.add_argument("--fps", type=float, default=5.0, help="frames to keep per second (default 5)")
    p.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    p.add_argument("--end", type=float, default=None, help="end time in seconds")
    args = p.parse_args(argv)
    frames = extract_frames(args.video, args.out_dir, args.fps, args.start, args.end)
    span = f"{frames[0].time_s:.1f}s to {frames[-1].time_s:.1f}s" if frames else "nothing"
    print(f"saved {len(frames)} frames ({span}) to {args.out_dir}")


if __name__ == "__main__":
    main()
