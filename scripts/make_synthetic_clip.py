"""Write a tiny fake race clip for tests: grey road, two 'runners' with coloured 'shoes'.

    python scripts/make_synthetic_clip.py data/raw/synthetic.mp4 --seconds 3 --fps 30

Returns the shoe boxes per frame so tests can check crops against known positions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

W, H = 320, 180
RUNNERS = [  # (start x, speed px per frame, y of feet, body colour, shoe colour)
    (20, 3, 150, (200, 120, 60), (0, 0, 255)),
    (260, -2, 140, (60, 160, 60), (255, 255, 255)),
]


def shoe_boxes(i: int) -> list[tuple[int, int, int, int]]:
    boxes = []
    for x0, v, feet_y, _, _ in RUNNERS:
        x = x0 + v * i
        boxes.append((x - 14, feet_y - 8, x - 2, feet_y))
        boxes.append((x + 2, feet_y - 8, x + 14, feet_y))
    return boxes


def make_clip(path: str | Path, seconds: float = 3.0, fps: int = 30) -> list[list[tuple[int, int, int, int]]]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError("OpenCV can't write mp4 here")
    all_boxes = []
    for i in range(int(seconds * fps)):
        img = np.full((H, W, 3), 110, np.uint8)
        cv2.line(img, (0, 160), (W, 160), (200, 200, 200), 1)
        for x0, v, feet_y, body, shoe in RUNNERS:
            x = x0 + v * i
            cv2.rectangle(img, (x - 10, feet_y - 70), (x + 10, feet_y - 10), body, -1)
        boxes = shoe_boxes(i)
        for (x1, y1, x2, y2), (_, _, _, _, shoe) in zip(boxes, [r for r in RUNNERS for _ in (0, 1)]):
            cv2.rectangle(img, (x1, y1), (x2, y2), shoe, -1)
        writer.write(img)
        all_boxes.append(boxes)
    writer.release()
    return all_boxes


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--fps", type=int, default=30)
    a = p.parse_args()
    make_clip(a.out, a.seconds, a.fps)
    print(f"wrote {a.out}")
