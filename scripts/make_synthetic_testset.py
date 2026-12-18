"""Build a labeled benchmark test set from the synthetic clip (for tests and demos only).

    python scripts/make_synthetic_testset.py data/testsets/synthetic --every 3

Writes images/*.png and testset.json in the format docs/BENCHMARK.md describes.
Runner 0's red shoes are labeled Nike "Red Racer", runner 1's white shoes Adidas
"White Trainer". PNG keeps the toy colours exact.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from make_synthetic_clip import make_clip

LABELS = [("Nike", "Red Racer"), ("Nike", "Red Racer"), ("Adidas", "White Trainer"), ("Adidas", "White Trainer")]


def make_testset(out_dir: str | Path, seconds: float = 3.0, fps: int = 30, every: int = 3,
                 race: str = "synthetic", camera: str = "synthetic-cam-A") -> Path:
    out_dir = Path(out_dir)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    clip = out_dir / "clip.mp4"
    truth = make_clip(clip, seconds, fps)
    cap = cv2.VideoCapture(str(clip))
    images = []
    for i in range(len(truth)):
        ok, bgr = cap.read()
        if not ok:
            break
        if i % every:
            continue
        name = f"synthetic_f{i:04d}.png"
        cv2.imwrite(str(images_dir / name), bgr)
        shoes = [{"box": list(map(float, b)), "brand": brand, "model": model}
                 for b, (brand, model) in zip(truth[i], LABELS)]
        images.append({"file": name, "time_s": round(i / fps, 3), "shoes": shoes})
    cap.release()
    clip.unlink()
    path = out_dir / "testset.json"
    path.write_text(json.dumps({"name": f"{race}-{camera}", "race": race, "camera": camera,
                                "images_dir": "images", "images": images}, indent=1))
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out_dir")
    p.add_argument("--every", type=int, default=3, help="keep every Nth frame")
    a = p.parse_args()
    print(f"wrote {make_testset(a.out_dir, every=a.every)}")
