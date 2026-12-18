"""Find shoes and name their brands in a photo, a folder of photos, or a video.

    python -m shoedet.predict race_photo.jpg results/
    python -m shoedet.predict photos/ results/
    python -m shoedet.predict finish_line.mp4 results/ --fps 10 --start 3600 --end 3900

Writes results/shoes.csv and results/shoes.json, plus annotated copies of the
input (boxes and brands drawn on) unless --no-annotate.

Photos: one row per shoe, brand from that single crop.
Video:  shoes are tracked across sampled frames and one row is written per
        track, with the brand voted over all its crops (shoedet.classify.vote).
        A logo that is blurred in one frame is often readable in the next.

From Python:

    from shoedet import ShoeDetector
    det = ShoeDetector.load("synthetic")
    shoes = det.predict("race_photo.jpg")
"""

from __future__ import annotations

import argparse
import csv
import json
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .boxes import Box
from .classify import UNCLEAR, vote
from .extract import iter_frames
from .models import BACKENDS, BrandNamer, ShoeFinder, load_backend
from .track import Tracker

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}


@dataclass
class Shoe:
    source: str
    box: Box  # for a video track: its highest-scoring box
    brand: str
    confidence: float
    n_crops: int = 1
    time_s: float | None = None  # video: time of `box`
    first_s: float | None = None
    last_s: float | None = None
    track: int | None = None

    def row(self) -> dict:
        b = self.box
        return {
            "source": self.source, "track": self.track, "time_s": _r(self.time_s),
            "first_s": _r(self.first_s), "last_s": _r(self.last_s),
            "x1": round(float(b.x1), 1), "y1": round(float(b.y1), 1),
            "x2": round(float(b.x2), 1), "y2": round(float(b.y2), 1),
            "score": round(float(b.score), 3), "brand": self.brand, "confidence": round(float(self.confidence), 3),
            "n_crops": self.n_crops,
        }


def _r(v: float | None) -> float | None:
    return None if v is None else round(float(v), 3)


@dataclass
class VideoResult:
    shoes: list[Shoe]
    # Per sampled frame: (time_s, [(track id, box)]), for drawing and debugging.
    frames: list[tuple[float, list[tuple[int, Box]]]] = field(default_factory=list)


class ShoeDetector:
    def __init__(
        self,
        finder: ShoeFinder,
        namer: BrandNamer,
        min_score: float = 0.3,
        pad: float = 0.15,
        min_conf: float = 0.6,
        min_crops: int = 3,
        min_share: float = 0.6,
        min_track_frames: int = 2,
        max_dist: float = 0.75,
        max_gap: int = 2,
    ):
        """min_conf: photo brand threshold. min_crops / min_share: video vote thresholds.
        Tracks seen in fewer than min_track_frames frames are dropped as noise."""
        self.finder, self.namer = finder, namer
        self.min_score, self.pad, self.min_conf = min_score, pad, min_conf
        self.min_crops, self.min_share, self.min_track_frames = min_crops, min_share, min_track_frames
        self.max_dist, self.max_gap = max_dist, max_gap

    @classmethod
    def load(cls, backend: str = "synthetic", **kwargs) -> "ShoeDetector":
        finder, namer = load_backend(backend)
        return cls(finder, namer, **kwargs)

    # --- one image ---------------------------------------------------------

    def _detect(self, rgb: np.ndarray) -> tuple[list[Box], list[dict[str, float]]]:
        boxes = [b for b in self.finder.find(rgb) if b.score >= self.min_score]
        h, w = rgb.shape[:2]
        crops = []
        for b in boxes:
            p = b.padded(self.pad, w, h)
            crops.append(rgb[int(p.y1) : max(int(p.y2), int(p.y1) + 1), int(p.x1) : max(int(p.x2), int(p.x1) + 1)])
        return boxes, (self.namer.name_brands(crops) if crops else [])

    def predict_image(self, image: str | Path | np.ndarray, source: str | None = None) -> list[Shoe]:
        """image: a path, or an RGB numpy array."""
        if isinstance(image, (str, Path)):
            source = source or Path(image).name
            image = _read_rgb(image)
        boxes, probs = self._detect(image)
        shoes = []
        for b, p in zip(boxes, probs):
            v = vote([p], min_crops=1, min_share=self.min_conf)
            shoes.append(Shoe(source or "image", b, v.label, v.confidence))
        return shoes

    # --- video -------------------------------------------------------------

    def predict_video(self, video: str | Path, fps: float = 10.0, start_s: float = 0.0, end_s: float | None = None) -> VideoResult:
        tracker = Tracker(self.max_dist, self.max_gap)
        probs_by_track: dict[int, list[dict[str, float]]] = {}
        frames: list[tuple[float, list[tuple[int, Box]]]] = []
        for t, bgr in iter_frames(video, fps, start_s, end_s):
            boxes, probs = self._detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            ids = tracker.update(t, boxes)
            for tid, p in zip(ids, probs):
                probs_by_track.setdefault(tid, []).append(p)
            frames.append((t, list(zip(ids, boxes))))

        shoes = []
        for tr in tracker.tracks:
            if len(tr.boxes) < self.min_track_frames:
                continue
            v = vote(probs_by_track.get(tr.id, []), self.min_crops, self.min_share)
            best = max(range(len(tr.boxes)), key=lambda i: tr.boxes[i].score)
            shoes.append(Shoe(Path(video).name, tr.boxes[best], v.label, v.confidence, v.n_crops,
                              tr.times[best], tr.times[0], tr.times[-1], tr.id))
        return VideoResult(shoes, frames)

    # --- anything ----------------------------------------------------------

    def predict(self, path: str | Path, **video_kwargs) -> list[Shoe]:
        """A photo, a folder of photos, or a video, decided by the path."""
        path = Path(path)
        if path.is_dir():
            return [s for p in image_files(path) for s in self.predict_image(p)]
        if path.suffix.lower() in VIDEO_EXT:
            return self.predict_video(path, **video_kwargs).shoes
        if path.suffix.lower() in IMAGE_EXT:
            return self.predict_image(path)
        raise ValueError(f"not a photo, folder or video: {path}")


def image_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT)


def _read_rgb(path: str | Path) -> np.ndarray:
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(f"can't read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# --- drawing and output --------------------------------------------------------


def _colour(key: str) -> tuple[int, int, int]:
    h = zlib.crc32(key.encode())
    return (64 + h % 192, 64 + (h >> 8) % 192, 64 + (h >> 16) % 192)


def draw(bgr: np.ndarray, items: list[tuple[Box, str]]) -> np.ndarray:
    """Draw boxes with labels on a copy of a BGR image."""
    out = bgr.copy()
    scale = max(0.35, min(out.shape[:2]) / 900)
    for b, label in items:
        c = _colour(label.split(" ")[0])
        p1, p2 = (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2))
        cv2.rectangle(out, p1, p2, c, max(1, int(scale * 2)))
        cv2.putText(out, label, (p1[0], max(10, p1[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, scale, c, 1, cv2.LINE_AA)
    return out


def write_rows(shoes: list[Shoe], out_dir: Path) -> None:
    rows = [s.row() for s in shoes]
    fields = list(Shoe("", Box(0, 0, 0, 0), "", 0.0).row())
    with open(out_dir / "shoes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (out_dir / "shoes.json").write_text(json.dumps(rows, indent=1))


def annotate_video(video: Path, result: VideoResult, out_path: Path, fps: float, start_s: float = 0.0, end_s: float | None = None) -> None:
    """Second pass over the same sampled frames, drawing each track's final brand."""
    brand = {s.track: s.brand for s in result.shoes}
    writer = None
    try:
        for (t, bgr), (_, dets) in zip(iter_frames(video, fps, start_s, end_s), result.frames):
            if writer is None:
                h, w = bgr.shape[:2]
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            items = [(b, f"{brand[tid]} #{tid}") for tid, b in dets if tid in brand]
            writer.write(draw(bgr, items))
    finally:
        if writer is not None:
            writer.release()


def run(input_path: str | Path, out_dir: str | Path, backend: str = "synthetic", fps: float = 10.0,
        start_s: float = 0.0, end_s: float | None = None, annotate: bool = True) -> list[Shoe]:
    det = ShoeDetector.load(backend)
    src, out_dir = Path(input_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() in VIDEO_EXT:
        result = det.predict_video(src, fps, start_s, end_s)
        shoes = result.shoes
        if annotate:
            annotate_video(src, result, out_dir / f"{src.stem}_annotated.mp4", fps, start_s, end_s)
    else:
        paths = image_files(src) if src.is_dir() else [src]
        shoes = []
        for p in paths:
            found = det.predict_image(p)
            shoes += found
            if annotate:
                bgr = cv2.imread(str(p))
                cv2.imwrite(str(out_dir / f"{p.stem}_annotated.jpg"),
                            draw(bgr, [(s.box, f"{s.brand} {s.confidence:.0%}") for s in found]))
    write_rows(shoes, out_dir)
    return shoes


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="a photo, a folder of photos, or a video")
    p.add_argument("out_dir", help="folder for shoes.csv, shoes.json and annotated copies")
    p.add_argument("--backend", default="synthetic", choices=sorted(BACKENDS), help="which models to use")
    p.add_argument("--fps", type=float, default=10.0, help="video: frames to look at per second (default 10)")
    p.add_argument("--start", type=float, default=0.0, help="video: start time in seconds")
    p.add_argument("--end", type=float, default=None, help="video: end time in seconds")
    p.add_argument("--no-annotate", action="store_true", help="skip the annotated copies")
    a = p.parse_args(argv)
    shoes = run(a.input, a.out_dir, a.backend, a.fps, a.start, a.end, not a.no_annotate)
    named = sum(s.brand != UNCLEAR for s in shoes)
    print(f"{len(shoes)} shoes ({named} with a brand, {len(shoes) - named} Unclear); wrote {a.out_dir}")


if __name__ == "__main__":
    main()
