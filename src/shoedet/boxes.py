"""Shared box type used by every stage."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Box:
    """A box in pixel coordinates: top-left (x1, y1), bottom-right (x2, y2)."""

    x1: float
    y1: float
    x2: float
    y2: float
    label: str = "shoe"
    score: float = 1.0

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    def padded(self, pad: float, img_w: int, img_h: int) -> "Box":
        """Grow the box by a fraction of its size on each side, clipped to the image."""
        dx, dy = self.width * pad, self.height * pad
        return Box(
            max(0.0, self.x1 - dx),
            max(0.0, self.y1 - dy),
            min(float(img_w), self.x2 + dx),
            min(float(img_h), self.y2 + dy),
            self.label,
            self.score,
        )

    @classmethod
    def from_label_studio(cls, value: dict, img_w: int, img_h: int, score: float = 1.0) -> "Box":
        """Label Studio stores rectangles as percentages of the image size."""
        x1 = value["x"] / 100.0 * img_w
        y1 = value["y"] / 100.0 * img_h
        x2 = x1 + value["width"] / 100.0 * img_w
        y2 = y1 + value["height"] / 100.0 * img_h
        labels = value.get("rectanglelabels") or ["shoe"]
        return cls(x1, y1, x2, y2, labels[0], score)

    def to_label_studio(self, img_w: int, img_h: int) -> dict:
        return {
            "x": self.x1 / img_w * 100.0,
            "y": self.y1 / img_h * 100.0,
            "width": self.width / img_w * 100.0,
            "height": self.height / img_h * 100.0,
            "rotation": 0,
            "rectanglelabels": [self.label],
        }
