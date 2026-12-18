"""Ultralytics YOLO as a benchmark reference only.

LICENSE WARNING: Ultralytics is AGPL-3.0. It is an optional extra
(`pip install -e ".[yolo-bench]"`), imported only when the benchmark asks for
`yolo`, and never by shoedet.predict or anything the core package ships.
Don't build the product on it without a commercial license.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..boxes import Box


class YoloFinder:
    def __init__(self, weights: str | None = None, conf: float = 0.05, imgsz: int | None = None):
        if not weights or not Path(weights).exists():
            raise FileNotFoundError(f"YOLO weights not found: {weights!r}; fine-tune YOLO on the same split, then "
                                    "pass --opt yolo.weights=<best.pt>")
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise ImportError('YOLO is benchmark-only: pip install -e ".[yolo-bench]" (AGPL-3.0)') from e
        self.model = YOLO(weights)
        self.conf, self.imgsz = conf, imgsz
        self.info = {"weights": str(weights), "conf": conf, "license": "AGPL-3.0 (benchmark only)"}

    def find(self, image: np.ndarray) -> list[Box]:
        kwargs = {"conf": self.conf, "verbose": False}
        if self.imgsz:
            kwargs["imgsz"] = self.imgsz
        r = self.model.predict(np.ascontiguousarray(image[..., ::-1]), **kwargs)[0]  # Ultralytics wants BGR arrays
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        return [Box(*map(float, b), label="shoe", score=float(s)) for b, s in zip(xyxy, conf)]
