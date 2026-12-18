"""Swappable models: a shoe finder (boxes) and a brand namer (brand probabilities).

Every backend takes RGB images as numpy arrays (H, W, 3, uint8), so the same
pipeline runs photos and video frames, and any backend can be benchmarked
against the same test set. Pick one by name:

    from shoedet.models import load_backend
    finder, namer = load_backend("synthetic")

Backends:
    synthetic   colour-blob toy for the synthetic test clip only (red = Nike,
                white = Adidas). Proves the plumbing; useless on real footage.

Planned: "zeroshot" (Grounding DINO + CLIP/SigLIP) and "trained" (RF-DETR +
fine-tuned classifier). Register a new one with @register("name").
"""

from __future__ import annotations

from typing import Callable, Protocol

import cv2
import numpy as np

from .boxes import Box
from .classify import UNCLEAR


class ShoeFinder(Protocol):
    def find(self, image: np.ndarray) -> list[Box]:
        """Return shoe boxes in pixel coordinates of an RGB image."""


class BrandNamer(Protocol):
    brands: list[str]

    def name_brands(self, crops: list[np.ndarray]) -> list[dict[str, float]]:
        """Return one {brand: probability} dict per RGB crop."""


BACKENDS: dict[str, Callable[..., tuple[ShoeFinder, BrandNamer]]] = {}


def register(name: str):
    def wrap(factory: Callable[..., tuple[ShoeFinder, BrandNamer]]):
        BACKENDS[name] = factory
        return factory

    return wrap


def load_backend(name: str, **kwargs) -> tuple[ShoeFinder, BrandNamer]:
    if name not in BACKENDS:
        raise ValueError(f"unknown backend {name!r}; choose from {sorted(BACKENDS)}")
    return BACKENDS[name](**kwargs)


# --- synthetic: for scripts/make_synthetic_clip.py only -----------------------


class ColorBlobFinder:
    """Finds the solid red and white 'shoes' the synthetic clip draws."""

    def __init__(self, min_w: int = 5, min_h: int = 4):
        self.min_w, self.min_h = min_w, min_h

    def find(self, image: np.ndarray) -> list[Box]:
        r, g, b = (image[..., i].astype(int) for i in range(3))
        red = (r > 150) & (g < 100) & (b < 100)
        white = (r > 215) & (g > 215) & (b > 215)
        boxes: list[Box] = []
        for mask in (red, white):
            n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
            for x, y, w, h, area in stats[1:]:
                if w >= self.min_w and h >= self.min_h:
                    boxes.append(Box(float(x), float(y), float(x + w), float(y + h), "shoe", float(min(1.0, area / (w * h)))))
        return boxes


class ColorBrandNamer:
    """Toy brand rule: mostly red is 'Nike', mostly white is 'Adidas'."""

    brands = ["Nike", "Adidas"]

    def name_brands(self, crops: list[np.ndarray]) -> list[dict[str, float]]:
        out = []
        for crop in crops:
            px = crop.reshape(-1, 3).astype(int)
            red = np.mean((px[:, 0] > 150) & (px[:, 1] < 100) & (px[:, 2] < 100))
            white = np.mean(px.min(axis=1) > 215)
            if red + white < 0.1:
                out.append({UNCLEAR: 1.0})
            else:
                nike = float(0.05 + 0.9 * red / (red + white))
                out.append({"Nike": nike, "Adidas": 1.0 - nike})
        return out


@register("synthetic")
def _synthetic() -> tuple[ShoeFinder, BrandNamer]:
    return ColorBlobFinder(), ColorBrandNamer()
