"""Swappable models: a shoe finder (boxes) and a brand namer (brand per crop).

Every model takes RGB images as numpy arrays (H, W, 3, uint8), so the same
pipeline runs photos and video frames, and `shoedet.benchmark` can score any of
them on the same test set.

    from shoedet.models import load_finder, load_namer, load_backend
    finder = load_finder("grounding-dino")
    namer = load_namer("claude")
    finder, namer = load_backend("synthetic")   # a matched pair for shoedet.predict

Finders and namers are registered by import path and imported only when asked
for, so heavy or differently licensed code (PyTorch models, Ultralytics YOLO,
API SDKs) never loads with the core package.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Protocol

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


@dataclass
class Naming:
    """One crop's answer, with what it cost. Namers may offer name_shoes() returning these."""

    brand: str
    confidence: float
    model: str | None = None
    probs: dict[str, float] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0


def name_shoes(namer: BrandNamer, crops: list[np.ndarray]) -> list[Naming]:
    """Use the namer's own name_shoes() if it has one, else derive it from name_brands()."""
    if hasattr(namer, "name_shoes"):
        return namer.name_shoes(crops)
    out = []
    for p in namer.name_brands(crops):
        named = {k: v for k, v in p.items() if k != UNCLEAR}
        if not named:
            out.append(Naming(UNCLEAR, float(p.get(UNCLEAR, 1.0)), probs=p))
        else:
            brand = max(named, key=named.get)
            out.append(Naming(brand, float(named[brand]), probs=p))
    return out


# name -> "module:factory". Factories take keyword options (--opt name.key=value).
FINDERS: dict[str, str] = {
    "synthetic": "shoedet.models:ColorBlobFinder",
    "rfdetr": "shoedet.adapters.local:RFDETRFinder",
    "grounding-dino": "shoedet.adapters.local:GroundingDinoFinder",
    "owlv2": "shoedet.adapters.local:Owlv2Finder",
    "yolo": "shoedet.adapters.yolo:YoloFinder",  # AGPL-3.0, benchmark-only extra
}
NAMERS: dict[str, str] = {
    "synthetic": "shoedet.models:ColorBrandNamer",
    "shoe-classifier": "shoedet.adapters.local:TrainedShoeClassifier",
    "claude": "shoedet.adapters.claude:ClaudeNamer",
    "gpt": "shoedet.adapters.openai_gpt:GptNamer",
    "gemini": "shoedet.adapters.gemini:GeminiNamer",
}
# Matched pairs for shoedet.predict.
BACKENDS: dict[str, tuple[str, str]] = {"synthetic": ("synthetic", "synthetic")}


def _load(registry: dict[str, str], kind: str, name: str, **options):
    if name not in registry:
        raise ValueError(f"unknown {kind} {name!r}; choose from {sorted(registry)}")
    module, attr = registry[name].split(":")
    return getattr(importlib.import_module(module), attr)(**options)


def load_finder(name: str, **options) -> ShoeFinder:
    return _load(FINDERS, "detector", name, **options)


def load_namer(name: str, **options) -> BrandNamer:
    return _load(NAMERS, "classifier", name, **options)


def load_backend(name: str) -> tuple[ShoeFinder, BrandNamer]:
    if name not in BACKENDS:
        raise ValueError(f"unknown backend {name!r}; choose from {sorted(BACKENDS)}")
    finder, namer = BACKENDS[name]
    return load_finder(finder), load_namer(namer)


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
    """Toy rule: mostly red is the 'Nike Red Racer', mostly white the 'Adidas White Trainer'."""

    brands = ["Nike", "Adidas"]
    MODELS = {"Nike": "Red Racer", "Adidas": "White Trainer"}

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

    def name_shoes(self, crops: list[np.ndarray]) -> list[Naming]:
        out = []
        for p in self.name_brands(crops):
            if UNCLEAR in p:
                out.append(Naming(UNCLEAR, 1.0, probs=p))
            else:
                brand = max(p, key=p.get)
                out.append(Naming(brand, p[brand], self.MODELS[brand], p))
        return out
