"""What every frontier-model namer shares: prompt, answer schema, parsing, image encoding.

Every provider gets the same crop (JPEG), the same prompt and the same brand
list, so the benchmark compares the models, not the prompts.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from ..classify import UNCLEAR, load_brands
from ..models import Naming

DEFAULT_BRANDS = Path(__file__).resolve().parents[3] / "configs" / "brands.txt"


def answer_schema(brands: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "brand": {"type": "string", "enum": brands},
            "model": {"type": "string"},
            "confidence": {"type": "number"},
        },
        "required": ["brand", "model", "confidence"],
        "additionalProperties": False,
    }


def prompt(brands: list[str]) -> str:
    named = [b for b in brands if b not in (UNCLEAR, "Other")]
    return (
        "This image is a crop of one running shoe on a runner in race footage.\n"
        f"Which brand is it? Answer with one of: {', '.join(brands)}.\n"
        f"Use 'Other' for a brand not in this list ({', '.join(named)} are the listed ones), and "
        f"'{UNCLEAR}' if the image doesn't show enough to tell. Don't guess from colour alone.\n"
        "Give the shoe model too (for example 'Vaporfly 3') only if you can recognise it; otherwise an empty string.\n"
        "confidence is your probability, from 0 to 1, that the brand is right.\n"
        "Reply with JSON only: {\"brand\": ..., \"model\": ..., \"confidence\": ...}"
    )


def parse_answer(text: str, brands: list[str]) -> tuple[str, str | None, float]:
    """Read the model's JSON reply; anything unusable becomes Unclear."""
    try:
        start, end = text.index("{"), text.rindex("}") + 1
        data = json.loads(text[start:end])
    except (ValueError, json.JSONDecodeError):
        return UNCLEAR, None, 0.0
    brand = str(data.get("brand", "")).strip()
    lookup = {b.lower(): b for b in brands}
    brand = lookup.get(brand.lower(), UNCLEAR)
    model = str(data.get("model") or "").strip() or None
    try:
        conf = min(1.0, max(0.0, float(data.get("confidence", 0.0))))
    except (TypeError, ValueError):
        conf = 0.0
    return brand, model, conf


def jpeg_bytes(rgb: np.ndarray, quality: int = 92) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("couldn't encode crop as JPEG")
    return buf.tobytes()


class FrontierNamer:
    """Base class: subclasses implement _ask(jpeg) -> (reply text, input tokens, output tokens)."""

    paid = True
    price_per_mtok: tuple[float | None, float | None] = (None, None)

    def __init__(self, brands: str | list[str] | None = None):
        if isinstance(brands, str):
            brands = [b.strip() for b in brands.split(",") if b.strip()]
        self.brands = brands or load_brands(DEFAULT_BRANDS)
        if UNCLEAR not in self.brands:
            self.brands = [*self.brands, UNCLEAR]
        self.prompt = prompt(self.brands)
        self.schema = answer_schema(self.brands)

    def _ask(self, jpeg: bytes) -> tuple[str, int, int]:
        raise NotImplementedError

    def name_shoes(self, crops: list[np.ndarray]) -> list[Naming]:
        out = []
        for c in crops:
            text, tin, tout = self._ask(jpeg_bytes(c))
            brand, model, conf = parse_answer(text, self.brands)
            out.append(Naming(brand, conf, model, {brand: conf}, tin, tout))
        return out

    def name_brands(self, crops: list[np.ndarray]) -> list[dict[str, float]]:
        return [n.probs for n in self.name_shoes(crops)]
