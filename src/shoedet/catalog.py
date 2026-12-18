"""Brand list and shoe-model catalog: one canonical spelling for every model.

configs/brands.txt        brands, plus Other and Unclear
configs/shoe_models.json  {brand: [{name, aliases, category}]}

canonical_model("Nike", "vf3") -> "Vaporfly 3". Unknown names are kept as typed
(tidied), so a new release isn't lost before it's added to the catalog.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
BRANDS_FILE = CONFIGS / "brands.txt"
MODELS_FILE = CONFIGS / "shoe_models.json"


def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "", text.lower())


@lru_cache(maxsize=None)
def load_catalog(path: str | Path = MODELS_FILE) -> dict[str, list[dict]]:
    data = json.loads(Path(path).read_text())
    return {k: v for k, v in data.items() if not k.startswith("_")}


@lru_cache(maxsize=None)
def _lookup(path: str | Path = MODELS_FILE) -> dict[tuple[str, str], str]:
    table = {}
    for brand, models in load_catalog(path).items():
        for m in models:
            for name in (m["name"], *m.get("aliases", [])):
                table[(brand, _key(name))] = m["name"]
                # People often write the brand too: "Nike Vaporfly 3".
                table[(brand, _key(f"{brand} {name}"))] = m["name"]
    return table


def canonical_model(brand: str | None, text: str | None, path: str | Path = MODELS_FILE) -> str | None:
    """Map a typed model name to its catalog name; None for empty input."""
    if not text or not text.strip():
        return None
    found = _lookup(path).get((brand or "", _key(text)))
    return found or " ".join(text.split())


def category(brand: str, model: str, path: str | Path = MODELS_FILE) -> str | None:
    for m in load_catalog(path).get(brand, []):
        if m["name"] == model:
            return m.get("category")
    return None


def features(brand: str, model: str, path: str | Path = MODELS_FILE) -> dict | None:
    """The catalog entry for a model (category, plate, looks, colorways, sources), or None."""
    for m in load_catalog(path).get(brand, []):
        if m["name"] == model:
            return m
    return None


def describe(brand: str, model: str, path: str | Path = MODELS_FILE) -> str:
    """One short paragraph on how to recognise a model, for prompts and reference lookups."""
    m = features(brand, model, path)
    if m is None:
        return f"{brand} {model}: not in the catalog."
    shown = m.get("brand", brand)
    parts = [f"{shown} {model} ({m['category']}" + (f", {m['release_year']}" if m.get("release_year") else "") + ")"]
    looks = m.get("looks") or {}
    for key, label in (("distinctive", "Tells"), ("sole", "Sole"), ("heel", "Heel"), ("logo", "Logo")):
        if looks.get(key):
            parts.append(f"{label}: {looks[key]}.")
    if m.get("colorways"):
        parts.append("Colorways: " + "; ".join(m["colorways"]) + ".")
    return " ".join(parts)
