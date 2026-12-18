"""The brand list, the labeling config and the model catalog stay in step."""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

from shoedet.catalog import canonical_model, category, load_catalog
from shoedet.classify import UNCLEAR, load_brands

ROOT = Path(__file__).resolve().parents[1]
BRANDS = load_brands(ROOT / "configs" / "brands.txt")


def test_brand_list_shape():
    assert len(BRANDS) == len(set(BRANDS))
    assert BRANDS[-2:] == ["Other", UNCLEAR]
    for b in ("Puma", "Mizuno", "Skechers", "Altra"):
        assert b in BRANDS


def test_labeling_config_matches_brand_list():
    root = ET.parse(ROOT / "labeling" / "brand_crops.xml").getroot()
    choices = root.find("Choices[@name='brand']")
    values = [c.get("value") for c in choices]
    assert values == BRANDS
    hotkeys = [c.get("hotkey") for c in choices]
    assert len(set(hotkeys)) == len(hotkeys) and all(hotkeys)


def test_catalog_brands_are_in_the_list_and_names_unique():
    cat = load_catalog()
    assert set(cat) <= set(BRANDS) - {UNCLEAR}  # "Other" holds models of brands not in the list
    for brand, models in cat.items():
        names = [m["name"] for m in models]
        assert len(names) == len(set(names)), brand
        for m in models:
            assert m["category"] in {"super", "plated", "trainer"}
            assert brand != "Other" or m.get("brand"), m["name"]  # real brand kept for Other
            if "looks" in m:  # researched entries always cite sources
                assert m["sources"] and all(u.startswith("http") for u in m["sources"]), m["name"]
                assert m.get("plate") in {"carbon", "other", "none", None}


def test_describe_for_prompts():
    from shoedet.catalog import describe, features

    text = describe("Nike", "Vaporfly 3")
    assert text.startswith("Nike Vaporfly 3 (super, 2023)") and "Tells:" in text and "Colorways:" in text
    assert "not in the catalog" in describe("Nike", "Air Max 90")
    assert features("Other", "Aero Glide 4")["brand"] == "Salomon"
    assert canonical_model("Other", "aero glide 4") == "Aero Glide 4"


def test_canonical_model():
    assert canonical_model("Nike", "vf3") == "Vaporfly 3"
    assert canonical_model("Nike", "Nike Vaporfly Next% 3") == "Vaporfly 3"
    assert canonical_model("Puma", "fastr nitro elite 3") == "Fast-R Nitro Elite 3"
    assert canonical_model("Nike", "  Brand  New   Shoe ") == "Brand New Shoe"  # unknown kept, tidied
    assert canonical_model("Nike", "") is None and canonical_model("Nike", None) is None
    assert category("Adidas", "Adios Pro Evo 1") == "super"


def test_frontier_prompt_uses_the_full_brand_list():
    from shoedet.adapters.frontier import DEFAULT_BRANDS

    assert DEFAULT_BRANDS.resolve() == (ROOT / "configs" / "brands.txt").resolve()


def test_pilot_labeler_uses_the_same_brands_and_hotkeys():
    html = (ROOT / "tools" / "pilot_labeler.html").read_text()
    brands = re.search(r"const BRANDS = (\[.*?\]);", html).group(1)
    keys = re.search(r"const KEYS = (\[.*?\]);", html).group(1)
    import json

    assert json.loads(brands) == BRANDS
    root = ET.parse(ROOT / "labeling" / "brand_crops.xml").getroot()
    assert json.loads(keys) == [c.get("hotkey") for c in root.find("Choices[@name='brand']")]
