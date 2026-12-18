"""Merge researched shoe features (a catalog_features.csv) into configs/shoe_models.json.

    python scripts/merge_catalog_features.py data/catalog/catalog_features.csv

CSV columns: brand, model, release_year, category, plate, heel_shape,
sole_and_midsole_look, logo_placement, distinctive_marks, common_colorways, sources.
Models are matched through catalog aliases; unknown models are added; brands not in
configs/brands.txt go under "Other". Blank cells stay blank: nothing is guessed.
Category conflicts are listed; KEEP_CATEGORY overrides a researched value we judged wrong.
Rerun safely: features are replaced, names and aliases are kept.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shoedet.catalog import MODELS_FILE, canonical_model, load_catalog  # noqa: E402
from shoedet.classify import load_brands  # noqa: E402

# (brand, model) -> (category, why we keep it over the researched one)
KEEP_CATEGORY = {
    ("Saucony", "Endorphin Pro 4"): ("super", "the research row itself describes a carbon plate and race foam"),
}
EXTRA_SOURCES = {
    ("Nike", "Alphafly 4"): ["https://about.nike.com/en/newsroom/releases/nike-alphafly-4-helps-more-runners-go-the-distance-with-speed-and-confidence"],
}


def split(text: str, sep: str = ";") -> list[str]:
    return [t.strip() for t in text.split(sep) if t.strip()]


def main(csv_path: str) -> None:
    data = json.loads(MODELS_FILE.read_text())
    brands = set(load_brands(ROOT / "configs" / "brands.txt")) - {"Other", "Unclear"}
    load_catalog.cache_clear()
    rows = list(csv.DictReader(open(csv_path, newline="", encoding="utf-8-sig")))
    added, updated, conflicts = [], 0, []
    for r in rows:
        raw = r["model"].replace("[new]", "").strip()
        brand = r["brand"].strip() if r["brand"].strip() in brands else "Other"
        name = canonical_model(brand, raw) if brand != "Other" else raw
        models = data.setdefault(brand, [])
        entry = next((m for m in models if m["name"] == name), None)
        if entry is None:
            entry = {"name": name, "aliases": [], "category": r["category"]}
            if brand == "Other":
                entry["brand"] = r["brand"].strip()
            models.append(entry)
            added.append(f"{r['brand']} {name}")
        else:
            updated += 1
        keep = KEEP_CATEGORY.get((brand, name))
        if keep:
            entry["category"] = keep[0]
            if r["category"] != keep[0]:
                conflicts.append(f"{brand} {name}: kept {keep[0]} over researched {r['category']} ({keep[1]})")
        elif r["category"] and entry["category"] != r["category"]:
            conflicts.append(f"{brand} {name}: {entry['category']} -> {r['category']} (researched)")
            entry["category"] = r["category"]
        distinctive = r["distinctive_marks"].strip()
        if distinctive.lower().startswith("new:"):
            distinctive = distinctive[4:].strip()
        entry.update({
            "release_year": int(r["release_year"]) if r["release_year"].strip().isdigit() else None,
            "plate": r["plate"].strip() or None,
            "looks": {"heel": r["heel_shape"].strip(), "sole": r["sole_and_midsole_look"].strip(),
                      "logo": r["logo_placement"].strip(), "distinctive": distinctive},
            "colorways": split(r["common_colorways"]),
            "sources": sorted(set(split(r["sources"])) | set(EXTRA_SOURCES.get((brand, name), []))),
        })
    data["_note"] = data["_note"].split(" Features")[0] + (
        " Features (release_year, plate, looks, colorways) come from web research with sources per model,"
        " merged by scripts/merge_catalog_features.py; blank means not verified.")
    MODELS_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print(f"{updated} models updated, {len(added)} added: {', '.join(added) or 'none'}")
    for c in conflicts:
        print("category:", c)
    missing = [f"{b} {m['name']}" for b, ms in data.items() if not b.startswith("_") for m in ms if "looks" not in m]
    print(f"{len(missing)} models still without features: {', '.join(missing)}")


if __name__ == "__main__":
    main(sys.argv[1])
