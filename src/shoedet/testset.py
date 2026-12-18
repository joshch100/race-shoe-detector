"""Build the benchmark's testset.json from the two Label Studio exports.

    python -m shoedet.testset data/labels/cim_boxes.json data/labels/cim_brands.json \\
        data/frames/cim2026_test data/crops/cim2026_test/crops.csv data/testsets/cim2026-v1/testset.json \\
        --name cim2026-finish-v1 --race "CIM 2026" --camera "finish-line stream"

Project 1 (labeling/shoe_boxes.xml): boxes on frames, with per-box flags
"partly hidden" and "too blurry". Project 2 (labeling/brand_crops.xml): one crop
per box, made by shoedet.crops, with a brand and an optional model.

Crops are named <frame stem>_s<box index>.jpg, and crops.csv maps each crop to
its frame, which is how a brand finds its box. A box becomes `ignore` when it's
flagged too blurry or its short side is under --min-side pixels (default 12).
A box with no brand label keeps brand null: it counts for detection but not naming.
Model names are mapped to configs/shoe_models.json spellings.

Written against Label Studio's documented JSON export format; check it on the
first real export.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

from .catalog import canonical_model
from .classify import load_brands
from .crops import boxes_from_export, resolve_image
from .extract import time_from_name

HASH_PREFIX = re.compile(r"^[0-9a-f]{8}-")
CROP_NAME = re.compile(r"^(?P<stem>.+)_s(?P<idx>\d+)\.[A-Za-z]+$")


def _latest(task: dict) -> dict | None:
    anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    return max(anns, key=lambda a: a.get("updated_at") or a.get("created_at") or "") if anns else None


def _ref_name(ref: str) -> str:
    from urllib.parse import parse_qs, unquote, urlparse

    parsed = urlparse(ref)
    q = parse_qs(parsed.query)
    name = Path(unquote(q["d"][0] if "d" in q else parsed.path)).name
    return HASH_PREFIX.sub("", name)


def box_flags(task: dict) -> list[set[str]]:
    """Per-box quality flags, in the same order as boxes_from_export's boxes."""
    ann = _latest(task)
    if ann is None:
        return []
    by_id: dict[str, set[str]] = {}
    for r in ann.get("result", []):
        if r.get("type") == "choices" and r.get("id"):
            by_id.setdefault(r["id"], set()).update(r["value"].get("choices", []))
    return [by_id.get(r.get("id"), set()) for r in ann.get("result", []) if r.get("type") == "rectanglelabels"]


def brand_labels(tasks: list[dict], brands: list[str]) -> dict[str, tuple[str, str | None]]:
    """crop file name -> (brand, model) from the brand project's export."""
    out = {}
    for task in tasks:
        ann = _latest(task)
        if ann is None:
            continue
        brand, model = None, None
        for r in ann.get("result", []):
            if r.get("from_name") == "brand" and r.get("type") == "choices":
                brand = (r["value"].get("choices") or [None])[0]
            elif r.get("from_name") == "model" and r.get("type") == "textarea":
                model = " ".join(r["value"].get("text") or []).strip() or None
        if brand is None:
            continue
        if brand not in brands:
            raise ValueError(f"brand {brand!r} isn't in configs/brands.txt; fix the label or the list")
        out[_ref_name(task["data"]["image"])] = (brand, canonical_model(brand, model))
    return out


def build_testset(boxes_tasks: list[dict], brand_tasks: list[dict], images_dir: str | Path, crops_csv: str | Path,
                  out_path: str | Path, name: str, race: str | None = None, camera: str | None = None,
                  min_side: float = 12.0, brands: list[str] | None = None) -> dict:
    images_dir, out_path = Path(images_dir), Path(out_path)
    brands = brands or load_brands(Path(__file__).resolve().parents[2] / "configs" / "brands.txt")
    with open(crops_csv, newline="") as f:
        crop_frame = {r["crop"]: r["frame"] for r in csv.DictReader(f)}
    labels: dict[tuple[str, int], tuple[str, str | None]] = {}
    for crop_name, value in brand_labels(brand_tasks, brands).items():
        m = CROP_NAME.match(crop_name)
        frame = crop_frame.get(crop_name)
        if not m or frame is None:
            raise ValueError(f"crop {crop_name} isn't in {crops_csv}; were the crops made from this box export?")
        labels[(frame, int(m["idx"]))] = value

    images, used = [], set()
    for task in boxes_tasks:
        if _latest(task) is None:
            continue  # not labeled yet: leave the frame out rather than count it as empty
        ref, boxes = boxes_from_export(task)
        path = resolve_image(ref, images_dir)
        flags = box_flags(task)
        shoes = []
        for i, b in enumerate(boxes):
            brand, model = labels.get((path.name, i), (None, None))
            used.add((path.name, i))
            ignore = "too blurry" in flags[i] or min(b.width, b.height) < min_side
            shoe = {"box": [round(v, 1) for v in (b.x1, b.y1, b.x2, b.y2)], "brand": brand, "model": model}
            if ignore:
                shoe["ignore"] = True
            if "partly hidden" in flags[i]:
                shoe["partly_hidden"] = True
            shoes.append(shoe)
        entry = {"file": path.relative_to(images_dir).as_posix(), "shoes": shoes}
        try:
            entry["time_s"] = time_from_name(path.name)
        except ValueError:
            pass
        if path.parent != images_dir:
            entry["window"] = path.parent.name
        images.append(entry)
    orphans = set(labels) - used
    if orphans:
        raise ValueError(f"{len(orphans)} brand label(s) point at boxes that no longer exist, e.g. {sorted(orphans)[0]}")

    data = {"name": name, "race": race, "camera": camera,
            "images_dir": os.path.relpath(images_dir.resolve(), out_path.parent.resolve()), "images": images}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=1))
    return data


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("boxes_export", help="Label Studio JSON export, project 1 (shoe boxes)")
    p.add_argument("brands_export", help="Label Studio JSON export, project 2 (brands)")
    p.add_argument("images_dir", help="folder with the frames (window subfolders are fine)")
    p.add_argument("crops_csv", help="crops.csv written by shoedet.crops")
    p.add_argument("out", help="testset.json to write")
    p.add_argument("--name", required=True, help="test set name, e.g. cim2026-finish-v1")
    p.add_argument("--race")
    p.add_argument("--camera")
    p.add_argument("--min-side", type=float, default=12.0)
    a = p.parse_args(argv)
    data = build_testset(json.loads(Path(a.boxes_export).read_text()), json.loads(Path(a.brands_export).read_text()),
                         a.images_dir, a.crops_csv, a.out, a.name, a.race, a.camera, a.min_side)
    shoes = [s for im in data["images"] for s in im["shoes"]]
    print(f"{len(data['images'])} frames, {len(shoes)} boxes ({sum(bool(s.get('ignore')) for s in shoes)} ignored), "
          f"{sum(bool(s['brand']) for s in shoes)} with a brand -> {a.out}")


if __name__ == "__main__":
    main()
