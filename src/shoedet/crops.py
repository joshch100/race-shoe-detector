"""Cut shoe crops out of frames, from a Label Studio export or from model boxes.

    python -m shoedet.crops data/labels/shoe_boxes.json data/frames data/crops --pad 0.15

Takes Label Studio's JSON export (project 1, shoe boxes). The crops become the
images for project 2 (brand labels). Crops smaller than --min-size pixels on
their short side are skipped, since nobody can read a brand from them.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from PIL import Image

from .boxes import Box


def resolve_image(ref: str, images_dir: Path) -> Path:
    """Map Label Studio's image reference to a file in images_dir.

    Handles plain paths, /data/upload/<n>/<hash>-name.jpg and
    /data/local-files/?d=frames/name.jpg by matching on the file name.
    """
    parsed = urlparse(ref)
    if "d" in parse_qs(parsed.query):
        name = Path(unquote(parse_qs(parsed.query)["d"][0])).name
    else:
        name = Path(unquote(parsed.path)).name
    direct = images_dir / name
    if direct.exists():
        return direct
    # Label Studio uploads prefix names with a hash, like 1a2b3c4d-clip_t0001.200.jpg
    candidates = [name] + ([name.split("-", 1)[1]] if "-" in name else [])
    for n in candidates:
        if (images_dir / n).exists():
            return images_dir / n
    # Frames sampled by shoedet.sample sit in one subfolder per window.
    for n in candidates:
        found = sorted(images_dir.rglob(n))
        if len(found) == 1:
            return found[0]
        if len(found) > 1:
            raise ValueError(f"{n} matches several files under {images_dir}: {found[:3]}")
    raise FileNotFoundError(f"{name} not found in {images_dir}")


def boxes_from_export(task: dict) -> tuple[str, list[Box]]:
    """Return the image reference and the newest annotation's shoe boxes for one task."""
    ref = task["data"]["image"]
    annotations = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    if not annotations:
        return ref, []
    latest = max(annotations, key=lambda a: a.get("updated_at") or a.get("created_at") or "")
    boxes = []
    for r in latest.get("result", []):
        if r.get("type") != "rectanglelabels":
            continue
        boxes.append(Box.from_label_studio(r["value"], r["original_width"], r["original_height"]))
    return ref, boxes


def crop_boxes(image_path: Path, boxes: list[Box], out_dir: Path, pad: float = 0.15, min_size: int = 24) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        for i, box in enumerate(boxes):
            b = box.padded(pad, img.width, img.height)
            if min(b.width, b.height) < min_size:
                continue
            crop = img.crop((round(b.x1), round(b.y1), round(b.x2), round(b.y2)))
            path = out_dir / f"{image_path.stem}_s{i:02d}.jpg"
            crop.save(path, quality=95)
            saved.append(path)
    return saved


def crops_from_export(export_json: Path, images_dir: Path, out_dir: Path, pad: float = 0.15, min_size: int = 24) -> list[Path]:
    tasks = json.loads(Path(export_json).read_text())
    saved: list[Path] = []
    rows = []
    for task in tasks:
        ref, boxes = boxes_from_export(task)
        if not boxes:
            continue
        image_path = resolve_image(ref, images_dir)
        for path in crop_boxes(image_path, boxes, out_dir, pad, min_size):
            saved.append(path)
            rows.append([path.name, image_path.name])
    with open(out_dir / "crops.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["crop", "frame"])
        writer.writerows(rows)
    return saved


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("export_json", help="Label Studio JSON export of the shoe-box project")
    p.add_argument("images_dir", help="folder with the frames")
    p.add_argument("out_dir", help="folder for the crops")
    p.add_argument("--pad", type=float, default=0.15, help="extra margin around each box, as a fraction")
    p.add_argument("--min-size", type=int, default=24, help="skip crops smaller than this many pixels")
    args = p.parse_args(argv)
    saved = crops_from_export(Path(args.export_json), Path(args.images_dir), Path(args.out_dir), args.pad, args.min_size)
    print(f"saved {len(saved)} crops to {args.out_dir}")


if __name__ == "__main__":
    main()
