"""Split a COCO export into train, valid and test by time window.

    python -m shoedet.split data/labels/shoe_boxes_coco.json data/frames data/splits --block 60

Neighbouring frames are near copies, so a random split leaks test frames into
training and inflates mAP. This groups frames into blocks of --block seconds
(from the timestamp in the file name) and assigns whole blocks to one split.

Output is the folder layout RF-DETR trains from:
    data/splits/{train,valid,test}/_annotations.coco.json plus the images.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

from .extract import time_from_name

SPLITS = ("train", "valid", "test")


def assign_blocks(times: dict[str, float], block_s: float, ratios=(0.8, 0.1, 0.1), seed: int = 0) -> dict[str, str]:
    """Map each frame name to a split, keeping each time block together."""
    blocks: dict[int, list[str]] = defaultdict(list)
    for name, t in times.items():
        blocks[int(t // block_s)].append(name)
    ids = sorted(blocks)
    random.Random(seed).shuffle(ids)
    n = len(ids)
    n_valid = max(1, round(n * ratios[1])) if n >= 3 else 0
    n_test = max(1, round(n * ratios[2])) if n >= 3 else 0
    split_of_block = {}
    for i, b in enumerate(ids):
        split_of_block[b] = "test" if i < n_test else "valid" if i < n_test + n_valid else "train"
    return {name: split_of_block[b] for b, names in blocks.items() for name in names}


def split_coco(coco_json: Path, images_dir: Path, out_dir: Path, block_s: float = 60.0, seed: int = 0) -> dict[str, int]:
    coco = json.loads(Path(coco_json).read_text())
    # Label Studio prefixes file names with a folder and sometimes a hash.
    names = {img["id"]: Path(img["file_name"]).name for img in coco["images"]}
    clean = {i: (n.split("-", 1)[1] if not (images_dir / n).exists() and "-" in n else n) for i, n in names.items()}
    times = {n: time_from_name(n) for n in clean.values()}
    split_of = assign_blocks(times, block_s, seed=seed)

    counts = {}
    for split in SPLITS:
        keep = {i for i, n in clean.items() if split_of[n] == split}
        sub = copy.deepcopy(coco)
        sub["images"] = [dict(img, file_name=clean[img["id"]]) for img in coco["images"] if img["id"] in keep]
        sub["annotations"] = [a for a in coco["annotations"] if a["image_id"] in keep]
        d = out_dir / split
        d.mkdir(parents=True, exist_ok=True)
        for img in sub["images"]:
            shutil.copy2(images_dir / img["file_name"], d / img["file_name"])
        (d / "_annotations.coco.json").write_text(json.dumps(sub))
        counts[split] = len(sub["images"])
    return counts


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("coco_json", help="COCO export from Label Studio")
    p.add_argument("images_dir", help="folder with the frames")
    p.add_argument("out_dir", help="output folder")
    p.add_argument("--block", type=float, default=60.0, help="seconds per time block (default 60)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    counts = split_coco(Path(args.coco_json), Path(args.images_dir), Path(args.out_dir), args.block, args.seed)
    print(", ".join(f"{k}: {v} frames" for k, v in counts.items()))


if __name__ == "__main__":
    main()
