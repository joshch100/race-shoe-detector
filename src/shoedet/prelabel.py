"""Draft shoe boxes with Grounding DINO and write them as Label Studio predictions.

    pip install -r requirements-ml.txt
    python -m shoedet.prelabel data/frames data/labels/prelabels.json --limit 50

Import prelabels.json into the shoe-box project; each frame opens with the draft
boxes already drawn, and you only fix them.

For the offline labeler (tools/pilot_labeler.html) write the test-set format instead,
with every box marked as a draft to review:

    python -m shoedet.prelabel data/muse/races data/muse/races_drafts.json --format labeler

Drafts make labeling faster but can bias the test set toward the drafting model
(see docs/RECOGNITION.md, "Honest evaluation"): label a share of frames from scratch.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .boxes import Box

MODEL_ID = "IDEA-Research/grounding-dino-tiny"  # Apache 2.0
PROMPT = "running shoe."  # Grounding DINO expects lower case phrases ending in a period


def pick_device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def draft_boxes(image_paths: list[Path], box_threshold: float = 0.30, text_threshold: float = 0.25) -> dict[Path, list[Box]]:
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    device = pick_device()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(device).eval()

    out: dict[Path, list[Box]] = {}
    for path in image_paths:
        image = Image.open(path).convert("RGB")
        inputs = processor(images=image, text=PROMPT, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        # The threshold argument name has changed across transformers versions;
        # check the signature if this raises a TypeError.
        result = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[image.size[::-1]],
        )[0]
        out[path] = [
            Box(*[float(v) for v in box], label="shoe", score=float(score))
            for box, score in zip(result["boxes"], result["scores"])
        ]
    return out


def to_label_studio_tasks(drafts: dict[Path, list[Box]], url_prefix: str) -> list[dict]:
    """One Label Studio task per frame, with the draft boxes as a prediction."""
    from PIL import Image

    tasks = []
    for path, boxes in drafts.items():
        with Image.open(path) as img:
            w, h = img.size
        results = [
            {
                "from_name": "label",
                "to_name": "image",
                "type": "rectanglelabels",
                "original_width": w,
                "original_height": h,
                "score": b.score,
                "value": b.to_label_studio(w, h),
            }
            for b in boxes
        ]
        tasks.append(
            {
                "data": {"image": f"{url_prefix}{path.name}"},
                "predictions": [{"model_version": "grounding-dino-tiny", "result": results}],
            }
        )
    return tasks


def to_labeler_json(drafts: dict[Path, list[Box]], name: str, race: str, camera: str) -> dict:
    """Drafts in the test-set format, every box marked draft for the offline labeler.

    The labeler refuses to save while any draft is unreviewed, so an unchecked model
    box can never become ground truth. File names are relative to the frames folder.
    """
    if not drafts:
        raise ValueError("no frames")
    folder = next(iter(drafts)).parent
    images = []
    for path, boxes in sorted(drafts.items()):
        shoes = [
            {"box": [round(v, 1) for v in (b.x1, b.y1, b.x2, b.y2)], "brand": None, "model": None,
             "draft": True, "score": round(b.score, 3)}
            for b in sorted(boxes, key=lambda b: (b.x1, b.y1))
        ]
        images.append({"file": path.relative_to(folder).as_posix(), "shoes": shoes})
    return {"name": name, "race": race, "camera": camera, "images_dir": folder.name,
            "drafted_with": MODEL_ID, "images": images}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("frames_dir")
    p.add_argument("out_json")
    p.add_argument("--limit", type=int, default=None, help="only the first N frames")
    p.add_argument("--box-threshold", type=float, default=0.30)
    p.add_argument(
        "--url-prefix",
        default="/data/local-files/?d=frames/",
        help="how Label Studio should find the frames (see README, local storage)",
    )
    p.add_argument("--format", choices=["label-studio", "labeler"], default="label-studio",
                   help="label-studio: predictions to import; labeler: drafts for tools/pilot_labeler.html")
    p.add_argument("--name", default="drafts", help="labeler format: test set name")
    p.add_argument("--race", default="", help="labeler format: race name")
    p.add_argument("--camera", default="", help="labeler format: camera")
    args = p.parse_args(argv)
    paths = sorted(Path(args.frames_dir).glob("*.jpg"))[: args.limit]
    drafts = draft_boxes(paths, args.box_threshold)
    if args.format == "labeler":
        out = to_labeler_json(drafts, args.name, args.race, args.camera)
    else:
        out = to_label_studio_tasks(drafts, args.url_prefix)
    Path(args.out_json).write_text(json.dumps(out, indent=1))
    print(f"drafted {sum(map(len, drafts.values()))} boxes on {len(drafts)} frames")


if __name__ == "__main__":
    main()
