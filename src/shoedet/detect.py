"""Fine-tune and run the shoe detector (RF-DETR, Apache 2.0 for Nano to Large).

    python -m shoedet.detect train data/splits --size small --epochs 30
    python -m shoedet.detect predict runs/detector/checkpoint_best_total.pth data/frames/clip_t0001.200.jpg

Not yet run: needs `pip install -r requirements-ml.txt` and a labeled split.
Training wants a GPU; use Colab or Kaggle and copy the checkpoint back.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .boxes import Box

SIZES = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium", "large": "RFDETRLarge"}


def load_model(size: str = "small", weights: str | None = None):
    import rfdetr

    cls = getattr(rfdetr, SIZES[size])
    return cls(pretrain_weights=weights) if weights else cls()


def train(dataset_dir: Path, size: str = "small", epochs: int = 30, batch_size: int = 4, out_dir: Path = Path("runs/detector")):
    """dataset_dir is the output of shoedet.split (train/valid/test with COCO json)."""
    model = load_model(size)
    model.train(
        dataset_dir=str(dataset_dir),
        epochs=epochs,
        batch_size=batch_size,
        grad_accum_steps=max(1, 16 // batch_size),
        output_dir=str(out_dir),
    )


def predict(model, image_path: Path, threshold: float = 0.4) -> list[Box]:
    from PIL import Image

    det = model.predict(Image.open(image_path).convert("RGB"), threshold=threshold)
    return [Box(*map(float, xyxy), label="shoe", score=float(s)) for xyxy, s in zip(det.xyxy, det.confidence)]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("dataset_dir")
    t.add_argument("--size", choices=SIZES, default="small")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch-size", type=int, default=4)
    t.add_argument("--out", default="runs/detector")
    r = sub.add_parser("predict")
    r.add_argument("weights")
    r.add_argument("image")
    r.add_argument("--size", choices=SIZES, default="small")
    r.add_argument("--threshold", type=float, default=0.4)
    args = p.parse_args(argv)
    if args.cmd == "train":
        train(Path(args.dataset_dir), args.size, args.epochs, args.batch_size, Path(args.out))
    else:
        for b in predict(load_model(args.size, args.weights), Path(args.image), args.threshold):
            print(f"{b.score:.2f}  {b.x1:.0f},{b.y1:.0f},{b.x2:.0f},{b.y2:.0f}")


if __name__ == "__main__":
    main()
