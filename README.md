# Race shoe detector

Find runners' shoes in race video, name the brand, and link each runner to their
finish time. Phase 1 scaffold: frame extraction, labeling setup, cropping and a
time-based train/test split work and are tested; the detector, pre-labeling and
brand classifier are written but not yet run.

Plan: see the "Race shoe detector: starter plan" doc.

## What works today

| Module | Status | What it does |
| --- | --- | --- |
| `shoedet.extract` | tested | Samples frames from a local video at N fps, names them by timestamp |
| `shoedet.crops` | tested | Cuts shoe crops from a Label Studio export, for brand labeling |
| `shoedet.split` | tested | Splits a COCO export into train/valid/test by time block (RF-DETR layout) |
| `shoedet.classify.vote` | tested | Turns many per-crop guesses on one runner into one brand or "Unclear" |
| `shoedet.prelabel` | not run | Grounding DINO draft boxes as Label Studio predictions |
| `shoedet.detect` | not run | RF-DETR fine-tuning and prediction |
| `shoedet.classify.BrandClassifier` | stub | Phase 2 |

## Setup on macOS

```bash
cd shoe-detector
python3 -m venv .venv && source .venv/bin/activate   # Python 3.10 or newer
pip install -r requirements.txt
pip install -e .
pytest -q                                            # 8 tests on a 3-second synthetic clip
```

Intel Macs: recent OpenCV has no prebuilt wheel there, and pip will try to compile it
from source (very slow). Add `--only-binary :all:` to the two `pip install` lines above.

For the model stack (Grounding DINO, RF-DETR, Label Studio), use a free Colab or
Kaggle GPU:

```bash
pip install -r requirements-ml.txt
```

This does not install on Intel Macs: PyTorch 2.3 and newer ship no Intel macOS
wheels (2.2.2 is the last). Apple silicon Macs run it through the MPS backend.
On Intel, run `prelabel` and `detect` on Colab or Kaggle, and copy the checkpoint
back into `weights/`. Label Studio doesn't need PyTorch, so on Intel install it on
its own with `pip install label-studio` and run it locally.

## Workflow

```bash
# 1. Frames: 5 per second from a clip you're allowed to use
python -m shoedet.extract data/raw/finish_cam.mp4 data/frames --fps 5 --start 3600 --end 5400

# 2. Draft boxes for the first 50 frames
python -m shoedet.prelabel data/frames data/labels/prelabels.json --limit 50

# 3. Label Studio, serving frames from data/
export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$PWD/data"
label-studio start
#   New project > Labeling Interface > Code > paste labeling/shoe_boxes.xml
#   Settings > Cloud Storage > Add Source Storage > Local files > $PWD/data/frames
#   Import data/labels/prelabels.json, fix the boxes, then export as COCO and as JSON

# 4. Split by time and train (on a GPU)
python -m shoedet.split data/labels/shoe_boxes_coco.json data/frames data/splits --block 60
python -m shoedet.detect train data/splits --size small --epochs 30

# 5. Crops for brand labeling (project 2 uses labeling/brand_crops.xml)
python -m shoedet.crops data/labels/shoe_boxes.json data/frames data/crops
```

Try it end to end without race footage:

```bash
python scripts/make_synthetic_clip.py data/raw/synthetic.mp4
python -m shoedet.extract data/raw/synthetic.mp4 data/frames --fps 5
```

## Layout

```
configs/brands.txt        brand list (keep in step with labeling/brand_crops.xml)
labeling/                 Label Studio configs for shoe boxes and brand crops
src/shoedet/              pipeline modules, one per stage
scripts/                  helpers (synthetic test clip)
tests/                    pytest suite, synthetic data only
data/                     gitignored: raw video, frames, crops, splits
```

## Licenses

This repo: Apache 2.0 (add the LICENSE file when creating the GitHub repo).
Tools, checked Dec 17, 2026: Label Studio Apache 2.0, Grounding DINO tiny Apache 2.0,
RF-DETR Apache 2.0 for Nano to Large (XL and up use Roboflow's platform license),
PaddleOCR Apache 2.0 (phase 3). Ultralytics YOLO is AGPL-3.0, so it's left out
to keep a commercial version possible.

## Footage and data

Race video belongs to the race and its broadcaster. Keep it in `data/` (never
committed), and don't publish frames, crops, labels or demo clips made from it
unless the race says that's OK. Publish code, weights and aggregate brand
counts only, never a list of named runners and their shoes.
