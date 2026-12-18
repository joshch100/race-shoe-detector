# Race shoe detector

Find runners' shoes in race video, name the brand, and link each runner to their
finish time. Phase 1 scaffold: frame extraction, labeling setup, cropping and a
time-based train/test split work and are tested; the detector, pre-labeling and
brand classifier are written but not yet run.

Plan: see the "Race shoe detector: starter plan" doc.

## Goal and pipeline

Take a long race video (or photos), say which brand each runner wore, link runners to
the official results, and report the most popular shoes by gender, age group and finish
time (for example sub 3:00). Aggregate stats only.

```
video/photos -> frames -> shoe boxes -> brand per crop -> vote per runner ----+
                  |                                                           +-> join on bib -> stats
                  +-> runner tracks -> bib number (OCR) -----------------------+
```

| Stage | Status |
| --- | --- |
| Frames, shoe labeling, shoe detector | built; detector not trained yet |
| Brand classifier and per-runner vote | vote built; classifier is phase 2 |
| Runner tracking and bib OCR (the link to a person) | not started, phase 3 |
| Join to results and brand stats | built (`shoedet.report`), needs `runner_shoes.csv` from the stages above |

Footage matters more than model choice. A fixed camera at the finish line, where runners
come at the lens one at a time with bibs visible, can work end to end. A broadcast feed
mostly follows the leaders, so it covers few runners, and logos on shoes are often too
small to read. Expect many runners to come out "Unclear"; the report shows coverage
beside every share so that isn't hidden. Measure accuracy on a labeled test set before
trusting any number.

## What works today

| Module | Status | What it does |
| --- | --- | --- |
| `shoedet.sample` | tested on synthetic data | Pulls frames from named time windows of a local video (video or finish-clock time) for labeling. Plan: [docs/LABELING.md](docs/LABELING.md) |
| `shoedet.extract` | tested | Samples frames from a local video at N fps, names them by timestamp |
| `shoedet.crops` | tested | Cuts shoe crops from a Label Studio export, for brand labeling |
| `shoedet.split` | tested | Splits a COCO export into train/valid/test by time block (RF-DETR layout) |
| `shoedet.classify.vote` | tested | Turns many per-crop guesses on one runner into one brand or "Unclear" |
| `shoedet.predict` | tested | Photo, folder or video in; shoes, brands and annotated copies out. Video shoes are tracked and brand-voted per track |
| `shoedet.models` | tested | Swappable model backends behind one interface; only the `synthetic` toy backend so far |
| `shoedet.track` | tested | Simple constant-velocity tracker that follows each shoe across video frames |
| `shoedet.benchmark` | tested on synthetic data | Scores detectors and brand namers on a held-out labeled test set: mAP, brand/model top-1, macro F1, cost and speed, with 95% intervals. Plan: [docs/BENCHMARK.md](docs/BENCHMARK.md) |
| `shoedet.adapters` | not run on real models | RF-DETR, Grounding DINO, OWLv2, YOLO (AGPL, benchmark-only extra), Claude, GPT, Gemini |
| `shoedet.results` | tested | Turns an official results file (.xlsx or .csv) into results.csv with age groups |
| `shoedet.link` | tested on synthetic data | Links shoe tracks to runners by finish time, and measures how often a time names one runner |
| `shoedet.testset` | tested on hand-built exports | Builds the benchmark's testset.json from the two Label Studio exports |
| `shoedet.catalog` | tested | Brand list and shoe-model catalog (configs/shoe_models.json) with aliases |
| `shoedet.agent_label` | tested, not yet run with the paid API | Hierarchical agentic labeling: runner, bib, brand, category, model, voted across frames and checked against the catalog; drafts for a person to review ([docs/RECOGNITION.md](docs/RECOGNITION.md)) |
| `shoedet.eda` | tested | Aggregate-only exploration of official results; see [notebooks/02_cim_results_eda.ipynb](notebooks/02_cim_results_eda.ipynb) |
| `shoedet.report` | tested | Joins runner brands to official results by bib; top brands by overall, gender, age group, finish-time band |
| `shoedet.prelabel` | not run | Grounding DINO draft boxes as Label Studio predictions |
| `shoedet.detect` | not run | RF-DETR fine-tuning and prediction |
| `shoedet.classify.BrandClassifier` | stub | Phase 2 |

## Setup on macOS

```bash
cd shoe-detector
python3 -m venv .venv && source .venv/bin/activate   # Python 3.10 or newer
pip install -r requirements.txt
pip install -e .
pytest -q                                            # 87 tests, synthetic data only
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
On Intel, the zero-shot detectors (Grounding DINO, OWLv2) still run on the CPU
with pinned versions, about 8 to 10 s per frame:

```bash
pip install --only-binary :all: -r requirements-intel-mac.txt
```

Train RF-DETR on Colab or Kaggle, and copy the checkpoint back into `weights/`. Label Studio doesn't need PyTorch, so on Intel install it on
its own with `pip install label-studio` and run it locally.

## Detect shoes in a photo or video

```bash
python -m shoedet.predict race_photo.jpg results/            # one photo
python -m shoedet.predict photos/ results/                   # a folder
python -m shoedet.predict finish_line.mp4 results/ --fps 10  # a video
```

```python
from shoedet import ShoeDetector
det = ShoeDetector.load("synthetic")     # backend name; see shoedet/models.py
for shoe in det.predict("race_photo.jpg"):
    print(shoe.brand, shoe.confidence, shoe.box)
```

Output: `shoes.csv` and `shoes.json` (box, brand, confidence; for video also the
track and its time span), plus annotated copies. Models are swappable backends
(`--backend`), so each one can be benchmarked on the same test set. Today only the
`synthetic` toy backend exists, for the test clip; `zeroshot` (Grounding DINO +
CLIP/SigLIP) and `trained` (RF-DETR + fine-tuned classifier) come next.

## Benchmark

```bash
python scripts/make_synthetic_testset.py data/testsets/synthetic     # toy test set
python -m shoedet.benchmark data/testsets/synthetic/testset.json \
    --detectors synthetic,grounding-dino,owlv2 --classifiers synthetic,claude \
    --out runs/bench/demo
```

Optional extras: `.[ml]` for the local models, `.[frontier]` for Claude, GPT and
Gemini (paid; they only run with `--allow-paid`), and `.[yolo-bench]` for
Ultralytics YOLO, which is AGPL-3.0 and used as a benchmark reference only.
See [docs/BENCHMARK.md](docs/BENCHMARK.md) for the test-set rules and metrics,
[docs/LABELING.md](docs/LABELING.md) for the CIM labeling plan, and
[docs/DECISIONS.md](docs/DECISIONS.md) for the rules we committed to before seeing results, and
[docs/PILOT.md](docs/PILOT.md) for a dry run on your own phone clip (with an offline labeler, `tools/pilot_labeler.html`), and
[docs/RECOGNITION.md](docs/RECOGNITION.md) for how a shoe gets from a photo to a brand and model, and how we keep the evaluation honest.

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
configs/brands.txt        brand list (a test keeps it in step with labeling/brand_crops.xml)
configs/shoe_models.json  shoe models per brand, with aliases (a starting list: check before labeling)
labeling/                 Label Studio configs for shoe boxes and brand crops
src/shoedet/              pipeline modules, one per stage (report.py = results join and stats)
notebooks/                exploration only; imports from the package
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
