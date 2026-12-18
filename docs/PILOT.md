# Pilot: your own shoes on a phone clip

A dry run of the whole benchmark before the CIM footage arrives: film a minute,
label about 20 frames, run the zero-shot detectors and Claude on them. With one
runner and about 20 frames it **can't say which model is best**. It checks that
every step works on real video and gives a first feel for what's hard.

Everything stays on your Mac under `data/pilot/` (gitignored).

## 1. Film it

| | |
| --- | --- |
| Phone | landscape, propped still at **ankle to knee height** (on a step or a bag), not hand-held |
| Distance | run past **2 to 4 m** from the phone; shoes should fill a decent part of the frame |
| Angle | mostly side-on, plus a few passes angled 45° towards the phone (like a finish camera) |
| Light | daylight, sun behind or beside the phone, not behind you; avoid deep shade |
| Speed | a mix: a jog, a steady run and a faster stride, so there's some motion blur |
| Settings | 1080p at 30 or 60 fps; normal mode (not slow-motion, not cinematic) |
| Shoes | 3 to 5 pairs, about 2 to 3 passes each, a few seconds of empty frame between passes |
| Length | about 60 to 90 s in total; one file is easiest, several are fine |

Keep other people and house numbers out of shot. Then AirDrop or copy the file to
`data/pilot/raw/pilot.mov` (any name, .mov or .mp4).

Your rotation for this: Nike Structure Plus, Salomon Aero Glide 4 (label it
**Other**, model "Aero Glide 4": Salomon isn't in the brand list), On Cloudmonster
3 Hyper, On Cloudboom Zone, On Cloudeclipse. Three On pairs make a nice
model-level test: same brand, different shoes.

## 2. Sample 20 frames

```bash
python -m shoedet.sample data/pilot/raw/pilot.mov data/pilot/frames --count 20
```

Frames are spread evenly over the clip into `data/pilot/frames/all/`. Empty
frames are fine: leave them without boxes.

## 3. Label (about 15 minutes)

Open `tools/pilot_labeler.html` in Chrome or Safari (double-click it). It runs
offline and uploads nothing.

1. Pick the folder `data/pilot/frames`.
2. Drag a box around each visible shoe, tight, including the sole.
3. Set the brand (keys 1-9, q-r, 0 as in Label Studio) and the model if you're sure.
4. Tick "too blurry" for shoes you can't judge, "partly hidden" for covered ones.
5. "Save testset.json", then move it to `data/pilot/testset.json`
   (next to the `frames` folder).

Label Studio works too (see [LABELING.md](LABELING.md)), but it's a bigger
install and the lighter page is enough for 20 frames.

## 4. Run the benchmark

**Free part, no downloads:** checks the test set loads and the scoring works.

```bash
python -m shoedet.benchmark data/pilot/testset.json --detectors synthetic --classifiers synthetic --out data/pilot/bench0
```

**Zero-shot detectors (needs installs and downloads, ask first):**

```bash
pip install "torch==2.2.2" "transformers"   # newest torch for Intel Macs; pin transformers if it complains
python -m shoedet.benchmark data/pilot/testset.json --detectors grounding-dino,owlv2 --classifiers synthetic \
    --out data/pilot/bench1
```

**Claude naming the crops (paid, ask first):**

```bash
pip install anthropic
ant auth login            # or set ANTHROPIC_API_KEY
python -m shoedet.benchmark data/pilot/testset.json --classifiers claude --allow-paid --max-crops 60 \
    --out data/pilot/bench2
```

## What it costs

| Step | Download or spend | Notes |
| --- | --- | --- |
| PyTorch 2.2.2 + transformers | about 200 to 300 MB of packages | |
| Grounding DINO tiny | about 0.7 GB of weights, once | Apache 2.0 |
| OWLv2 base (ensemble) | about 0.6 GB of weights, once | Apache 2.0 |
| Claude (`claude-opus-5-5`, effort low) | about 40 to 60 crops; roughly US$0.01 per crop, so **under US$1** | the report prints the real tokens and cost; `--max-crops 60` caps it |

Sizes are approximate (from the model pages); each gets confirmed before downloading.

## What to look at

- Detection: are all your shoes found, and what's in the false boxes (feet? bags?).
- Naming: does Claude get On right and tell the three On models apart; does it
  say Unclear on blurry crops instead of guessing.
- Speed per frame on this Mac, to plan the 4.5-hour stream.
