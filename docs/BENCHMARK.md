# Benchmark plan

How we decide which shoe detector and which brand namer is best, with numbers
someone else can rerun. The tool is `shoedet.benchmark`:

```bash
python -m shoedet.benchmark data/testsets/<name>/testset.json \
    --detectors rfdetr,grounding-dino,owlv2,yolo \
    --classifiers shoe-classifier,claude,gpt,gemini \
    --out runs/bench/<date>
```

## 1. What we compare

The two stages are scored separately, so a weak detector can't hide a strong
classifier or the other way round.

| Stage | Candidate | Adapter | Notes |
| --- | --- | --- | --- |
| Detect | Our detector, RF-DETR fine-tuned (Apache 2.0, Nano to Large) | `rfdetr` | needs `--opt rfdetr.weights=...` |
| Detect | Grounding DINO tiny, zero-shot, prompt "running shoe." | `grounding-dino` | no training; ~0.7 GB weights |
| Detect | OWLv2 base, zero-shot, prompt "a running shoe" | `owlv2` | no training; ~0.6 GB weights |
| Detect | YOLO (Ultralytics) fine-tuned, reference baseline | `yolo` | **AGPL-3.0: benchmark only**, optional extra, never imported by the core package |
| Name | Our fine-tuned shoe classifier | `shoe-classifier` | phase 2; not trained yet |
| Name | Claude (`claude-opus-5-5` by default) | `claude` | paid API, needs `--allow-paid` |
| Name | GPT (model given with `--opt gpt.model=...`) | `gpt` | paid API, needs `--allow-paid` |
| Name | Gemini (model given with `--opt gemini.model=...`) | `gemini` | paid API, needs `--allow-paid` |
| Both | `synthetic` toy | `synthetic` | for the synthetic clip and tests only |

Every namer sees **the same crops**: the hand-labeled boxes, padded 15%, cut
from the test images. Frontier models get one crop per request and the same
prompt, brand list and JSON answer format.

## 2. The test set

- **Held out and frozen.** Hand-labeled images the models never trained on.
  Once results are published, the set doesn't change; a new set gets a new name.
- **Different race or camera from training**, so the score measures how well it
  generalises, not memory of one camera angle. `testset.json` records `race` and
  `camera`; pass the training set with `--train-set` and the benchmark warns if
  they match or if any image file appears in both.
- **Split by time** inside a race (see `shoedet.split`): neighbouring video
  frames are near-duplicates and must never straddle train and test.
- **Label rules:** a box on every visible shoe; `brand` from `configs/brands.txt`,
  or `Unclear` when a person can't tell; `model` (for example "Vaporfly 3") only
  when it's readable; `ignore: true` for shoes too small or hidden to judge, so
  no detector is punished or rewarded for them.
- **Size:** at least 300 images and 500 labeled shoes before reporting a winner,
  and at least 30 shoes per brand that appears in the rankings.

Format (`images_dir` is relative to the JSON file; boxes are pixel x1, y1, x2, y2):

```json
{
  "name": "cim2026-finish-v1",
  "race": "CIM 2026",
  "camera": "finish-line stream",
  "images_dir": "images",
  "images": [
    {"file": "cim_t05012.400.jpg", "time_s": 5012.4,
     "shoes": [{"box": [412, 655, 470, 690], "brand": "Nike", "model": "Vaporfly 3"},
               {"box": [80, 700, 95, 709], "brand": "Unclear", "ignore": true}]}
  ]
}
```

## 3. Metrics

| Stage | Metric | Why |
| --- | --- | --- |
| Detect | AP@0.5 (main), AP@0.5:0.95 (COCO style, 101-point) | standard; AP@0.5 matters most because crops only need to contain the shoe |
| Detect | Recall@0.5 | a missed shoe is a missed runner in the final counts |
| Name | Brand top-1 accuracy | share of crops named correctly; "Unclear" counts as wrong |
| Name | Brand macro F1 | averages over brands, so small brands count as much as Nike |
| Name | Coverage and accuracy-when-answered | how often the model commits, and how right it is when it does |
| Name | Model top-1 | exact model match, on crops whose model is labeled |
| Both | ms per frame / per crop, tokens per crop, $ per 1,000 crops | what it costs to run 3 hours of video |

Every headline number gets a **95% bootstrap interval** (images resampled for
detection, crops for naming). Two candidates whose intervals overlap heavily are
a tie; pick on cost, speed and license instead.

Costs: the Claude adapter carries Anthropic's list price for its default model;
for GPT and Gemini pass `--opt gpt.price_in=... --opt gpt.price_out=...` (US$ per
million tokens) or cost shows as n/a. Local models show compute time only.

## 4. Fairness rules

- Same test set, same crops, same brand list for every candidate.
- Tune thresholds and prompts on a **validation** split, never on the test set.
- Record versions: model ID or weights file, package versions, date. The
  benchmark writes them to `results.json`.
- Report every candidate that was run, including the ones that lost.

## 5. Spending and downloads

- Paid APIs only run with `--allow-paid`, and `--max-crops` caps how many crops
  each one sees. Do a small priced pilot (say 50 crops) before a full run.
- Model weights download on first use. Grounding DINO tiny and OWLv2 base are
  each under 1 GB; check sizes before trying larger variants.

## 6. Status

- Done: the benchmark tool, all adapters, metrics with intervals, tested on the
  synthetic clip with the `synthetic` toy and with fake API clients.
- Not run yet: any real model or paid API. Real numbers need the CIM test set
  labeled first, and the detector and classifier trained.
