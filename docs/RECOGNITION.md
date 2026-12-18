# Recognition plan: from a shoe in a photo to brand and model

Written December 18, 2026, before any shoe has been labeled. Numbers marked
*measured* come from runs on our own data; everything else is a plan.

## What we have

| Data | Count | Use |
| --- | --- | --- |
| Shoe catalog (`configs/shoe_models.json`) | 73 models, 63 with researched looks, plate, colorways and sources | text the namer compares against |
| Race photos, openly licensed (Wikimedia Commons) | 200, unlabeled; by file-name year about 87 from the 2020s, 76 older | first labeled dev set |
| Model reference photos, openly licensed | 4 (Adios Pro 3, Boston 12, Metaspeed Edge Paris, Cloudboom Strike) | too few for anything but spot checks |
| CIM 2026 finish-line footage | none yet, requested from SRA | final test set |
| CIM 2026 results | 8,534 finishers | linking and the report |

Photos and labels stay out of git (see `.gitignore`); only code, configs and
aggregate results are published.

## The pipeline

```
frame ──► 1. find shoes ──► 2. crop (pad 15%) ──► 3. brand ──► 4. model (or "unsure") ──► 5. link to runner
```

1. **Find shoes.** Zero-shot Grounding DINO now (*measured*: finds most shoes in
   race photos, about 8 to 15 s per photo on this Mac's CPU); fine-tune RF-DETR
   once a few hundred boxes are labeled. OWLv2 missed more shoes in the first
   test and stays a benchmark baseline only.
2. **Crop.** The same padded crops go to every namer, so they're compared fairly.
3. **Brand** (14 classes, including Other and Unclear). Logos are large and
   distinct, so brand is the feasible target and the main result of the report.
   Candidates: a frontier vision model with the brand list (no training), and a
   small classifier fine-tuned on our labeled crops once we have enough.
4. **Model**, only within the predicted brand, and allowed to answer "unsure".
   With 4 reference photos there is nothing to train a model classifier on, so
   the first approach is **catalog-guided naming**: send the crop to a vision
   model with the `describe()` text of that brand's models (heel shape, sole,
   logo placement, distinctive marks, colorways) and ask it to pick one or say
   unsure. This is the "search plus RAG" harness: the catalog is the retrieved
   knowledge, the crop is the query. Image-to-image retrieval against reference
   crops comes later, when we have reference crops per model (see below).
   A middle level, **category** (super, plated, trainer), is reported too: it's
   coarser but much easier than the exact model.
5. **Link** to finish times as already built (`shoedet.link`).

Answering "unsure" is a feature: a wrong model name hurts the report more than
a missing one. Every namer reports coverage (share it named) alongside accuracy.

## Agentic labeling harness (`shoedet.agent_label`)

A hierarchical labeler that drafts labels faster than a person can, so a person
only checks them. Each level waits on the one before it:

1. **Runner**: Grounding DINO finds people and shoes (local, free); each shoe goes
   to the runner whose lower body holds it.
2. **Bib**: read only if every digit is legible. A bib links the runner to the
   results exactly, which time alone can't do in the busy windows.
3. **Brand** from logos only, then **category**, then a **model** from that
   brand's catalog entries, or "unsure". One Claude call per runner, with the
   runner crop, a zoomed crop of each shoe, and the catalog in a cached prompt.
4. **Verify across frames**: answers with the same bib are pooled (several video
   frames, or several photos of one runner); a brand or model needs 60% of the
   confidence weight.
5. **Verify against outside knowledge**: the catalog, researched with sources,
   is the second check. A model outside it is flagged "check online" for now;
   an automated web search is a later step.

Anything unsure, split, outside the catalog or without a bib is flagged for
review. The agent's answers are **drafts, never ground truth**: the test set
stays human-checked, and the drafts given to the labeler hide the agent's
answers by default so the person checking isn't anchored. That makes the
interesting comparison possible: how close does agentic labeling get to a person?

Paid calls need `--allow-paid` and stop at `--max-runners`; `--dry-run` finds
runners and estimates the cost for free.

## What to label first

In order, and why:

1. **Boxes on the 200 race photos**, starting from Grounding DINO drafts
   (`python -m shoedet.prelabel ... --format labeler`, then fix them in
   `tools/pilot_labeler.html`). Nearly every photo shows shoes (draft boxes on
   199 of 200, median 2.5 per photo), and they're large: a median shorter side
   of about 59 px, likely bigger than on a finish-line stream. Report detection
   scores by shoe size, so this easier set doesn't flatter the detectors.
2. **Brand on every box** you can read, `Unclear` otherwise. This is quick:
   hotkeys, about 2 to 3 seconds a shoe.
3. **Model only when you're sure** (photos from before about 2020 predate every catalog model, so they get brand only): printed on the shoe, an unmistakable
   silhouette, or a known elite's sponsored shoe. Leave it blank otherwise.
   Expect most boxes to have no model; that's honest, not a failure.

Then, when SRA's footage arrives, the same steps on the CIM `elite_otq` cohort
frames (`configs/cim2026_cohorts.json`).

## Honest evaluation

- **Two separate sets.** The Commons race photos are a *dev set*: use them to
  compare approaches and pick thresholds. CIM frames are the *test set*: run each
  approach once, at the end, with thresholds frozen. They differ on purpose
  (photographers' photos of many races vs one fixed finish-line camera).
- **Split by photo and event, never by crop.** Two shoes of one runner, or two
  photos of one race, must not straddle a train/test split.
- **Draft bias.** Boxes drafted by Grounding DINO and then corrected may favor
  Grounding DINO in the detection benchmark (shoes it missed are easier to miss
  while correcting). Label at least 30 of the 200 photos **from scratch**,
  without drafts, and report detection scores on that subset separately. The
  labeler won't save while a draft is unreviewed, and the benchmark refuses
  a test set with unreviewed drafts.
- **Sample sizes stated with every number.** Bootstrap 95% intervals (already in
  `shoedet.benchmark`). No per-brand result under 30 labeled shoes; no
  per-model result under 20. Elite race photos are heavy on Nike and Adidas, so
  per-brand counts for others will be small at first.
- **Reference photos are not a test set.** Four photos, chosen because they
  were easy to name, would only flatter a model.
- **Baselines.** Always report "most common brand" and "always unsure" next to
  real namers, so a reader can see what doing nothing scores.
- **Pre-registered rules** in `docs/DECISIONS.md` decide feasibility and ties
  before results are seen.

## Where more labeled photos are needed

| Goal | Need | Have |
| --- | --- | --- |
| Detection benchmark | 300 images, 500 shoes (BENCHMARK.md) | 0 labeled; 200 photos to label |
| Brand ranking | 30 shoes per ranked brand | 0 |
| Model accuracy, per model | 20 labeled crops per model reported | 0 |
| Model retrieval by image | about 10 reference crops per model, several angles | 4 photos for 4 of 73 models |
| Fine-tuned brand classifier | roughly 100+ crops per main brand | 0 |

Reference photos per model need a bigger licensed source: an Openverse or Flickr
API key (free) and a rerun of Muse's collector with `--models-only`. Even then,
expect thin coverage for newer racing shoes. The most reliable source of model
labels is likely our own labeled race crops where the model is readable.

## Spending

Catalog-guided naming calls a paid API. Before any run: the crop count, the
expected cost, and `--max-crops`, approved first (see BENCHMARK.md section 5).
