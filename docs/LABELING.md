# CIM 2026 labeling plan

Status: **waiting on footage.** SRA has been asked for the original files of
both finish-line videos (the 4:28:25 stream and the 33-minute "2026 CIM
Championship" video) or a few segments. Nothing here needs YouTube.

The goal is a frozen, held-out test set for `shoedet.benchmark` (see
[BENCHMARK.md](BENCHMARK.md)): about 300 frames and 500+ labeled shoes from
four 5-minute windows, plus training and validation data that never overlaps it.

## 1. The four test windows

Times are the **finish clock** (time of day; the race started at 07:00:00).
Counts are finishers in that 5 minutes, from the official results. The windows
live in [`configs/cim2026_windows.json`](../configs/cim2026_windows.json).

| Window | Clock | Gun time | Finishers | Why |
| --- | --- | --- | --- | --- |
| `w1_elite` | 09:08:00 to 09:13:00 | 2:08 to 2:13 | 29 | lead men; few runners, clean views, the easy case |
| `w2_sub3` | 09:54:00 to 09:59:00 | 2:54 to 2:59 | 287 | the sub-3:00 rush; fast and dense |
| `w3_peak` | 11:03:00 to 11:08:00 | 4:03 to 4:08 | 346 | densest 5 minutes of the 3:30 to 4:30 band; most occlusion |
| `w4_late` | 12:15:00 to 12:20:00 | 5:15 to 5:20 | 107 | later finishers; walking, mixed gear |

The stream runs 4:28:25 and finishes span 09:08:37 to 13:33:36, so it very
likely starts around 09:05 and covers all four windows. **Check this on the
file:** find a finisher whose gun time is known (the leader crossed at 2:08:37,
clock 09:08:37), note the video time, and set
`video_start_clock = 09:08:37 - that video time`.

## 1b. First cohort: elites and Olympic Trials qualifiers

The stream is 4.5 hours, so the first end-to-end run uses one slice of it:
**09:08:00 to 09:40:00** on the finish clock (gun times 2:08 to 2:40), in
[`configs/cim2026_cohorts.json`](../configs/cim2026_cohorts.json).

- **618 finishers** (518 men, 99 women), including every man under the 2:16
  Olympic Trials standard (81) and every woman under 2:37 (65).
- About 30 minutes of video, roughly 1 to 2 GB at 1080p: a sensible first
  segment to ask SRA for.
- Few runners at a time and clean views, and finish times often identify the
  runner (72% within ±1 s in the elite window), so linking mostly works
  without bib reading.
- Almost all super shoes: the first story is "what the fastest 600 runners at
  CIM wore", with the OTQ packs as the highlight.

```bash
python -m shoedet.sample <video> data/frames/cim2026_elite_otq \
    --windows configs/cim2026_cohorts.json --video-start-clock <hh:mm:ss>
```

It sits inside the test plan: test window `w1_elite` (09:08 to 09:13) is part
of the cohort. Frames from that window are test data only. Running the
detector over the whole cohort for the report is fine; training on it is not.

## 2. Frames per window

- Sample **one frame every 4 seconds**: 75 frames per window, 300 in all.
  Frames 4 s apart show mostly different runners, so they aren't near-duplicates.
- Skip frames with no runner in them (Label Studio's Skip). `w1_elite` will lose
  many; that's fine, it's the easy case.
- Expected shoes: few in `w1_elite`, roughly 4 to 15 per frame in the others,
  so well over 500 in total. If `w1_elite` ends up under 30 shoes, add the
  women's lead (about 09:25 to 09:30) as `w1b_elite_women`.

```bash
python -m shoedet.sample data/raw/cim2026/finish_stream.mp4 data/frames/cim2026_test \
    --windows configs/cim2026_windows.json --video-start-clock 09:05:11
```

(09:05:11 is a placeholder until it's measured on the file.)

## 3. Train, validation and test split

Each runner crosses the line once and is on screen for seconds, so windows far
apart in time hold different people.

- **Test (frozen):** the four windows above. Never trained or tuned on.
- **Buffer:** nothing within 10 minutes of a test window is used for anything.
- **Validation:** two 3-minute windows from the rest, for tuning thresholds and
  prompts, for example 10:20:00 to 10:23:00 and 11:45:00 to 11:48:00.
- **Training:** the rest of the stream outside the buffers, plus Open Images
  "Footwear" for detector pretraining.
- **Different-camera test:** the 33-minute Championship video uses another
  camera. Label about 60 of its frames as a second, smaller test set
  (`cim2026-championship-v1`) to measure how well models carry over.

The benchmark will warn that the main test set shares race and camera with
training. That's expected for this in-domain set; the Championship set is the
cross-camera check.

## 4. Label Studio setup

Runs locally; nothing is uploaded. (Install when labeling starts:
`pip install label-studio`, which doesn't need PyTorch.)

```bash
export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$PWD/data"
label-studio start        # http://localhost:8080
```

**Project 1, "CIM shoe boxes"** (config: `labeling/shoe_boxes.xml`)
- Source storage: Local files, `data/frames/cim2026_test`.
- Optional draft boxes: `python -m shoedet.prelabel` with Grounding DINO
  (about 0.7 GB, downloads on first use), then import `prelabels.json`.
- Export as JSON when done.

**Project 2, "CIM shoe brands"** (config: `labeling/brand_crops.xml`)
- Make crops: `python -m shoedet.crops <project 1 export> data/frames/cim2026_test data/crops/cim2026_test --min-size 12`
  (12 matches the ignore rule below, so every scored box gets a crop).
- Source storage: Local files, `data/crops/cim2026_test`. Export as JSON.

## 5. Label schema and rules

| Field | Where | Values | Rule |
| --- | --- | --- | --- |
| box | project 1 | rectangle `shoe` | one per visible shoe, tight to the shoe incl. the sole; both feet are two boxes |
| partly hidden | project 1, per box | flag | a leg, another runner or a barrier covers part of it; still scored |
| too blurry | project 1, per box | flag | it's a shoe but nothing more can be seen; becomes `ignore` in the test set |
| brand | project 2 | `configs/brands.txt` (Nike, Adidas, Asics, Hoka, Saucony, Brooks, New Balance, On, Puma, Mizuno, Skechers, Altra, Other, Unclear; hotkeys 1-9, q-r, 0) | only what you can see: logo, sole pattern or distinctive design. "Other" = a readable brand not in the list. When in doubt, Unclear |
| model | project 2, optional | name from [`configs/shoe_models.json`](../configs/shoe_models.json), e.g. "Vaporfly 3" | only when you're sure; leave empty otherwise. Aliases ("VF3") are mapped to the catalog name |

Also `ignore` automatically: boxes whose short side is under 12 pixels.

**Consistency check:** a week after labeling, relabel a random 50 crops without
looking at the first answers. Brand agreement under about 90% means the rules
above need tightening before the numbers are trusted.

**Bibs:** finish times alone rarely identify a runner in the busy windows (see
[DECISIONS.md](DECISIONS.md) section 3), so a later pass may add the bib number
where it's readable. Not needed for the test set.

**Privacy:** frames, crops and labels stay in `data/` (gitignored). Results are
published as aggregates only, and no frame goes into the repo unless SRA agrees.

## 6. Waiting on footage

1. Measure `video_start_clock` and sanity-check the four windows on screen.
2. `shoedet.sample` the windows (and the Championship video).
3. Feasibility look: shoe size in pixels and how many brands a person can read.
4. Label projects 1 and 2, then build `testset.json` from the two exports with
   `python -m shoedet.testset` (tested on hand-built exports; check it on the
   first real one).
