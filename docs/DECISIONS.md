# Decision rules, written before seeing results

Written 2026-12-18, before any CIM frame has been looked at. Changing a rule
after seeing results is allowed only with a dated note here saying what changed
and why, so nobody (including us) can tune the story to the numbers.

## 1. Is brand recognition feasible on this footage? (pilot, ~100 frames)

Measured on the labeled pilot frames, by a person, before any model:

| Readable share of shoes (brand labeled, not Unclear or ignore) | Decision |
| --- | --- |
| 50% or more | go: full 300-frame test set, then training |
| 25 to 50% | go, but report only windows where the share is 40% or more |
| under 25% | stop on this camera: ask SRA for other angles or use photos |

Also recorded: median shoe size in pixels per window, so the write-up can say
why the hard windows are hard.

## 2. When is one model better than another?

- Primary detection metric: AP@0.5 on the frozen test set. Primary naming
  metric: brand macro F1 (so small brands count), with top-1 alongside.
- A model "wins" only if its 95% bootstrap interval doesn't overlap the other's.
  Overlapping intervals are a tie, settled on cost per 1,000 crops, speed and
  license, in that order.
- The frozen test set is scored at most once per model version. Tuning happens
  on the validation windows only.

## 3. Linking shoes to runners

Measured 2026-12-18 on the official results (whole-second finish times), share
of finishers with no other finisher within the tolerance:

| Window | Finishers | ±0.5 s | ±1 s | ±2 s |
| --- | --- | --- | --- | --- |
| whole race | 8,534 | 49% | 17% | 7% |
| w1_elite | 29 | 93% | 72% | 59% |
| w2_sub3 | 287 | 34% | 7% | 1% |
| w3_peak | 346 | 25% | 4% | 0% |
| w4_late | 107 | 63% | 26% | 13% |

(±0.5 s means "the same second"; times are whole seconds, so ±1 s and ±1.5 s
give the same answer.)

**Decision:** finish time alone can't identify runners outside the elite
window. So:
- **Finish-time band stats** need no identity: a shoe's crossing time gives its
  band directly. These come first.
- **Gender and age stats** need either a bib reader, or soft linking: each shoe
  counts fractionally toward the gender and age mix of the runners who finished
  in that second. Soft linking gives unbiased group shares with wider
  intervals; it is the default until a bib reader exists and is benchmarked.
- A hard link (one bib) is used only where exactly one finisher fits.

## 4. What the report may claim

- A group's brand shares are published only if the group has at least 30 named
  shoes **and** coverage (named / all detected) of at least 50%. Below that the
  row says "not enough readable shoes".
- Every share is shown with its 95% interval and its coverage.
- Groups under 10 runners are never shown (re-identification risk), whatever
  the coverage.
- Brand shares are "among shoes we could read", never "of all runners", unless
  a check shows readable and unreadable shoes don't differ (for example the
  shares are stable across windows with different coverage).
- Sanity check: where a published hand count exists for a comparable race,
  compare and report the gap rather than hiding it.

## 5. What gets published

Aggregates only. No frame, crop or per-runner row in the repo or the write-up
unless SRA agrees in writing; any frame shown would have faces and bibs blurred.
