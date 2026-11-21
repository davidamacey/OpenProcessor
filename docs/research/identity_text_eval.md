# Plate text: reader, confident tier and the burst vote (run R7)

Status: registered 19 November 2026, before anything was scored. Public half scored 20 November 2026 (this file); set P pending.

Decision: interim, set P pending: on the public test half both dedicated readers clear the reader bar over today's reader (+13.5 and +14.4 points, intervals above 0); the final reader decision needs the set P half; the confident tier is not shown on the public set (45 of 222 test plates confident at the dev-fitted cut, 44 right, lower bound 0.88); the vote is not measured.

## Question

How well does today's text reader read plate boxes, does one dedicated plate reader beat it, and how
much does a vote over the photos of one vehicle gain?

## Registered before any read

**Data.** Public: `openalpr_endtoend` (OpenALPR benchmark, folder `endtoend`; registry identity
`616bcaf43b390ea9dc7388fbf2869388133076402269f6e0290046723de13e53`): 444 photos, one plate each
(222 US, 108 EU, 114 Brazilian; the card says 445, the register and the files say 444). The text
file beside each photo holds the plate box (x, y, w, h in pixels) and the plate text. The set is
local only: the repository is AGPL-3.0, the image terms are not stated, no picture and no plate
string enters a tracked file. Private: set P, as counts, rates and intervals only (the plate boxes
the stack's detector stored; two independent transcriptions; settled by the coordinator).

**Split.** The 444 plates are split 50/50 by image inside each of the three regions, seed
`20261104` (a seeded shuffle of the sorted file ids, then alternate). The confident-tier cut `c_hi`
is fitted on the dev half and scored on the test half. Reader comparisons use all 444 plates and are
also shown per half. Set P: the cut fitted on the OpenALPR dev half is applied unchanged (no fitting
on set P).

**Readers (P1).** Today's text reader: the product's PP-OCR line reader through `POST /ocr/predict` of
the running stack, then the product's own dominant-text selection (`read_dominant_text`) with the
plate region profile's settings (the public example profile). The dedicated plate reader: `fast-plate-ocr` 1.1.0, models
`cct-s-v2-global-model` and `cct-xs-v2-global-model`. Licence of each reader is recorded in the
results. Other readers of the protocol are not run.

**Metrics.** Character accuracy = 1 - CER (sum of Levenshtein distances over the sum of
ground-truth lengths, on `text_norm`). Full-plate exact match on `text_norm`, and after confusable
folding. Every rate carries n and a 95% Wilson interval; a difference of readers is the paired
bootstrap (10,000 resamples, by plate) plus McNemar's exact test. Confident tier: precision with a
Clopper-Pearson interval, coverage, risk-coverage curve. Vote gain = exact match of the
confidence-weighted vote minus exact match of the best single frame, paired bootstrap by group.

**Bars (written first, never moved).**

- A dedicated reader is adopted only if its exact match beats today's reader by at least 2 points on
  the public test half **and** on set P, the paired interval excluding 0 on both, with throughput no
  worse than today's text path. Otherwise lane T1 is not run and today's reader stays.
- The confident tier ships only if, on the test half, the Clopper-Pearson lower bound of its
  precision is at least 0.99 **and** its coverage is at least 30% of the plate boxes. Otherwise lane
  PT1 ships partial and none only. Correction of an arithmetic slip in the first registration (the bar
  is not moved): the two-sided 95% Clopper-Pearson lower bound reaches 0.99 only with at least 368
  confident readings and no error (the one-sided rule of three gives 300, which is not the interval
  used here). The OpenALPR test half holds about 222 plates, so on it the bar cannot be shown whatever
  the reader does; the run reports the tier there as a rate with its interval and judges the bar on
  set P (about 1,000 plates), with the cut fitted on the OpenALPR dev half and applied unchanged. If
  set P is "not measured", the tier is recorded as "not shown" and PT1 ships partial and none only.
- The vote ships on by default only if its gain over the best single frame is at least 2 points on
  set P with the paired interval excluding 0. The published sibling set (UFPR-ALPR) is not requested
  (owner, 17 November), so the plan's "and on UFPR-ALPR" half of the bar cannot be tested; this is
  recorded and does not move the set P bar. The vote is measured only if, after the transcriptions,
  at least 30 groups of at least 3 photos have the same settled plate text; otherwise it is recorded
  as "not measured" and the vote stays off by default.
- Throughput rows (batch 1 and 32, 3 repetitions on a quiet card) are measured only if a dedicated
  reader clears the reader bar.

**Not run.** P4 (needs the private set's capture times), P6 (a training run), the other readers of
the protocol's table.

**Seed.** `20261104` for the split and `20261104` for the bootstrap.

## Results

Measured 20 November 2026 on the OpenALPR end-to-end set (444 plates), run once; today's reader through the
stack's `/ocr/predict` (PP-OCRv6 in the route today), the two dedicated models of `fast-plate-ocr` 1.1.0 on
the ONNX Runtime CPU provider. Raw outputs: `artifacts_local/research/R7/full/` (not tracked; log
`artifacts_local/research/stack_window_2.log`). One dataset quirk was fixed first: one annotation names a
`.png` while the set ships a `.jpg` (`photo_path` falls back by stem). Licences: `fast-plate-ocr` code MIT
(package metadata); the weights' training data are not stated by the package and were not checked here;
OpenALPR images as in the header; today's reader Apache-2.0 (PP-OCR). Rates are exact match on `text_norm`,
n and Wilson 95% interval in brackets.

### P1: which reader (all 444 plates)

| Reader | Exact match | Exact, confusables folded | Character accuracy | No reading |
|---|---|---|---|---|
| Today's text reader | 338/444 = 76.1% (72.0 to 79.9) | 83.1% | 91.65% | 13 |
| `cct-s-v2-global-model` | 401/444 = 90.3% (87.2 to 92.7) | 94.1% | 98.02% | 0 |
| `cct-xs-v2-global-model` | 394/444 = 88.7% (85.5 to 91.4) | 91.9% | 97.79% | 0 |

By region (exact match; today's / `cct-s-v2` / `cct-xs-v2`): Brazil (114) 93.0 / 97.4 / 93.0%; EU (108)
79.6 / 92.6 / 92.6%; US (222) 65.8 / 85.6 / 84.7%.

### Reader bar (paired, by plate; bootstrap 10,000 resamples, seed 20261104)

| Candidate against today's reader | Set | n | Difference | 95% interval | Only candidate right / only today's right | McNemar p |
|---|---|---|---|---|---|---|
| `cct-s-v2-global-model` | all | 444 | +14.2 points | +10.4 to +18.0 | 73 / 10 | 6e-13 |
| `cct-s-v2-global-model` | test half | 222 | +13.5 points | +8.6 to +18.9 | 35 / 5 | 1.4e-6 |
| `cct-xs-v2-global-model` | all | 444 | +12.6 points | +8.8 to +16.4 | 69 / 13 | 2e-10 |
| `cct-xs-v2-global-model` | test half | 222 | +14.4 points | +9.0 to +19.8 | 37 / 5 | 4e-7 |

The public half of the bar (at least 2 points on the public test half, interval above 0) is cleared by both
models, far outside what a 2-point difference would need (the sample is 222 plates, so a 2-point difference
alone would not be visible; these differences are). The bar needs the same on set P and throughput no worse
than today's text path; neither is measured yet, so the reader decision is **pending**. A caution for the
owner: the OpenALPR boxes are hand-made tight boxes, not detector boxes, and a model's training data may
overlap public plate sets; set P is the check that matters.

### P2: the confident tier (cut fitted on the dev half, scored on the test half, 222 plates)

Two confidence measures are recorded separately. They are not the same quantity: the dedicated readers give
a probability per character and the tier uses the **character minimum**; today's reader, through the route,
gives only a **line score** (the mean probability of the line's characters), because `/ocr/predict` does not
return the engine's character minimum (a route field is a later product lane's work). Their cuts and
coverages are therefore not comparable.

| Reader (confidence measure) | Cut (highest dev cut with dev precision at least 0.99) | Confident on test | Correct | Precision, Clopper-Pearson 95% | Coverage of plates | Bar (lower bound at least 0.99 and coverage at least 30%) |
|---|---|---|---|---|---|---|
| `cct-s-v2` (character minimum) | 0.9997 | 45 | 44 | 97.8% (88.2 to 99.9) | 20.3% | not shown |
| `cct-xs-v2` (character minimum) | 0.9996 | 47 | 45 | 95.7% (85.5 to 99.5) | 21.2% | not shown |
| Today's reader (line score) | 0.9999 | 5 | 5 | 100% (47.8 to 100) | 2.3% | not shown |

The bar cannot be shown on this half whatever the reader does (at least 368 clean confident readings are
needed, the half has 222 plates), and these rates are also below 0.99 with coverage below 30%. The cuts sit at
the extreme top of the score range: the model's probabilities are near 1 for most readings, so a precision
of 0.99 on the dev half is only reached with almost no coverage. The tier is judged on set P (pending).

### P3: the vote

Not measured yet: it needs the set P transcriptions and at least 30 groups of 3 or more photos with the same
settled plate text. The published multi-frame set is not requested (owner, 17 November). Until measured, the
vote stays off by default (lane PT2).

### P5: throughput

Not run: owed only if a dedicated reader clears the reader bar on set P too (batch 1 and 32, 3 repetitions,
quiet card).

### Set P

Pending: the Haiku transcriptions and a project holding set P plate region boxes.
