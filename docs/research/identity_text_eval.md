# Plate text: reader, confident tier and the burst vote (run R7)

Status: registered 19 November 2026, before anything is scored. Results are filled in by the run.

Decision: not yet taken (the run has not been scored)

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

Not yet scored.
