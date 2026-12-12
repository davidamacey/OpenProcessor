# Plate text: reader, confident tier and the burst vote (run R7)

Names updated 11 Dec 2026: `identity_text_*` became `plate_*` (models, scripts, modules, settings); the runs used the old names; no number changed.

Status: registered 19 November 2026, before anything was scored. Public half scored 20 November 2026 (this file); set P parked by the owner on 21 November 2026 (no GPU window), then scored 6 December 2026 (section "Set P"; its reference check failed).

Decision (set P half, 6 December 2026): the two-model reference failed its precondition (rule 1) in both attempts (exact match on the public-check crops 93.8% with Haiku passes, 95.3% with Sonnet passes, against 0.97), so by the registered rule the set P reference is not used: the dedicated reader is neither confirmed nor refused on set P, every set P half of a bar is "not shown on set P", and the vote is not measured (11 and 16 groups of 3 against 30 needed) and stays off. The registered fallback makes the plate reader a choice with PP-OCR the default read and leaves lane T1 unrun. What ships follows the owner's answer of 5 December 2026 instead (plate plan, "Owner answers"): the plate reader is in the default install and reads every plate cut beside PP-OCR, a reading both agree on is `confident`, and the two texts are served when they differ (plan section 2.3). The exploratory set P numbers below do not contradict that: the dedicated reader is never worse than PP-OCR on a scored cut.

Earlier decision (owner, 21 November 2026): plate boxes are read by `fast-plate-ocr` `cct-s-v2-global-model` (401 of 444 public plates exact, 90.3%, +14.2 points over today's reader, interval +10.4 to +18.0); PP-OCR stays the reader of text over the whole image. The set P half is parked until a GPU window: its tooling and its bars are merged and nothing on set P was scored. The confident tier is not shown (45 of 222 test plates confident, lower bound 0.88) and the vote is not measured.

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

### Set P amendment, 21 November

Registered on 21 November 2026, after the public half was scored and before any set P reading is
scored. It replaces the set P wording above (the stack's stored boxes, "settled by the coordinator");
every bar of the public half stands unchanged.

**What changed and why.** No project holds plate boxes for set P and no person transcribed its plates, so
set P gets plate boxes from a plate detector and its truth from a two-model reference. Nothing about set
P's plate text is settled by hand.

**Data (set P parts).**

- Part **reader**: the 1,000 registered set P photos (about 20 MP, JPEG).
- Part **vote**: 120 bursts drawn from the registered list of photo bursts, only bursts that contain a
  set P photo. Burst window rule: the burst's photos in listed (time) order; the window is 6 consecutive
  photos starting at the set P photo, shifted back so it stays inside the burst; a burst of 3 to 5 photos
  is taken whole. Bursts are sampled with a seeded shuffle (`20261104`) of the sorted eligible bursts.
  A window can hold more than one vehicle; grouping by reference text handles that.
- Public check: 200 evenly spaced OpenALPR plates with their human text, mixed blind into the same
  transcription sheets as the set P crops.

**Plate boxes.** The owner's plate detector: YOLO26-nano, one class, trained in May 2026 at 640 on a
curated whole-frame plate export (frozen test split 5,837 frames; operating point on it at confidence
0.25 and match IoU 0.45: precision 0.934, recall 0.941, mean IoU 0.906). Weights sha256
`74926fa78bcee15849ed234b01098128fba4d75530d574737d13c20a80cda66c`. The detector is not re-measured here
(no plate-box truth exists for set P). Run at 640, confidence 0.25; every box at 0.25 or above is read;
the crop is the box as detected, no padding. Leakage note: the detector's training photos came from the
same photo store as set P, so its boxes on set P may be better than on new photos; every reader reads the
same boxes, so the reader comparison is not biased by it. Crops below 8 px high are read but not sent
for transcription and are counted as "too small".

**Two-model reference (the only truth on set P).** Two independent transcription passes by hosted models
over the same shuffled contact sheets (12 tiles per sheet, shuffled with seed `20261104`; hosted model
on set P pictures allowed by the owner, 17 November). A box enters the reference only when both passes
say legible and give the same `text_norm`. A disagreement, an "illegible" from either pass, or a missing
line drops the box from every truth-based number and is counted. Not measurable by this design:
accuracy on the dropped boxes (probably the hard ones, so every truth-based rate is optimistic for every
reader) and errors both passes make the same way (the public check bounds this on clean plates only).
Agreement of readers is not accuracy and is reported only as agreement.

**Readers added (evidence rows).** `paddleocr-vl-1.5` (PaddleOCR-VL-1.5, 0.9B, Apache-2.0, prompt `OCR:`)
and `gemma-4-e4b` (Gemma 4 E4B instruct, Apache-2.0), both served by vLLM. Rules: temperature 0, 32 new
tokens at most, one image per request, token log-probabilities on (the lowest token probability is kept
as `token_min`; it is not comparable with the other readers' confidences and no tier is fitted on it).
Gemma prompt: read the vehicle registration plate in the image, answer with only its characters, A to Z
and 0 to 9, top line first, no spaces, `NONE` if no plate text can be read; thinking off.
PaddleOCR-VL: the output is split into lines, each normalised with the product's `text_norm`, lines
outside length 2 to 10 dropped, the longest remaining line wins (first on a tie). `NONE` or nothing left
is an empty reading. These two are evidence rows: scored like every reader, never eligible for the pick
(the product serves an ONNX model with a probability per character; a VLM has neither). Their reference
numbers are flagged as possibly favoured, since a hosted VLM is closer in kind to the reference than the
ONNX readers are.

**Registered measurements without truth (always reported, per part).** Detector counts (boxes per photo,
box confidence bands, crop height bands under 16, 16 to 31, 32 px and up); per reader the reading rate
and the share of readings in each confidence band; pairwise exact agreement of every pair of readers on
`text_norm` (Wilson 95%) and "today's reader, `cct-s-v2` and `cct-xs-v2` all agree"; burst consistency per
reader on part vote (over windows with exactly one box in at least 3 photos: the mean share of frames
equal to the window's most common reading, and the share of windows where all frames agree); tier
coverage per reader at the OpenALPR dev-half cut.

**Bars (set P half).**

1. **Reference check (precondition).** On the 200 public-check crops the reference keeps at least 160
   (80%) and its exact match against the human text is at least 0.97. If not, the set P reference is not
   used: set P is reported without truth, every set P half of a bar is "not shown on set P", the reader
   bar is missed by its own words and lane T1 is not run.
2. **Reader bar, set P half.** On part reader, on the reference's agreed boxes, a dedicated reader's exact
   match beats today's reader by at least 2 points, paired bootstrap 95% interval above 0 (10,000
   resamples by box, seed `20261104`), McNemar shown; together with the public half (cleared) and rule 5.
3. **Confident tier.** The cut fitted on the OpenALPR dev half, applied unchanged; part reader only (part
   vote holds repeated plates, so its boxes are not independent). Bar: Clopper-Pearson lower bound at
   least 0.99 and coverage at least 30%. The bound reaches 0.99 only with at least 368 confident readings
   and no error, so at 30% coverage the part needs at least 1,227 agreed boxes; with fewer, the tier is
   "not shown" whatever the reader does.
4. **Vote.** Part vote: groups are boxes with equal reference text, at least 3 per group; measured only
   with at least 30 groups, else "not measured". Gain of the confidence-weighted vote over the best single
   frame at least 2 points, paired interval above 0, by group, for the picked reader (today's reader if
   none is picked).
5. **Throughput.** Only if a dedicated reader clears rules 1 and 2: plates per second at batch 32 on the
   GPU (ONNX Runtime CUDA provider, 3 repetitions, quiet card) at least today's path's rate (the
   `/ocr/predict` route, same 200 public crops, same harness, 3 repetitions).
6. **Detector confidence** 0.25; a sensitivity row at 0.5 is reported and never used for a decision.
7. The evidence rows of the two added readers are never eligible for the pick.

**Decision rule for the reader.** Eligible: `cct-s-v2-global-model` and `cct-xs-v2-global-model`. An
eligible reader is adopted when it clears the public half (done for both), rules 1 and 2 and rule 5. If
both clear, the higher set P exact match is picked; if their paired interval includes 0, the higher
batch-32 rate. If neither clears, or rule 1 fails, today's reader stays and lane T1 is not run. Licence
rule: the code is MIT and the weights' training data are not stated, so an adopted reader is an opt-in
`text_recognizer` choice and today's reader stays the default until the owner clears the weights' terms. (Set P outcome, 6 December 2026: the rule 1 failure leaves the plate reader a choice with PP-OCR the default read and lane T1 unrun; the owner's decision that the plate reader ships installed by default, beside PP-OCR, is in the Decision paragraph above and does not rest on set P.)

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
than today's text path; neither was measured then (set P was parked), so the 21 November decision rested on the public half; the set P half of 6 December could not confirm it either (its reference check failed, section "Set P"). A caution for the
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
of 0.99 on the dev half is only reached with almost no coverage. The tier would be judged on set P, where it is not shown either (section "Set P").

### P3: the vote

Not measured: on set P (6 December) 11 and 16 groups held the same reference text, under the 30 groups of 3 or more photos with the same
settled plate text needed. The published multi-frame set is not requested (owner, 17 November). Until measured, the
vote stays off by default (lane PT2).

### P5: throughput

Not run: owed only if a dedicated reader clears the reader bar on set P too (batch 1 and 32, 3 repetitions,
quiet card).

### Set P

Parked by the owner on 21 November 2026 (no GPU window) and scored on 6 December 2026 (chapter 18, row R7P), by
the 21 November amendment. Counts, rates and intervals only; no picture, path or plate text of set P is here, and
the raw private outputs stay under `artifacts_local/research/R7/` (not tracked).

How it ran, with its deviations stated:

- Steps 1 to 3 (select, detect with the registered private detector, sheets) ran on 21 November: boxes in 266 of
  the 1,000 reader photos (285 boxes; 249 photos with exactly one) and in 192 of 707 vote photos (207 boxes); 492
  set P tiles and the 200 public-check crops on 58 sheets.
- Today's reader was PP-OCRv6 medium (detector and recogniser, ONNX Runtime, FP32) through a local copy of the
  pipeline feeding the product's dominant-text rule and plate profile, because the stack could not be used. Its
  check on the 444 OpenALPR plates: 339 exact (76.4%) against 338 (76.1%) through the stack on 20 November.
- Two transcription attempts, each two independent hosted-model passes over the shuffled sheets (attempt 1 Haiku,
  then attempt 2 Sonnet after rule 1 failed); both are reported in full and neither is chosen for its result. The
  owner's 17 November allowance covered this run only.
- The plate plan's 5 December change to bar 3 (the pair rule in place of the per-character cut) was not written
  here before scoring, so the pair-rule numbers below are reported as information, as the run reported them.

**Rule 1 (reference check): failed.** Attempt 1 kept 161 of 200 public crops (80.5%) and matched the human text
on 151 (93.8%); attempt 2 kept 170 (85.0%) and matched 162 (95.3%); the bar is 160 kept and 0.97 exact. The
reference agreed on 274 of 492 boxes in attempt 1 (20 disagreed, 198 illegible) and on 331 in attempt 2 (1 and
160).

**Truth-free numbers (registered, always reported; part reader, 285 boxes; Wilson 95%).** Reading rate: PP-OCR
77.9% (72.7 to 82.3), `cct-s-v2` 89.5% (85.4 to 92.5), `cct-xs-v2` 87.7% (83.4 to 91.0). Exact agreement:
`cct-s-v2` with PP-OCR 49.8% (44.1 to 55.6), `cct-xs-v2` with PP-OCR 50.5% (44.8 to 56.3), the two dedicated
readers 59.3% (53.5 to 64.8), all three 46.7% (41.0 to 52.5). Part vote (207 boxes): `cct-s-v2` with PP-OCR
44.0%, all three 40.6%.

**Exploratory, reference forced on (information only, not a decision).** Exact match on the agreed boxes:

| Attempt (agreed boxes) | PP-OCR | `cct-s-v2` | `cct-xs-v2` | `cct-s-v2` minus PP-OCR (95% CI, McNemar p) | `cct-xs-v2` minus PP-OCR |
|---|---|---|---|---|---|
| 1, Haiku (171) | 79.5% | 81.3% | 81.3% | +1.8 (-5.3 to +8.8), p 0.75 | +1.8 (-4.7 to +8.2), p 0.72 |
| 2, Sonnet (204) | 74.0% | 81.4% | 79.4% | +7.4 (+0.5 to +13.7), p 0.044 | +5.4 (-1.0 to +11.8), p 0.13 |

On the public half the gap was 14.2 points; on set P it is 7.4 (attempt 2) or none (attempt 1). The reference
drops the illegible and disagreed boxes, probably the hard ones, and its public-check exactness is under 0.97.
Agreement of a dedicated reader with PP-OCR, scored against the reference: `cct-s-v2` 188 of 197 (95.4%, 91.5
to 97.6) in attempt 1 and 216 of 220 (98.2%, 95.4 to 99.3) in attempt 2, covering 72% and 66% of the reference
boxes; `cct-xs-v2` 94.7% and 97.3%. The registered bar for agreement (G-2c) is on public data.

**Tier and vote.** The per-character tier is not shown (204 agreed boxes; 1,227 needed). The vote is not
measured: 11 and 16 groups of at least 3 photos with the same reference text, under the 30 needed.

**Throughput (rule 5).** Not run: it is owed only when rules 1 and 2 clear. Information only (GPU, ONNX Runtime
CUDA, a loaded host, not a quiet card): `cct-s-v2` 136 plates/s at batch 1 and 1,352 at batch 32; `cct-xs-v2` 148
and 2,856.

## Reproduce

Public half: `scripts/research/plates/read_plates.py openalpr <dataset_root> <out_dir> --readers todays,cct-s-v2-global-model,cct-xs-v2-global-model --stack http://localhost:4603`, then `evaluate.py openalpr <run_dir>`. Dataset: the public `openalpr_endtoend` set, fetched by `scripts/datasets/fetch_openalpr_endtoend.py`. Metrics and intervals are in `score.py` (tests: `tests/research_scripts/test_plates.py`). The reader that ships is wired through `OP_PLATE_TEXT_MAX_MODE` (`src/config/plate_text.py`) and documented in [OCR.md](../OCR.md).

Raw outputs: archived privately, outside the repository (set P and a hosted model's view of it are in the run).
