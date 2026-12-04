# Copy text (OCR) v2: research results

Status: run 3 to 4 December 2026 on `int/consolidate` at `17372061e` (the plan,
[copy_text_ocr_v2_plan.md](../design/copy_text_ocr_v2_plan.md)), harness on branch `lane/c9-ocr-research`.
Research only: no product code changed. Public data only (TextOCR validation photos, COCO-Text).

## Answer in five lines

- **Winning arm by the plan's rule: B**, PP-OCRv6 medium detector and medium recogniser, everything else as today.
  Kit lines found on T100: **0.539** (today 0.493 in the harness, 0.491 in the product). T400: 0.504 against 0.461,
  +0.044 with a 95 % interval of +0.032 to +0.057. It reaches **60 % of the 0.90 bar** and 58 % of what a perfect
  reader scores on this kit (0.935).
- No other single change clears the plan's margin (+0.02 and an interval above zero). The closest: detector side
  `resize_long` 1920 (+0.018), the line merge at k = 1.5 (+0.012), cap 512 (+0.006). Orientation and both threshold
  sets do not help.
- Stacking the near misses on B (size 1920, cap 512, merge k = 1.5) gives 0.561 on T100 and 0.542 on T400
  (+0.038 over B, interval +0.025 to +0.054). The plan judges changes one at a time, so this is reported as an
  observation, not as adopted. It costs 1.94 times today's latency.
- **0.90 is not reachable on this kit.** A perfect reader scores 0.935 on T100 at the kit's own join rule, 0.896 on
  T300, and 0.680 and 0.703 if it serves one line per word. 11.7 % (T100) and 14.2 % (T300) of the labelled lines
  say something the photo does not.
- Published state of the art is a word-level end-to-end F of 63.6 on the TextOCR validation set (UNITS, 2023,
  vendor-reported by the paper). No published method reaches 0.90 at word level on TextOCR, and none publishes a
  line-level number.

## Setup

| Item | Value |
|---|---|
| Code | `int/consolidate` at `17372061e`; harness `scripts/research/copy_text_ocr/` on `lane/c9-ocr-research` |
| GPU | RTX A6000 (card 2, driver 620.70.10), `CUDA_VISIBLE_DEVICES=2`; the live stack stayed up on the card; peak allocated at most 2.95 GB (arm B5); process memory in the timing arms at most 2.5 GB |
| Stack | `paddlepaddle-gpu==3.3.1` (cu130 index), `paddleocr==3.8.0`, `paddlex==3.8.0`, Python 3.12, FP32 Paddle inference; pins in `requirements.txt` and `requirements.lock.txt` |
| Models | official PaddleX weights fetched by PaddleX: `PP-OCRv6_small_det`/`_rec`, `PP-OCRv6_medium_det`/`_rec`, `PP-OCRv5_server_det`/`_rec`, `PP-LCNet_x1_0_textline_ori` |
| Host | shared; load average 20 to 45 during the accuracy runs, 20.7 at the timing run (exclusive host lock held, one stream) |
| GPU time | about 36 minutes of inference over 14 arms plus the stack arm, plus about 5 minutes for the timing pass (budget 2 hours) |
| Repeats | accuracy is deterministic; the timing pass is one pass over 100 photos per arm, no repeats |

Sets (all public):

| Set | Photos | Labelled lines | Truth |
|---|---|---|---|
| T100 | 100 | 1,344 | the kit's own text set (TextOCR validation, words of 3 or more characters) |
| T300 | 300 | 3,661 | 300 more TextOCR validation photos by the kit's picker (`pick_text_photos`, seed 0), disjoint from T100 |
| T400 | 400 | 5,005 | T100 and T300 together; the set the decision uses |
| C400 | 396 | 1,960 | COCO-Text, legible English words of 3 or more characters (4 of the 400 photos have none); lines built by the kit's `group_lines` |

Lines and words are scored by the kit's own `group_lines` and `found`
(`scripts/bench/_eval_rows_intake.py`, loaded by path): a served line must contain the whole text of the labelled
line and its box must cover at least half of the labelled line's box.

## Deviations from the plan (all small, all recorded)

1. **T300 candidate list.** The plan names the Open Images V7 train list (2.7 GB, over the 1 GB limit). The 2018
   train list `train-images-boxable-with-rotation.csv` (638 MB, same `License` and `OriginalLandingURL` columns) was
   streamed and filtered to the TextOCR validation ids instead (all 3,124 present); only the filtered rows were
   kept. Re-picking T100 from it gives the same 100 photos, so T300 follows the kit's own order. The 300 photos
   (about 90 MB) were fetched with a generic client name and a delay between requests.
2. **"max 1920" is `resize_long`.** In PaddleX `DetResizeForTest`, `limit_type = max` only shrinks, so "long side
   to 1920" is `resize_long` (installed `paddlex/inference/models/text_detection/processors.py`, `resize_image_type0`).
   Arms: `D1024`, `D1280` (`min`), `Dlong1920`, `Dlong2560` (`resize_long`, with the long-side cap set to the same value).
3. **The cap of 128** is applied inside the pipeline right after detection (highest detector scores kept, reading
   order restored), as the engine's `settle` does, so the dropped lines are never read. `overflow` counts them.
4. **COCO-Text file.** The file's own `info` says version 1.4; the dataset pin says v1.3.
5. **One extra arm, `Dstack`** (B, `resize_long` 1920, cap 512), added to see what stacking the near misses gives.
   It is not in the plan's table and is marked as an observation everywhere.
6. **VRAM and time are Paddle FP32 inference**, not the product's TensorRT (the product detector is FP16). They rank
   arms; they do not predict the product's numbers (plan step I-7 measures those).

## Calibration gate (before any arm counted)

Arm A on T100 in the harness: 662 / 1,344 = **0.493** lines found, 0.646 words. The product at w11: 0.491 and 0.648.
Difference +0.002 and -0.002, inside the plan's plus or minus 0.03. The gate passed, so the harness ranks arms and
also predicts the gate number within about 0.01 for these models.

## Results

Lines found (kit rule). In brackets: difference against A and its bootstrap 95 % interval (1,000 resamples over
photos, seed 0). Arms after `@B` are applied on B. Rows are rounded to three decimals.

| Arm | T100 lines | T300 lines | T400 lines | C400 lines |
|---|---|---|---|---|
| A | 0.493 | 0.449 | 0.461 | 0.521 |
| B | 0.539 (+0.046 [+0.024, +0.073]) | 0.492 (+0.043 [+0.030, +0.055]) | 0.504 (+0.044 [+0.032, +0.057]) | 0.578 (+0.057 [+0.040, +0.075]) |
| B-d | 0.517 (+0.025 [+0.006, +0.049]) | 0.481 (+0.032 [+0.020, +0.044]) | 0.491 (+0.030 [+0.021, +0.042]) | 0.559 (+0.038 [+0.023, +0.054]) |
| B-r | 0.510 (+0.018 [+0.008, +0.029]) | 0.457 (+0.008 [+0.001, +0.014]) | 0.471 (+0.011 [+0.005, +0.016]) | 0.537 (+0.016 [+0.007, +0.025]) |
| B5 | 0.440 (-0.052 [-0.080, -0.024]) | 0.391 (-0.058 [-0.076, -0.041]) | 0.404 (-0.056 [-0.071, -0.041]) | 0.470 (-0.051 [-0.069, -0.032]) |
| D1024@B | 0.543 (+0.051 [+0.029, +0.080]) | 0.505 (+0.057 [+0.043, +0.072]) | 0.515 (+0.055 [+0.043, +0.068]) | 0.592 (+0.071 [+0.053, +0.091]) |
| D1280@B | 0.541 (+0.048 [+0.025, +0.078]) | 0.510 (+0.061 [+0.046, +0.078]) | 0.518 (+0.058 [+0.045, +0.073]) | 0.584 (+0.063 [+0.045, +0.082]) |
| Dlong1920@B | 0.545 (+0.052 [+0.030, +0.081]) | 0.514 (+0.065 [+0.051, +0.080]) | 0.522 (+0.062 [+0.049, +0.076]) | 0.583 (+0.062 [+0.045, +0.080]) |
| Dlong2560@B | 0.543 (+0.051 [+0.027, +0.080]) | 0.507 (+0.058 [+0.043, +0.073]) | 0.516 (+0.056 [+0.043, +0.070]) | 0.579 (+0.058 [+0.039, +0.077]) |
| Dt-pipeline@B | 0.522 (+0.029 [+0.007, +0.058]) | 0.479 (+0.030 [+0.019, +0.042]) | 0.491 (+0.030 [+0.019, +0.042]) | 0.571 (+0.050 [+0.034, +0.067]) |
| Dt-lowbox@B | 0.541 (+0.048 [+0.026, +0.077]) | 0.495 (+0.047 [+0.033, +0.061]) | 0.508 (+0.047 [+0.036, +0.061]) | 0.578 (+0.057 [+0.040, +0.075]) |
| F@B | 0.539 (+0.046 [+0.024, +0.073]) | 0.500 (+0.051 [+0.037, +0.065]) | 0.510 (+0.050 [+0.038, +0.063]) | 0.578 (+0.057 [+0.040, +0.075]) |
| C@B | 0.523 (+0.031 [+0.001, +0.062]) | 0.490 (+0.041 [+0.027, +0.056]) | 0.499 (+0.038 [+0.026, +0.052]) | 0.574 (+0.054 [+0.036, +0.071]) |
| Dstack@B | 0.545 (+0.053 [+0.030, +0.083]) | 0.523 (+0.075 [+0.059, +0.091]) | 0.529 (+0.069 [+0.056, +0.084]) | 0.583 (+0.062 [+0.045, +0.080]) |


Words found (the kit's diagnostic share, same rule on single words):

| Arm | T100 words | T300 words | T400 words | C400 words |
|---|---|---|---|---|
| A | 0.646 | 0.630 | 0.634 | 0.659 |
| B | 0.685 (+0.039 [+0.020, +0.061]) | 0.684 (+0.054 [+0.031, +0.083]) | 0.684 (+0.050 [+0.031, +0.072]) | 0.725 (+0.066 [+0.049, +0.083]) |
| B-d | 0.672 (+0.026 [+0.011, +0.045]) | 0.674 (+0.044 [+0.022, +0.071]) | 0.673 (+0.039 [+0.023, +0.059]) | 0.698 (+0.039 [+0.024, +0.054]) |
| B-r | 0.658 (+0.012 [+0.004, +0.022]) | 0.636 (+0.006 [-0.001, +0.012]) | 0.642 (+0.007 [+0.002, +0.013]) | 0.678 (+0.018 [+0.010, +0.026]) |
| B5 | 0.604 (-0.042 [-0.070, -0.019]) | 0.589 (-0.041 [-0.067, -0.016]) | 0.593 (-0.042 [-0.063, -0.022]) | 0.626 (-0.033 [-0.062, -0.007]) |
| D1024@B | 0.694 (+0.048 [+0.028, +0.072]) | 0.685 (+0.055 [+0.026, +0.086]) | 0.687 (+0.053 [+0.031, +0.076]) | 0.730 (+0.071 [+0.052, +0.090]) |
| D1280@B | 0.689 (+0.043 [+0.022, +0.067]) | 0.687 (+0.057 [+0.027, +0.088]) | 0.687 (+0.053 [+0.031, +0.077]) | 0.728 (+0.069 [+0.052, +0.087]) |
| Dlong1920@B | 0.691 (+0.044 [+0.023, +0.070]) | 0.686 (+0.056 [+0.026, +0.087]) | 0.687 (+0.053 [+0.030, +0.077]) | 0.722 (+0.062 [+0.046, +0.080]) |
| Dlong2560@B | 0.686 (+0.040 [+0.019, +0.063]) | 0.681 (+0.051 [+0.029, +0.077]) | 0.682 (+0.048 [+0.030, +0.068]) | 0.722 (+0.063 [+0.044, +0.082]) |
| Dt-pipeline@B | 0.672 (+0.026 [+0.006, +0.047]) | 0.653 (+0.023 [+0.000, +0.047]) | 0.658 (+0.024 [+0.006, +0.042]) | 0.718 (+0.059 [+0.043, +0.076]) |
| Dt-lowbox@B | 0.691 (+0.045 [+0.026, +0.066]) | 0.692 (+0.062 [+0.038, +0.092]) | 0.692 (+0.058 [+0.039, +0.079]) | 0.727 (+0.067 [+0.051, +0.084]) |
| F@B | 0.686 (+0.040 [+0.021, +0.061]) | 0.710 (+0.080 [+0.044, +0.121]) | 0.704 (+0.070 [+0.044, +0.103]) | 0.725 (+0.066 [+0.049, +0.083]) |
| C@B | 0.694 (+0.048 [+0.002, +0.106]) | 0.687 (+0.057 [+0.030, +0.089]) | 0.689 (+0.055 [+0.030, +0.082]) | 0.721 (+0.062 [+0.045, +0.081]) |
| Dstack@B | 0.692 (+0.045 [+0.024, +0.070]) | 0.721 (+0.091 [+0.055, +0.135]) | 0.714 (+0.080 [+0.053, +0.112]) | 0.722 (+0.062 [+0.046, +0.080]) |

The decision uses T400 lines. C400 is the guard against overfitting to TextOCR; the full per-set intervals for every
arm, including the merge arms, are in the appendix.

## Decision, by the plan's rule (5.9)

An arm is better than another when its T400 line share is at least +0.02 higher, the bootstrap lower bound is above
zero, the C400 word share does not fall by more than 0.01, and the over-merge rate stays within the base's + 0.02.
Each change is judged on top of the ones adopted before it, in the order models, size, thresholds, cap,
orientation, merge. Differences are against the base named in the table.

| Step | Arm | Base | T400 lines vs base [95% CI] | C400 words vs base | over-merge T400 (base) | Rule 1 |
|---|---|---|---|---|---|---|
| 1 models | B | A | +0.044 [+0.032, +0.057] | +0.066 | 0.0001 (0.0000) | better |
| 1 models | B-d | A | +0.030 [+0.021, +0.042] | +0.039 | 0.0003 (0.0000) | better |
| 1 models | B-r | A | +0.011 [+0.005, +0.016] | +0.018 | 0.0000 (0.0000) | no |
| 1 models | B5 | A | -0.056 [-0.071, -0.041] | -0.033 | 0.0001 (0.0000) | no |
| 2 detector size | D1024@B | B | +0.011 [+0.004, +0.018] | +0.005 | 0.0001 (0.0001) | no |
| 2 detector size | D1280@B | B | +0.014 [+0.006, +0.022] | +0.003 | 0.0001 (0.0001) | no |
| 2 detector size | Dlong1920@B | B | +0.018 [+0.009, +0.026] | -0.003 | 0.0001 (0.0001) | no |
| 2 detector size | Dlong2560@B | B | +0.012 [+0.002, +0.021] | -0.003 | 0.0001 (0.0001) | no |
| 3 thresholds | Dt-pipeline@B | B | -0.014 [-0.020, -0.008] | -0.007 | 0.0002 (0.0001) | no |
| 3 thresholds | Dt-lowbox@B | B | +0.003 [+0.002, +0.006] | +0.002 | 0.0003 (0.0001) | no |
| 4 line cap | F@B | B | +0.006 [+0.000, +0.016] | +0.000 | 0.0001 (0.0001) | no |
| 5 orientation | C@B | B | -0.005 [-0.011, +0.001] | -0.004 | 0.0001 (0.0001) | no |
| 6 line merge | B+E0.5 | B | +0.005 [+0.003, +0.007] | +0.001 | 0.0004 (0.0001) | no |
| 6 line merge | B+E1.0 | B | +0.009 [+0.005, +0.013] | +0.001 | 0.0009 (0.0001) | no |
| 6 line merge | B+E1.5 | B | +0.012 [+0.007, +0.017] | +0.002 | 0.0013 (0.0001) | no |
| observation: stack | Dstack@B | B | +0.025 [+0.013, +0.039] | -0.003 | 0.0001 (0.0001) | better |
| observation: stack | Dstack@B+E1.5 | B | +0.038 [+0.025, +0.054] | -0.001 | 0.0007 (0.0001) | better |

Reading the table:

- **Adopted: B (PP-OCRv6 medium detector and recogniser).** Both halves help (B-d +0.030, B-r +0.011), the
  detector more than the recogniser. B-d, the cheaper pair, is within 0.014 of B (interval +0.007 to +0.020 for B
  over B-d), so it is the fallback if the recogniser's cost matters; it was not timed. PP-OCRv5 server (B5) is worse
  by 0.056 and peaked at 2.95 GB allocated in Paddle. It also needs a different dictionary, so it is dropped.
- **Size.** Nothing clears +0.02. `resize_long` 1920 is closest (+0.018, interval +0.009 to +0.026) and costs 1.46
  times B's latency. 2560 is no better than 1280 and costs more VRAM. Not adopted.
- **Thresholds.** The two published sets do not help: pipeline defaults 0.3 / 0.6 / 1.5 lose 0.014 lines and 0.026
  words, 0.2 / 0.3 / 1.4 gains 0.003. Not adopted. Today's 0.2 / 0.45 / 1.4 stays.
- **Cap.** 512 instead of 128 removes the overflow (271 lines dropped on T400 at B) but moves lines only by +0.006
  (interval +0.000 to +0.016). On T300 it lifts words from 0.684 to 0.710. Not adopted by the lines rule; it is the
  one change that helps search recall on dense photos.
- **Orientation.** The text-line orientation model does not help (-0.005, interval -0.011 to +0.001) and adds 12 %
  to the latency. Arm C is not built; plan step I-6 is dropped.
- **Merge.** Alone on B it adds +0.005, +0.009 and +0.012 at k = 0.5, 1.0 and 1.5 (all intervals above zero). It is
  below the margin, so it is not adopted on its own. The detector already serves boxes of line size: 15 to 19
  served lines per photo against about 13 labelled lines.
- **Stack (observation, outside the rule).** B with `resize_long` 1920 and cap 512 is +0.025 over B (interval
  +0.013 to +0.039); with the merge at k = 1.5 it is +0.038 (interval +0.025 to +0.054), C400 words -0.001, over-merge
  0.0007. T100 0.561, T400 0.542. Mean latency 1.94 times A and 1.47 times B, process memory +1.1 GB over A. A
  coordinator who wants the stack takes it as a bundle after the owner's answer in plan section 7; each piece alone
  fails the margin, so the plan's rule does not adopt it.
- **Cost guard (plan 5.9 rule 3).** B costs 1.31 times A's research latency (limit 2 times) and 1.18 GB more process
  memory (limit 1.5 GB), so it is within the guard. The stack is at 1.94 times and +1.13 GB, also within, with
  little room.

Plan section 6 is updated by this result: I-1 and I-2 (medium pins and exporters) stay; I-3 keeps the 1920
profile (nothing wants a larger side); I-4 changes no value; I-5 (merge) and I-6 (orientation) are not needed by
the rule; I-5 becomes a coordinator choice if the stack is taken.

## Over-merge check for arm E

Measure (plan 5.4): the share of served lines that contain two whole labelled lines which do not share a row along
the served line's own direction (the normal of its polygon, so rotated text is judged along its own axis). Test: a
served line passes the kit's `found` for both labelled lines.

| Arm | k | over-merge T400 | served lines per photo T400 |
|---|---|---|---|
| A (no merge) | none | 0.0000 | 15.1 |
| A | 0.5 / 1.0 / 1.5 | 0.0003 / 0.0007 / 0.0007 | 14.5 / 14.1 / 13.7 |
| B (no merge) | none | 0.0001 | 17.4 |
| B | 0.5 / 1.0 / 1.5 | 0.0004 / 0.0009 / 0.0013 | 16.8 / 16.2 / 15.7 |

Every merge arm stays within A + 0.02 by a wide margin (largest 0.0013); the per-arm values are in the merge table
below. Validity check on B, T100: the measure rises as the merge gets looser (k = 1.5: 0.0024; 3: 0.0045; 6:
0.0054; 12: 0.0102 against 0.0000 without merge), so it responds to over-merging. Its limit: the labels have
axis-aligned boxes only and few labelled lines per photo share a served line, so it sees gross gluing (two rows or
two columns in one served line) and little else. It does not see a merge that glues two things the label also
groups, and it does not see a merged line that is too long to copy cleanly. The merge's one visible effect is
fewer served lines (15.7 against 17.4 per photo at k = 1.5).

The merge table (every arm, three k values):


| Arm | k | T100 lines | T100 words | T400 lines | T400 lines vs same arm without merge [95% CI] | C400 words | over-merge T400 | served lines per photo T400 |
|---|---|---|---|---|---|---|---|---|
| A | none | 0.493 | 0.646 | 0.461 | | 0.659 | 0.0000 | 15.1 |
| A | 0.5 | 0.501 | 0.647 | 0.464 | +0.004 [+0.001, +0.006] | 0.659 | 0.0003 | 14.5 |
| A | 1.0 | 0.507 | 0.649 | 0.467 | +0.007 [+0.004, +0.011] | 0.660 | 0.0007 | 14.1 |
| A | 1.5 | 0.508 | 0.650 | 0.469 | +0.009 [+0.005, +0.013] | 0.661 | 0.0007 | 13.7 |
| B | none | 0.539 | 0.685 | 0.504 | | 0.725 | 0.0001 | 17.4 |
| B | 0.5 | 0.545 | 0.685 | 0.509 | +0.005 [+0.003, +0.007] | 0.726 | 0.0004 | 16.8 |
| B | 1.0 | 0.552 | 0.688 | 0.513 | +0.009 [+0.005, +0.013] | 0.726 | 0.0009 | 16.2 |
| B | 1.5 | 0.554 | 0.689 | 0.516 | +0.012 [+0.007, +0.017] | 0.727 | 0.0013 | 15.7 |
| B-d | none | 0.517 | 0.672 | 0.491 | | 0.698 | 0.0003 | 17.5 |
| B-d | 0.5 | 0.524 | 0.673 | 0.495 | +0.004 [+0.002, +0.007] | 0.699 | 0.0006 | 16.8 |
| B-d | 1.0 | 0.531 | 0.676 | 0.499 | +0.008 [+0.005, +0.012] | 0.699 | 0.0008 | 16.2 |
| B-d | 1.5 | 0.533 | 0.677 | 0.501 | +0.011 [+0.006, +0.015] | 0.700 | 0.0013 | 15.7 |
| B-r | none | 0.510 | 0.658 | 0.471 | | 0.678 | 0.0000 | 15.1 |
| B-r | 0.5 | 0.518 | 0.660 | 0.475 | +0.004 [+0.001, +0.007] | 0.678 | 0.0003 | 14.5 |
| B-r | 1.0 | 0.525 | 0.661 | 0.478 | +0.007 [+0.004, +0.011] | 0.678 | 0.0009 | 14.1 |
| B-r | 1.5 | 0.526 | 0.663 | 0.480 | +0.009 [+0.005, +0.014] | 0.679 | 0.0009 | 13.7 |
| B5 | none | 0.440 | 0.604 | 0.404 | | 0.626 | 0.0001 | 17.9 |
| B5 | 0.5 | 0.455 | 0.605 | 0.424 | +0.020 [+0.015, +0.026] | 0.630 | 0.0002 | 16.1 |
| B5 | 1.0 | 0.464 | 0.606 | 0.430 | +0.026 [+0.019, +0.033] | 0.630 | 0.0005 | 15.5 |
| B5 | 1.5 | 0.467 | 0.608 | 0.433 | +0.029 [+0.022, +0.036] | 0.631 | 0.0008 | 15.1 |
| C@B | none | 0.523 | 0.694 | 0.499 | | 0.721 | 0.0001 | 17.4 |
| C@B | 0.5 | 0.530 | 0.694 | 0.503 | +0.005 [+0.003, +0.007] | 0.723 | 0.0004 | 16.7 |
| C@B | 1.0 | 0.536 | 0.697 | 0.508 | +0.009 [+0.005, +0.013] | 0.723 | 0.0009 | 16.2 |
| C@B | 1.5 | 0.539 | 0.697 | 0.511 | +0.012 [+0.007, +0.018] | 0.723 | 0.0013 | 15.7 |
| D1024@B | none | 0.543 | 0.694 | 0.515 | | 0.730 | 0.0001 | 18.2 |
| D1024@B | 0.5 | 0.553 | 0.694 | 0.521 | +0.005 [+0.002, +0.009] | 0.731 | 0.0003 | 17.5 |
| D1024@B | 1.0 | 0.561 | 0.697 | 0.525 | +0.010 [+0.005, +0.015] | 0.732 | 0.0006 | 17.0 |
| D1024@B | 1.5 | 0.562 | 0.698 | 0.527 | +0.012 [+0.006, +0.018] | 0.732 | 0.0011 | 16.5 |
| D1280@B | none | 0.541 | 0.689 | 0.518 | | 0.728 | 0.0001 | 18.7 |
| D1280@B | 0.5 | 0.549 | 0.689 | 0.524 | +0.006 [+0.003, +0.009] | 0.730 | 0.0001 | 18.0 |
| D1280@B | 1.0 | 0.555 | 0.692 | 0.528 | +0.010 [+0.006, +0.014] | 0.730 | 0.0003 | 17.5 |
| D1280@B | 1.5 | 0.557 | 0.694 | 0.530 | +0.012 [+0.007, +0.017] | 0.730 | 0.0006 | 17.1 |
| Dlong1920@B | none | 0.545 | 0.691 | 0.522 | | 0.722 | 0.0001 | 18.7 |
| Dlong1920@B | 0.5 | 0.553 | 0.691 | 0.528 | +0.006 [+0.004, +0.009] | 0.723 | 0.0003 | 18.1 |
| Dlong1920@B | 1.0 | 0.559 | 0.693 | 0.531 | +0.009 [+0.006, +0.014] | 0.723 | 0.0004 | 17.7 |
| Dlong1920@B | 1.5 | 0.560 | 0.695 | 0.534 | +0.012 [+0.007, +0.017] | 0.724 | 0.0007 | 17.3 |
| Dlong2560@B | none | 0.543 | 0.686 | 0.516 | | 0.722 | 0.0001 | 19.1 |
| Dlong2560@B | 0.5 | 0.551 | 0.687 | 0.523 | +0.007 [+0.004, +0.010] | 0.723 | 0.0001 | 18.4 |
| Dlong2560@B | 1.0 | 0.555 | 0.689 | 0.526 | +0.010 [+0.006, +0.014] | 0.724 | 0.0003 | 18.0 |
| Dlong2560@B | 1.5 | 0.558 | 0.690 | 0.529 | +0.013 [+0.008, +0.018] | 0.724 | 0.0006 | 17.6 |
| Dt-pipeline@B | none | 0.522 | 0.672 | 0.491 | | 0.718 | 0.0002 | 16.1 |
| Dt-pipeline@B | 0.5 | 0.527 | 0.672 | 0.494 | +0.003 [+0.002, +0.005] | 0.719 | 0.0005 | 15.5 |
| Dt-pipeline@B | 1.0 | 0.535 | 0.676 | 0.499 | +0.009 [+0.005, +0.013] | 0.720 | 0.0010 | 14.9 |
| Dt-pipeline@B | 1.5 | 0.536 | 0.676 | 0.501 | +0.010 [+0.006, +0.015] | 0.720 | 0.0014 | 14.4 |
| Dt-lowbox@B | none | 0.541 | 0.691 | 0.508 | | 0.727 | 0.0003 | 18.8 |
| Dt-lowbox@B | 0.5 | 0.548 | 0.691 | 0.512 | +0.005 [+0.003, +0.008] | 0.728 | 0.0006 | 18.0 |
| Dt-lowbox@B | 1.0 | 0.554 | 0.694 | 0.517 | +0.009 [+0.005, +0.014] | 0.728 | 0.0010 | 17.4 |
| Dt-lowbox@B | 1.5 | 0.557 | 0.695 | 0.519 | +0.012 [+0.007, +0.017] | 0.728 | 0.0013 | 16.9 |
| F@B | none | 0.539 | 0.686 | 0.510 | | 0.725 | 0.0001 | 18.1 |
| F@B | 0.5 | 0.545 | 0.687 | 0.515 | +0.005 [+0.003, +0.008] | 0.726 | 0.0004 | 17.2 |
| F@B | 1.0 | 0.552 | 0.690 | 0.519 | +0.009 [+0.006, +0.014] | 0.726 | 0.0011 | 16.6 |
| F@B | 1.5 | 0.554 | 0.690 | 0.522 | +0.012 [+0.007, +0.018] | 0.727 | 0.0019 | 16.0 |
| Dstack@B | none | 0.545 | 0.692 | 0.529 | | 0.722 | 0.0001 | 19.7 |
| Dstack@B | 0.5 | 0.554 | 0.692 | 0.536 | +0.007 [+0.004, +0.010] | 0.723 | 0.0003 | 18.8 |
| Dstack@B | 1.0 | 0.560 | 0.694 | 0.540 | +0.011 [+0.007, +0.015] | 0.723 | 0.0004 | 18.3 |
| Dstack@B | 1.5 | 0.561 | 0.696 | 0.542 | +0.013 [+0.008, +0.019] | 0.724 | 0.0007 | 17.8 |


## Latency and VRAM

T100, one stream at batch 1, 10 warm-up photos, exclusive host lock, Paddle FP32 on one A6000. Stage times are the detector, the orientation model and the recogniser; the rest of the mean is the pipeline's own crop and sort work. Time per 100,000 photos is the single-stream research estimate (mean wall time times 100,000); use it to rank arms only.

| Arm | p50 s | p95 s | mean s | det s | orientation s | rec s | 100,000 photos, h (one stream) | mean vs A | peak VRAM allocated MB | reserved MB | process MB (nvidia-smi) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 0.095 | 0.405 | 0.138 | 0.039 | 0.000 | 0.093 | 3.8 | 1.00x | 363 | 946 | 1296 |
| B | 0.133 | 0.507 | 0.181 | 0.055 | 0.000 | 0.120 | 5.0 | 1.31x | 799 | 2071 | 2476 |
| Dlong1920@B | 0.214 | 0.593 | 0.265 | 0.129 | 0.000 | 0.130 | 7.4 | 1.92x | 1035 | 2022 | 2424 |
| C@B | 0.143 | 0.561 | 0.202 | 0.054 | 0.026 | 0.116 | 5.6 | 1.47x | 932 | 2145 | 2500 |
| Dstack@B | 0.213 | 0.636 | 0.267 | 0.131 | 0.000 | 0.131 | 7.4 | 1.94x | 1035 | 2022 | 2424 |

Only the arms that matter for the decision were timed (A, B, the closest size arm, orientation, the stack). The merge is CPU-only.

## Measurement fairness: what a perfect reader scores on this kit

Method: `scripts/research/copy_text_ocr/kit_ceiling.py`. The perfect reader reads every TextOCR word exactly,
short ones included, skips only illegible words (`.`) and serves lines joined at a gap of g word heights
(g = 1.0 is exactly the kit's own join rule). It uses no product output.

| Perfect reader, join gap g | T100 lines found | T300 lines found | T400 |
|---|---|---|---|
| 0 (one served line per word) | 914 / 1,344 = 0.680 | 2,573 / 3,661 = 0.703 | 0.697 |
| 0.3 | 0.839 | 0.831 | 0.833 |
| 0.5 | 0.881 | 0.855 | 0.862 |
| 0.75 | 0.911 | 0.875 | 0.884 |
| 1.0 (the kit's own rule) | 1,256 / 1,344 = **0.935** | 3,279 / 3,661 = **0.896** | 0.906 |

**Label mismatch.** A labelled line has a mismatch when a word the set maker dropped (under 3 characters, or
illegible) sits inside its span, so the label says something the photo does not and no exact reader can contain it.
T100: 157 of 1,344 lines = **11.7 %** (69 of them by an illegible word). T300: 519 of 3,661 = **14.2 %** (196 by an
illegible word). T400: 676 of 5,005 = 13.5 %.

A perfect reader clears 0.90 only on T100, and only if it joins words exactly as the kit does (0.935; 0.911 at a gap
of 0.75). On T300 it never does (0.896 at best). The T100 numbers repeat the plan's section 4 to the digit.

Where the product's lines are lost (B, T400, kit rule, `miss_breakdown.py`): 50.4 % found; 8.1 % missed although
every word of the line was found as a single word (a split or glue problem, what the merge addresses); 13.4 %
missed with some words found; 28.2 % missed with no word found (the detector or the recogniser). For A the same
four shares are 46.1 %, 7.1 %, 12.9 % and 33.9 %. The medium models mainly move lines out of the last group.

## Owner-facing numbers (the plan's section 7)

| | Value |
|---|---|
| Published, TextOCR test, end-to-end word F (vendor-reported by the papers) | 30.5 (ABCNet) to 50.8 (Mask TextSpotter v3 fine-tuned on TextOCR) |
| Published best, TextOCR validation (UNITS, fine-tuned on TextOCR) | detection recall 67.1, end-to-end 63.6 |
| Ours today, kit words (recall, looser match), T100 | 0.646 harness (0.648 product, w8) |
| Ours today, kit lines, T100 | 0.493 harness (0.491 product, w11) |
| **Ours, best by the plan's rule (B), kit lines, T100** | **0.539** (words 0.685) |
| Ours, best observed (stack with merge, outside the rule), T100 | 0.561 (words 0.696) |
| **A perfect reader on the same kit, T100** | **0.935** at the kit's own join rule; 0.680 if it serves words |
| The bar | 0.90 lines |

The published numbers are end-to-end F on all words including short ones and count false positives, and the
validation figure is for a spotter trained on TextOCR; our word share counts recall only and drops 1-2 character
words, so they sit in the same range but are not comparable. The best result reaches 60 % of the bar (62 % for the
stack) and 58 % of the perfect-reader score (60 % for the stack). Even a perfect reader leaves the bar out of reach
on this kit, so the decision in the plan's section 7 stands as it was: it is the owner's.

## Limits of this run

- Paddle FP32 inference on the shared host. The product runs a TensorRT detector in FP16 and a TensorRT
  recogniser; accuracy matched within 0.002 at A, but VRAM and time do not transfer. The product time per 100,000
  photos is not computed: no measured time of the frame engine's OCR branch for arm A exists in the repo docs
  (`docs/PERFORMANCE.md` has only the old Python route), so the plan's second estimate (product A time times the
  ratio) waits for step I-7. The ratios to use are in the timing table (B 1.31 times A).
- One timing pass per arm on T100 (100 photos, 10 warm-up, batch 1, one stream). The p95 is dominated by the dense
  photos; the host stayed loaded (load average 20).
- The merge costs CPU only: under 7 ms per photo including scoring, in unoptimised Python.
- The label problems in the fairness section apply to every number in this file. They were not changed.
- 4 of 400 COCO-Text photos have no scored words and are out of C400.

## Reproduce

```bash
python3.12 -m venv .claude/tmp/venv-ocr-research
.claude/tmp/venv-ocr-research/bin/python -m pip install paddlepaddle-gpu==3.3.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu130/
.claude/tmp/venv-ocr-research/bin/python -m pip install -r scripts/research/copy_text_ocr/requirements.txt
python3 -I scripts/research/copy_text_ocr/sets.py --textocr <TextOCR_0.1_val.json> --oi-images-csv <filtered train list> \
    --coco-text <ocr_text dir> --t100 <kit text set dir> --out <sets dir>
CUDA_VISIBLE_DEVICES=2 .claude/tmp/venv-ocr-research/bin/python -I scripts/research/copy_text_ocr/run_arm.py \
    --arm A --sets <sets dir> --out scripts/research/copy_text_ocr/results          # then B, B-d, B-r, B5
CUDA_VISIBLE_DEVICES=2 ... run_arm.py --arm D1280 --base B --label D1280@B ...      # arms on top of B
.venv/bin/python scripts/research/copy_text_ocr/merge_eval.py --results scripts/research/copy_text_ocr/results --sets <sets dir>
CUDA_VISIBLE_DEVICES=2 ... time_arms.py --arms A,B,Dlong1920@B,C@B,Dstack@B --sets <sets dir> --out scripts/research/copy_text_ocr/results
python3 -I scripts/research/copy_text_ocr/summarise.py --results scripts/research/copy_text_ocr/results --base A --intervals
python3 -I scripts/research/copy_text_ocr/kit_ceiling.py --textocr <val.json> --set T100=<sets>/T100 --set T300=<sets>/T300
python3 -I scripts/research/copy_text_ocr/miss_breakdown.py --results scripts/research/copy_text_ocr/results --sets <sets dir> A B
```

The committed `results/` hold, per arm and set, the kit totals and per-photo counts (`<arm>_<set>.json`), the raw
rows per photo (`raw/<arm>/<set>.jsonl.gz`: text, pixel polygon, scores), `timing.json` and `ceiling.json`. The
merge arms (`<arm>+E<k>_<set>.json`) are regenerated by `merge_eval.py` from the raw rows (identical to the numbers
here; checked on all 126 merge result files). Photos and annotations stay in the public datasets and are not
committed.

## Sources

- PaddleOCR 3.x OCR pipeline, model table and parameters: https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/OCR.html (vendor-reported model scores; the PP-OCRv6 and v5 figures are on different sets and the page says they are not comparable).
- PP-OCRv6: https://www.paddleocr.ai/main/en/version3.x/algorithm/PP-OCRv6/PP-OCRv6.html ; https://huggingface.co/blog/PaddlePaddle/pp-ocrv6 ; arXiv 2606.13108.
- PaddleX OCR pipeline defaults: https://raw.githubusercontent.com/PaddlePaddle/PaddleX/develop/paddlex/configs/pipelines/OCR.yaml
- Installed sources read (version 3.8.0): `paddleocr/_pipelines/ocr.py` (`PaddleOCR.__init__`, parameter names), `paddlex/inference/pipelines/ocr/pipeline.py` (stage order, what the pipeline drops), `paddlex/inference/models/text_detection/processors.py` (`DetResizeForTest` limit types).
- PaddlePaddle GPU install: https://www.paddlepaddle.org.cn/documentation/docs/en/install/pip/linux-pip_en.html
- TextOCR: https://textvqa.org/textocr/ ; Singh et al., CVPR 2021, https://openaccess.thecvf.com/content/CVPR2021/papers/Singh_TextOCR_Towards_Large-Scale_End-to-End_Reasoning_for_Arbitrary-Shaped_Scene_Text_CVPR_2021_paper.pdf (Table 4: 30.5 to 50.8 F on the test set; annotations CC BY 4.0).
- UNITS: Kil et al., CVPR 2023, https://arxiv.org/html/2304.03435 (Table A6: TextOCR validation, detection recall 67.1, end-to-end 63.6).
- Open Images (images CC BY 2.0, annotations CC BY 4.0): https://storage.googleapis.com/openimages/web/download_v7.html ; the 2018 train list `https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv`.
- COCO-Text (annotations CC BY 4.0; MS-COCO photos under per-photo Flickr licences): http://vision.cornell.edu/se3/coco-text/ ; dataset pin `ocr_text`.
- Plan and kit code: `docs/design/copy_text_ocr_v2_plan.md`; `scripts/bench/_eval_rows_intake.py` (`group_lines`, `found`).

## Appendix: full output of `summarise.py --base A --intervals`

Every arm, every merge variant (`+E<k>`), per-set intervals against A for lines and words, and the timing table.
The rule-1 column there compares with A; the decision table above compares with the right base.

Base for the differences: A

| Arm | T100 lines | T100 words | T300 lines | T300 words | T400 lines | T400 diff vs base [95% CI] | C400 lines | C400 words | over-merge T400 | served/photo T400 | overflow T400 | rule 1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 0.493 | 0.646 | 0.449 | 0.630 | 0.461 | +0.000 [+0.000, +0.000] | 0.521 | 0.659 | 0.000 | 15.1 | 157 | no |
| A+E0.5 | 0.501 | 0.647 | 0.451 | 0.631 | 0.464 | +0.004 [+0.001, +0.006] | 0.526 | 0.659 | 0.000 | 14.5 | 157 | no |
| A+E1.0 | 0.507 | 0.649 | 0.453 | 0.632 | 0.467 | +0.007 [+0.004, +0.011] | 0.529 | 0.660 | 0.001 | 14.1 | 157 | no |
| A+E1.5 | 0.508 | 0.650 | 0.455 | 0.633 | 0.469 | +0.009 [+0.005, +0.013] | 0.530 | 0.661 | 0.001 | 13.7 | 157 | no |
| B | 0.539 | 0.685 | 0.492 | 0.684 | 0.504 | +0.044 [+0.032, +0.057] | 0.578 | 0.725 | 0.000 | 17.4 | 271 | better |
| B+E0.5 | 0.545 | 0.685 | 0.495 | 0.685 | 0.509 | +0.048 [+0.036, +0.062] | 0.584 | 0.726 | 0.000 | 16.8 | 271 | better |
| B+E1.0 | 0.552 | 0.688 | 0.499 | 0.685 | 0.513 | +0.053 [+0.039, +0.068] | 0.587 | 0.726 | 0.001 | 16.2 | 271 | better |
| B+E1.5 | 0.554 | 0.689 | 0.502 | 0.686 | 0.516 | +0.055 [+0.042, +0.071] | 0.587 | 0.727 | 0.001 | 15.7 | 271 | better |
| B-d | 0.517 | 0.672 | 0.481 | 0.674 | 0.491 | +0.030 [+0.021, +0.042] | 0.559 | 0.698 | 0.000 | 17.5 | 271 | better |
| B-d+E0.5 | 0.524 | 0.673 | 0.485 | 0.675 | 0.495 | +0.035 [+0.024, +0.046] | 0.563 | 0.699 | 0.001 | 16.8 | 271 | better |
| B-d+E1.0 | 0.531 | 0.676 | 0.487 | 0.676 | 0.499 | +0.038 [+0.028, +0.051] | 0.566 | 0.699 | 0.001 | 16.2 | 271 | better |
| B-d+E1.5 | 0.533 | 0.677 | 0.490 | 0.677 | 0.501 | +0.041 [+0.030, +0.054] | 0.566 | 0.700 | 0.001 | 15.7 | 271 | better |
| B-r | 0.510 | 0.658 | 0.457 | 0.636 | 0.471 | +0.011 [+0.005, +0.016] | 0.537 | 0.678 | 0.000 | 15.1 | 157 | no |
| B-r+E0.5 | 0.518 | 0.660 | 0.459 | 0.637 | 0.475 | +0.014 [+0.007, +0.021] | 0.542 | 0.678 | 0.000 | 14.5 | 157 | no |
| B-r+E1.0 | 0.525 | 0.661 | 0.461 | 0.637 | 0.478 | +0.018 [+0.010, +0.025] | 0.545 | 0.678 | 0.001 | 14.1 | 157 | no |
| B-r+E1.5 | 0.526 | 0.663 | 0.464 | 0.639 | 0.480 | +0.020 [+0.012, +0.028] | 0.546 | 0.679 | 0.001 | 13.7 | 157 | no |
| B5 | 0.440 | 0.604 | 0.391 | 0.589 | 0.404 | -0.056 [-0.071, -0.041] | 0.470 | 0.626 | 0.000 | 17.9 | 203 | no |
| B5+E0.5 | 0.455 | 0.605 | 0.413 | 0.591 | 0.424 | -0.037 [-0.050, -0.022] | 0.491 | 0.630 | 0.000 | 16.1 | 203 | no |
| B5+E1.0 | 0.464 | 0.606 | 0.417 | 0.592 | 0.430 | -0.031 [-0.045, -0.016] | 0.495 | 0.630 | 0.000 | 15.5 | 203 | no |
| B5+E1.5 | 0.467 | 0.608 | 0.421 | 0.593 | 0.433 | -0.027 [-0.042, -0.013] | 0.498 | 0.631 | 0.001 | 15.1 | 203 | no |
| C@B | 0.523 | 0.694 | 0.490 | 0.687 | 0.499 | +0.038 [+0.026, +0.052] | 0.574 | 0.721 | 0.000 | 17.4 | 271 | better |
| C@B+E0.5 | 0.530 | 0.694 | 0.494 | 0.688 | 0.503 | +0.043 [+0.030, +0.058] | 0.580 | 0.723 | 0.000 | 16.7 | 271 | better |
| C@B+E1.0 | 0.536 | 0.697 | 0.497 | 0.689 | 0.508 | +0.047 [+0.034, +0.064] | 0.583 | 0.723 | 0.001 | 16.2 | 271 | better |
| C@B+E1.5 | 0.539 | 0.697 | 0.501 | 0.691 | 0.511 | +0.051 [+0.037, +0.067] | 0.584 | 0.723 | 0.001 | 15.7 | 271 | better |
| D1024@B | 0.543 | 0.694 | 0.505 | 0.685 | 0.515 | +0.055 [+0.043, +0.068] | 0.592 | 0.730 | 0.000 | 18.2 | 386 | better |
| D1024@B+E0.5 | 0.553 | 0.694 | 0.509 | 0.686 | 0.521 | +0.060 [+0.048, +0.075] | 0.597 | 0.731 | 0.000 | 17.5 | 386 | better |
| D1024@B+E1.0 | 0.561 | 0.697 | 0.512 | 0.686 | 0.525 | +0.065 [+0.051, +0.080] | 0.601 | 0.732 | 0.001 | 17.0 | 386 | better |
| D1024@B+E1.5 | 0.562 | 0.698 | 0.514 | 0.687 | 0.527 | +0.067 [+0.053, +0.083] | 0.601 | 0.732 | 0.001 | 16.5 | 386 | better |
| D1280@B | 0.541 | 0.689 | 0.510 | 0.687 | 0.518 | +0.058 [+0.045, +0.073] | 0.584 | 0.728 | 0.000 | 18.7 | 436 | better |
| D1280@B+E0.5 | 0.549 | 0.689 | 0.515 | 0.688 | 0.524 | +0.064 [+0.050, +0.079] | 0.590 | 0.730 | 0.000 | 18.0 | 436 | better |
| D1280@B+E1.0 | 0.555 | 0.692 | 0.518 | 0.689 | 0.528 | +0.068 [+0.053, +0.084] | 0.594 | 0.730 | 0.000 | 17.5 | 436 | better |
| D1280@B+E1.5 | 0.557 | 0.694 | 0.520 | 0.689 | 0.530 | +0.070 [+0.055, +0.086] | 0.594 | 0.730 | 0.001 | 17.1 | 436 | better |
| Dlong1920@B | 0.545 | 0.691 | 0.514 | 0.686 | 0.522 | +0.062 [+0.049, +0.076] | 0.583 | 0.722 | 0.000 | 18.7 | 412 | better |
| Dlong1920@B+E0.5 | 0.553 | 0.691 | 0.519 | 0.687 | 0.528 | +0.068 [+0.055, +0.083] | 0.590 | 0.723 | 0.000 | 18.1 | 412 | better |
| Dlong1920@B+E1.0 | 0.559 | 0.693 | 0.521 | 0.688 | 0.531 | +0.071 [+0.058, +0.086] | 0.593 | 0.723 | 0.000 | 17.7 | 412 | better |
| Dlong1920@B+E1.5 | 0.560 | 0.695 | 0.524 | 0.688 | 0.534 | +0.073 [+0.060, +0.088] | 0.594 | 0.724 | 0.001 | 17.3 | 412 | better |
| Dlong2560@B | 0.543 | 0.686 | 0.507 | 0.681 | 0.516 | +0.056 [+0.043, +0.070] | 0.579 | 0.722 | 0.000 | 19.1 | 366 | better |
| Dlong2560@B+E0.5 | 0.551 | 0.687 | 0.513 | 0.682 | 0.523 | +0.063 [+0.049, +0.077] | 0.587 | 0.723 | 0.000 | 18.4 | 366 | better |
| Dlong2560@B+E1.0 | 0.555 | 0.689 | 0.515 | 0.682 | 0.526 | +0.066 [+0.052, +0.080] | 0.590 | 0.724 | 0.000 | 18.0 | 366 | better |
| Dlong2560@B+E1.5 | 0.558 | 0.690 | 0.518 | 0.683 | 0.529 | +0.069 [+0.054, +0.084] | 0.590 | 0.724 | 0.001 | 17.6 | 366 | better |
| Dstack@B | 0.545 | 0.692 | 0.523 | 0.721 | 0.529 | +0.069 [+0.056, +0.084] | 0.583 | 0.722 | 0.000 | 19.7 | 0 | better |
| Dstack@B+E0.5 | 0.554 | 0.692 | 0.530 | 0.723 | 0.536 | +0.076 [+0.062, +0.092] | 0.590 | 0.723 | 0.000 | 18.8 | 0 | better |
| Dstack@B+E1.0 | 0.560 | 0.694 | 0.533 | 0.724 | 0.540 | +0.079 [+0.064, +0.097] | 0.593 | 0.723 | 0.000 | 18.3 | 0 | better |
| Dstack@B+E1.5 | 0.561 | 0.696 | 0.536 | 0.725 | 0.542 | +0.082 [+0.067, +0.100] | 0.594 | 0.724 | 0.001 | 17.8 | 0 | better |
| Dt-lowbox@B | 0.541 | 0.691 | 0.495 | 0.692 | 0.508 | +0.047 [+0.036, +0.061] | 0.578 | 0.727 | 0.000 | 18.8 | 346 | better |
| Dt-lowbox@B+E0.5 | 0.548 | 0.691 | 0.500 | 0.693 | 0.512 | +0.052 [+0.040, +0.065] | 0.584 | 0.728 | 0.001 | 18.0 | 346 | better |
| Dt-lowbox@B+E1.0 | 0.554 | 0.694 | 0.503 | 0.694 | 0.517 | +0.056 [+0.043, +0.072] | 0.587 | 0.728 | 0.001 | 17.4 | 346 | better |
| Dt-lowbox@B+E1.5 | 0.557 | 0.695 | 0.506 | 0.695 | 0.519 | +0.059 [+0.045, +0.075] | 0.587 | 0.728 | 0.001 | 16.9 | 346 | better |
| Dt-pipeline@B | 0.522 | 0.672 | 0.479 | 0.653 | 0.491 | +0.030 [+0.019, +0.042] | 0.571 | 0.718 | 0.000 | 16.1 | 211 | better |
| Dt-pipeline@B+E0.5 | 0.527 | 0.672 | 0.482 | 0.654 | 0.494 | +0.033 [+0.022, +0.046] | 0.576 | 0.719 | 0.000 | 15.5 | 211 | better |
| Dt-pipeline@B+E1.0 | 0.535 | 0.676 | 0.486 | 0.655 | 0.499 | +0.039 [+0.026, +0.053] | 0.579 | 0.720 | 0.001 | 14.9 | 211 | better |
| Dt-pipeline@B+E1.5 | 0.536 | 0.676 | 0.488 | 0.657 | 0.501 | +0.040 [+0.028, +0.054] | 0.579 | 0.720 | 0.001 | 14.4 | 211 | better |
| F@B | 0.539 | 0.686 | 0.500 | 0.710 | 0.510 | +0.050 [+0.038, +0.063] | 0.578 | 0.725 | 0.000 | 18.1 | 0 | better |
| F@B+E0.5 | 0.545 | 0.687 | 0.504 | 0.711 | 0.515 | +0.055 [+0.042, +0.069] | 0.584 | 0.726 | 0.000 | 17.2 | 0 | better |
| F@B+E1.0 | 0.552 | 0.690 | 0.508 | 0.712 | 0.519 | +0.059 [+0.045, +0.074] | 0.587 | 0.726 | 0.001 | 16.6 | 0 | better |
| F@B+E1.5 | 0.554 | 0.690 | 0.511 | 0.713 | 0.522 | +0.062 [+0.047, +0.078] | 0.587 | 0.727 | 0.002 | 16.0 | 0 | better |

Difference against A with a bootstrap 95 % interval (1,000 resamples over photos, seed 0)

| Arm | set | lines diff [95% CI] | words diff [95% CI] |
|---|---|---|---|
| A+E0.5 | T100 | +0.008 [+0.001, +0.018] | +0.001 [+0.000, +0.002] |
| A+E0.5 | T300 | +0.002 [+0.001, +0.004] | +0.001 [+0.000, +0.003] |
| A+E0.5 | T400 | +0.004 [+0.001, +0.006] | +0.001 [+0.000, +0.003] |
| A+E0.5 | C400 | +0.005 [+0.002, +0.008] | +0.000 [+0.000, +0.000] |
| A+E1.0 | T100 | +0.014 [+0.005, +0.026] | +0.002 [+0.001, +0.005] |
| A+E1.0 | T300 | +0.004 [+0.002, +0.007] | +0.002 [+0.001, +0.004] |
| A+E1.0 | T400 | +0.007 [+0.004, +0.011] | +0.002 [+0.001, +0.004] |
| A+E1.0 | C400 | +0.008 [+0.004, +0.012] | +0.000 [+0.000, +0.001] |
| A+E1.5 | T100 | +0.016 [+0.005, +0.028] | +0.004 [+0.001, +0.007] |
| A+E1.5 | T300 | +0.006 [+0.003, +0.010] | +0.003 [+0.002, +0.005] |
| A+E1.5 | T400 | +0.009 [+0.005, +0.013] | +0.003 [+0.002, +0.005] |
| A+E1.5 | C400 | +0.009 [+0.005, +0.013] | +0.001 [+0.000, +0.003] |
| B | T100 | +0.046 [+0.024, +0.073] | +0.039 [+0.020, +0.061] |
| B | T300 | +0.043 [+0.030, +0.055] | +0.054 [+0.031, +0.083] |
| B | T400 | +0.044 [+0.032, +0.057] | +0.050 [+0.031, +0.072] |
| B | C400 | +0.057 [+0.040, +0.075] | +0.066 [+0.049, +0.083] |
| B+E0.5 | T100 | +0.053 [+0.030, +0.081] | +0.039 [+0.021, +0.061] |
| B+E0.5 | T300 | +0.047 [+0.034, +0.060] | +0.055 [+0.031, +0.084] |
| B+E0.5 | T400 | +0.048 [+0.036, +0.062] | +0.051 [+0.032, +0.073] |
| B+E0.5 | C400 | +0.063 [+0.045, +0.081] | +0.067 [+0.050, +0.084] |
| B+E1.0 | T100 | +0.060 [+0.032, +0.094] | +0.042 [+0.023, +0.064] |
| B+E1.0 | T300 | +0.050 [+0.037, +0.064] | +0.056 [+0.032, +0.085] |
| B+E1.0 | T400 | +0.053 [+0.039, +0.068] | +0.052 [+0.033, +0.075] |
| B+E1.0 | C400 | +0.066 [+0.048, +0.085] | +0.067 [+0.050, +0.084] |
| B+E1.5 | T100 | +0.062 [+0.033, +0.099] | +0.043 [+0.023, +0.066] |
| B+E1.5 | T300 | +0.053 [+0.040, +0.067] | +0.057 [+0.033, +0.086] |
| B+E1.5 | T400 | +0.055 [+0.042, +0.071] | +0.053 [+0.034, +0.076] |
| B+E1.5 | C400 | +0.066 [+0.049, +0.085] | +0.067 [+0.050, +0.084] |
| B-d | T100 | +0.025 [+0.006, +0.049] | +0.026 [+0.011, +0.045] |
| B-d | T300 | +0.032 [+0.020, +0.044] | +0.044 [+0.022, +0.071] |
| B-d | T400 | +0.030 [+0.021, +0.042] | +0.039 [+0.023, +0.059] |
| B-d | C400 | +0.038 [+0.023, +0.054] | +0.039 [+0.024, +0.054] |
| B-d+E0.5 | T100 | +0.031 [+0.012, +0.056] | +0.027 [+0.012, +0.045] |
| B-d+E0.5 | T300 | +0.036 [+0.024, +0.048] | +0.046 [+0.025, +0.073] |
| B-d+E0.5 | T400 | +0.035 [+0.024, +0.046] | +0.041 [+0.025, +0.061] |
| B-d+E0.5 | C400 | +0.042 [+0.027, +0.058] | +0.040 [+0.025, +0.055] |
| B-d+E1.0 | T100 | +0.039 [+0.015, +0.069] | +0.030 [+0.014, +0.049] |
| B-d+E1.0 | T300 | +0.038 [+0.026, +0.051] | +0.046 [+0.025, +0.074] |
| B-d+E1.0 | T400 | +0.038 [+0.028, +0.051] | +0.042 [+0.026, +0.062] |
| B-d+E1.0 | C400 | +0.045 [+0.029, +0.061] | +0.040 [+0.025, +0.055] |
| B-d+E1.5 | T100 | +0.040 [+0.016, +0.073] | +0.030 [+0.014, +0.051] |
| B-d+E1.5 | T300 | +0.041 [+0.029, +0.054] | +0.048 [+0.027, +0.075] |
| B-d+E1.5 | T400 | +0.041 [+0.030, +0.054] | +0.043 [+0.027, +0.063] |
| B-d+E1.5 | C400 | +0.045 [+0.030, +0.062] | +0.040 [+0.025, +0.056] |
| B-r | T100 | +0.018 [+0.008, +0.029] | +0.012 [+0.004, +0.022] |
| B-r | T300 | +0.008 [+0.001, +0.014] | +0.006 [-0.001, +0.012] |
| B-r | T400 | +0.011 [+0.005, +0.016] | +0.007 [+0.002, +0.013] |
| B-r | C400 | +0.016 [+0.007, +0.025] | +0.018 [+0.010, +0.026] |
| B-r+E0.5 | T100 | +0.025 [+0.011, +0.041] | +0.014 [+0.005, +0.024] |
| B-r+E0.5 | T300 | +0.010 [+0.004, +0.017] | +0.007 [+0.000, +0.013] |
| B-r+E0.5 | T400 | +0.014 [+0.007, +0.021] | +0.009 [+0.003, +0.014] |
| B-r+E0.5 | C400 | +0.021 [+0.012, +0.031] | +0.018 [+0.010, +0.026] |
| B-r+E1.0 | T100 | +0.032 [+0.016, +0.050] | +0.015 [+0.006, +0.027] |
| B-r+E1.0 | T300 | +0.012 [+0.005, +0.019] | +0.008 [+0.001, +0.014] |
| B-r+E1.0 | T400 | +0.018 [+0.010, +0.025] | +0.010 [+0.004, +0.015] |
| B-r+E1.0 | C400 | +0.024 [+0.014, +0.033] | +0.019 [+0.010, +0.027] |
| B-r+E1.5 | T100 | +0.033 [+0.016, +0.053] | +0.016 [+0.007, +0.028] |
| B-r+E1.5 | T300 | +0.015 [+0.007, +0.022] | +0.009 [+0.002, +0.015] |
| B-r+E1.5 | T400 | +0.020 [+0.012, +0.028] | +0.011 [+0.005, +0.016] |
| B-r+E1.5 | C400 | +0.026 [+0.015, +0.035] | +0.020 [+0.012, +0.028] |
| B5 | T100 | -0.052 [-0.080, -0.024] | -0.042 [-0.070, -0.019] |
| B5 | T300 | -0.058 [-0.076, -0.041] | -0.041 [-0.067, -0.016] |
| B5 | T400 | -0.056 [-0.071, -0.041] | -0.042 [-0.063, -0.022] |
| B5 | C400 | -0.051 [-0.069, -0.032] | -0.033 [-0.062, -0.007] |
| B5+E0.5 | T100 | -0.038 [-0.067, -0.007] | -0.041 [-0.068, -0.017] |
| B5+E0.5 | T300 | -0.036 [-0.052, -0.021] | -0.039 [-0.064, -0.014] |
| B5+E0.5 | T400 | -0.037 [-0.050, -0.022] | -0.039 [-0.062, -0.019] |
| B5+E0.5 | C400 | -0.030 [-0.048, -0.012] | -0.030 [-0.058, -0.004] |
| B5+E1.0 | T100 | -0.028 [-0.057, +0.003] | -0.040 [-0.066, -0.016] |
| B5+E1.0 | T300 | -0.031 [-0.047, -0.016] | -0.038 [-0.064, -0.013] |
| B5+E1.0 | T400 | -0.031 [-0.045, -0.016] | -0.039 [-0.061, -0.019] |
| B5+E1.0 | C400 | -0.026 [-0.045, -0.009] | -0.029 [-0.058, -0.003] |
| B5+E1.5 | T100 | -0.026 [-0.056, +0.007] | -0.038 [-0.064, -0.014] |
| B5+E1.5 | T300 | -0.028 [-0.044, -0.012] | -0.037 [-0.063, -0.012] |
| B5+E1.5 | T400 | -0.027 [-0.042, -0.013] | -0.037 [-0.060, -0.017] |
| B5+E1.5 | C400 | -0.023 [-0.043, -0.006] | -0.028 [-0.057, -0.003] |
| C@B | T100 | +0.031 [+0.001, +0.062] | +0.048 [+0.002, +0.106] |
| C@B | T300 | +0.041 [+0.027, +0.056] | +0.057 [+0.030, +0.089] |
| C@B | T400 | +0.038 [+0.026, +0.052] | +0.055 [+0.030, +0.082] |
| C@B | C400 | +0.054 [+0.036, +0.071] | +0.062 [+0.045, +0.081] |
| C@B+E0.5 | T100 | +0.037 [+0.007, +0.070] | +0.048 [+0.003, +0.107] |
| C@B+E0.5 | T300 | +0.045 [+0.031, +0.060] | +0.058 [+0.031, +0.090] |
| C@B+E0.5 | T400 | +0.043 [+0.030, +0.058] | +0.055 [+0.031, +0.082] |
| C@B+E0.5 | C400 | +0.059 [+0.041, +0.077] | +0.063 [+0.046, +0.081] |
| C@B+E1.0 | T100 | +0.044 [+0.009, +0.083] | +0.051 [+0.005, +0.109] |
| C@B+E1.0 | T300 | +0.049 [+0.034, +0.064] | +0.059 [+0.031, +0.091] |
| C@B+E1.0 | T400 | +0.047 [+0.034, +0.064] | +0.057 [+0.032, +0.084] |
| C@B+E1.0 | C400 | +0.062 [+0.044, +0.080] | +0.063 [+0.046, +0.081] |
| C@B+E1.5 | T100 | +0.046 [+0.011, +0.089] | +0.051 [+0.005, +0.110] |
| C@B+E1.5 | T300 | +0.052 [+0.038, +0.068] | +0.061 [+0.033, +0.093] |
| C@B+E1.5 | T400 | +0.051 [+0.037, +0.067] | +0.058 [+0.034, +0.086] |
| C@B+E1.5 | C400 | +0.063 [+0.045, +0.081] | +0.063 [+0.046, +0.082] |
| D1024@B | T100 | +0.051 [+0.029, +0.080] | +0.048 [+0.028, +0.072] |
| D1024@B | T300 | +0.057 [+0.043, +0.072] | +0.055 [+0.026, +0.086] |
| D1024@B | T400 | +0.055 [+0.043, +0.068] | +0.053 [+0.031, +0.076] |
| D1024@B | C400 | +0.071 [+0.053, +0.091] | +0.071 [+0.052, +0.090] |
| D1024@B+E0.5 | T100 | +0.060 [+0.034, +0.092] | +0.048 [+0.028, +0.073] |
| D1024@B+E0.5 | T300 | +0.060 [+0.046, +0.075] | +0.056 [+0.027, +0.086] |
| D1024@B+E0.5 | T400 | +0.060 [+0.048, +0.075] | +0.054 [+0.031, +0.077] |
| D1024@B+E0.5 | C400 | +0.076 [+0.057, +0.096] | +0.072 [+0.053, +0.092] |
| D1024@B+E1.0 | T100 | +0.068 [+0.038, +0.107] | +0.051 [+0.030, +0.076] |
| D1024@B+E1.0 | T300 | +0.063 [+0.048, +0.079] | +0.057 [+0.027, +0.088] |
| D1024@B+E1.0 | T400 | +0.065 [+0.051, +0.080] | +0.055 [+0.033, +0.079] |
| D1024@B+E1.0 | C400 | +0.080 [+0.061, +0.099] | +0.072 [+0.054, +0.092] |
| D1024@B+E1.5 | T100 | +0.070 [+0.038, +0.111] | +0.052 [+0.031, +0.077] |
| D1024@B+E1.5 | T300 | +0.065 [+0.050, +0.082] | +0.057 [+0.028, +0.088] |
| D1024@B+E1.5 | T400 | +0.067 [+0.053, +0.083] | +0.056 [+0.034, +0.079] |
| D1024@B+E1.5 | C400 | +0.080 [+0.061, +0.099] | +0.072 [+0.054, +0.092] |
| D1280@B | T100 | +0.048 [+0.025, +0.078] | +0.043 [+0.022, +0.067] |
| D1280@B | T300 | +0.061 [+0.046, +0.078] | +0.057 [+0.027, +0.088] |
| D1280@B | T400 | +0.058 [+0.045, +0.073] | +0.053 [+0.031, +0.077] |
| D1280@B | C400 | +0.063 [+0.045, +0.082] | +0.069 [+0.052, +0.087] |
| D1280@B+E0.5 | T100 | +0.057 [+0.032, +0.087] | +0.043 [+0.022, +0.067] |
| D1280@B+E0.5 | T300 | +0.067 [+0.052, +0.083] | +0.058 [+0.028, +0.089] |
| D1280@B+E0.5 | T400 | +0.064 [+0.050, +0.079] | +0.054 [+0.031, +0.078] |
| D1280@B+E0.5 | C400 | +0.069 [+0.052, +0.089] | +0.070 [+0.053, +0.088] |
| D1280@B+E1.0 | T100 | +0.062 [+0.035, +0.099] | +0.045 [+0.023, +0.069] |
| D1280@B+E1.0 | T300 | +0.069 [+0.054, +0.086] | +0.059 [+0.028, +0.090] |
| D1280@B+E1.0 | T400 | +0.068 [+0.053, +0.084] | +0.055 [+0.032, +0.080] |
| D1280@B+E1.0 | C400 | +0.073 [+0.055, +0.092] | +0.071 [+0.053, +0.089] |
| D1280@B+E1.5 | T100 | +0.065 [+0.037, +0.102] | +0.048 [+0.025, +0.072] |
| D1280@B+E1.5 | T300 | +0.071 [+0.055, +0.088] | +0.059 [+0.030, +0.090] |
| D1280@B+E1.5 | T400 | +0.070 [+0.055, +0.086] | +0.056 [+0.033, +0.081] |
| D1280@B+E1.5 | C400 | +0.073 [+0.055, +0.093] | +0.071 [+0.054, +0.089] |
| Dlong1920@B | T100 | +0.052 [+0.030, +0.081] | +0.044 [+0.023, +0.070] |
| Dlong1920@B | T300 | +0.065 [+0.051, +0.080] | +0.056 [+0.026, +0.087] |
| Dlong1920@B | T400 | +0.062 [+0.049, +0.076] | +0.053 [+0.030, +0.077] |
| Dlong1920@B | C400 | +0.062 [+0.045, +0.080] | +0.062 [+0.046, +0.080] |
| Dlong1920@B+E0.5 | T100 | +0.060 [+0.035, +0.092] | +0.045 [+0.024, +0.070] |
| Dlong1920@B+E0.5 | T300 | +0.070 [+0.056, +0.086] | +0.057 [+0.026, +0.089] |
| Dlong1920@B+E0.5 | T400 | +0.068 [+0.055, +0.083] | +0.054 [+0.031, +0.078] |
| Dlong1920@B+E0.5 | C400 | +0.069 [+0.052, +0.088] | +0.064 [+0.047, +0.081] |
| Dlong1920@B+E1.0 | T100 | +0.066 [+0.037, +0.102] | +0.047 [+0.025, +0.072] |
| Dlong1920@B+E1.0 | T300 | +0.073 [+0.058, +0.088] | +0.058 [+0.027, +0.089] |
| Dlong1920@B+E1.0 | T400 | +0.071 [+0.058, +0.086] | +0.055 [+0.032, +0.078] |
| Dlong1920@B+E1.0 | C400 | +0.072 [+0.055, +0.091] | +0.064 [+0.047, +0.082] |
| Dlong1920@B+E1.5 | T100 | +0.068 [+0.038, +0.104] | +0.049 [+0.027, +0.075] |
| Dlong1920@B+E1.5 | T300 | +0.075 [+0.061, +0.091] | +0.058 [+0.027, +0.089] |
| Dlong1920@B+E1.5 | T400 | +0.073 [+0.060, +0.088] | +0.056 [+0.033, +0.079] |
| Dlong1920@B+E1.5 | C400 | +0.073 [+0.056, +0.092] | +0.065 [+0.048, +0.083] |
| Dlong2560@B | T100 | +0.051 [+0.027, +0.080] | +0.040 [+0.019, +0.063] |
| Dlong2560@B | T300 | +0.058 [+0.043, +0.073] | +0.051 [+0.029, +0.077] |
| Dlong2560@B | T400 | +0.056 [+0.043, +0.070] | +0.048 [+0.030, +0.068] |
| Dlong2560@B | C400 | +0.058 [+0.039, +0.077] | +0.063 [+0.044, +0.082] |
| Dlong2560@B+E0.5 | T100 | +0.058 [+0.033, +0.088] | +0.041 [+0.019, +0.065] |
| Dlong2560@B+E0.5 | T300 | +0.064 [+0.050, +0.080] | +0.052 [+0.029, +0.078] |
| Dlong2560@B+E0.5 | T400 | +0.063 [+0.049, +0.077] | +0.049 [+0.031, +0.069] |
| Dlong2560@B+E0.5 | C400 | +0.066 [+0.048, +0.085] | +0.064 [+0.046, +0.084] |
| Dlong2560@B+E1.0 | T100 | +0.062 [+0.035, +0.096] | +0.043 [+0.021, +0.066] |
| Dlong2560@B+E1.0 | T300 | +0.067 [+0.052, +0.082] | +0.052 [+0.030, +0.079] |
| Dlong2560@B+E1.0 | T400 | +0.066 [+0.052, +0.080] | +0.050 [+0.032, +0.070] |
| Dlong2560@B+E1.0 | C400 | +0.069 [+0.050, +0.088] | +0.065 [+0.046, +0.085] |
| Dlong2560@B+E1.5 | T100 | +0.065 [+0.036, +0.103] | +0.044 [+0.023, +0.068] |
| Dlong2560@B+E1.5 | T300 | +0.070 [+0.055, +0.085] | +0.053 [+0.030, +0.079] |
| Dlong2560@B+E1.5 | T400 | +0.069 [+0.054, +0.084] | +0.051 [+0.032, +0.070] |
| Dlong2560@B+E1.5 | C400 | +0.069 [+0.051, +0.089] | +0.065 [+0.046, +0.085] |
| Dstack@B | T100 | +0.053 [+0.030, +0.083] | +0.045 [+0.024, +0.070] |
| Dstack@B | T300 | +0.075 [+0.059, +0.091] | +0.091 [+0.055, +0.135] |
| Dstack@B | T400 | +0.069 [+0.056, +0.084] | +0.080 [+0.053, +0.112] |
| Dstack@B | C400 | +0.062 [+0.045, +0.080] | +0.062 [+0.046, +0.080] |
| Dstack@B+E0.5 | T100 | +0.061 [+0.035, +0.092] | +0.046 [+0.024, +0.070] |
| Dstack@B+E0.5 | T300 | +0.081 [+0.065, +0.099] | +0.094 [+0.056, +0.139] |
| Dstack@B+E0.5 | T400 | +0.076 [+0.062, +0.092] | +0.081 [+0.054, +0.116] |
| Dstack@B+E0.5 | C400 | +0.069 [+0.052, +0.088] | +0.064 [+0.047, +0.081] |
| Dstack@B+E1.0 | T100 | +0.067 [+0.038, +0.104] | +0.048 [+0.026, +0.074] |
| Dstack@B+E1.0 | T300 | +0.084 [+0.067, +0.102] | +0.094 [+0.057, +0.139] |
| Dstack@B+E1.0 | T400 | +0.079 [+0.064, +0.097] | +0.082 [+0.054, +0.117] |
| Dstack@B+E1.0 | C400 | +0.072 [+0.055, +0.091] | +0.064 [+0.047, +0.082] |
| Dstack@B+E1.5 | T100 | +0.068 [+0.039, +0.106] | +0.050 [+0.027, +0.076] |
| Dstack@B+E1.5 | T300 | +0.087 [+0.069, +0.106] | +0.095 [+0.057, +0.141] |
| Dstack@B+E1.5 | T400 | +0.082 [+0.067, +0.100] | +0.084 [+0.055, +0.119] |
| Dstack@B+E1.5 | C400 | +0.073 [+0.056, +0.092] | +0.065 [+0.048, +0.083] |
| Dt-lowbox@B | T100 | +0.048 [+0.026, +0.077] | +0.045 [+0.026, +0.066] |
| Dt-lowbox@B | T300 | +0.047 [+0.033, +0.061] | +0.062 [+0.038, +0.092] |
| Dt-lowbox@B | T400 | +0.047 [+0.036, +0.061] | +0.058 [+0.039, +0.079] |
| Dt-lowbox@B | C400 | +0.057 [+0.040, +0.075] | +0.067 [+0.051, +0.084] |
| Dt-lowbox@B+E0.5 | T100 | +0.055 [+0.032, +0.083] | +0.045 [+0.027, +0.067] |
| Dt-lowbox@B+E0.5 | T300 | +0.051 [+0.038, +0.065] | +0.063 [+0.039, +0.093] |
| Dt-lowbox@B+E0.5 | T400 | +0.052 [+0.040, +0.065] | +0.058 [+0.040, +0.080] |
| Dt-lowbox@B+E0.5 | C400 | +0.063 [+0.045, +0.081] | +0.069 [+0.051, +0.086] |
| Dt-lowbox@B+E1.0 | T100 | +0.062 [+0.035, +0.097] | +0.048 [+0.028, +0.070] |
| Dt-lowbox@B+E1.0 | T300 | +0.054 [+0.040, +0.070] | +0.064 [+0.040, +0.094] |
| Dt-lowbox@B+E1.0 | T400 | +0.056 [+0.043, +0.072] | +0.060 [+0.041, +0.082] |
| Dt-lowbox@B+E1.0 | C400 | +0.066 [+0.048, +0.085] | +0.069 [+0.051, +0.086] |
| Dt-lowbox@B+E1.5 | T100 | +0.064 [+0.035, +0.104] | +0.049 [+0.029, +0.071] |
| Dt-lowbox@B+E1.5 | T300 | +0.057 [+0.043, +0.072] | +0.065 [+0.041, +0.095] |
| Dt-lowbox@B+E1.5 | T400 | +0.059 [+0.045, +0.075] | +0.061 [+0.042, +0.083] |
| Dt-lowbox@B+E1.5 | C400 | +0.066 [+0.049, +0.085] | +0.069 [+0.052, +0.086] |
| Dt-pipeline@B | T100 | +0.029 [+0.007, +0.058] | +0.026 [+0.006, +0.047] |
| Dt-pipeline@B | T300 | +0.030 [+0.019, +0.042] | +0.023 [+0.000, +0.047] |
| Dt-pipeline@B | T400 | +0.030 [+0.019, +0.042] | +0.024 [+0.006, +0.042] |
| Dt-pipeline@B | C400 | +0.050 [+0.034, +0.067] | +0.059 [+0.043, +0.076] |
| Dt-pipeline@B+E0.5 | T100 | +0.034 [+0.011, +0.063] | +0.026 [+0.006, +0.047] |
| Dt-pipeline@B+E0.5 | T300 | +0.033 [+0.022, +0.045] | +0.024 [+0.001, +0.048] |
| Dt-pipeline@B+E0.5 | T400 | +0.033 [+0.022, +0.046] | +0.025 [+0.007, +0.042] |
| Dt-pipeline@B+E0.5 | C400 | +0.055 [+0.038, +0.072] | +0.060 [+0.043, +0.077] |
| Dt-pipeline@B+E1.0 | T100 | +0.042 [+0.014, +0.079] | +0.029 [+0.009, +0.052] |
| Dt-pipeline@B+E1.0 | T300 | +0.037 [+0.025, +0.050] | +0.025 [+0.002, +0.049] |
| Dt-pipeline@B+E1.0 | T400 | +0.039 [+0.026, +0.053] | +0.026 [+0.008, +0.044] |
| Dt-pipeline@B+E1.0 | C400 | +0.058 [+0.041, +0.075] | +0.060 [+0.044, +0.078] |
| Dt-pipeline@B+E1.5 | T100 | +0.044 [+0.014, +0.082] | +0.030 [+0.009, +0.053] |
| Dt-pipeline@B+E1.5 | T300 | +0.039 [+0.027, +0.052] | +0.027 [+0.004, +0.051] |
| Dt-pipeline@B+E1.5 | T400 | +0.040 [+0.028, +0.054] | +0.028 [+0.010, +0.045] |
| Dt-pipeline@B+E1.5 | C400 | +0.058 [+0.042, +0.076] | +0.061 [+0.044, +0.078] |
| F@B | T100 | +0.046 [+0.024, +0.073] | +0.040 [+0.021, +0.061] |
| F@B | T300 | +0.051 [+0.037, +0.065] | +0.080 [+0.044, +0.121] |
| F@B | T400 | +0.050 [+0.038, +0.063] | +0.070 [+0.044, +0.103] |
| F@B | C400 | +0.057 [+0.040, +0.075] | +0.066 [+0.049, +0.083] |
| F@B+E0.5 | T100 | +0.053 [+0.030, +0.081] | +0.041 [+0.022, +0.062] |
| F@B+E0.5 | T300 | +0.055 [+0.041, +0.070] | +0.081 [+0.045, +0.123] |
| F@B+E0.5 | T400 | +0.055 [+0.042, +0.069] | +0.071 [+0.045, +0.104] |
| F@B+E0.5 | C400 | +0.063 [+0.045, +0.081] | +0.067 [+0.050, +0.084] |
| F@B+E1.0 | T100 | +0.060 [+0.032, +0.094] | +0.043 [+0.024, +0.066] |
| F@B+E1.0 | T300 | +0.059 [+0.044, +0.074] | +0.082 [+0.046, +0.123] |
| F@B+E1.0 | T400 | +0.059 [+0.045, +0.074] | +0.072 [+0.045, +0.106] |
| F@B+E1.0 | C400 | +0.066 [+0.048, +0.085] | +0.067 [+0.050, +0.084] |
| F@B+E1.5 | T100 | +0.062 [+0.033, +0.099] | +0.044 [+0.024, +0.066] |
| F@B+E1.5 | T300 | +0.062 [+0.046, +0.079] | +0.083 [+0.046, +0.124] |
| F@B+E1.5 | T400 | +0.062 [+0.047, +0.078] | +0.073 [+0.046, +0.107] |
| F@B+E1.5 | C400 | +0.066 [+0.049, +0.085] | +0.067 [+0.050, +0.084] |

| Arm | p50 s | p95 s | mean s | det s | ori s | rec s | 100k photos (h, single stream) | peak VRAM allocated MB | reserved MB | process MB (nvidia-smi) |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 0.095 | 0.405 | 0.138 | 0.039 | 0.000 | 0.093 | 3.8 | 363 | 946 | 1296 |
| B | 0.133 | 0.507 | 0.181 | 0.055 | 0.000 | 0.120 | 5.0 | 799 | 2071 | 2476 |
| Dlong1920@B | 0.214 | 0.593 | 0.265 | 0.129 | 0.000 | 0.130 | 7.4 | 1035 | 2022 | 2424 |
| C@B | 0.143 | 0.561 | 0.202 | 0.054 | 0.026 | 0.116 | 5.6 | 932 | 2145 | 2500 |
| Dstack@B | 0.213 | 0.636 | 0.267 | 0.131 | 0.000 | 0.131 | 7.4 | 1035 | 2022 | 2424 |
