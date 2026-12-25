# 10. FP16 against FP32 for the two text networks: the answers on real photos

Measured on 2026-12-24 through the running engine, with the product's own text plan. This is about answers, not speed.

## Short version

- With true text to compare against (COCO-Text 400 and TextOCR 400), FP16 keeps 99.85 % or more of every FP32 score. No difference can be told from chance: every 95 % interval contains zero.
- On 548 large photos (8 to 51 MP), FP16 finds 99.1 % of the lines FP32 finds. Of the matched lines, 93.7 % have exactly the same text.
- That 93.7 % is lower than on small photos (95.6 % to 97.4 %). Lines with weak recogniser scores explain most of the gap. Where both arms score 0.8 or more, 98.9 % have the same text, as on the small sets (98.9 % to 99.5 %).
- There is no public set here with true text for large photos. On large photos this report shows agreement, not accuracy. The only accuracy hint there is 11 disagreeing lines read by eye. They came out even.
- The noise floor is clean. Each arm gives the same boxes and the same text when it is run again. So the differences below come from the precision.
- No photo failed. The FP16 overflow guard counted 0 for both networks.

## Method

**Engines.** Both arms ran the same engine image (`op-local/openprocessor-frame-engine:latest-r3-83582a63`) on the same RTX A6000, with the TensorRT executor. Only the precision of the two text networks differed.

| Arm | Network | Precision in `engine.json` | `plan_sha256` |
|---|---|---|---|
| FP32 | `paddleocr_det_trt_uint8` | fp32 | `f8203590444307915fbe0d49c1f5041ced502281ccf79733f8875e7556c443ad` |
| FP32 | `paddleocr_rec_trt_uint8` | fp32 | `8b80320b4516e26a160e8b1cc07b8ea974799a5b4bd92a9307bf97a386160064` |
| FP16 | `paddleocr_det_trt_uint8` | fp16 | `b6a2627f6c8e16efb451fb9b5bf7b9c17ccef2ac030bd3ab1e7a68da145f10a8` |
| FP16 | `paddleocr_rec_trt_uint8` | fp16 | `82e4b4e5587e6086fbad4ba81fc733e5745b99db479761b40e0b74edda86691d` |

The weights are the same in both arms (`source_sha256` `eb13b44b...` for the detector and `9c09abf0...` for the recogniser).

**How the FP16 arm was confirmed.** The engine's log does not print `precision="fp16"` for the two text networks. It prints a precision only when the committed evidence has no entry for it, and FP16 has entries. The precision was read from the metrics page instead. There, `op_frame_engine_model_accuracy_ratio` carries `executor="tensorrt",precision="fp16"` for both networks. On the FP32 arm the same series says `precision="fp32"`. The two arms also hold different amounts of GPU memory for these networks and give different answers.

**Plan.** `artifacts_local/reports/engine_baseline_2026-12-24/plans/only_ocr.json`: detector side 736 on the shorter side, at most 1920 on the longer side, mask threshold 0.2, box threshold 0.45, unclip 1.4, at most 128 lines. For large photos the detector input was most often 1280x1920 (129 photos) and 1440x1920 (44 photos).

**Sending.** Each photo's bytes went in the request, at most 4 at a time per engine.

**Sets.** The file lists are in `artifacts_local/reports/engine_baseline_2026-12-24/fp16_ocr/lists/`.

| Set | Photos | Size | List | True text |
|---|---|---|---|---|
| Large, FP32 finds lines | 373 | 8 to 51 MP, median 16 | `large_text.txt` | no |
| Large, FP32 finds none | 175 | 10 to 24 MP | `large_no_text.txt` | no |
| COCO-Text 400 | 400 | 0.1 to 0.4 MP | `cocotext400.txt` | yes |
| TextOCR 400 | 400 | 0.4 to 1.0 MP, one of 14 MP | `textocr400.txt` | yes |
| COCO 200 | 200 | 0.1 to 0.4 MP | `coco200.txt` | no |

- The large photos are 477 from `commons_hires_500` and 71 from the public dataset archive (23 from `set_b`, 36 from `metadata_testset/commons`, 12 from `op-bench-v1/images/commons`). Files with the same content were taken once.
- All 175 large photos without text were kept, not a sample.
- COCO 200 is a random draw from `coco_val2017` (seed 0).
- The committed evidence was measured on the same COCO-Text 400 photos.

**The large set holds less text than its size suggests.** Of the 548 photos, 373 have at least one FP32 line, 229 have a line with a score of 0.5 or more, and 111 have a line of three or more letters or digits with a score of 0.8 or more. Of the 2,058 matched lines, 643 have a score under 0.5 in at least one arm. On the lines looked at by eye, many were patterns such as shells, railings and windows.

**Matching rule.** `match_detections` and `quad_iou` from `scripts/bench/_ocr_precision_metrics.py`. FP16 lines are taken in order of detector score. Each takes the free FP32 line with the highest overlap, if the overlap (IoU) is at least 0.5. Each line is used once.

**Other repository functions used.** `levenshtein`, `normalised`, `ratio_to`, `meets_bar` from the same file, and `judge_photo`, `coco_text_truth` and `group_lines` through `scripts/bench/ocr_precision_accuracy.py`. New code: the runner, the tables and a reader for the TextOCR annotations. In TextOCR a word marked `.` is illegible and was treated as "do not care".

**Text height** is the shorter side of the line's box, in pixels of the photo as sent. The box is a little taller than the letters.

## Noise floor

The FP32 arm ran three times over every set, the third time in reverse order, so that other photos shared the engine at the same moment. The FP16 arm ran twice, the second time in reverse.

| Set | Lines (FP32) | Photos with another box or text, FP32 runs 1, 2 and 3 | Photos with another box or text, FP16 runs 1 and 2 | Largest score change |
|---|---|---|---|---|
| Large, all 548 | 2,077 | 0 | 0 | 0 |
| COCO-Text 400 | 3,053 | 0 | 0 | 0.00001 (FP32), 0.0013 (FP16) |
| TextOCR 400 | 7,044 | 0 | 0 | 0.00002 (FP32), 0 (FP16) |
| COCO 200 | 342 | 0 | 0 | 0 |

On the large set and on COCO 200 every answer is identical to the last digit. On the other two sets a few photos (at most 6 of 400) have a tiny score change with the same boxes and the same text. The differences between FP16 and FP32 below are far larger than this.

## Accuracy against true text

The protocol is the one behind `contracts/json/precision_accuracy.json`. "Kept" is the FP16 score divided by the FP32 score. The bar in that file is 99 %. The interval is a 95 % bootstrap over photos.

COCO-Text 400 (4,026 readable words):

| Score | FP32 | FP16 | Kept | Difference in points | 95 % interval |
|---|---|---|---|---|---|
| Finding lines (hmean) | 54.07 % | 54.00 % | 99.87 % | -0.07 | -0.19 to +0.02 |
| Finding words (hmean) | 35.64 % | 35.58 % | 99.85 % | -0.05 | -0.17 to +0.05 |
| Finding and reading lines (hmean) | 36.69 % | 36.65 % | 99.91 % | -0.03 | -0.17 to +0.09 |
| Words read right | 53.90 % | 53.90 % | 100.00 % | 0.00 | -0.17 to +0.18 |

FP16 lost 7 words that FP32 read and gained 7 others. On the lines both arms found, the character error rate is 12.67 % for FP32 and 12.66 % for FP16.

TextOCR 400 (14,989 words):

| Score | FP32 | FP16 | Kept | Difference in points | 95 % interval |
|---|---|---|---|---|---|
| Finding lines (hmean) | 49.92 % | 49.89 % | 99.95 % | -0.02 | -0.11 to +0.05 |
| Finding words (hmean) | 29.32 % | 29.32 % | 99.99 % | 0.00 | -0.06 to +0.05 |
| Finding and reading lines (hmean) | 34.82 % | 34.77 % | 99.85 % | -0.05 | -0.15 to +0.04 |
| Words read right | 55.68 % | 55.67 % | 99.98 % | -0.01 | -0.11 to +0.09 |

FP16 lost 20 words and gained 18. On the lines both arms found, the character error rate is 9.38 % for FP32 and 9.39 % for FP16.

The committed file has 99.96 % to 100.08 % kept for finding lines on COCO-Text, measured with a test harness on an RTX 3080 Ti. This run gives 99.87 % through the product's path.

## Agreement of FP16 with FP32, one table per set

"Sure" means both arms have a recogniser score of 0.5 or more. "Error rate" is the character error rate of the FP16 text against the FP32 text. FP32 is only the reference here. It is not always right.

### Large photos where FP32 finds lines (373 photos)

| Measure | All lines | Sure lines |
|---|---|---|
| Lines, FP32 and FP16 | 2,077 and 2,069 | 1,424 and 1,421 |
| FP32 lines with a match | 99.09 % (2,058) | 99.37 % (1,415) |
| FP16 lines with a match | 99.47 % | 99.58 % |
| Lines only in FP32, only in FP16 | 19, 11 | 9, 6 |
| Matched lines with exactly the same text | 93.68 % | 96.96 % |
| Error rate | 1.91 % | 0.61 % |
| Recogniser score difference, middle value | 0.000 | 0.000 |
| Recogniser score difference, 5th to 95th percentile | -0.015 to +0.017 | -0.008 to +0.009 |
| Recogniser score difference, 1st to 99th percentile | -0.172 to +0.213 | -0.056 to +0.085 |
| Lines whose score moved by more than 0.05 | 5.7 % | 2.5 % |

- The number of lines differs on 27 of 373 photos. FP16 has more on 10 and fewer on 17.
- FP16 also has 95.6 % of the FP32 words of three or more letters or digits (1,237 of 1,294) in the same photo. This is what search sees.
- 90 % of the matched lines have the same box to the pixel. Among those, 97.8 % have the same text. Where the box moved, 56.4 % have the same text (115 of 204).

By text height in the original photo:

| Height | FP32 lines | FP16 lines | Matched | Only FP32 | Only FP16 | Same text | Error rate |
|---|---|---|---|---|---|---|---|
| under 16 px | 56 | 52 | 50 | 6 | 2 | 94.0 % | 1.73 % |
| 16 to 32 px | 644 | 645 | 638 | 6 | 7 | 96.2 % | 0.99 % |
| above 32 px | 1,377 | 1,372 | 1,370 | 7 | 2 | 92.5 % | 2.40 % |
| of these, 64 px and more | 689 | 686 | 684 | 5 | 2 | 89.2 % | 4.40 % |

Small text does lose more lines at FP16: 6 of 56 FP32 lines under 16 px have no match, against 6 of 644 from 16 to 32 px and 7 of 1,377 above 32 px. Three of the six lie on a box of the other arm, so the text was found but boxed another way. The group is small. On the two sets with true text, which hold 4,562 FP32 lines under 16 px, 15 have no match.

Among sure lines the same-text share is 97.2 % under 16 px, 97.4 % from 16 to 32 px and 96.7 % above 32 px. The low share for tall text comes from weak lines.

By photo size:

| Size | FP32 lines | FP16 lines | Matched | Only FP32 | Only FP16 | Same text | Error rate | Same text, sure lines |
|---|---|---|---|---|---|---|---|---|
| 8 to 14 MP | 988 | 989 | 984 | 4 | 5 | 94.7 % | 1.43 % | 97.0 % |
| 14 to 18 MP | 507 | 504 | 500 | 7 | 4 | 93.0 % | 2.64 % | 96.1 % |
| 18 MP and more | 582 | 576 | 574 | 8 | 2 | 92.5 % | 2.33 % | 97.7 % |

### Large photos where FP32 finds nothing (175 photos)

FP16 finds nothing either on 174. On one it reports one false line: `外`, 76 px high, score 0.61, detector score 0.458, just over the box threshold of 0.45.

### COCO-Text 400

| Measure | All lines | Sure lines |
|---|---|---|
| Lines, FP32 and FP16 | 3,053 and 3,050 | 2,808 and 2,808 |
| FP32 lines with a match | 99.71 % | 99.82 % |
| FP16 lines with a match | 99.80 % | 99.82 % |
| Lines only in FP32, only in FP16 | 9, 6 | 5, 5 |
| Matched lines with exactly the same text | 97.37 % | 98.18 % |
| Error rate | 0.49 % | 0.25 % |
| Score difference, 1st to 99th percentile | -0.035 to +0.023 | -0.021 to +0.018 |

The number of lines differs on 12 of 400 photos. Same text by height: 97.0 % under 16 px (2,088 matched), 98.1 % from 16 to 32 px (727), 98.7 % above 32 px (229). All 9 lines only in FP32 are under 16 px.

### TextOCR 400

| Measure | All lines | Sure lines |
|---|---|---|
| Lines, FP32 and FP16 | 7,044 and 7,044 | 6,540 and 6,540 |
| FP32 lines with a match | 99.89 % | 99.91 % |
| FP16 lines with a match | 99.89 % | 99.91 % |
| Lines only in FP32, only in FP16 | 8, 8 | 6, 6 |
| Matched lines with exactly the same text | 96.90 % | 97.63 % |
| Error rate | 0.41 % | 0.31 % |
| Score difference, 1st to 99th percentile | -0.041 to +0.043 | -0.032 to +0.035 |

The number of lines differs on 10 of 400 photos. Same text by height: 97.0 % under 16 px (2,459 matched), 96.7 % from 16 to 32 px (2,818), 97.2 % above 32 px (1,759). Four photos pass the limit of 128 lines, in both arms.

### COCO 200

| Measure | All lines | Sure lines |
|---|---|---|
| Lines, FP32 and FP16 | 342 and 341 | 261 and 260 |
| FP32 lines with a match | 99.42 % | 99.62 % |
| FP16 lines with a match | 99.71 % | 100.00 % |
| Lines only in FP32, only in FP16 | 2, 1 | 1, 0 |
| Matched lines with exactly the same text | 95.59 % | 97.31 % |
| Error rate | 1.17 % | 0.53 % |
| Score difference, 1st to 99th percentile | -0.165 to +0.169 | -0.067 to +0.019 |

The number of lines differs on 3 of 200 photos. Same text by height: 95.7 % under 16 px (188 matched), 97.7 % from 16 to 32 px (86), 92.4 % above 32 px (66).

### Same text by recogniser score

| Matched lines | Large | COCO-Text 400 | TextOCR 400 | COCO 200 |
|---|---|---|---|---|
| Either score under 0.5 | 86.5 % (643) | 88.0 % (241) | 87.5 % (502) | 90.0 % (80) |
| Both 0.5 or more | 97.0 % (1,415) | 98.2 % (2,803) | 97.6 % (6,534) | 97.3 % (260) |
| Both 0.8 or more | 98.9 % (1,048) | 99.1 % (2,390) | 98.9 % (5,550) | 99.5 % (204) |

The library stores every line whatever its score, so a person can see the weak ones too.

## Large photos: the sure disagreements, read by eye

43 matched lines on the large photos have scores of 0.5 or more in both arms and different text. Each was cut from the original photo and looked at.

- 14 show no text at all.
- 18 are in a script the recogniser did not read as such (Cyrillic, Greek), upside down, only partly in the box, or not readable by eye.
- 11 could be read. Over their 132 letters FP32 makes 16 errors and FP16 makes 17. FP32 is closer on 3 lines, FP16 on 3, and 5 are equal.

This is a small sample. An AI model did the reading, and it had seen the two answers before, so it was not a blind test. The crops and the readings are in `results/disagree_sheet_0.png`, `results/disagree_sheet_1.png` and `results/disagree_read.json`.

## Ten disagreements

The first eight are the largest by number of changed characters in the large set. The last two are the largest one with real text that could be read, and the surest line only one arm found that has no counterpart. Boxes are the corners in pixels of the original photo, from the top left corner of the line, clockwise.

| Photo | Box | FP32 text (score) | FP16 text (score) |
|---|---|---|---|
| `148122247.jpg` | 999,3540 2382,3498 2384,3564 1001,3606 | `はクッーははンンンンにーンーでンパイのンンンスンでのンンてパででやみーです` (0.16) | `ははッーははンのにーントーではーのンンンスンでのプンてパのでですそすでよ` (0.16) |
| `153179782.jpg` | 1163,674 1290,825 1253,855 1127,704 | `+*++十十+++` (0.43) | `十十十十十十十十` (0.59) |
| `183625250.jpg` | 2074,1847 2233,1844 2234,1869 2074,1871 | `OESEEGRS` (0.40) | `RER` (0.50) |
| `21697028.jpg` | 2663,3187 2696,3193 2692,3214 2659,3207 | empty (0.00) | `In Ca` (0.51) |
| `44154701.jpg`, a worn Greek inscription | 1079,4030 2114,3932 2122,4016 1087,4114 | `AITONTELNONDEOZTIATPHOIS` (0.73) | `AITANTEANONTEDZTIATPHOIS` (0.77) |
| `4780164.jpg` | 2571,2096 3382,2066 3391,2314 2581,2344 | `EERB` (0.36) | `CLBRR` (0.29) |
| `107047779.jpg`, statues on a wall, no text | 2037,1366 2989,1185 3009,1290 2057,1472 | `iaibiarahadal` (0.59) | `taiaiaraiahal` (0.61) |
| `121146401.jpg`, an ornament, no text | 1065,3295 1361,3295 1361,3340 1065,3340 | `enetonoF` (0.52) | `enenonar` (0.67) |
| `162919291.jpg`, a banner that says CONTRE LE RACISME ET L'EXTRÊME DROITE | 820,1077 1344,1129 1338,1185 815,1134 | `CONTRELERACISMEETLEXTRÉMEDROITE` (0.94) | `CONTRELERACISMEETEXTRÉMEDROTE` (0.90) |
| `33730422.jpg`, found by FP16 only | 2516,3356 2539,3356 2539,3373 2516,3373 | no line | `EA` (1.00) |

`183625250.jpg` is in `set_b`. `21697028.jpg`, `107047779.jpg` and `162919291.jpg` are in `metadata_testset/commons`. The others are in `commons_hires_500`. All disagreements are in `results/*_pairs.json` and `results/*_single.json`.

## Counters and log of the FP16 engine

- `op_frame_engine_model_fp16_non_finite_total` is 0 for both text networks, before and after 3,096 photos.
- All 3,096 FP16 answers and all 4,644 FP32 answers have status `ok`. The engine's own count of photos answered ok matches the number sent, in both arms.
- The log has no warning, no error and no guard message. The accuracy warning gauges for the two networks are 0.

## What the numbers show

- On small photos with true text, FP16 and FP32 give the same quality through the product's path, within about 0.2 points.
- On large photos the detector finds nearly the same lines. The lines only one arm finds sit at the detector's threshold: their middle detector score is 0.458 (FP32 only) and 0.453 (FP16 only), and the threshold is 0.45.
- FP16 does not add false text on photos without text, apart from one line in 175 photos.
- FP16 does change some answers. About 1 matched line in 16 on large photos has another text, and about 1 in 33 among sure lines.

## What the numbers do not show

- Accuracy on large photos. No set here has true text for them. Agreement can stay below 100 % without FP16 being worse.
- Large photos dense with text, such as documents, menus and screenshots. Only 111 of the 548 large photos have a clearly read word. A labelled set of large photos full of text would close both gaps.
- Text under 16 px on large photos. There are only 56 such lines.
- Any script in particular. The sets with true text are mostly English.
- Other cards. All runs were on an RTX A6000 (compute class 8.6).
- Other plans. Region text and the plate reader were not tested.
- The raw mask agreement bar that keeps FP16 off today. It was not measured again.

## Repeat it

The runner, the comparison and the table scripts are kept beside the answers, in the git-ignored folder
`artifacts_local/reports/engine_baseline_2026-12-24/fp16_ocr/scripts/` (`make_lists.py`, `make_extra_list.py`,
`run_all.sh`, `run_extra.sh`, `run_arm.py`, `compare.py`, `crop_sheet.py`, `score_sheet.py`). They are not in the
repository: they would join `scripts/bench/` in the lane that makes the FP16 change, if the owner decides for it.

1. Start the FP32 arm and the FP16 arm with [`scripts/bench/engine_speed/engine_up.sh`](../../../../scripts/bench/engine_speed/README.md),
   on two port bases. The FP16 arm takes `--env OP_FRAME_ENGINE_OCR_PRECISION=fp16` and one `--overlay` per text
   model, each naming a private copy of the model folder with an FP16 engine built in. The install's own model
   folders are never changed.
2. Check the FP16 arm on its metrics page: `op_frame_engine_model_accuracy_ratio` must carry `precision="fp16"` for
   both text networks.
3. Make the lists (`make_lists.py`, `make_extra_list.py`), then run every list on each arm: FP32 three times and
   FP16 twice, the last run of each with `--reverse` (`run_all.sh`, `run_extra.sh`).
4. `compare.py` writes `results/summary.json` with every number of this file. `crop_sheet.py` and `score_sheet.py`
   make the sheets of the disagreements read by eye.
5. Remove the second engine and its volume.

Everything is under `artifacts_local/reports/engine_baseline_2026-12-24/fp16_ocr/`: `answers/` (one JSON line per
photo, arm and run), `results/summary.json`, `metrics/` (counters before and after, and the FP16 log), `lists/`
and `scripts/`.
