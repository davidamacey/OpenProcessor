# Shippable plate detector (run R-DET)

Decision: pending (the owner decides; the numbers say both registered bars are met, see "Results"). The sections
above "Setup" are the registration, written before any training; the results and findings were added after the run
and change nothing registered there.

Status: registered 6 December 2026 (lane L18-R-DET, chapter 18 plan, section 4). Measured at
commit: set in "Setup" when the run starts. Hardware: one RTX A6000 (GPU 0 or 2; GPU 1 is never used).

## Question

Can we ship a small plate detector trained only on public data with permissive terms (Open Images V7, images
listed as CC BY 2.0), good enough that a person only corrects its misses? A photo library reads plate text in two
steps: this detector finds plates on vehicle cuts, then the readers of [identity_text_eval.md](identity_text_eval.md)
read them. The owner's private detector (used for set P in run R7) never ships and is never mounted into this
training.

## Registered before any training

### Data

Open Images V7, class "Vehicle registration plate" (`/m/01jfm_`). The set builder is
`scripts/datasets/fetch_openimages_plate_detector.py` (lane L18-D0), the pin is
`scripts/datasets/manifests/oi_plates_detector.json`.

- Terms: the annotations are CC BY 4.0 (Google LLC); an image is kept only when its own `License` column is
  exactly CC BY 2.0. No warranty per image; the fetcher writes `ATTRIBUTION.csv` (author and original URL per
  image). Source: [Open Images V7 facts and figures](https://storage.googleapis.com/openimages/web/factsfigures_v7.html).
- Rules: an image counts only when a person verified the class present (image-level human label, `Confidence` 1);
  `IsGroupOf` plate boxes are dropped; each kept image yields the whole frame plus one cut per `Car`, `Truck`,
  `Bus` or `Motorcycle` box that holds a plate box (the box grown by 10% a side; a cut whose edge slices a plate
  is dropped). A cut and its frame stay in the file's own split (train, validation or test), and an image id in
  two split files is refused. A frame whose original file (`OriginalMD5`) also appears in a different split is
  dropped from train, so no test or validation photo is trained on under another id.
- Counts (after the filters above):

| Split | Frames | Frame boxes | Cuts | Cut boxes | Role |
|---|---|---|---|---|---|
| train | 5,368 | 7,849 | 5,855 | 6,864 | trains the model (counted 6 December 2026, see "Train counts") |
| validation | 724 | 985 | 841 | 1,034 | picks the best epoch (Ultralytics) and fits the confidence floor |
| test | 2,065 | 2,835 | 2,449 | 2,966 | the bars; never trained on, never used to choose anything |

The validation and test numbers are pinned in the manifest of lane L18-D0 and are re-checked by the fetch run that
adds the train split (the run refuses if they drift). Train counts do not enter any bar; they were counted and written
below before the training starts (the registration of the bars above was committed before the train split was
fetched).

- Supplement: CCPD (MIT, [detectRecog/CCPD](https://github.com/detectRecog/CCPD)) enters training only under bar
  rule 3 below, and never in validation or test.
- Not used: UFPR-ALPR, RodoSol-ALPR, UC3M-LP, Roboflow mirrors (terms, plan section 4.2). The OpenALPR benchmark
  `endtoend` (444 photos, `scripts/datasets/fetch_openalpr_endtoend.py`) is local and numbers-only, never trained
  on; its images and plate strings never enter a tracked file.

### Model and recipe (fixed)

- Trainer: `docker/trainer` through `trainer.run_training` (Ultralytics 8.4.220, `VALID_FAMILIES = {'yolo26'}`),
  started by `scripts/research/identity_text/train_plate_detector.py`, which validates a run spec with the
  trainer's own `parse_and_validate_spec` and builds the `model.train()` arguments with the trainer's own
  `build_train_kwargs`. The same OOM back-off, ONNX export and test-split evaluation as a product run apply.
- Model: YOLO26n from `yolo26n.pt` (Ultralytics assets release `v8.4.0`, SHA-256
  `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`, 5,544,453 bytes), one class (the plate),
  `imgsz` 640.
- Hyperparameters are the repo's `nano` profile (`src/services/training/profiles.py`: `batch` 64, optimizer
  `MuSGD`, `lr0` 0.0054, `momentum` 0.947, `weight_decay` 0.00064, `mosaic` 0.909, `mixup` 0.012, `copy_paste`
  0.075) with `epochs` 100 and `patience` 20, `seed` 20261205, `deterministic` True (the trainer's default).
  All other Ultralytics arguments keep their defaults ([train settings](https://docs.ultralytics.com/modes/train/)),
  including `fliplr` 0.5 (a detector finds the rectangle; it does not read the text) and `close_mosaic` 10. The
  trainer's image-augmentation preset stays off (`augmentation.enabled` false), as in a product run. A unit test
  fails when this table drifts from the profile table.
- Cost: about 2 to 3 hours on one A6000. A run past 6 hours (twice the estimate) stops and reports. One training
  run per registered recipe; bar rule 3 allows exactly one more.

### Scoring protocol (fixed)

- Seen height. A plate's height is its box height in pixels in the image the detector sees: the stored frame or cut
  file scaled by `min(1, 640 / longest side)` (no upscaling). An "eligible" truth box is at least 16 px high
  (the plates a reader can read); smaller truth boxes are neither required nor penalised (a detection that matches
  one is ignored).
- Match. Greedy by descending confidence, one prediction per truth box, IoU at least 0.5 on the stored image.
  Predictions are collected at confidence 0.001. Because matching is greedy from the top, the matches at a floor are
  exactly the prefix of the matches at 0.001, so one pass scores every floor.
- Operating point. The highest confidence floor on the validation **cuts** (the input of inference, plan 4.3)
  where recall of eligible boxes is at least 0.90. If no floor reaches 0.90 the run reports "no floor" and bar 1
  is missed. The same floor is then applied to the test cuts, the test frames and the OpenALPR photos. It is
  fitted once and never refitted on test.
- Intervals. Wilson 95% (`score.wilson`), shown beside each point value. **A bar is on the point value.**

### Bars (fixed, never moved)

1. On the Open Images test split, at the fitted floor, recall at least 0.90 and precision at least 0.90, for
   vehicle cuts and for whole frames reported separately. The bar applies to the cuts. Open Images test boxes are
   not exhaustive, so raw precision is understated. False-positive check, before the bar is judged:
   - Take the false positives of the test **cuts** at the floor: all of them when there are 200 or fewer, else a
     seeded sample (seed 20261205) of 200.
   - Each is shown as the cut with the predicted box drawn. Two independent passes of a hosted vision model
     (fresh context, shuffled order, public photos only, the model named in the results) answer "is the box on a
     real vehicle licence plate: yes, no or unclear". A false positive is "real" only when both passes say yes;
     any other outcome (a no, an unclear, or a disagreement) leaves it a false positive.
   - Corrected precision = (TP + F_total * share_real) / (TP + F_total), where `F_total` is the number of false
     positives at the floor and `share_real` the confirmed share of the checked ones (Wilson interval of the
     share carried through for the interval). Both raw and corrected precision are reported; the corrected value
     is the one judged. Recall is not corrected.
2. On the OpenALPR 444 photos (whole frames; detector box against the hand box, IoU 0.5, same 16 px eligibility,
   the count of ineligible plates reported): recall at least 0.95.
3. A miss on bar 1 or bar 2: add CCPD to the training set (only if owner question 8's recommended answer holds,
   which the owner accepted on 5 December) and train once more with the same recipe. A second miss ships nothing:
   the feature stays unavailable and the owner decides.

mAP50 and mAP50-95 on the test split are reported as information, not bars. No number from the private set is
reported.

### Readable height and the vehicle floor (fixed)

Run on the OpenALPR hand boxes with the readers of run R7 through the product path (the PT-E kit,
`scripts/bench/library_eval_identity_text.py`, and `scripts/research/identity_text/readers.py`):

- Ladder. Each photo is downscaled (`cv2.INTER_AREA`, never upscaled) so its hand-box plate height is each level in
  8, 10, 12, 14, 16, 20, 24, 32 and 48 px; the plate is cut from the hand box on the downscaled photo. A plate
  whose native height is below a level is left out of that level; the count at each level is reported.
- Rate. The exact-match rate (`score.exact` on `text_norm`) of the plate reader, of PP-OCR alone and of the pair's
  chosen text, per level, with Wilson intervals.
- Bars of the fit (the G-1 bars of the plan, as rates): the plate reader 397 of 444 (0.8941); PP-OCR alone 330 of
  444 (0.7432); the pair is held to the plate reader's bar.
- Fit. A reader's fitted height is the smallest level at which its point rate meets its bar and keeps meeting it at
  every higher level. The plate height `h_fit` is the larger of the two readers' fitted heights.
  `IDENTITY_TEXT_READ_MIN_PX` = `h_fit`, and `IDENTITY_TEXT_VEHICLE_MIN_PX` = `ceil(h_fit / 0.06)` (a plate is about
  6% of a car's width; plan section 2.2). If no level qualifies for a reader the constants stay at 16 and 280 and
  the note says so. Lane L18-M1 copies the fitted values; this note only reports them.

### Seeds, outputs, licence

- Seed `20261205` for training, the false-positive sample and any bootstrap. Scoring code:
  `scripts/research/identity_text/detector_scoring.py` and `height_fit.py`; tests in
  `tests/research_scripts/test_plate_detector.py`.
- Raw outputs (predictions, sheets, logs, weights) go to `artifacts_local/research/identity_text_detector/`
  (git-ignored). No image and no plate string enters a tracked file.
- Licence of the result: Ultralytics' terms put models trained with its code under AGPL-3.0
  ([Ultralytics licence](https://www.ultralytics.com/license)); that is compatible with this project's
  AGPL-3.0-or-later. Anyone wanting closed use of the weights needs Ultralytics' Enterprise licence; the model
  card (lane L18-M1) says so, with the Open Images attribution.

## Train counts

Fetched 6 December 2026 by `scripts/datasets/fetch_openimages_plate_detector.py` (lane L18-R-DET), after the
registration commit and before any training. Source files are the V7 download page's files; train adds three
(SHA-256 in the manifest, `scripts/datasets/manifests/oi_plates_detector.json`):

| Source file | Bytes | SHA-256 |
|---|---|---|
| `oidv6-train-annotations-bbox.csv` | 2,258,447,590 | `dfc9637907a6b105f87e435bac91a5ee9b29af3ff8391168f86c1d63879786b6` |
| `oidv7-train-annotations-human-imagelabels.csv` | 2,735,816,020 | `0237e1e4080291b959ceb99484a8f2d723aeeb7d15b2adf60337f2c027174116` |
| `oidv6-train-images-with-labels-with-rotation.csv` | 2,684,720,962 | `5758734fae55dddf7ed6e4505e25a19c45ea5f6cff7f524eae1721b841b98a79` |

After the verified-label, CC BY 2.0 and group-box filters: train 5,368 frames with 7,849 plate boxes and 5,855
vehicle cuts with 6,864 boxes. Train images dropped because the same file is in validation or test: 0. Kept images
that also had a dropped group plate box: 11 (all three splits; 8 in validation and test before train was added).
The validation and test counts and their id digest are unchanged from the pin of lane L18-D0 (the extension check
of the builder passed). Pinned id digest of the whole set: `d69015bff6b5838eac57814cad772e53445b15d131606f35d5e21f44bca4fbf1`.
On disk (git-ignored): 11,223 train, 1,565 validation and 4,514 test image files, 3.5 GB, none missing upstream;
the three source CSVs add 7.7 GB. Every frame's author and original URL are in the set's `ATTRIBUTION.csv`.

## Setup

- Commit: the run's checkout was `c7fda42fa` (branch `int/consolidate`) plus the scoring fix `56e9dd34f` (see
  Findings). Scoring and the ladder ran from that commit's scripts.
- Training (6 December 2026, `logs/train.log`): trainer image `op-local/openprocessor-trainer:w34c-63c7f12bc`
  (Ultralytics 8.4.220, PyTorch 2.15.0+cu132), GPU 0 (RTX A6000, 48 GB), driver 620.70.10. Early stopping ended it
  at epoch 58, the best epoch was 38, 0.997 h (the registered stop was 6 h).
- Scoring: the same trainer image, `docker run --gpus device=0 --cpus 12` (container `op-rdet-score`), under
  `nice -n 19` and `flock -s ~/host-coord/heavy.lock`, GPU 0. Load average at the end of the scoring and ladder
  session: 43.1 / 43.6 / 41.9 (1, 5 and 15 minutes; a shared host, another project's builds and tests were running).
  Accuracy numbers do not depend on load; no timing is reported.
- False-positive check: hosted model `claude-sonnet-5-5` (Claude Sonnet 5.5), two fresh-context passes.
- Ladder: the live stack `op-combined` (health `ready`, version 0.6.0) at `http://127.0.0.1:5403` for PP-OCR
  ("todays"); the plate reader `cct-s-v2-global-model` in a venv outside the repo made from
  `scripts/research/identity_text/requirements.txt` with `onnxruntime` replaced by `onnxruntime-gpu==1.32.0` (as that
  file says for GPU runs) plus `nvidia-cudnn-cu13` 9.29.0.40 (the host has CUDA 13 but no cuDNN), run with
  `CUDA_VISIBLE_DEVICES=0`. The API key was passed in `OP_API_KEY` and is not recorded.
- Raw outputs, all under `artifacts_local/research/identity_text_detector/` (git-ignored): `aggregates.json`
  (and `aggregates_before_correct.json`), `fp_sample.json`, `fp_check/` (the 79 sheets), `fp_pass1_order.json`,
  `fp_pass2_order.json`, `fp_pass1_answers.json`, `fp_pass2_answers.json`, `ladder/aggregates_ladder.json`,
  `result.json`, `logs/` (`train.log`, `score.log`, `ladder.log`, `score_attempt1_oom.log`).

## Method

Training: one command in the trainer image (the coordinator starts it in a GPU window on GPU 0 or 2, never GPU 1).
`$WT` is the checkout holding this lane's merge, `$ART` its `artifacts_local` (the main checkout's, where the set and the weights sit):

```
WT=$(git rev-parse --show-toplevel) ; ART=$WT/artifacts_local
IMG=op-local/openprocessor-trainer:w34c-63c7f12bc    # any trainer image of the current checkout
timeout 21600 docker run --rm --gpus device=0 --shm-size 8g --entrypoint python -w /app -e PYTHONPATH=/app \
  -v $ART/datasets/oi_plate_detector/set:/data/set \
  -v $ART/research/identity_text_detector:/out \
  -v $WT/scripts/research/identity_text/train_plate_detector.py:/work/train_plate_detector.py:ro \
  $IMG /work/train_plate_detector.py --dataset /data/set --out /out --gpu 0
```

`/out` already holds the pinned `yolo26n.pt`; the script checks its SHA-256 and refuses another file, refuses GPU 1,
and refuses a folder that is not the fetched public set. For GPU 2 use `--gpus device=2` and `--gpu 2` together. The
run writes `runs/`, `mlruns/` (a local MLflow file store; no server) and `result.json` (state, test-split
evaluation, checkpoint path) under `/out`. The 6 hour `timeout` is the registered stop at twice the estimate.

Scoring, after the run (all numbers and identifiers only; sheets show public photos):

```
.venv/bin/python scripts/research/identity_text/score_plate_detector.py score --weights <best.pt> \
  --dataset $ART/datasets/oi_plate_detector/set --openalpr <openalpr root> --out $ART/research/identity_text_detector --device 0
# two hosted-model passes over fp_check/ sheets listed in fp_sample.json, then:
.venv/bin/python scripts/research/identity_text/score_plate_detector.py correct $ART/research/identity_text_detector/aggregates.json --checked N --confirmed K
.venv/bin/python scripts/research/identity_text/height_ladder.py <openalpr root> $ART/research/identity_text_detector --stack http://localhost:4603 --device cuda
```

## Results

Registered floor (fitted once on the 773 eligible truth boxes of the validation cuts, never refitted):
**confidence 0.5022** (0.50218). Intervals are Wilson 95%. A bar is on the point value.

| # | Bar | Point value | Wilson 95% | Verdict |
|---|---|---|---|---|
| 1 | Test cuts, recall of eligible boxes at least 0.90 | 0.9024 (1,950 of 2,161) | 0.8891 to 0.9142 | PASS (by 0.0024) |
| 1 | Test cuts, precision at least 0.90, raw | 0.9611 (1,950 of 2,029) | 0.9517 to 0.9686 | PASS |
| 1 | Test cuts, precision at least 0.90, corrected (the judged value) | 0.9788 | 0.9747 to 0.9831 | PASS |
| 2 | OpenALPR 444 photos, recall at least 0.95 | 0.9506 (404 of 425 eligible) | 0.9256 to 0.9675 | PASS (by 0.0006) |

Bar 1 is met on the cuts, as the rule says (the bar applies to the cuts; frames are reported beside them). Bar 2 is met
by one plate: 403 of 425 would have been 0.9482 and a miss. Both lower interval bounds sit under their bars (0.8891 and
0.9256), so the two recall passes are on the point value, as registered, with little margin. Bar rule 3 (CCPD and one
more training run) is not triggered.

Test split at the floor, cuts and frames reported separately (the same floor, not refitted):

| Part | Eligible truths | TP | FN | FP | Recall | Wilson | Precision (raw) | Wilson |
|---|---|---|---|---|---|---|---|---|
| Cuts (2,449 images) | 2,161 | 1,950 | 211 | 79 | 0.9024 | 0.8891 to 0.9142 | 0.9611 | 0.9517 to 0.9686 |
| Frames (2,065 images) | 2,050 | 1,862 | 188 | 74 | 0.9083 | 0.8950 to 0.9200 | 0.9618 | 0.9523 to 0.9694 |

The frames are not subject to the false-positive correction (the registered check takes the cuts only). Frame recall
is above 0.90 as well and the raw frame precision above 0.90, so the frames would pass both on the same numbers.

OpenALPR (whole frames, hand box against detector box, IoU 0.5): 444 photos, **19 plates ineligible** (under 16
seen pixels high, neither required nor penalised), 425 eligible, 404 found.

mAP50 and mAP50-95 on the test split at Ultralytics' default confidence, information only, not a bar (`result.json`,
best epoch 38): mAP50 0.8818, mAP50-95 0.5930, precision 0.9260, recall 0.8237, support 5,801 boxes (frames and cuts
together, every box size, so recall is lower than the 16-pixel-eligible recall above).

### False-positive check

79 test-cut false positives at the floor, which is 200 or fewer, so all 79 were checked (no sample drawn). Each sheet
is the cut with the predicted box drawn in red. Two passes of `claude-sonnet-5-5`, each a fresh-context agent that saw
the 79 sheets in its own order (the sorted ids shuffled with `random.Random(pass number)`: seeds 1 and 2; the orders
are `fp_pass1_order.json` and `fp_pass2_order.json`). Answers ("is the box on a real vehicle licence plate"):

| | Pass 2 yes | Pass 2 no | Pass 2 unclear |
|---|---|---|---|
| Pass 1 yes | 36 | 0 | 10 |
| Pass 1 no | 0 | 24 | 0 |
| Pass 1 unclear | 0 | 1 | 8 |

Pass 1 gave 46 yes, 24 no, 9 unclear; pass 2 gave 36 yes, 25 no, 18 unclear. A false positive is real only when both
say yes: **36 of 79** (share 0.456); the other 43 stay false positives. Corrected precision = (1,950 + 79 x 36/79) /
(1,950 + 79) = 1,986 / 2,029 = **0.9788** (interval 0.9747 to 0.9831, the Wilson interval of the share carried
through); raw precision 0.9611.

### Readable height and the vehicle floor

Run on the 444 OpenALPR hand boxes, readers read through `read_plates.make_reader`: PP-OCR through the stack ("todays")
and the plate reader `cct-s-v2-global-model`. Exact match on `text_norm`, Wilson 95% beside each rate. N is the number
of plates tall enough at that level (a plate whose native height is below the level is left out).

| Level (px) | N | Plate reader exact | Wilson | PP-OCR exact | Wilson |
|---|---|---|---|---|---|
| 8 | 444 | 0.0450 (20) | 0.0293 to 0.0685 | 0.0203 (9) | 0.0107 to 0.0381 |
| 10 | 444 | 0.2185 (97) | 0.1825 to 0.2592 | 0.1847 (82) | 0.1513 to 0.2234 |
| 12 | 444 | 0.3784 (168) | 0.3345 to 0.4244 | 0.3288 (146) | 0.2868 to 0.3738 |
| 14 | 444 | 0.4730 (210) | 0.4270 to 0.5194 | 0.4324 (192) | 0.3871 to 0.4789 |
| 16 | 444 | 0.6532 (290) | 0.6077 to 0.6959 | 0.5608 (249) | 0.5143 to 0.6063 |
| 20 | 436 | 0.8303 (362) | 0.7922 to 0.8626 | 0.7202 (314) | 0.6763 to 0.7603 |
| 24 | 411 | 0.8929 (367) | 0.8593 to 0.9193 | 0.7835 (322) | 0.7411 to 0.8206 |
| 32 | 326 | 0.9233 (301) | 0.8892 to 0.9475 | 0.7975 (260) | 0.7506 to 0.8376 |
| 48 | 197 | 0.9594 (189) | 0.9219 to 0.9793 | 0.8426 (166) | 0.7853 to 0.8869 |

Bars of the fit: plate reader 0.8941 (397 of 444), PP-OCR 0.7432 (330 of 444). The plate reader first reaches its bar at
**32 px** (24 px gives 0.8929, 367 of 411: 0.0012 under the bar, one or two plates). PP-OCR reaches its bar at
**24 px** (0.7835) and keeps it at 32 and 48. `h_fit` is the larger, 32. Fitted constants:

- `IDENTITY_TEXT_READ_MIN_PX` = **32**
- `IDENTITY_TEXT_VEHICLE_MIN_PX` = ceil(32 / 0.06) = **534**

Both readers fitted a level, so the starting values 16 and 280 are not used. The pair's chosen-text row is not produced
(see Open issues).

## Findings

- **Both registered bars are met on the point value, and the detector is a ship candidate on the registered
  evidence.** Raw precision (0.961) already clears 0.90, so the verdict on bar 1 does not depend on the hosted-model
  false-positive check; only the corrected figure does. Recall is the tight side: 0.9024 on the cuts and 0.9506 on
  OpenALPR, each within 0.003 of its bar with a lower interval bound below the bar. A reader should treat "met" as "met
  with little margin", not as comfortably above.
- The false-positive check shows the Open Images labels are not exhaustive: 36 of 79 false positives (46%) were judged
  real plates by both passes. A further 10 got one yes and one unclear. Taking those as real as well would raise the
  corrected precision, never lower it, so the registered rule (both must say yes) is the conservative one.
- The fitted readable height is 32 px for a plate, and 534 px for a vehicle (a plate is about 6% of a car's width). The
  plate reader's 24 px rate (0.8929) misses its bar by 0.0012, so the fitted height sits right at a step; it is a
  starting value for lane L18-M1 (see Open issues on downscaled close-ups).
- Scoring script bug found and fixed by this run (commit `56e9dd34f`): the first scoring attempt died with a CUDA
  out-of-memory error on the test cuts (`logs/score_attempt1_oom.log`). Ultralytics predicts a list source as one batch
  (the `batch` argument is not applied to a list), so 2,449 images needed about 40 GB at once; the 841 validation cuts
  fitted by luck (about 19 GB). The predictor now runs chunks of 16 images (a test fails against the old code). The
  validation fit and every number above come from the repaired run; no number from the failed attempt is used. Single
  image and 16-image predictions of the same images gave the same box counts.
- No bar rule 3 action is needed. No second training run was started.

## Open issues

- Both recall bars are met by a hair on the point value (0.9024 against 0.90 and 0.9506 against 0.95) with the lower
  interval bound under the bar; a different seed, a longer run or a repeat of the whole recipe could land on either
  side. One training run was done, so training-to-training spread is unmeasured.
- The scoring and the ladder needed local fixes to run (the chunked predictor, a venv with `onnxruntime-gpu` and cuDNN
  because the host has no cuDNN and a CPU-only PyTorch). The run recipe in "Reproduce" records them; `Method` still
  shows the plain commands of the registration.
- Open Images boxes are not exhaustive; the false-positive check is the registered correction, and its hosted-model
  judgement is itself an approximation (a "yes" from both passes is required).
- The OpenALPR ladder simulates small plates by downscaling close-ups, which is cleaner than a real far-away plate
  (no motion blur, no sensor noise); the fitted heights are therefore optimistic by an unknown amount, and the
  vehicle floor is a starting value for lane L18-M1, not a guarantee. The readers upscale a crop under their own
  minimum height (the plate profile's `text_crop_min_height`), so a very small plate is read from an upscaled crop,
  as in the product.
- The ladder script reports the two readers; the pair's chosen-text row of the registration is not produced by it
  (the pair rule lives in `src/domain/text_consensus.py` and needs the product's reading objects). The bar of the
  fit is the plate reader's own rate either way.

## Model card

The card that ships beside the weights is `scripts/release/onnx_asset_cards/identity_text_detector.md` (the release
asset `identity_text_detector.MODEL_CARD.md`); this section is its summary. Data and counts: the three tables
above (Open Images V7 only, CC BY 2.0 images, CC BY 4.0 annotations; the author and original URL of every image
are in the `ATTRIBUTION.csv` released with the weights). Licence: AGPL-3.0 (base `yolo26n.pt` AGPL-3.0,
Ultralytics 8.4.220). Recipe, bars and results: "Registered before any training" and "Results". Operating point:
confidence floor 0.5022. Known limits: the country mix of Open Images, plates under 16 px high at the 640 px input
(readers need about 32 px of plate height), night photos and heavy angles, and the non-exhaustive labels.
**Intended use: reading plates in your own photos. It is not for surveillance and not for a lookup of owners.**
The weights are released with the attribution file; this note asserts nothing more about whether weights are an
adaptation of the training images (the law differs by jurisdiction). Release assets are built locally by
`scripts/release/publish_onnx_assets.py`; nothing is published until the owner says so, and the install pins the
released ONNX by SHA-256 (`export/export_identity_text_detector.py`).

## Reproduce

1. `scripts/datasets/fetch_openimages_plate_detector.py --cache-dir $ART/datasets/oi_plate_detector --splits train validation test --images-out $ART/datasets/oi_plate_detector/set --manifest scripts/datasets/manifests/oi_plates_detector.json`
   (resumable; the run verifies the pin and refuses drift in validation or test). OpenALPR: `scripts/datasets/fetch_openalpr_endtoend.py`.
2. The training command under "Method".
3. Scoring, as run (the host `.venv` has a CPU-only PyTorch, so the GPU run is inside the trainer image; `$WT` and
   `$ART` as under "Method"; the container user is the image's own `appuser`, uid 1000):
   ```
   timeout 1800 nice -n 19 docker run --rm --name op-rdet-score --user 1000:1000 --gpus device=0 --cpus 12 --shm-size 8g \
     --entrypoint python -w /work -e PYTHONPATH=/app -v $WT/scripts:/work/scripts:ro \
     -v $ART/datasets/oi_plate_detector/set:/data/set:ro -v $ART/datasets/openalpr_endtoend:/data/openalpr:ro \
     -v $ART/research/identity_text_detector:/out $IMG /work/scripts/research/identity_text/score_plate_detector.py score \
     --weights /out/runs/identity_text_detector/weights/best.pt --dataset /data/set --openalpr /data/openalpr --out /out --device 0
   ```
4. The false-positive check: two fresh-context passes over the sheets in `fp_check/`, each in its own seeded order,
   then `score_plate_detector.py correct $ART/research/identity_text_detector/aggregates.json --checked 79 --confirmed 36`
   (run with the host `.venv/bin/python -I`; the tally of the two answer files is "both said yes").
5. The ladder, as run: a venv outside the repo (`python3.12 -m venv <venv>`; `pip install -r
   scripts/research/identity_text/requirements.txt`; replace `onnxruntime` by `onnxruntime-gpu==1.32.0`; add
   `nvidia-cudnn-cu13`, link `libcudnn.so` to `libcudnn.so.9` in its `nvidia/cudnn/lib` and put that folder on
   `LD_LIBRARY_PATH`), with the live stack up (`OP_API_KEY` in the environment, never on the command line):
   ```
   CUDA_VISIBLE_DEVICES=0 OP_API_KEY=... <venv>/bin/python -I scripts/research/identity_text/height_ladder.py \
     $ART/datasets/openalpr_endtoend $ART/research/identity_text_detector/ladder \
     --readers todays,cct-s-v2-global-model --stack http://127.0.0.1:5403 --device cuda
   ```
   Tests of the helpers: `tests/research_scripts/test_plate_detector.py`; of the set builder:
   `tests/datasets/test_fetch_openimages_plate_detector.py`.

Raw outputs: archived privately, outside the repository.
