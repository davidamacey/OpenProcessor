# Shippable plate detector (run R-DET)

Decision: pending. This note is the registration, written before any training. The results, the findings and the
decision are added after the run and never change anything registered here.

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
| train | filled in below (section "Train counts") | | | | trains the model |
| validation | 724 | 985 | 841 | 1,034 | picks the best epoch (Ultralytics) and fits the confidence floor |
| test | 2,065 | 2,835 | 2,449 | 2,966 | the bars; never trained on, never used to choose anything |

The validation and test numbers are pinned in the manifest of lane L18-D0 and are re-checked by the fetch run that
adds the train split (the run refuses if they drift). Train counts do not enter any bar; they are written below
before the training starts.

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

## Setup

Filled in when the run starts (commit, image tag, GPU, driver, load average).

## Method

Filled in with the run (the commands are under "Reproduce").

## Results

Not run yet.

## Findings

Not run yet.

## Open issues

- Open Images boxes are not exhaustive; the false-positive check is the registered correction, and its hosted-model
  judgement is itself an approximation (a "yes" from both passes is required).
- The OpenALPR ladder simulates small plates by downscaling close-ups, which is cleaner than a real far-away plate
  (no motion blur, no sensor noise); the fitted heights are therefore optimistic by an unknown amount, and the
  vehicle floor is a starting value for lane L18-M1, not a guarantee.

## Reproduce

Written with the run. The train set fetch and the training command are recorded in "Train counts" and
"Training command" below as they happen.
