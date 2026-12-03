# Run RV6: trackers, face path, detection interval and precision of the video engine

Registered 2 December 2026 on branch `lane/c14-rv6` (base `ac852e046`), before anything was scored. Hardware: one RTX A6000
(GPU 2 of the development host), the DeepStream 9.2 image of run RV5 (`video_engine.md`). By the DeepStream licence
(container clause 4.g, SDK supplement 3.I) this note carries no DeepStream timing and no per-arm number: it states the
Decision and each arm's pass or fail against the bars. Per-arm numbers stay in the private bundle (coordinator ruling,
2 December). Public data only: video set V (`scripts/datasets/manifests/video_set_v.json`) and COCO 2017 val.

Decision: pending (stage A scored, owner asked; see Results).

## Question

Which tracker configuration, detection interval, face path and precision per detector should the video engine run, so
that a face track never holds two people (purity first), appearances are found, and the detectors cost the least?

## Arms

| Factor | Arms |
|---|---|
| Tracker | NvDCF without ReID (`config_tracker_NvDCF_perf.yml`), NvDCF with ReID (`config_tracker_NvDCF_accuracy.yml` with NVIDIA's ReIdentificationNet), NvSORT (`config_tracker_NvSORT.yml`), IOU (`config_tracker_IOU.yml`); each is NVIDIA's sample file from the pinned image with `checkClassMatch: 1`; every other changed key is listed in Decision with its reason |
| Face path | P: SCRFD 10G as a secondary detector on the object detector's `person` boxes, after the tracker (a face carries its person's track); F: SCRFD as a second primary detector on the whole frame, before the tracker (a face is tracked itself) |
| Interval | the object and face detectors run every 1st, 2nd, 3rd and 5th frame (`interval` 0, 1, 2, 4); 30 fps clips take 1, 60 fps clips 3 for the same inference per second |
| Precision | FP16 against INT8 per detector, from the explicitly quantised graphs of L-VM part 1 (`network-mode=0` on the Q/DQ graph) |

Staging, no full factorial: A is the four trackers by the two face paths at interval 1 and FP16 (8 runs); B is the two
best arms of A at intervals 0, 1, 2 and 4; C is INT8 against FP16 on B's best arm.

## Data

- Video set V, the 91 clips with judged people (`people_spans` not empty; all have a 30 fps phone H.264 derivation, two
  also a 60 fps one), 2,598 judged frames (one every 2 s), 1,694 of them with at least one judged person letter, 511
  judged person letters. The four film subjects (long films, truth in several chunks) are not in this run.
- Face boxes with identities (DV14c, round 2): SCRFD faces of path F, FP16, interval 0, score at least 0.5 (the face graph applies the photo engine's face threshold itself, so no arm sees a box below it), at every judged frame of
  those clips, each as a saved crop with its size. Two judges per clip give every crop an identity of their own naming
  (`P1`, `P2`, ..., consistent within the clip), `not_face` or `too_small_or_blurred`; the identities of the second judge
  are renamed onto the first by best one-to-one agreement per clip and a Sonnet adjudicator settles the crops they still
  label differently. Identity truth is defined up to a renaming, so every identity measure is permutation-invariant.
  Only crops of at least 40 px (short side, the product's minimum face size) are scored; smaller crops and
  `too_small_or_blurred` ones are ignore regions (an arm box on one is neither a hit nor a false positive), and the
  share of each class above and below 40 px is reported with every arm. A judged identity with no proposed box is a
  miss charged to every arm alike and reported as the recall floor.
- COCO 2017 val (public, 5,000 photos, `instances_val2017.json`) for the object detector's recall, FP16 against INT8;
  photos that the INT8 calibration used are left out.

## Metric

CLEAR MOT (Bernardin and Stiefelhagen 2008) and identity measures (Ristani et al. 2016) through `motmetrics` 1.4.0 on
the judged frames: IDF1, IDP, IDR, MOTA and ID switches. Distance is 1 - IoU, NaN below IoU 0.5; `update()` runs on
every judged frame, those without truth or hypotheses included. Face tracks: purity (the share of a track's labelled
boxes carrying the track's majority identity, overall and the minimum over tracks), judged appearances covered (at least
half of an appearance's judged frames have an arm box with IoU of at least 0.5), tracks per appearance. Object recall at
IoU 0.5 and 100 detections per photo by `pycocotools` 2.0.11 at the deployed threshold. Rates carry a 95 percent Wilson
interval; differences a paired bootstrap of 10,000 resamples, seed 14. Detector cost is a count (frames inferred per
second of media), never a timing. Rank: purity bar, then IDR, then cost.

## Bars (fixed at registration, never moved)

| Bar | Value |
|---|---|
| Track purity | at least 0.99 |
| Judged appearances covered | at least 0.90 |
| Tracks per appearance | at most 2 |
| INT8 is the default for a detector | recall drops at most 0.01 (COCO val for objects, judged face boxes for faces) and its stage is at least 1.2 times faster (a private timing row in an exclusive window) |
| Path F replaces P | only if P misses more than 0.05 of the judged faces F finds and F keeps every bar |

The join of tracks to the same actor's stills (RV3's fourth bar) needs the photo stack: it is the gate's `people` row.

## Setup

| Item | Value |
|---|---|
| Image | the pinned DeepStream 9.2 image of RV5 (`video_engine.md`, Setup), the long-lived container on GPU 2 |
| Spike | RV5's spike with the face paths, `--tracker`, `--interval`, `--precision`, a per-frame dump (detector, track, parent track, class, box, score) and one-frame streams for JPEG photos; out of tree in the private bundle |
| Detectors | L-VM part 1's graphs (`pytorch_models/video/manifest.json`, re-exported on 2 December so SCRFD carries the `value_info` fix): YOLO26 small and SCRFD 10G, `fp32` built as FP16 (`network-mode=2`) and the Q/DQ graph built with `network-mode=0` (TensorRT runs Q/DQ layers in INT8 by itself; the engine's own renderer does the same). Object threshold 0.25, face threshold 0.5 (applied in the graph) |
| Face class | the spike's SCRFD parser writes class 80, so the tracker (`checkClassMatch: 1`) never mixes a face with a person |
| Batching | one source at a time (K = 1, engine batch 4), so `interval` counts one stream's frames; `nvinfer` counts batches, and the engine's full slots approximate the same |
| Tracker files | NVIDIA's samples from the image, unchanged (`checkClassMatch: 1` is already their value) except NvSORT's `minTrackerConfidence` (see Deviations); the ReID arm replaces the sample's `tltEncodedModel`, `tltModelKey` and `modelEngineFile` with `onnxFile` (NVIDIA's ReIdentificationNet ONNX) and its own engine path, nothing else |
| Run | `scripts/research/video/trackers_eval.py score` per arm, `coco` for object recall, `rank`, `decide`; `.venv/bin/python -m pytest tests/research_scripts/test_trackers_eval.py` for the helpers |

## Deviations from the card, and why

- DV14c round 1 gave the judges the set V letters of the frame to choose from and failed its stop rule (72 percent
  `none`, caused by that protocol: the letters have no picture behind them and a frame cannot use more of them than set V
  named). Round 2 replaces it with per-clip identities of the judges' own naming and a 40 px scoring floor (Data above).
- The DV14c proposals are at score 0.5, not 0.3: the SCRFD graph applies the photo engine's face threshold itself.
- The Q/DQ graphs build at `network-mode=0`, not 1: the engine renderer's reading of the nvinfer page (explicit quantisation needs no
  precision flag and no calibration file), and the INT8 COCO run below differs from FP16, which shows the graph is not the FP16 one.
- NvSORT's sample file sets `minTrackerConfidence: 0.8216`; with it the tracker writes no object at all (the first NvSORT
  runs gave zero objects on all 91 clips, exit code 0, nothing logged). One short clip, same spike, key changed only:
  0.4 and 0.0 emit objects, 0.6 and 0.8 emit none, so the tracker confidence NvSORT carries lies between 0.4 and 0.6 and
  the sample's value drops every target into shadow tracking, where nothing is reported. The key is listed for NvDCF only
  in the [nvtracker page](https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvtracker.html)
  (DeepStream 9.2, "Configuration Parameters"); the IOU sample has no such key. The NvSORT arms run with it at 0.0, every
  other key as NVIDIA's sample.
- The first scoring pooled track numbers across clips, but the dump numbers tracks per clip (196 of 411 numbers of one
  arm recur in several clips), so purity counted pure tracks of different clips as impure ones. Purity is now keyed by
  clip and track number.
- Set V's four film subjects (long, truth in several chunks) are not in the people arms; the 91 phone-class commons clips are.

## Results

Stage A scored 3 December 2026 (numbers stay private; B and C not run yet):

| Arm (face path F; P fails the coverage bar in every tracker) | Purity 0.99 | Coverage 0.90 | Tracks per appearance 2 |
|---|---|---|---|
| NvDCF without ReID | fail as counted, see below | pass | pass |
| NvDCF with ReID | fail | pass | pass |
| NvSORT (`minTrackerConfidence` 0.0) | fail as counted | fail | pass |
| IOU | fail | fail | pass |

No arm passes purity as the scorer counts it. A hand check of the 26 impure tracks of NvDCF without ReID (path F) found that
most of the impure boxes are the judges' naming errors (the same face under two names, non-faces, blurs), not tracker
merges, so purity on this truth is a noisy lower bound; the card sends the case to the owner. The Decision stays pending.
