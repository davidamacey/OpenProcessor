# v0.8.0 plan 14: tracker identity: appearance re-identification, per-class tracking, more association modes, and a side-by-side tracker comparison

Status: **plan only; nothing here is built.** Written 11 Dec 2026 on `int/v080` at `4d41f54ac7` (lane
`v8-tracker-plan`), from the owner's ask of 11 Dec: bring the Rust video tracker up to the owner's production tracker
(NVIDIA's NvDCF **with** a ReID appearance model), add the open trackers worth having, and compare every tracker side
by side on truth. A fresh implementation agent executes a card of section 9 from this file plus the files that card
names. Paths are under `engine/crates/` unless they start at the repository root or with `docs/`, `scripts/`,
`tests/`, `export/` or `models/`. Marks: **[E]** measured or read (source given), **[P]** this plan's design or
arithmetic, **[U]** unknown until a lane or a wave measures it. Codes are local to this file: gaps G1 to G12, arms A0
to A9, sets S-face, S-vehicle, S-person, S-clean, lanes TK1 to TK9, wave rows R1 to R8.

**Rules this plan keeps.**

- **No DeepStream figure** in this file or any tracked file (plan 05 §5.6): no timing, accuracy or agreement number
  of NVIDIA's tracker, and no ranking of a comparison with it. A row against DeepStream is named here with its
  method, never its number; its result stays in the coordinator's private notes.
- **Public documentation only.** Everything said here about NvDCF, NvDeepSORT, NvSORT and the ReID module comes from
  NVIDIA's public Gst-nvtracker page (DeepStream 9.2) and the sample configuration files NVIDIA ships with the SDK
  (key names and values only). Nothing comes from reading NVIDIA's binaries: the DeepStream licence forbids reverse
  engineering, and some private notes the owner keeps describe such reading; no detail of that kind is used here or
  may be used by a lane. Where the page is silent, the choice is this plan's own, marked [P], with the published
  open-source tracker it follows.
- **The owner's production app is private.** This file states only what the brief itself states about it (NvDCF with a
  ReID block; a PE-Core-B16 appearance encoder, 768-d, landscape 192 x 256 input, against NVIDIA's person-trained
  ReIdentificationNet) and the public NVIDIA key names its configuration uses. No path, class name, measured number
  or file content of it is copied. Lanes never read it.
- **Licences checked per source** (section 2.3). Ported algorithms carry a header with the source repository, its
  licence and commit, and an `ATTRIBUTION.md` entry in the same commit.

## 0. The user's job

A user puts videos into the library or a project. The engine finds people, vehicles and faces with the existing
detectors, and the tracker turns those per-frame boxes into **identities**: one track per object for as long as it is
in view, not restarted after an occlusion, not duplicated while it is visible, not swapped with a neighbour. Tracks are
what search finds ("the clip where this car appears", "every video of this person"), what video stills and their
boxes carry into labeling (plan 13 §4.10), and what a cluster of one object's crops is built from. A swapped or split
track puts two objects in one cluster or one object in two, so the user labels the same thing twice or labels a
mixture, and the trained model learns from that.

People and vehicles behave differently:

- **Box shape.** A person's box is tall (height over width about 2 to 3); a car's is wide; a truck's or bus's aspect
  ratio changes as it turns. A filter whose noise does not scale with the box mispredicts small far objects and large
  near ones alike.
- **Speed and motion.** Vehicles move fast and straight on roads and stop at lights; people move slowly and change
  direction; handheld phone video adds camera motion to both.
- **Occlusion.** Vehicles occlude each other in queues and roundabouts for many frames, at nearly the same box size, so
  overlap alone swaps them; people cross, group and leave the frame and come back.
- **Appearance.** A vehicle's appearance is stable (colour, shape) but many vehicles look alike; a person's appearance
  changes with pose but clothing is distinctive; a face has a dedicated identity embedding the engine already computes
  (ArcFace).

So the tracker needs per-class settings and an appearance (ReID) term, and which association works best for each
class is a measured question, not a choice made once for all classes.

## 1. Audit: what runs today [E]

### 1.1 `gpu_track` (read at `4d41f54ac7`)

| Part | File | What it does | Source it follows |
|---|---|---|---|
| Boxes | `gpu_track/src/bbox.rs` | `BBox` top-left, width, height in pixels | |
| Filter | `gpu_track/src/kalman.rs` `BboxKalman` | the documented SIMPLE estimator: state `{x, y, w, h, dx, dy}`, constant velocity, fixed noise from `processNoiseVar4Loc/Size/Vel`, measurement variance `measurementNoiseVar4Detector` or `...Tracker`; initial covariance its own choice (stated in the module) | Gst-nvtracker "State Estimator"; SORT |
| Pair score and matcher | `gpu_track/src/assoc.rs` | IoU, size similarity (smaller area over larger), weighted sum with floors, a visual term when a visual tracker located the target; **greedy** matching best score first (not Hungarian; its test shows the difference) | Gst-nvtracker "Data Association" ("each stage uses greedy matching") |
| Lifecycle | `gpu_track/src/lifecycle.rs` | tentative, active, inactive (shadow), terminated; `probationAge`, `earlyTerminationAge`, `maxShadowTrackingAge`, `minTrackerConfidence`; the service's expiry net (`TRACK_EXPIRY_FRAMES` 150, must exceed the shadow age) | Gst-nvtracker "Target Management" |
| Tracker | `gpu_track/src/sort.rs` `SortTracker` | predict, visual localize, association (greedy, or the three-stage cascade: confirmed detections against validated targets with the full score, tentative detections against active targets on IoU, confirmed detections against probation targets on IoU), a **recovery stage** of its own (by overlap; where last seen, OC-SORT's observation-centric recovery; bounded by `RECOVERY_MAX_AGE` 15 detector frames, ByteTrack's lost-track buffer), lifecycle, spawn with `minIouDiff4NewTarget`, report | Gst-nvtracker; SORT; OC-SORT; ByteTrack |
| Visual tracker | `gpu_track/src/visual.rs` (`Visual` seam), `gpu_track/src/dcf/` | the correlation-filter tracker (ColorNames and HOG features, `featureImgSizeLevel`, `filterLr`, `filterChannelWeightsLr`, `gaussianSigma`), on the host (`CpuBackend`) or on the card (feature `device`, `DcfKernels`); its response is the pair's visual similarity and a second Kalman measurement | Gst-nvtracker "NvDCF Visual Tracker" |
| Configuration | `gpu_track/src/config.rs` `TrackerConfig::parse` | the OpenCV YAML subset DeepStream reads; groups `BaseConfig`, `TargetManagement`, `DataAssociator`, `StateEstimator`, `VisualTracker`; `TrajectoryManagement` skipped whole; **fails closed** on any unknown key or group | Gst-nvtracker "Configuration File Settings" |

What the parser refuses today, by line and reason (`config.rs`):

- `stateEstimatorType` other than 1: "only the simple bbox filter (1) is implemented";
- `useAspectRatio: 1`: "the aspect-ratio state is not implemented";
- `noiseWeightVar4Loc` or `noiseWeightVar4Vel` at 0 or above: "height-proportional noise is not implemented";
- `dataAssociatorType` other than 0, `visualTrackerType: 1` (legacy NvDCF), `vpiBackend4DcfTracker: 2` (PVA);
- a `ReID:` group: "unknown group ReID" (there is no ReID at all);
- any key NVIDIA's NvDeepSORT and NvSORT samples add (`thresholdMahalanobis`, `minMatchingScore4ReidSimilarity`,
  `matchingScoreWeight4ReidSimilarity`, `usePrediction4Assoc`): "unknown key".

**One configuration for every class.** `frame_engine/src/video/wiring.rs` `tracker_config` parses one file,
`engine/video_engine/configs/tracker_nvdcf_perf.yml` (NVIDIA's NvDCF perf sample, Apache-2.0, read with
`include_str!`), applies the adopted rules (`age_skipped_frames`, recovery by overlap and where last seen; plan 05
§3.5) and builds one `SortTracker` per video (`video/analyser.rs` `stages`). Faces are a class of their own
(`AnalyserConfig::face_class`, one past the detector's labels) inside that same tracker, separated from objects only
by `checkClassMatch: 1`. People, cars, buses and faces therefore share every threshold, every noise value and the same
visual-tracker feature size.

**Settings** (`frame_engine/src/video/settings.rs`): `OP_VIDEO_TRACKER` (`nvdcf` default, `sort`),
`OP_VIDEO_TRACKER_FEATURE_LEVEL` (1 to 5, overrides `featureImgSizeLevel`), `OP_VIDEO_FACE_TRACKING` (`adopted`
default, `previous` = the file's keys alone). None is in `env.template`; they are research arms.

**Where the tracker runs** (`video/analyser.rs`): the track thread (`TrackHalf::track`) waits for the detectors'
answers, settles them into `Detection`s (`settle`: objects then faces, landmarks dropped), and steps the tracker on
the resident frame (`TrackHalf::step`, through `TrackCard::step_with` when the visual tracker is on). The track side
makes **no model call** today; the decode side submits the detector calls (`FrontCard::submit`). With the visual
tracker off, a non-detector frame gets no slot and a detector frame's slot is released once its calls and still are
queued.

### 1.2 What the truth says today [E]

- **Set V, run RV6, 91 clips** (`docs/research/video_trackers.md`; scored by `scripts/research/video/trackers_eval.py`
  and `video_gate.py`): face boxes with identities of the judges' own naming, one judged frame every 2 s, 40 px and
  96 px readings, the original and the extended truth (round 3), and two clocks (the registered one and the container
  clock of `clock_correction.json`). **It holds identity truth for faces only.** People are judged as letters per
  frame without boxes; there is no vehicle identity truth in set V at all.
- **After lane v8-video-interval** (plan 05 §3.5): coverage 0.937, purity 0.985, tracks per appearance 1.246 (native,
  extended truth, 40 px, corrected clock). The splits that remain are named there: "rebirths after cuts and
  re-entries elsewhere need appearance re-identification". The replay fixtures of those splits are in
  `gpu_track/tests/fixtures/` (`split_rebirth_{1,2,3}.jsonl`, `split_duplicate_{1..5}.jsonl`,
  `recovery_other_person.jsonl`, `crossing.jsonl`).
- **No figure for vehicles or for people's tracks exists** in the repository. A vehicle or person tracker decision
  needs a new truth set (section 6).

### 1.3 What the owner's production tracker adds (public key names only)

From the brief and the public NVIDIA keys the owner's configuration sets: an NvDCF tracker (visual tracker on, ColorNames
and HOG) with a `ReID:` group whose encoder is a PE-Core-B16 image tower producing 768-d features from a landscape
192 x 256 crop, L2-normalised (`addFeatureNormalization`), squashed rather than letterboxed (`keepAspc: 0`), with a
per-target gallery (`reidHistorySize`) and ReID features handed out per object (`outputReidTensor`). Its association
weights the visual term above IoU, for dense traffic where overlap alone swaps neighbours. NVIDIA's motion-based
re-association (`enableReAssoc`) is not switched on there. Its NvDeepSORT and NvSORT variants use NVIDIA's REGULAR
estimator with `useAspectRatio: 1` and height-proportional noise (`noiseWeightVar4Loc`, `noiseWeightVar4Vel`), which
is exactly what our parser refuses (1.1).

**The encoder.** PE-Core-B16 is Meta's Perception Encoder, core variant, ViT-B/16 (public weights, Apache-2.0; section
2.3), used **zero-shot** as an appearance embedding, not a model fine-tuned on a ReID set. The engine already serves
the larger PE-Core image tower natively (`vit_rs`; `frame_engine/src/models/pe.rs`: `pe_image_encoder` at 336 and
`pe_crop_encoder` at 224, one weight file, 1024-d output), so the B16 tower is the same family at a smaller size.
NVIDIA's ReIdentificationNet is a ResNet-50 person model (256 x 128 input) trained on person ReID data.

## 2. Documented patterns and sources, read first

### 2.1 NVIDIA's documented tracker (public page, DeepStream 9.2) [E]

From the Gst-nvtracker page (https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvtracker.html,
read 11 Dec 2026):

- **State estimator.** `stateEstimatorType` is "DUMMY=0, SIMPLE=1, REGULAR=2, SIMPLE_LOC=3". SIMPLE has 6 states
  `{x, y, w, h, dx, dy}`; REGULAR has 8, adding `dw, dh`; SIMPLE_LOC has 4, `{x, y, dx, dy}`. With `useAspectRatio`
  the filter "uses the aspect ratio a and its velocity in place of w and dw" (mainly for NvDeepSORT).
  `noiseWeightVar4Loc` and `noiseWeightVar4Vel` are weights that, when set, make the location and velocity noise
  proportional to the box height. **The page gives no formula** (G3 below takes DeepSORT's published one).
- **ReID.** `reidType` is "DUMMY=0, NvDEEPSORT=1, Reid based reassoc=2, both NvDEEPSORT and reid based reassoc=3".
  For NvDeepSORT association the **detections** are cropped and resized to the network input (`inferDims`,
  `keepAspc` choosing whether the aspect is kept); for re-association the **targets'** features are extracted
  before a target is lost, every `reidExtractionInterval` frames (`TrajectoryManagement`). Each target keeps a
  gallery of recent features (`reidHistorySize`). The similarity of a detection and a target is the **maximum cosine
  similarity** (dot product of L2-normalised features) between the detection's feature and the target's gallery, in
  [0, 1]; `addFeatureNormalization` normalises an encoder output that is not. Defaults in the key table: `reidType`
  0, `reidFeatureSize` 128, `reidHistorySize` 100, `addFeatureNormalization` 0, `keepAspc` 1, `outputReidTensor`
  0; the inference keys (`batchSize`, `networkMode`, `inferDims`, `colorFormat`, `offsets`, `netScaleFactor`,
  `onnxFile`, `modelEngineFile`) are the "Model Inference" module's.
- **Score.** The pair score is the weighted sum of IoU, size similarity, ReID similarity and visual similarity, each
  with its own floor. The ReID keys are `matchingScoreWeight4ReidSimilarity` and `minMatchingScore4ReidSimilarity`
  in NVIDIA's shipped NvDeepSORT sample; the key table of the page spells the weight
  `matchingScoreWeight4ReIDSimilarity` (TK2 reads the page and the sample again and accepts exactly NVIDIA's
  spellings, no others).
- **NvDeepSORT.** A detection-target pair is gated by the **Mahalanobis distance** of the detection to the target's
  predicted state and its uncertainty (`thresholdMahalanobis`); ReID similarity as above; NVIDIA's cascaded
  association replaces DeepSORT's matching by track age.
- **Re-association** (`enableReAssoc`, "motion-based target re-association", needs the state estimator) with
  `TrajectoryManagement` keys for tracklet matching (`minTrackletMatchingScore`, `matchingScoreWeight4TrackletSimilarity`,
  trajectory projection lengths and noise scales, angle, speed and size similarity floors, a time search range). The
  page documents these at the parameter level only, not the algorithm.
- **Per-class configuration: none.** One configuration per tracker instance; sub-batches split by stream, not by
  class; `checkClassMatch` only keeps classes from associating.

NvDeepSORT's gate, from the same page: `dist_ij = (D_i - Y_j)^T S_j^-1 (D_i - Y_j)` over the detection and the
target's predicted measurement and its covariance; `thresholdMahalanobis` defaults to -1 (off) and counts as set above
0; the page recalls the original DeepSORT value 9.4877 (the 95 % chi-square bound for 4 degrees of freedom). The page's
re-association describes five steps (tracklet prediction in shadow mode, ReID extraction, target id acquisition,
tracklet matching, tracklet fusion) with `totalScore = w_1 * IoU + w_2 * reidSimilarity`, and needs the state
estimator. **The page has no accuracy table** of NVIDIA's trackers on MOT17 or any set; it compares them only
qualitatively. Its two tables disagree on the default of `minMatchingScore4ReidSimilarity` (0.0 in the data
associator's table, 0.8 in re-association's); our files always set it explicitly.

### 2.2 Open-source trackers and ReID projects (survey of 11 Dec 2026)

Licences from each repository's LICENSE file (GitHub API SPDX id, checked against the text where the API says
NOASSERTION); activity from the last push date. Numbers are HOTA / IDF1 / MOTA on the test split as the paper (P) or the
README (R) reports them, with the publicly available detections of each paper's own detector (mostly YOLOX), so they
rank methods, not what our detector will give. They are other projects' figures, quoted with their source; none is
ours.

| Tracker | Repository, licence, last push | Paper | What it adds over SORT | MOT17 | MOT20 | DanceTrack |
|---|---|---|---|---|---|---|
| ByteTrack | [ifzhang/ByteTrack](https://github.com/ifzhang/ByteTrack), **MIT**, Jun 2024 (stale) | Zhang et al., ECCV 2022, arXiv 2110.06864 | low-score detections associated in a second pass; lost-track buffer | 63.1 / 77.3 / 80.3 (P) | 61.3 / 75.2 / 77.8 (R) | |
| BoT-SORT | [NirAharon/BoT-SORT](https://github.com/NirAharon/BoT-SORT), **MIT**, Aug 2024 (stale) | Aharon et al., arXiv 2206.14651 | Kalman state with width and height (not aspect), camera motion compensation, IoU-gated ReID fused by minimum cost | 65.0 / 80.2 / 80.5 with ReID (P); 64.6 / 79.5 / 80.6 without (R) | 63.3 / 77.5 / 77.8 with ReID (R) | |
| OC-SORT | [noahcao/OC_SORT](https://github.com/noahcao/OC_SORT), **MIT**, Apr 2026 (light) | Cao et al., CVPR 2023, arXiv 2203.14360 | observation-centric re-update, momentum, recovery; CPU-cheap | 63.2 / 77.5 / 78.0 (R) | 62.4 / 76.4 / 75.9 (R) | 55.1 / 54.2 / 89.4 (R) |
| Deep OC-SORT | [GerardMaggiolino/Deep-OC-SORT](https://github.com/GerardMaggiolino/Deep-OC-SORT), **MIT**, May 2023 (stale) | Maggiolino et al., arXiv 2302.11813 (preprint) | adaptive ReID weighting, camera motion compensation on OC-SORT | HOTA 64.9 (P) | HOTA 63.9 (P) | HOTA 61.3 (P) |
| StrongSORT(++) | [dyhBUPT/StrongSORT](https://github.com/dyhBUPT/StrongSORT), **GPL-3.0**, May 2024 (stale) | Du et al., IEEE TMM 2023, arXiv 2202.13514 | modernised DeepSORT (EMA features, NSA Kalman, ECC), appearance-free tracklet linking, Gaussian interpolation (offline) | 64.4 / 79.5 / 79.6 (P, ++) | 62.6 / 77.0 / 73.8 (P, ++) | |
| Hybrid-SORT | [ymzis69/HybridSORT](https://github.com/ymzis69/HybridSORT), **MIT**, Apr 2024 (stale) | Yang et al., AAAI 2024, arXiv 2308.00783 | weak cues (confidence, height state) beside IoU and appearance | 64.0 / 78.7 / 79.9 with ReID (R) | 63.9 / 78.4 / 76.7 with ReID (R) | 65.7 / 67.4 / 91.8 with ReID (R) |
| BoostTrack, BoostTrack++ | [vukasin-stanojevic/BoostTrack](https://github.com/vukasin-stanojevic/BoostTrack), **MIT**, Mar 2026 (active) | Stanojevic and Todorovic, MVA 2024 (DOI 10.1007/s00138-024-01531-5); BoostTrack++ arXiv 2408.13003 | detection-confidence boosting, a better similarity, tracklet-based detection of missed objects | 66.6 / 82.2 / 80.7 (R, ++) | 66.4 / 82.0 / 77.7 (R, ++) | |
| DeepSORT | [nwojke/deep_sort](https://github.com/nwojke/deep_sort), **GPL-3.0**, stale | Wojke et al., ICIP 2017, arXiv 1703.07402 | cosine ReID gallery, Mahalanobis gate, matching cascade by age; height-proportional noise | | | |
| SMILEtrack | GPL-3.0, stale | AAAI 2024, arXiv 2211.08824 | a learned patch-similarity network | skipped (licence, heavy extra network) | | |

Transformer and end-to-end trackers (MOTIP, CVPR 2025, Apache-2.0; MOTRv2, CVPR 2023, MIT; SambaMOTR, ICLR 2025,
MIT, about 16 frames/s on an RTX 4090 by its README) lead DanceTrack but are PyTorch transformers with a heavy
backbone run per frame; they do not fit a per-video real-time engine and are not ported.

**Collections.** Ultralytics' `trackers/` (ByteTrack, BoT-SORT; **AGPL-3.0**, derived from the MIT originals),
[BoxMOT](https://github.com/mikel-brostrom/boxmot) (AGPL-3.0, active; nine trackers and bundled ReID models) and
[roboflow/trackers](https://github.com/roboflow/trackers) (Apache-2.0, active; SORT, ByteTrack, OC-SORT, C-BIoU,
BoT-SORT with optional ReID). Roboflow's README measures one detector across trackers (HOTA on MOT17 / SportsMOT /
DanceTrack, its own defaults): ByteTrack 60.1 / 73.0 / 53.3, OC-SORT 61.9 / 71.7 / 54.1, BoT-SORT 63.7 / 73.8 / 57.8,
BoT-SORT + ReID 63.9 / 75.5 / 57.0 (R). **What that says for us:** with a good detector, ReID adds little on
pedestrian benchmarks and can cost on look-alike crowds; its value is in long occlusions, re-entries and look-alikes
of different appearance (vehicles in queues, a person leaving and coming back), exactly the residual splits of 1.2.
So ReID is measured per class, not assumed.

**ReID models and projects.**

| Item | Licence, activity | Weights and their training data | Use here |
|---|---|---|---|
| Meta Perception Encoder, PE-Core ([facebookresearch/perception_models](https://github.com/facebookresearch/perception_models)) | Apache-2.0 code; `LICENSE.PE` is Apache-2.0 for the models; timm's `vit_pe_core_base_patch16_224.fb` card states apache-2.0 | image-text pairs, no ReID set; Bolya et al., arXiv 2504.13181 | B16 and L14 as zero-shot appearance encoders (section 5) |
| NVIDIA TAO ReIdentificationNet (ResNet-50) | NGC card "ready for commercial use", no licence name on the card; NVIDIA model terms | Market-1501 (751 ids) plus AI City 2023 people (partly synthetic); input 3 x 256 x 128; 256-d in the TAO config | arm only on the owner's yes |
| FastReID ([JDAI-CV/fast-reid](https://github.com/JDAI-CV/fast-reid)) | Apache-2.0 code, stale | person and vehicle zoos trained on Market-1501, DukeMTMC, MSMT17, VeRi, VehicleID, VERI-Wild (non-commercial sets) | not used (weights' data terms) |
| Torchreid / OSNet ([KaiyangZhou/deep-person-reid](https://github.com/KaiyangZhou/deep-person-reid)) | MIT code | Market, Duke, MSMT variants (non-commercial data); ImageNet-only variants exist | an ImageNet-only OSNet is the only clean person-ReID option; arm only if PE loses badly on people |
| CLIP-ReID, TransReID | MIT code, stale | per-dataset weights (MSMT17, Market, VeRi, VehicleID) | not used (weights' data terms) |
| A permissive vehicle ReID model with clean training data | none found | VeRi-776 and VehicleID are non-commercial, on request | hence PE-Core zero-shot for vehicles |

### 2.3 Licences: what each allows in this AGPL-3.0 repository

- **MIT and Apache-2.0** (ByteTrack, BoT-SORT, OC-SORT, Deep OC-SORT, Hybrid-SORT, BoostTrack, roboflow/trackers,
  PE-Core, TrackEval, py-motmetrics, `pathfinding`, `lapjv`): may be ported into AGPL-3.0 code, keeping the copyright and
  licence notice and stating changes (Apache-2.0 also its NOTICE). **This plan ports only from these** (ByteTrack and
  BoT-SORT for TK4) and writes the NVIDIA-equivalent parts from the public page.
- **GPL-3.0** (DeepSORT, StrongSORT, SMILEtrack): GPLv3 and AGPLv3 section 13 allow combining into an AGPL-3.0 work,
  but this plan does not copy them: the DeepSORT filter is written from its paper, and its reference code is only a
  test oracle run out of tree (TK1).
- **AGPL-3.0** (Ultralytics' trackers, BoxMOT): the same licence as ours, so copying would be allowed with notices,
  but their trackers derive from the MIT originals, which are the cleaner source; not copied.
- **Weights:** a code licence does not cover weights. Weights trained on Market-1501, DukeMTMC (withdrawn by its
  authors), MSMT17, VeRi-776, VehicleID or CityFlow carry those sets' non-commercial terms; CityFlow's licence also
  covers "any models developed using the DATASET". None is shipped by default.
- **NVIDIA's samples** (Apache-2.0 headers) may be read and their key names and values used; the shipped
  `tracker_nvdcf_perf.yml` already is.

### 2.4 Evaluation tools

- **TrackEval** ([JonathonLuiten/TrackEval](https://github.com/JonathonLuiten/TrackEval), MIT; last push Jul 2024,
  stale but the reference implementation of HOTA, used by MOTChallenge, KITTI and BDD): HOTA (DetA, AssA, LocA),
  CLEAR (MOTA, ID switches, fragmentation), Identity (IDF1, IDP, IDR), Count; MOTChallenge 2D, KITTI 2D and BDD100K
  formats. Not released on PyPI under its own name: TK7a pins it by commit (`git+https://...@<sha>` in
  `requirements-test.txt`, the lock-file exception of the lane rules) after checking it runs on the venv's Python
  (its README says tested on Python 3.7; numpy deprecations are a known issue to check, not patch silently).
- **py-motmetrics** (MIT, PyPI 1.4.0 of Dec 2022, repository active): CLEAR and identity measures, no HOTA. It stays the
  scorer of the registered RV6 rows.
- **HOTA:** Luiten et al., "HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking", IJCV 2021, arXiv
  2009.07736. **CLEAR MOT:** Bernardin and Stiefelhagen 2008. **Identity measures:** Ristani et al. 2016, arXiv
  1609.01775.

## 3. The gaps, against the documented NvDCF and NvDeepSORT and against the open trackers

| # | Gap | Today | What closes it | Lane |
|---|---|---|---|---|
| G1 | **ReID appearance term** (`reidType` 1: features of detections, a gallery per target, max cosine, weight and floor in the pair score) | none; the `ReID:` group is refused | `gpu_track` appearance seam, gallery and score term (section 4.2); features extracted by the frame engine (section 4.3) | TK2, TK5 |
| G2 | **ReID in recovery** (a target missed longer than the recovery age bound, re-found by appearance: rebirths after cuts, re-entries elsewhere) | the recovery stage is bounded at 15 detector frames by overlap alone | an appearance-gated recovery for validated targets in shadow tracking, up to `maxShadowTrackingAge` (section 4.2) | TK2 |
| G3 | **Height-proportional noise** (`noiseWeightVar4Loc`, `noiseWeightVar4Vel`) | refused | DeepSORT's published form (section 4.4) | TK1 |
| G4 | **REGULAR estimator and the aspect-ratio state** (`stateEstimatorType: 2`, `useAspectRatio: 1`) | refused | an 8-state filter with `w` or `a` (section 4.4) | TK1 |
| G5 | **Mahalanobis gating** (`thresholdMahalanobis`, NvDeepSORT) | none | the filter's gating distance and a DeepSORT-equivalent mode (section 4.5) | TK1 (distance), TK4 (mode) |
| G6 | **Per-class configuration** (vehicles, people, faces) | one configuration for all classes | class groups by name, one tracker per group, one id space per video (section 4.6) | TK3 |
| G7 | **Optimal assignment** (ByteTrack, BoT-SORT, OC-SORT use a linear assignment solver) | greedy only (correct for the NvDCF-equivalent: NVIDIA documents greedy) | a maintained Rust solver crate (section 4.5) | TK4 |
| G8 | **ByteTrack and BoT-SORT modes** | none (ByteTrack's buffer and OC-SORT's recovery are borrowed as rules) | modes beside the cascade (section 4.5) | TK4 |
| G9 | **Face identity as ReID** (ArcFace on aligned faces) | the engine computes ArcFace for photos only; video face detections drop their landmarks | carry the landmarks through `settle`, warp and embed with the photo path's `faces::align` (section 4.3) | TK5 |
| G10 | **NVIDIA's motion re-association** (`enableReAssoc`) | `TrajectoryManagement` skipped whole | **not built** (documented at the key level only; not on in the owner's production config); G2 covers the measured need | none (question 5) |
| G11 | **Camera motion compensation** (BoT-SORT's GMC; handheld phone video) | none | deferred until BoT-SORT without it shows a gain (question 7) | later |
| G12 | **Per-track appearance vector out** (`outputReidTensor`: a feature per track for search and clustering) | none | after this plan, through plan 13's track rows (question 6) | later |

The refusal of `visualTrackerType: 1` (legacy NvDCF) stays: our correlation filter is the equivalent of type 2, and a
file that asks for type 1 is refused rather than silently run as 2. Comparison profiles are written from NVIDIA's
public samples (section 7), never from the owner's file.

## 4. Design [P]

### 4.1 Shape of the change

```text
frame_engine (track thread)                      gpu_track
  settle -> detections (+ face landmarks)
  ReID crops of the detections the groups ask -> TrackCard::embed (encoder sessions, batched)
  features ---------------------------------------> ClassTrackers::step(detections, features, visual)
                                                     group "vehicle": mode Cascade (+DCF) + ReID gallery
                                                     group "person":  mode Cascade | ByteTrack | BotSort ...
                                                     group "face":    mode Cascade (+DCF) + ArcFace gallery
                                                     one id source per video
```

`gpu_track` stays free of models and of the card: it receives features as plain `f32` vectors, exactly as it receives
the correlation filter's answers through the `Visual` seam today. The frame engine owns crops, encoders and batching.

### 4.2 Appearance (ReID) in `gpu_track` (G1, G2)

- **Seam.** A new module `gpu_track/src/appearance.rs`: `Feature` (an L2-normalised `Box<[f32]>`, dimension checked
  against the group's `reidFeatureSize`), `Gallery` (per target: a ring of at most `reidHistorySize` features; the
  similarity to a detection is the maximum dot product over the ring, NVIDIA's documented rule; `GalleryRule::Ema
  { alpha }` is the BoT-SORT form, a moving average with its paper's `alpha`, used only by that mode), and
  `normalize` for `addFeatureNormalization: 1`. A feature whose norm is zero or not finite is refused (no feature for
  that detection), never divided.
- **Input.** `step` gains `features: &[Option<Feature>]`, one per detection, `None` where the class has no ReID or the
  crop was empty. `SortTracker::step_with_classes` keeps its signature for groups without ReID; the ReID-aware entry is
  a new method, so groups without ReID run exactly today's code (bit-equal replay, a guard test).
- **Score.** `ScoreRule` gains `weight_reid` and `min_reid`; `score_with` adds `weight_reid * similarity` for a pair
  whose target has a gallery and whose detection has a feature, and refuses the pair under `min_reid`. A pair missing
  either side is scored as today. Used in the cascade's first stage (validated targets against confirmed
  detections), as NVIDIA documents for NvDeepSORT; the IoU-only stages stay IoU-only.
- **Gallery update.** A target's gallery takes the feature of the detection matched to it, at most every
  `reidExtractionInterval + 1` detector frames (0 = every matched frame), read from `TrajectoryManagement` (the group
  stops being skipped whole: `useUniqueID` and `reidExtractionInterval` are read, `enableReAssoc: 1` is refused as not
  implemented, any other key is refused as unknown).
- **Appearance recovery (G2, our rule, written from the BoT-SORT and StrongSORT papers' use of appearance for lost
  tracks).** After the cascade and the overlap recovery, a confirmed detection still left over goes to a validated
  target in shadow tracking of the same class, missed for more than `recovery.max_age` and at most
  `maxShadowTrackingAge` detector frames, when their gallery similarity reaches a new floor `recovery.min_reid`
  (default [U], fixed by the comparison on S-face and S-vehicle train splits only) and the detection lies inside a
  search region around the target's last box grown with its age. Such a pair restarts the target's filter at the
  detection, as recovery where last seen does today. Greedy, best similarity first. This is what turns a rebirth into
  a continued track; the `recovery_other_person.jsonl` fixture is the guard that a different object at the same
  place, with a different feature, is not taken.

### 4.3 Feature extraction in the frame engine (G1, G9)

- **Where.** On the track thread, between `settle` and the tracker step (`TrackHalf::track`), only on frames a
  detector ran on, only for detections whose class group has ReID. A new `TrackCard::embed(slot, calls, halt) ->
  Result<Vec<Answer>, StageError>` writes each encoder's input from the held slot with one `Resample` per crop (the
  photo path's crop geometry: `branches/embed.rs` `letterbox_geometry` for `keepAspc: 1`, a plain resample to the
  input size for `keepAspc: 0`) and submits the calls through the shared batcher (`gpu_sched`) like the detector
  calls, so crops of several videos batch together. The answer is waited for within the stage's answer bound,
  looking at `halt`. The stub cards of the analyser tests implement it with fixed features.
- **Faces.** `settle` keeps each face's five landmarks (the photo branch's `faces::settle` already returns them); a
  face crop is the ArcFace warp of `branches/faces/align.rs` (`warp_params`) and the ArcFace session the photo path
  uses (`arcface_w600k_r50`). No new face model.
- **Slots.** With any group's ReID on, a detector frame's slot is held until its crops are written (as the visual
  tracker holds every frame's slot today): `DecodeHalf` keeps the slot when `reid` is on, and `ring_target` counts
  it. VRAM per slot is unchanged; the number of held slots on detector frames rises only with the visual tracker off.
- **Encoders are served models.** Each group names a model of the repository (`ModelRepository::is_ready`). The video
  service preloads the encoders its profile names, `Status` lists them beside the detectors, and readiness requires
  them. Batch and precision come from the model's own serving config, not from the tracker file:
  `batchSize`, `networkMode`, `onnxFile`, `modelEngineFile`, `tltEncodedModel`, `tltModelKey` and
  `useVPICropScaler` other than 0 are refused in our files with the reason "the encoder is a served model named by
  the tracker profile"; `inferDims`, `colorFormat`, `offsets`, `netScaleFactor` and `reidFeatureSize` must equal the
  served model's manifest (input size, RGB, the identity transform when the model normalises in its graph, output
  width) or the profile is refused at load, naming both values.
- **Cost.** One encoder call per detector frame per video with ReID (rows = ReID-eligible detections, capped by
  `maxTargetsPerStream`), on the shared batcher. Measured in R5 (section 8).

### 4.4 The filter (G3, G4, part of G5)

- `gpu_track/src/kalman.rs` gains an estimator kind: SIMPLE (today's, unchanged, the guard), REGULAR (8 states,
  `{x, y, w, h, dx, dy, dw, dh}`), REGULAR with `useAspectRatio` (`{x, y, a, h, dx, dy, da, dh}`, `a = w / h`), and
  SIMPLE_LOC only if a sample NVIDIA ships uses it (TK1 checks; otherwise it stays refused). The box out is always
  `left, top, width, height`.
- **Height-proportional noise** follows the published DeepSORT filter (Wojke, Bewley and Paulus, "Simple Online and
  Realtime Tracking with a Deep Association Metric", ICIP 2017, arXiv 1703.07402; its reference `kalman_filter.py`):
  standard deviations proportional to the box height, `sigma_pos = w_pos * h` for position and height and
  `sigma_vel = w_vel * h` for their velocities, the aspect-ratio entries fixed small (DeepSORT's weights are 1/20
  and 1/160). NvDeepSORT is NVIDIA's version of that tracker and its page says the noise is proportional to the box
  height, but it states no formula and NVIDIA's sample values differ from DeepSORT's; so the form is [U] until the
  private black-box comparison (plan 00 §9.3's method) agrees, and our profiles' values are tuned (section 7), not
  copied. The reference is used as a **test oracle only** (values computed out of tree into a
  committed fixture with its provenance), never copied, whatever its licence allows.
- **Gating distance.** `BboxKalman::gating_distance(z)`: the squared Mahalanobis distance of a measured box to the
  predicted measurement, with the innovation covariance the update already forms. Used by the DeepSORT-equivalent
  mode (4.5) with `thresholdMahalanobis`.

### 4.5 Association modes (G5, G7, G8)

A group's `mode` (a profile field, section 4.6, not a YAML key, since NVIDIA's format has none):

| Mode | What it is | From | Visual tracker | ReID |
|---|---|---|---|---|
| `cascade` | today's NvSORT/NvDCF-equivalent cascade, greedy, with the recovery stage | Gst-nvtracker (documented), plan 05 §3.5 rules | optional (DCF) | optional (4.2) |
| `deepsort` | the NvDeepSORT-equivalent: Mahalanobis gate, the cascade, ReID score, REGULAR filter with aspect ratio | Gst-nvtracker NvDeepSORT; DeepSORT paper | no | required |
| `bytetrack` | two associations per frame: high-score detections against all tracks, then low-score detections against the tracks left, IoU cost, linear assignment; lost-track buffer | ByteTrack (section 2.2, MIT) | no | no |
| `botsort` | ByteTrack's two associations with BoT-SORT's filter (`x, y, w, h` and their velocities, i.e. REGULAR) and its fused cost: IoU distance, appearance distance gated by IoU proximity and an appearance floor, the minimum of the two; EMA gallery | BoT-SORT (section 2.2, licence in 2.3) | no | optional |

- **Solver.** A maintained crate, not a hand-written Hungarian or Jonker-Volgenant (rule: libraries before
  hand-rolling). Candidates read on crates.io on 11 Dec 2026: `pathfinding` 4.17.0 (Apache-2.0 OR MIT, 0.73 M recent
  downloads; `kuhn_munkres` over integer weights, rows at most columns) and `lapjv` 0.3.0 (MIT, Jonker-Volgenant over a
  square `f64` matrix, much less used). TK4 reads both crates' docs at their newest versions and picks one, with
  thresholds applied by masking invalid pairs and dropping assigned pairs over the threshold (ByteTrack's own
  `linear_assignment` with `cost_limit` does the same).
- **Mode parameters** (ByteTrack's `track_thresh`, `match_thresh`, `track_buffer`, the new-track threshold; BoT-SORT's
  `proximity_thresh`, `appearance_thresh`, `alpha`) live in a `[mode]` table of the group's profile entry, with the
  papers' published defaults cited at each field. The lifecycle (probation, shadow age) is shared, so every mode
  reports through the same `FrameResult`.
- **OC-SORT** is not a separate mode: its observation-centric recovery is already the cascade's recovery where last
  seen (`sort.rs`). Its observation-centric re-update (ORU) and momentum term (OCM) are arms only if the comparison
  shows rebirths left after G2 (question 3).

### 4.6 Per-class profiles (G6)

- **Class groups by name**, never by index (class identity is the name, CLAUDE.md): a profile lists groups, each with
  the class names it takes (`person`; `car`, `truck`, `bus`, `motorcycle`, `bicycle`; `face`), its mode, its
  NVIDIA-format tracker file and its ReID encoder (a served model name, or none). A detector class in no group goes
  to the profile's `default` group. Names are resolved against the video's detector labels when the analyser starts
  (plan 13 lets each video choose its detector); a name the detector lacks is allowed, a class in two groups is
  refused, and a profile with no `default` group is refused.
- **One tracker per group, one id space.** `gpu_track/src/classes.rs` `ClassTrackers` holds one tracker per group and
  a shared id source (`next_id` moves out of `SortTracker` into an `IdSource` the trackers draw from), routes each
  detection to its group's tracker, steps every group, and merges the reports in id order. With `checkClassMatch: 1`
  (all shipped profiles) classes never associate across groups, so splitting by group changes no pairing; it only
  lets each group have its own thresholds, noise, feature size, mode and encoder. `maxTargetsPerStream` becomes per
  group. The video service's expiry check (`check_expiry`) runs per group against that group's shadow age.
- **The correlation filter per group.** One `Dcf` per group that enables it (its feature size may differ per group);
  ids are unique across groups, so the filters never collide.
- **File format.** The profile is TOML (the workspace already pins `toml` 1.2.3); each group's tracker settings stay
  in NVIDIA's OpenCV YAML subset, so NVIDIA's samples and our files read the same way. Shipped profiles live in a
  new home, `engine/crates/frame_engine/configs/tracker/` (plan 05 §3.4 already moves `tracker_nvdcf_perf.yml` out
  of `engine/video_engine/` when DeepStream is deleted; the copy read today stays there until then, and the new home
  holds our own files only). Every comparison arm of section 7 is one profile file there or in the research tree.

### 4.7 Settings, defaults and refusals

- **One setting:** `OP_VIDEO_TRACKER_PROFILE`, a shipped profile name (`default`, plus the research arms) or a path.
  It replaces `OP_VIDEO_TRACKER`, `OP_VIDEO_TRACKER_FEATURE_LEVEL` and `OP_VIDEO_FACE_TRACKING`, which are deleted in
  the same change and added to `contracts/json/retired_env.json` (refused at start, CLAUDE.md "No dead code or
  shims"); the arms they selected become profiles (`sort.toml`, `previous.toml`). Documented in `env.template`'s
  video block and the video engine's docs page.
- **Default profile until the comparison decides** (section 10, question 2): every group in `cascade` mode with
  today's adopted rules and visual tracker, i.e. today's behaviour split by group with today's values in every group
  (a guard: the 12 capture clips' dumps are bit-equal to before with the default profile and no ReID). ReID and
  per-class values change the default only by section 7's adoption rule.
- **Fail closed** (each a refusal naming the setting, the group and the reason; the service then reports not ready
  with that reason, as for a missing detector):
  - a profile that does not parse, a class in two groups, no `default` group, an unknown mode, an unknown key in any
    group's YAML (as today);
  - a mode with a setting it cannot use (`bytetrack` with a visual tracker or ReID; `deepsort` without ReID);
  - a ReID encoder that is not in the repository, not built for this card, or whose manifest disagrees with
    `reidFeatureSize`, `inferDims`, `colorFormat`, `offsets` or `netScaleFactor`;
  - `reidType` 2 or 3 (re-association, G10 not built), `enableReAssoc: 1`, `networkMode: 2` (INT8).

## 5. Encoders per class

| Class group | Candidates | How it runs in our engine | Licence of the weights and their data |
|---|---|---|---|
| face | **ArcFace w600k r50** (already served; `models/arcface_w600k_r50`) on the five-point warp | `faces_rs` ArcFace session, the photo path's `faces::align` warp, 112 x 112, the served precision | already shipped by this repository (its terms are recorded in `ATTRIBUTION.md` and 02_sources); nothing new |
| vehicle | **PE-Core-B16** (the owner's choice), zero-shot, 768-d | `vit_rs` PE family (the same code as `pe_crop_encoder`): a B16 manifest from `export/weights/pe.py`, first at a **224 square** bucket (no `vit_rs` change; a vehicle box squashed or letterboxed into it), then a **192 x 256** landscape bucket only on evidence (`vit_rs/src/arch/spec.rs` buckets are square today: rectangular grids need the rotary tables per grid shape, lane TK8); TensorRT executor engine as for the other PE models (plan 09) | Apache-2.0 code and weights (section 2.3); trained on image-text pairs, no ReID set in its lineage |
| vehicle | PE-Core-L14 crop encoder (already served, 1024-d, 224) | `pe_crop_encoder` as is: zero conversion work | as above |
| vehicle | MobileCLIP2-S2 image encoder (already served) | as is | already shipped (02_sources) |
| person | PE-Core-B16 (as for vehicles; portrait crops squashed into the square bucket) | as above | as above |
| person | NVIDIA ReIdentificationNet (ResNet-50, 256 x 128, person ReID) | through the TensorRT executor (plan 09) from its ONNX; a native lowering only if it wins (a torchvision-style ResNet-50 is not one of `gpu_nn`'s families; `faces_rs`'s IResNet-50 is a different block) | NVIDIA's model licence and its training data's terms (section 2.3); **an arm only on the owner's yes** (question 1) |
| person | OSNet or another person ReID model from Torchreid or FastReID | as ReIdentificationNet | weights trained on Market-1501, DukeMTMC or MSMT17 inherit those sets' non-commercial terms (section 2.3); arm only on the owner's yes |

**Screening before tracking.** Encoders are first screened as retrieval on crops, which costs one embedding pass and
no tracker run: vehicles on CityFlow's ReID split (AIC21 Track 2, evaluation only) and on same-track crop pairs from
UA-DETRAC train; people on MOT17 train track crops (same-track positives, other-track negatives in the same
sequence); faces need no screen (ArcFace). Metrics: ROC AUC of same-identity pairs and mAP / rank-1 of the query
split. The square-against-landscape question for B16 is screened here in a research script on the PyTorch weights
(timm loads the model at any patch-multiple size), before TK8 writes rectangular buckets.

## 6. Truth sets for the comparison

### 6.1 What is on the owner's NAS share already (listed read-only, 11 Dec) [E]

| Set | Classes | Identity truth | Licence | State |
|---|---|---|---|---|
| **Set V, RV6, 91 clips** | faces (identities per clip, judged frames every 2 s), people letters (no boxes) | faces | per file (`ATTRIBUTION.txt` of set V; public Commons clips) | in use; scorer in tree |
| **UA-DETRAC** | car, bus, van, other (vehicles), 100 sequences (60 train, 40 test), 960 x 540, 25 fps, about 1.27 M boxes, ignore regions | full MOT track ids, train and test annotations both present | **no published licence**: research use with citation; an absent licence is all rights reserved, so evaluation only, never redistributed, never used to fit a shipped default | original zips, an extracted copy and an H.264 transcode already exist on the share |
| **CityFlowV2** (AI City 2022 Track 1, multi-camera vehicles) and **AIC21 Track 2** (vehicle ReID crops) | vehicles | per-camera track ids (train and validation; test truth not public); ReID query and gallery ids | NVIDIA Dataset License AIC2022: non-commercial research only, no sharing, and "any models developed using the DATASET" may not be used commercially; evaluation only, never used to fit a shipped default | zips, an extracted copy and an H.264 transcode (its `.avi` files are MPEG-4 Part 2, which NVDEC cannot decode) |
| **MEVA** (Kitware / IARPA) | people and vehicles, fixed campus cameras | object tracks in the annotation repository (not fetched yet; completeness for MOT scoring [U]) | **CC BY 4.0** (attribution: Kitware Inc. and IARPA) | 727 of 1,073 clips of one date on the share; annotations not fetched |
| Fisheye8K | vehicles, people (detection) | no track ids [U] | CC BY-NC-SA 4.0 | detection only; not a tracking set |
| COCO, Objects365, Open Images, Stanford Cars, VMMRdb, CUB and the other `eval/` and `op-bench-data/` sets | still photos | no tracks | various | not usable for tracking; Stanford Cars and VMMRdb are make-model classification, not identity |

**S-clean** is the licence-clean tuning pool: set V (faces) and MEVA (people and vehicles, once its annotations are
fetched and checked to have every object tracked in the chosen clips). Shipped defaults are fitted only on S-clean
and on train splits of sets whose terms allow it; UA-DETRAC and CityFlow test and evaluate, never fit.

### 6.2 Public sets to fetch later (no download in this pass)

| Set | Licence | Size, classes | Truth scoreable locally | Fetch |
|---|---|---|---|---|
| [MOT17](https://motchallenge.net/data/MOT17/) | CC BY-NC-SA 3.0 (some sequences with third-party terms) | 14 sequences (7 train, 7 test), 5.5 GB, pedestrians | **train only** (the test server is closed, so test figures can no longer be had) | yes (S-person, first) |
| [MOT20](https://motchallenge.net/data/MOT20/) | CC BY-NC-SA 3.0 | 8 sequences (4 train, 4 test), 13,410 frames, 5.0 GB, dense crowds | train only | yes (S-person, crowds) |
| [DanceTrack](https://github.com/DanceTrack/DanceTrack) | annotations CC BY 4.0; data non-commercial research only | 100 videos (40 train, 25 val, 35 test), dancers: uniform appearance, hard association | train and val (test on CodaBench) | yes (the look-alike stress case for ReID) |
| [SportsMOT](https://github.com/MCG-NJU/SportsMOT) | CC BY-NC 4.0, no redistribution | 240 clips, players | val | optional |
| [KITTI tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) | CC BY-NC-SA 3.0, academic use | 21 train, 29 test, cars and pedestrians, a moving car camera | train | optional (camera motion) |
| VeRi-776, VehicleID, Market-1501, MSMT17 | non-commercial, on request or no licence | ReID crops | yes | not needed: encoders are screened on AIC21 Track 2 (already on the share) and on track crops; fetch only if the owner wants a published ReID row |
| BDD100K MOT | data non-commercial (BDD terms), code BSD-3 | 2,000 driving videos at 5 fps | val (unverified) | not planned |

All are non-commercial or unlicensed except MEVA's CC BY 4.0 and DanceTrack's annotations; all are used for internal
evaluation and a research paper's figures, never redistributed and never used to fit a shipped default.

### 6.3 The sets the comparison scores

- **S-face:** set V RV6, 91 clips: the registered rows (purity, coverage, tracks per appearance; IDF1, IDR and ID
  switches through `motmetrics`) at 40 and 96 px, both clocks, both truths. HOTA is not reported on it: its truth is
  one sparse frame every 2 s with ignore regions, and HOTA's detection term needs every frame.
- **S-vehicle:** UA-DETRAC test (40 sequences) per class and pooled; CityFlowV2 validation per camera. Every frame
  scored, ignore regions honoured.
- **S-person:** MOT17 train (7 sequences, the ByteTrack half split for tuning against scoring), MOT20 train and
  DanceTrack validation once fetched (section 6.2); MEVA people once its annotations are checked.

## 7. The comparison harness

### 7.1 Two levels, so each check runs once

1. **Capture once per set and encoder (GPU, a wave row).** A new device test of `frame_engine/tests/video_gate_device.rs`,
   `capture_detections_and_features`, runs the real decode and detectors over a clip list and writes per clip one
   JSONL: per detector frame the detections (box, class **name**, score, face landmarks) and, per named encoder, each
   detection's feature (FP16, base64). Detector and encoder versions and the profile are recorded in a header line.
   Size [P]: UA-DETRAC test about 56 k frames, at about 15 vehicles a frame and 768 FP16 values, is about 1.3 GB per
   encoder at detector interval 1 (half the frames); kept under the main checkout's `artifacts_local/`.
2. **Replay every non-visual arm on the host (CPU, deterministic, no GPU).** A `gpu_track` example binary,
   `gpu_track/examples/replay_arms.rs`, reads a capture and a profile and writes MOTChallenge text per clip
   (`frame, id, left, top, width, height, score, class`). Every arm without the correlation filter (all of
   `bytetrack`, `botsort`, `deepsort`, and `cascade` without DCF, each with and without ReID) runs from the same
   capture, so the arms differ only in the tracker. Seconds per arm per set; any number of arms; no GPU booking.
3. **Device arms only where pixels are needed.** Arms with the correlation filter need the frames: they run through
   `analyse_clips_to_a_dump` with `OP_VIDEO_TRACKER_PROFILE` set to the arm's profile, one wave slot each (GPU 2).

### 7.2 Scoring

- **TrackEval** (section 2.4) for HOTA (with DetA and AssA), CLEAR (MOTA, ID switches, fragmentation) and Identity
  (IDF1, IDP, IDR), per class and per class group (person, vehicle, face), in MOTChallenge 2D format; UA-DETRAC's and
  CityFlow's annotations are converted to it by `scripts/research/video/mot_sets.py` with ignore regions as
  distractors. **motmetrics** stays for the registered RV6 rows (`trackers_eval.py`, `video_gate.py`), which are not
  re-registered.
- **Statistics:** per-sequence scores; differences between two arms by a paired bootstrap over sequences (10,000
  resamples, seed 14, as RV6); an arm is better when the 95 % interval of (arm minus A0) lies wholly on the better side.
- **Rank:** identity first (IDF1 and AssA; on S-face purity first, as registered), then HOTA, then cost (7.3).
- **Registration:** the arm list, the sets, the splits and the bars are committed (`scripts/research/video/
  tracker_arms.json`) before any arm is scored; a change after a score is seen is a new registration with its reason.

### 7.3 Cost of each mode

- **Host tracker time** per detector frame against the number of live targets (10, 50, 150), single thread, from the
  replay binary's own timer on a quiet host; reported per mode (the correlation filter excluded; its kernels have their
  own timing test, `gpu_nn/tests/gpu/track_speed.rs`).
- **Encoder time** per call at batch 1, 8, 32 and 64 crops, per encoder, on GPU 0, in the booked hold (plan 06 §5.2).
- **End to end:** video hours per wall hour at 1, 6 and 16 videos for A0 and the adopted profile (ABAB, plan 06 §5.2),
  and the slot count VRAM allows with ReID on (plan 06's memory rows).

### 7.4 Arms (registered before scoring; no full factorial)

| Arm | Profile | Where |
|---|---|---|
| A0 | today: one group, cascade, DCF, adopted rules (the `default` profile before any change) | device |
| A1 | A0 split into person, vehicle, face, default groups with A0's values in each (must equal A0: a guard) | device |
| A2 | A1 with per-group values: REGULAR filter with aspect ratio and height-proportional noise for person and vehicle; values from NVIDIA's public samples for the starting point, tuned on S-clean | device |
| A3 | A2 + ReID: vehicle PE-Core-B16 (224), person PE-Core-B16 (224), face ArcFace | device |
| A4 | A3 without the visual tracker (does ReID replace DCF?) | host |
| A5 | `deepsort` (NvDeepSORT-equivalent) for person and vehicle, A3's encoders | host |
| A6 | `bytetrack` for person and vehicle | host |
| A7 | `botsort` with A3's encoders, no camera motion compensation | host |
| A8 | the best of A3 to A7 per group, with the encoder winner of section 5's screen (a second encoder only if it beat B16 by the screen's margin) | device or host |
| A9 | A8 with B16 at 192 x 256, only if the screen showed landscape ahead (needs TK8) | device |

Staging: A0, A1 first (A1 = A0 or stop); then the host arms A4 to A7 on every set (cheap); then A2, A3 on the device;
then A8 (and A9). The private DeepStream row (NvDCF with ReID on the same clips, plan 05 §3.4's method) is the
coordinator's, outside this file.

### 7.5 Adoption

An arm becomes a group's default when, on that group's sets, it is **not worse than A0 on any registered row** (the
95 % interval of arm minus A0 not wholly on the worse side, on S-face's purity, coverage and tracks per appearance at
40 and 96 px on both clocks and both truths, and on IDF1 and HOTA on S-vehicle and S-person) and **better on at least
one identity row**, at a cost the budget of plan 05 §3.2 holds. Purity on S-face is never traded for coverage (RV6's
rank). A mode that is better nowhere is deleted with its tests after the comparison (no dead code), unless the owner
keeps it as a selectable option (question 3).

## 8. Wave rows owed (coordinator; untimed GPU 2 unless marked)

| Row | What | After |
|---|---|---|
| R1 | A0 and A1 on the 12 capture clips: dumps bit-equal (guard of TK3) | TK3 merged (host replay) and TK5 (device) |
| R2 | encoder screen: PE-Core-B16 square and landscape (PyTorch, research script), PE-Core-L14 crop encoder, MobileCLIP2-S2; ReIdentificationNet only on the owner's yes | TK6 for the served ones |
| R3 | captures: set V 91 clips, UA-DETRAC test, CityFlowV2 validation, MOT17 train (once fetched), one per encoder | TK5, TK7 |
| R4 | host replay of A4 to A7 on every set, scored | TK4, TK7 |
| R5 | device arms A0, A2, A3, A8 on set V and UA-DETRAC test | TK5, TK6 |
| R6 (timed hold) | encoder time per batch; end-to-end video hours per wall hour at 1, 6, 16 videos for A0 and the adopted profile; VRAM per slot with ReID | R5 |
| R7 | the private DeepStream row on the same captures (coordinator only, no tracked figure) | R5 |
| R8 | A9 (landscape B16) | TK8, only if R2 shows landscape ahead |

## 9. Lanes

### 9.1 Order and overlap with the open lanes

Checked on 11 Dec 2026 with `git -C .claude/worktrees/<lane> status --short` and `git log int/v080..lane/<lane>`
for each open lane:

| Open lane | Files it holds | Overlap with this plan |
|---|---|---|
| `v8-plate-names` | a wide rename: `contracts/json/retired_env.json`, `env.template`, `docker-compose.yml`, `CLAUDE.md`, `export/model_sources.py`, `frame_engine/src/models/families.rs`, docs-site, `02_sources.md`, migrations | TK5 (retired env, `env.template`, docs) and TK6 (`export/model_sources.py`, `families.rs`) start after it merges |
| `v8-vc-engine` (VC3) | `frame_engine/src/video/{analyser,analysers,mod,models,proto,sampling,service,wiring}.rs` and their tests, `tests/video_gate_device.rs`, `tests/video_rig/{mod,detections}.rs`, the proto and its Python stubs | TK5 and TK7's device test start after it merges |
| `v8-vc-pose-engine` (VC4a) | `frame_engine/src/branches/{detect,mod,pose,pose_tests}.rs`, `models/yolo.rs` | TK5 reads `branches/faces/` and `branches/embed.rs` only, no overlap; TK5 still starts after it to keep `branches/mod.rs` single-writer |
| `v8-fuse-conv`, `v8-fuse-gemm` | `gpu_nn/src/net/cuda/{lower16,lower}.rs`, `gpu_nn/src/net/{tune,faces}.rs`, `gpu_nn/src/kernels/linear.rs`, `yolors`, `faces_rs/tests/` | TK8 (rectangular ViT buckets may touch `gpu_nn` attention tables) starts after both merge |
| `v8-ocr-accuracy` | new OCR test and bench files | none |

No open lane touches `engine/crates/gpu_track/`. So TK1 and TK7a start now; the `gpu_track` chain runs while the
engine lanes finish.

| Wave | Lane | Start condition | Model, effort |
|---|---|---|---|
| 1 (now) | TK1 `v8-trk-kalman` | none | Sonnet, high |
| 1 (now) | TK7a `v8-trk-harness` (Python half) | none | Sonnet, medium |
| 2 | TK2 `v8-trk-reid-core` | TK1 merged (both edit `config.rs`, `sort.rs`) | Sonnet, high; Opus review of the recovery rule |
| 3 | TK3 `v8-trk-classes` | TK2 merged (`sort.rs`, `lib.rs`, `config.rs`) | Sonnet, high |
| 4 | TK4 `v8-trk-modes` | TK3 merged (`lib.rs`, the profile's mode table) | Sonnet, high |
| 4 | TK6 `v8-trk-encoders` | `v8-plate-names` merged | Sonnet, high |
| 5 | TK5 `v8-trk-engine` | TK3, VC3, VC4a and `v8-plate-names` merged | Sonnet, high; Opus review of the track-thread change |
| 5 | TK7b `v8-trk-capture` (device test and replay binary) | TK3 and VC3 merged; its replay binary's modes grow with TK4 (it reads the profile, so no rewrite) | Sonnet, medium |
| 6 | TK8 `v8-trk-vit-rect` | R2 shows landscape ahead; `v8-fuse-conv` and `v8-fuse-gemm` merged | Sonnet, high |
| 7 | TK9 `v8-trk-adopt` (defaults and docs) | R4 and R5 scored; the owner's answers | Sonnet, medium |

Every card below follows plan 13 §6's lane rules and its corner-cut checklist (names from the code, no shim, fail
closed, red first with the red output quoted in the commit body, guards marked, docs checked by
`check_docs_vs_code.py`), and plan 06a §1's light-checks rule. Rust: `CARGO_TARGET_DIR` per lane, `CARGO_BUILD_JOBS=6`,
`nice -n 10`; `cargo fmt`, `clippy -D warnings`, `cargo doc` with warnings denied, `cargo test -p <crate> --locked`
for touched crates. Every brief starts: read the Gst-nvtracker page and the paper or repository the card ports, cite
them with version and commit in the commit body; ported code carries a header (source repository, licence, commit)
and an `ATTRIBUTION.md` entry in the same commit.

### TK1 `v8-trk-kalman`: estimator kinds, height-proportional noise, gating distance

- **Files:** `gpu_track/src/kalman.rs`, `gpu_track/src/config.rs` (`apply_estimator`, `StateEstimatorConfig`,
  `noise_params`), `gpu_track/src/sort.rs` (`create`, the restart in `step_with_classes`: build the filter from the
  config's kind), `gpu_track/tests/{kalman,config}.rs`, a new fixture `gpu_track/tests/fixtures/kalman_regular.json`.
- **Scope:** 4.4: SIMPLE unchanged; REGULAR; REGULAR with `useAspectRatio`; `noiseWeightVar4Loc` and
  `noiseWeightVar4Vel` (negative = unset, as today; zero or above = height-proportional); `gating_distance`. Reads
  NVIDIA's NvDeepSORT and NvSORT samples (as shipped in the DeepStream 9.2 SDK, quoted in the commit) for which keys
  and values exist. `thresholdMahalanobis` is parsed in TK4, not here (no key read before its user).
- **Tests (red first):** `useAspectRatio: 1` and `stateEstimatorType: 2` parse (red: `Unsupported` today); a REGULAR
  filter predicts a growing box's size forward (red: SIMPLE keeps the size); the aspect-ratio filter returns
  `width = a * h` boxes; the noise of a box twice as tall is four times the variance (squared standard deviation) for
  position and velocity; prediction, update and gating distance match the fixture computed out of tree from DeepSORT's
  published filter (provenance in the fixture header). **Guards:** SIMPLE's state, covariance and every existing
  replay fixture unchanged.
- **Pending wave:** none.

### TK2 `v8-trk-reid-core`: the appearance seam, gallery, score term and appearance recovery

- **Files:** new `gpu_track/src/appearance.rs`; `gpu_track/src/{assoc,config,sort,lib}.rs`; `gpu_track/tests/{assoc,
  config,sort,replay}.rs`, new `gpu_track/tests/appearance.rs`; fixtures: the existing split and recovery fixtures
  gain a `feat` field per object (small synthetic vectors, documented in each fixture's header), or sibling fixtures
  if the reader must stay unchanged.
- **Scope:** 4.2 whole: the `ReID:` group (keys of 2.1; `reidType` 0 and 1 only; the served-model keys refused as 4.3
  says, since the encoder is the profile's), `TrajectoryManagement` read (`useUniqueID`, `reidExtractionInterval`,
  `enableReAssoc` refused at 1), the two DataAssociator ReID keys in NVIDIA's spellings, the gallery (max rule and the
  EMA rule), the score term, the appearance recovery with `recovery.min_reid`. `Recovery` stays a `TargetManagement`
  field, not a file key (as today).
- **Tests (red first):** a target that leaves for 30 detector frames and reappears 200 px away with the same feature
  keeps its id (red: a new id today); `recovery_other_person.jsonl` with distinct features keeps two ids (guard); two
  crossing targets with distinct features do not swap (`crossing.jsonl` with features; red if today's overlap-only
  cascade swaps them, else a guard); the gallery keeps at most `reidHistorySize` features and scores the maximum
  cosine; a zero or NaN feature is refused; the `ReID:` group parses and refuses `reidType: 2`, `onnxFile`,
  `networkMode: 2`. **Guards:** every replay fixture without features gives the same ids as before.
- **Pending wave:** R4 needs TK7.

### TK3 `v8-trk-classes`: class groups, one tracker per group, one id space

- **Files:** new `gpu_track/src/classes.rs`, new `gpu_track/src/profile.rs` (TOML profile: groups, class names,
  mode, tracker file, encoder name; `toml` as a workspace dependency of `gpu_track`); `gpu_track/src/{sort,lib}.rs`
  (`IdSource`); `gpu_track/Cargo.toml`; new `engine/crates/frame_engine/configs/tracker/{default.toml,
  default_group.yml}` (today's values, NVIDIA's perf sample content with its Apache-2.0 header), `sort.toml`,
  `previous.toml`; `gpu_track/tests/classes.rs`, `gpu_track/tests/profile.rs`.
- **Scope:** 4.6; the profile names classes by name and resolves them against a label list passed in; `mode` accepts
  only `cascade` here (TK4 adds the rest to the same enum).
- **Tests (red first):** a person and a car with different `probationAge` in their groups are confirmed after their own
  ages (red: one config today); ids are unique and increasing across groups; a class in two groups, a missing
  `default` group, an unknown mode and an unknown class-name field are refused with the group named; per-group expiry
  check. **Guard:** the `default` profile replays every existing fixture to the same ids as a single `SortTracker`.
- **Pending wave:** R1 (host half).

### TK4 `v8-trk-modes`: DeepSORT-equivalent, ByteTrack and BoT-SORT modes

- **Files:** new `gpu_track/src/modes/{mod,deepsort,bytetrack,botsort}.rs`, new `gpu_track/src/lap.rs` (the solver
  crate's adapter); `gpu_track/src/{classes,profile,config,lib}.rs` (`thresholdMahalanobis`, the mode enum and its
  `[mode]` tables); `gpu_track/Cargo.toml` and `engine/Cargo.lock` (the solver crate, newest version, docs cited);
  `gpu_track/tests/modes_*.rs`; fixtures generated out of tree from the reference implementations (ByteTrack's
  `byte_tracker.py`, BoT-SORT's `bot_sort.py` at their pinned commits) on three short synthetic sequences, committed
  with provenance; `ATTRIBUTION.md`.
- **Scope:** 4.5. Ports written from the papers and the reference code, with headers.
- **Tests (red first):** ByteTrack keeps a track through frames where only a low-score detection overlaps it (red: no
  such mode); BoT-SORT's fused cost refuses a pair under the appearance floor; the DeepSORT mode refuses a pair outside
  the Mahalanobis gate; each mode's ids on the three fixtures equal the reference implementation's; a mode with a
  setting it cannot use is refused at profile load. **Guard:** `cascade` unchanged.
- **Pending wave:** R4.

### TK5 `v8-trk-engine`: profiles and ReID in the video service

- **Files:** `frame_engine/src/video/{analyser,analysers,card,settings,wiring,stage,models}.rs` and their tests
  (`video/analyser/tests.rs`, `video/analyser/tests/golden.rs`, `video/settings/tests.rs`,
  `video/service/tests/stages.rs`, `video/models/tests.rs`); `frame_engine/src/video/test_support.rs`;
  `contracts/json/retired_env.json`; `env.template` (the video block); `docs-site/docs/` video engine page; the
  device legs of `frame_engine/tests/video_analyse_device.rs` compile only.
- **Scope:** 4.3 and 4.7: `OP_VIDEO_TRACKER_PROFILE` (three variables retired in the same commit), `ClassTrackers` in
  `TrackHalf`, `TrackCard::embed` on the real card and the stubs, face landmarks through `settle`, the slot rule,
  encoder preload, `Status` and readiness, every refusal of 4.7.
- **Tests (red first):** with a profile whose vehicle group has a (stub) encoder, a detector frame makes one embed call
  holding exactly that group's detections, and none on other frames (red: no call); a face group's crops are the
  warp of its landmarks; the slot of a detector frame is held until the embed call is written; a profile naming an
  encoder that is not loaded makes the service not ready with that reason and refuses analysis; `OP_VIDEO_TRACKER`
  is refused at start as retired; a manifest whose output width disagrees with `reidFeatureSize` is refused naming
  both. **Guards:** the `default` profile's golden dump (`golden.rs`) is bit-equal to before.
- **Pending wave:** R1 (device half), R3, R5.

### TK6 `v8-trk-encoders`: PE-Core-B16 as a served model

- **Files:** `export/weights/pe.py` (the B16 variant), `export/model_sources.py`, a new `models/<name>/config.pbtxt`
  (name from the repository's convention, e.g. `pe_b16_crop_encoder`), `frame_engine/src/models/{families,pe}.rs` only
  if the family table needs the name, tests beside each.
- **Scope:** the B16 tower at the 224 bucket through the existing PE family, native and TensorRT; source and licence
  recorded in `ATTRIBUTION.md` and 02_sources; no `vit_rs` change.
- **Tests (red first):** the manifest of a B16 model loads with width 768 and 12 layers (red: no B16 entry); the export
  writes the B16 manifest; the served output is 768-d. **Pending wave:** R2 (served parity against the PyTorch tower,
  cosine as the PE rows of 09 use), R3.

### TK7a `v8-trk-harness` (Python) and TK7b `v8-trk-capture` (device test and replay binary)

- **TK7a files:** new `scripts/research/video/{mot_sets,tracker_compare}.py`, new `scripts/research/video/
  tracker_arms.json` (the registration), `tests/research_scripts/test_{mot_sets,tracker_compare}.py`; TrackEval as a
  pinned test dependency (`requirements-test.txt`, the lane may install once as the lock-file exception allows; its
  install form and pin from section 2.4).
- **TK7a scope:** converters (UA-DETRAC XML to MOTChallenge with ignore regions; CityFlow per-camera ground truth;
  MOT17), the TrackEval runner per class group, the bootstrap and the cost table, reading MOTChallenge files the
  replay binary and the device dumps write. **Tests (red first):** a two-sequence toy truth and hypothesis with a known
  HOTA and IDF1 from TrackEval's own test data; an ignore region removes a hypothesis box from the false positives;
  the bootstrap's interval on identical arms contains 0.
- **TK7b files:** `frame_engine/tests/video_gate_device.rs` (`capture_detections_and_features`),
  `frame_engine/tests/video_rig/` as needed, new `gpu_track/examples/replay_arms.rs`.
- **TK7b tests:** the replay binary on a committed tiny capture writes the expected MOTChallenge lines (red: no binary);
  the device test compiles (runs in R3).

### TK8 `v8-trk-vit-rect`: rectangular shape buckets for the PE tower (on evidence)

- **Files:** `vit_rs/src/arch/spec.rs` (a bucket becomes `(height, width)`), `vit_rs/src/{plan,exec,reference}` as the
  grid shape reaches them, the rotary tables per grid, `frame_engine/src/models/pe.rs`, tests.
- **Start only if R2 shows the landscape input ahead by the screen's margin.** **Tests:** a 192 x 256 bucket's
  reference forward equals the PyTorch tower at that size within the PE tolerance; square buckets unchanged (guard).

### TK9 `v8-trk-adopt`: defaults and docs

- **Files:** `engine/crates/frame_engine/configs/tracker/default.toml` and its group files, `docs-site/docs/` video
  pages, `docs/research/video_trackers.md` (a dated record of the comparison, numbers only for our own arms),
  `CHANGELOG.md`; deletion of a mode that section 7.5 drops, with its tests.
- **Scope:** the adopted per-group profile, written from R4 and R5 and the owner's answers.

## 10. Owner questions, each with a recommendation (the plan proceeds on the recommendation)

1. **Which ReID encoder per class?** Recommend: **vehicles: PE-Core-B16** (your production choice; Apache-2.0, no
   ReID set in its lineage), served at a 224 square first, the 192 x 256 landscape input built only if the screen
   shows it ahead; **people: PE-Core-B16 as well** (licence-clean) with the already-served PE-Core-L14 crop encoder
   as its screen rival; **faces: ArcFace** (already served). NVIDIA ReIdentificationNet and Market-1501-trained models
   only as measured arms if you accept their terms.
2. **Default mode?** Recommend: keep the NvDCF-equivalent **cascade with the correlation filter** in every group, add
   per-group values and ReID, and change a group's mode only where section 7.5's rule shows a win.
3. **Ship ByteTrack and BoT-SORT?** Recommend: **build both** (permissive licences, small), run them as arms; keep a
   mode as a selectable option only where it wins a class or ties at lower cost, and delete it otherwise. OC-SORT's
   remaining parts only if rebirths remain after ReID.
4. **Datasets:** use UA-DETRAC and CityFlow (non-commercial or unlicensed) for **evaluation only**, never to fit a
   shipped default; fit on set V, MEVA (CC BY 4.0) and train splits whose terms allow it; fetch MOT17, MOT20 and
   DanceTrack for people. Recommend yes.
5. **NVIDIA's motion re-association** (`enableReAssoc`): recommend **not now** (documented only at the key level, off
   in your production tracker); appearance recovery (G2) covers re-entries.
6. **A per-track appearance vector for search and clustering:** recommend **later**, through plan 13's track rows,
   once the encoders are chosen.
7. **Camera motion compensation for BoT-SORT on handheld video:** recommend **defer** until BoT-SORT without it shows a
   gain on set V.

## 11. Standards this plan applies, and how each is checked

| Standard | How |
|---|---|
| Rust gates (fmt, clippy `-D warnings`, doc, tests per touched crate) | lane hooks; the coordinator's wave |
| No dead code, no shims | retired variables in `retired_env.json`; a dropped mode deleted with its tests (7.5, TK9) |
| Fail closed | 4.7's refusals, each a test in TK3 to TK5 |
| Class identity by name | 4.6; TK3's tests refuse an index-keyed profile field |
| Libraries before hand-rolling | the assignment solver crate (4.5), TrackEval (7.2), `toml` (4.6); custom code only for the tracker logic itself, ported with attribution |
| Licences | 2.3; headers and `ATTRIBUTION.md` per ported file; datasets per 6.1 |
| No DeepStream figure, no disassembly-derived detail | this file's rules; reviews ask it |
| Tests red first, guards marked | each card |

## 12. Sources

- NVIDIA, Gst-nvtracker, DeepStream 9.2 developer guide:
  https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvtracker.html (read 11 Dec 2026).
- NVIDIA sample tracker configurations shipped with the DeepStream 9.2 SDK (`config_tracker_NvDCF_perf.yml`,
  `config_tracker_NvDCF_accuracy.yml`, `config_tracker_NvDeepSORT.yml`, `config_tracker_NvSORT.yml`,
  `config_tracker_IOU.yml`; Apache-2.0 headers), key names only.
- Bewley et al., "Simple Online and Realtime Tracking", ICIP 2016, arXiv 1602.00763.
- Wojke, Bewley, Paulus, "Simple Online and Realtime Tracking with a Deep Association Metric", ICIP 2017, arXiv
  1703.07402.
- crates.io API, `pathfinding` 4.17.0 and `lapjv` 0.3.0 (read 11 Dec 2026); docs.rs `pathfinding::kuhn_munkres`.
- Repository: `gpu_track` (all modules), `frame_engine/src/video/`, plans 05, 06, 06a, 13, `docs/research/video_trackers.md`,
  `scripts/research/video/{trackers_eval,video_gate}.py`.
- The owner's NAS dataset share (listed read-only 11 Dec 2026; dataset cards for UA-DETRAC, CityFlow and MEVA
  quoted for licence and size).
- Survey of 11 Dec 2026 (repositories, licences, papers and quoted figures): the links in section 2.2, 2.3, 2.4 and
  6.2 tables; GitHub API licence ids and last-push dates read that day.
