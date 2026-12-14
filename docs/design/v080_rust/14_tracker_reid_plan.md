# v0.8.0 plan 14: tracker identity: appearance re-identification by the search encoder, per-shape tracking profiles, more association modes, and a side-by-side tracker comparison

Status: **open. Built: TK1 to TK7 and TK11, merged. Open: TK8b and TK9, planned in plan 23.** Written 11 Dec 2026 on
`int/v080` at `4d41f54ac7` (lane `v8-tracker-plan`); **updated 12 Dec 2026 on `int/v080` at `6bef0dc7a3`** (all of
plan 13's lanes merged: VC3 `tasks_version` 2 and `LoadModel`, VC4a/b pose, VC7 kept stills and `video_still_boxes`,
VC8 prompts; plan 12's F1, F2 and F3 merged; the plate names renamed) with the owner's additions of 11 and 12 Dec and
one coordinator finding:

1. **NvDCF with ReID at parity with NVIDIA's documented tracker** (the public Gst-nvtracker page only). Reading the
   page again (12 Dec) corrected this plan: NvDCF's documented use of ReID is **target re-association** (`reidType`
   2, `enableReAssoc: 1` in NVIDIA's NvDCF accuracy sample); ReID similarity inside the per-frame association is
   NvDeepSORT's. Re-association is therefore built (TK10), and the plan's own "appearance recovery" rule of 11 Dec is
   dropped in its favour (one mechanism, the documented one).
2. **ReID by the search encoder.** The ReID vector of a track is the semantic-search embedding (one pass: track and
   search). Candidates are the library's own crop encoder and light, pruned or quantized PE variants; a dedicated ReID
   model is the fallback when no search encoder reaches the identity accuracy needed. The choice is made by accuracy
   and speed **measured in our Rust stack**, compared against published ReID models, not on paper numbers alone
   (sections 5, 7.5).
3. **Per-shape profiles by detector class** (tractor-trailers, tall people): per-group ReID crop aspect and per-group
   motion noise (section 4.6).
4. **Side-by-side tests with and without ReID, and against DeepStream**; DeepStream figures stay in the coordinator's
   private RESULTS files, never in a tracked file (section 7.4).
5. **Seam with plan 15** (vehicle "following" detection, planned in parallel): the track-level appearance vector is
   stored once and searchable, and plan 15 reads it (section 4.8).
6. **A host wait in the tracker's learn step** (coordinator, 12 Dec, from the video-speed stock-take): the device
   backend of the correlation filter waits for its stream at the end of every learn call
   (`gpu_track/src/dcf/device.rs` `learn_batch`, line 485 at `6bef0dc7a3`), one of about six host waits per detector
   frame left in the video path. It becomes a stream event the slot's release waits on, with byte-identical tracks
   (G15, TK12).

A fresh implementation agent executes one card of section 9 from this file plus the files that card names. Paths are
under `engine/crates/` unless they start at the repository root or with `engine/video_engine/`, `src/`, `docs/`,
`docs-site/`, `scripts/`, `tests/`, `export/`, `models/` or `contracts/`. Marks: **[E]** measured or read (source
given), **[P]** this plan's design or arithmetic, **[U]** unknown until a lane or a wave measures it. Codes are local to
this file: gaps G1 to G15, arms A0 to A12 and D1 to D2, encoders E1 to E9, sets S-face, S-vehicle, S-person, S-clean,
lanes TK1 to TK12, wave rows R1 to R11.

**Rules this plan keeps.**

- **No DeepStream figure** in this file or any tracked file (plan 05 §5.6): no timing, accuracy or agreement number
  of NVIDIA's tracker, and no ranking of a comparison with it. A row against DeepStream is named here with its
  method, never its number; its result stays in the coordinator's **private RESULTS file** (untracked, under the main
  checkout's `.claude/work/`).
- **Public documentation only.** Everything said here about NvDCF, NvDeepSORT, NvSORT, the ReID module and
  re-association comes from NVIDIA's public Gst-nvtracker page (DeepStream 9.2) and the sample configuration files
  NVIDIA ships with the SDK (key names and values only). Nothing comes from reading NVIDIA's binaries: the DeepStream
  licence forbids reverse engineering, and some private notes the owner keeps describe such reading; no detail of
  that kind is used here or may be used by a lane. Where the page is silent, the choice is this plan's own, marked
  [P], with the published open-source tracker it follows.
- **The owner's production app is private.** This file states only what the brief itself states about it (NvDCF with a
  ReID block; a PE-Core-B16 appearance encoder, 768-d, landscape 192 x 256 input, against NVIDIA's person-trained
  ReIdentificationNet) and the public NVIDIA key names its configuration uses. No path, class name, measured number
  or file content of it is copied. Lanes never read it. Class names in shipped profiles are the public detectors'
  (COCO names); a deployment's own detector names its own groups in its own profile file.
- **Licences checked per source** (section 2.3). Ported algorithms carry a header with the source repository, its
  licence and commit, and an `ATTRIBUTION.md` entry in the same commit.
- **Code first, benchmarks after** (owner, 12 Dec): every lane codes and runs light checks only; every screen,
  capture, replay, device arm and timing is a wave row (section 8) the coordinator runs after all coding.

## 0. The user's job

A user puts videos into the library or a project. The engine finds people, vehicles and faces with the existing
detectors, and the tracker turns those per-frame boxes into **identities**: one track per object for as long as it is
in view, not restarted after an occlusion, not duplicated while it is visible, not swapped with a neighbour. Tracks are
what search finds ("the clip where this car appears", "every video of this person"), what video stills and their
boxes carry into labeling (`video_still_boxes.track_no`, plan 13 §4.10), and what a cluster of one object's crops is
built from. A swapped or split track puts two objects in one cluster or one object in two, so the user labels the same
thing twice or labels a mixture, and the trained model learns from that.

When the track's appearance vector is the search embedding, one pass gives both: the tracker keeps the identity, and
the same vector makes the track findable by text and by example, and lets plan 15 notice the same vehicle again in
another video.

People and vehicles behave differently:

- **Box shape.** A person's box is tall (height over width about 2 to 3); a car's is wide; a tractor-trailer's is very
  wide and its aspect ratio swings as the trailer turns; a bus's changes as it turns. A filter whose noise does not
  scale with the box mispredicts small far objects and large near ones alike, and a crop squeezed into a square
  wastes most of its pixels on a very wide or very tall object.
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

### 1.1 `gpu_track` (read at `6bef0dc7a3`; unchanged since `4d41f54ac7`)

| Part | File | What it does | Source it follows |
|---|---|---|---|
| Boxes | `gpu_track/src/bbox.rs` | `BBox` top-left, width, height in pixels | |
| Filter | `gpu_track/src/kalman.rs` `BboxKalman` | the documented SIMPLE estimator: state `{x, y, w, h, dx, dy}`, constant velocity, fixed noise from `processNoiseVar4Loc/Size/Vel`, measurement variance `measurementNoiseVar4Detector` or `...Tracker`; initial covariance its own choice (stated in the module) | Gst-nvtracker "State Estimator"; SORT |
| Pair score and matcher | `gpu_track/src/assoc.rs` | IoU, size similarity (smaller area over larger), weighted sum with floors (`ScoreRule::score_with`), a visual term when a visual tracker located the target; **greedy** matching best score first (`greedy_match`; not Hungarian; its test shows the difference) | Gst-nvtracker "Data Association" ("each stage uses greedy matching") |
| Lifecycle | `gpu_track/src/lifecycle.rs` | tentative, active, inactive (shadow), terminated; `probationAge`, `earlyTerminationAge`, `maxShadowTrackingAge`, `minTrackerConfidence`; the service's expiry net (`ExpiryNet`, `TRACK_EXPIRY_FRAMES` 150, must exceed the shadow age) | Gst-nvtracker "Target Management" |
| Tracker | `gpu_track/src/sort.rs` `SortTracker` (599 lines) | `step`, `step_classes`, `step_with`, `step_with_classes`, `step_predict_only(_with)`; predict, visual localize, association (greedy, or the three-stage cascade), a **recovery stage** of its own (`recover`, `recovery_score`: by overlap; where last seen, OC-SORT's observation-centric recovery; bounded by `RECOVERY_MAX_AGE` 15 detector frames, ByteTrack's lost-track buffer), lifecycle, `spawn` with `minIouDiff4NewTarget`, `create` (ids from the tracker's own `next_id`), `report` | Gst-nvtracker; SORT; OC-SORT; ByteTrack |
| Visual tracker | `gpu_track/src/visual.rs` (`Visual` seam), `gpu_track/src/dcf/` | the correlation-filter tracker (ColorNames and HOG features, `featureImgSizeLevel`, `filterLr`, `filterChannelWeightsLr`, `gaussianSigma`), on the host (`CpuBackend`) or on the card (feature `device`, `DcfKernels`, `dcf/device.rs` `GpuBackend`); its response is the pair's visual similarity and a second Kalman measurement. The device backend runs every kernel and copy of a call on its one stream and **ends every call with `finish` (`stream.synchronize`)**: `localize_live` because it reads the responses back (a real host need), `learn_batch` (line 485) only so the card side may overwrite the frame and the pinned upload block is free again; the video card therefore releases a tracked slot as `Release::HostComplete(HostContract::TrackerStepReturned)` (`video/card.rs` `release_of_step`; the marker trait `HostCompleteStep` in `video/analyser.rs`, whose doc names the lane that would replace the wait by an event fence) | Gst-nvtracker "NvDCF Visual Tracker" |
| Configuration | `gpu_track/src/config.rs` (718 lines) `TrackerConfig::parse` | the OpenCV YAML subset DeepStream reads; groups `BaseConfig`, `TargetManagement`, `DataAssociator`, `StateEstimator`, `VisualTracker`; `TrajectoryManagement` skipped whole (`apply`); **fails closed** on any unknown key or group | Gst-nvtracker "Configuration File Settings" |

What the parser refuses today, by line and reason (`config.rs`):

- `stateEstimatorType` other than 1: "only the simple bbox filter (1) is implemented";
- `useAspectRatio: 1`: "the aspect-ratio state is not implemented";
- `noiseWeightVar4Loc` or `noiseWeightVar4Vel` at 0 or above: "height-proportional noise is not implemented";
- `dataAssociatorType` other than 0, `visualTrackerType: 1` (legacy NvDCF), `vpiBackend4DcfTracker: 2` (PVA);
- a `ReID:` group: "unknown group ReID" (there is no ReID at all);
- any key NVIDIA's NvDeepSORT and NvSORT samples add (`thresholdMahalanobis`, `minMatchingScore4ReidSimilarity`,
  `matchingScoreWeight4ReidSimilarity`, `usePrediction4Assoc`): "unknown key".

`config.rs` is already over the 700-line guide; TK2b splits it by group (a pure move) before it adds the `ReID` and
`TrajectoryManagement` groups, so later lanes edit disjoint files.

### 1.2 The video service (read at `6bef0dc7a3`)

- **One configuration for every class.** `frame_engine/src/video/wiring.rs` `tracker_config` parses one file,
  `engine/video_engine/configs/tracker_nvdcf_perf.yml` (NVIDIA's NvDCF perf sample, Apache-2.0, read with
  `include_str!`), applies the adopted rules (`age_skipped_frames`, recovery by overlap and where last seen; plan 05
  §3.5) and returns `(TrackerConfig, Option<DcfParams>)`. Faces are a class of their own
  (`AnalyserConfig::face_class`, one past the detector's labels) inside that same tracker, separated from objects only
  by `checkClassMatch: 1`.
- **Per video since VC3.** `video/analysers.rs` builds each video's `AnalyserConfig` (`config_for`) from the request's
  `tasks_version` 2 fields (`run_objects`, `object_model`, `want_faces`): `objects: Option<ObjectModel>`, the chosen
  detector's `labels`, and the shared `tracker` and `dcf`. The window builder's shadow age is counted per video
  (`counted_shadow_age`, `max_shadow_tracking_age`) and the expiry net lives in `video/sampling.rs` (`ExpiryNet::new`
  with the tracker's `max_shadow_tracking_age`). `LoadModel` loads a detect model outside any video's slot.
- **Where the tracker runs** (`video/analyser.rs`): the track thread (`TrackHalf`, one `SortTracker` and an optional
  `Dcf` per video) waits for the detectors' answers, settles them (`TrackHalf::settle`: objects through
  `detect::settle`, faces through `faces::settle`, **landmarks dropped**) and steps the tracker
  (`TrackHalf::step`: `step_classes` without the visual tracker, `TrackCard::step_with` + `step_with_classes` with it).
  The `TrackCard` trait has `backend`, `step_with`, `release_of_step`; the track side makes **no model call**; the
  decode side submits the detector calls (`FrontCard::submit`). With the visual tracker off, a non-detector frame gets
  no slot and a detector frame's slot is released once its calls and still are queued.
- **Settings** (`video/settings.rs`): `OP_VIDEO_TRACKER` (`nvdcf` default, `sort`), `OP_VIDEO_TRACKER_FEATURE_LEVEL`
  (1 to 5), `OP_VIDEO_FACE_TRACKING` (`adopted` default, `previous`). All three are documented in `env.template`'s
  video block (lines about 992 to 999).
- **What leaves the engine** (`engine/video_engine/proto/video_engine_v1.proto`): per still, `TrackedBox`es
  (`track_no`, `class_name`, box, score); per ended track, `TrackEnded` (`track_no`, `class_name`, span, best time and
  box, score, `n_frames`), built in `video/sampling.rs` (`summary`). **No appearance vector leaves the engine.**
- **What Python stores** (`src/services/library/video/analyse_window.py`, `src/db/repos/video_frames.py`
  `TrackWrite`, `WindowWrite`): `video_object_tracks` (one row per object track, no vector), `video_still_boxes`
  (migration 0079, `track_no` per still box), `video_face_tracks` (face tracks from the stills' ArcFace vectors, made by
  the tracks job). Video stills go through the photo engine for the whole-frame vector, faces, text and pose
  (`analyse_stills.py`); **no crop vector is made for a video's object boxes or tracks.**
- **The embedding registry** (`src/domain/embedding_spaces.py` `Target`; `src/db/models/embeddings.py`
  `SPACE_TARGETS`): `item`, `box`, `frame`, `item_text`, `face`, `video_frame`. A photo's box crop vector (target
  `box`) is made by the library's crop encoder (`src/services/core_encoder.py`: `pe_crop_encoder`, PE-Core L14 at 224,
  for `OP_CORE_ENCODER=pe`; MobileCLIP2-S2 for `mobileclip`), cut by the photo crop rule of
  `frame_engine/src/branches/embed.rs` (`embed_crops`: PE letterboxes the box into the square with
  `letterbox_geometry`; MobileCLIP centre-crops it). `video_frame` (migration 0037) is the precedent for adding a
  video target to the registry.

### 1.3 What the truth says today [E]

- **Set V, run RV6, 91 clips** (`docs/research/video_trackers.md`; scored by `scripts/research/video/trackers_eval.py`
  and `video_gate.py`): face boxes with identities of the judges' own naming, one judged frame every 2 s, 40 px and
  96 px readings, the original and the extended truth (round 3), and two clocks (the registered one and the container
  clock of `clock_correction.json`). **It holds identity truth for faces only.** People are judged as letters per
  frame without boxes; there is no vehicle identity truth in set V at all.
- **After lane v8-video-interval** (plan 05 §3.5): coverage 0.937, purity 0.985, tracks per appearance 1.246 (native,
  extended truth, 40 px, corrected clock). The splits that remain are named there: "rebirths after cuts and
  re-entries elsewhere need appearance re-identification". The replay fixtures of those splits are in
  `gpu_track/tests/fixtures/` (`split_rebirth_{1,2,3}.jsonl`, `split_duplicate_{1..5}.jsonl`,
  `recovery_other_person.jsonl`, `crossing.jsonl`, `interval.jsonl`).
- **No figure for vehicles or for people's tracks exists** in the repository. A vehicle or person tracker decision
  needs a new truth set (section 6).

### 1.4 What the owner's production tracker adds (public key names only)

From the brief and the public NVIDIA keys the owner's configuration sets: an NvDCF tracker (visual tracker on, ColorNames
and HOG) with a `ReID:` group whose encoder is a PE-Core-B16 image tower producing 768-d features from a landscape
192 x 256 crop, L2-normalised (`addFeatureNormalization`), squashed rather than letterboxed (`keepAspc: 0`), with a
per-target gallery (`reidHistorySize`) and ReID features handed out per object (`outputReidTensor`). Its association
weights the visual term above IoU, for dense traffic where overlap alone swaps neighbours. NVIDIA's motion-based
re-association (`enableReAssoc`) is not switched on there. Its NvDeepSORT and NvSORT variants use NVIDIA's REGULAR
estimator with `useAspectRatio: 1` and height-proportional noise (`noiseWeightVar4Loc`, `noiseWeightVar4Vel`), which
is exactly what our parser refuses (1.1). This plan does not infer anything further about that configuration;
parity is with NVIDIA's **documented** tracker (2.1), and the private side-by-side (D rows) is where the owner's own
tracker is compared.

**The encoder.** PE-Core-B16 is Meta's Perception Encoder, core variant, ViT-B/16 (public weights, Apache-2.0; section
2.3), used **zero-shot** as an appearance embedding, not a model fine-tuned on a ReID set. The engine already serves
the larger PE-Core image tower natively (`vit_rs`; `frame_engine/src/models/pe.rs`: `pe_image_encoder` at 336 and
`pe_crop_encoder` at 224, one weight file, 1024-d output), so the B16 tower is the same family at a smaller size.
NVIDIA's ReIdentificationNet is a ResNet-50 person model (256 x 128 input) trained on person ReID data.

## 2. Documented patterns and sources, read first

### 2.1 NVIDIA's documented tracker (public page, DeepStream 9.2) [E]

From the Gst-nvtracker page (https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvtracker.html,
read 11 Dec 2026 and again, for ReID and re-association, 12 Dec 2026):

- **State estimator.** `stateEstimatorType` is "DUMMY=0, SIMPLE=1, REGULAR=2, SIMPLE_LOC=3". SIMPLE has 6 states
  `{x, y, w, h, dx, dy}`; REGULAR has 8, adding `dw, dh`; SIMPLE_LOC has 4, `{x, y, dx, dy}`. With `useAspectRatio`
  the filter "uses the aspect ratio a and its velocity in place of w and dw" (mainly for NvDeepSORT).
  `noiseWeightVar4Loc` and `noiseWeightVar4Vel` are weights that, when set, make the location and velocity noise
  proportional to the box height. **The page gives no formula** (G3 takes DeepSORT's published one).
- **ReID module.** `reidType` is "{ DUMMY=0, NvDEEPSORT=1, Reid based reassoc=2, both NvDEEPSORT and reid based
  reassoc=3}". The ReID similarity term in the per-frame association is "specific to NvDeepSORT tracker"; for NvDCF
  the page says "NvDCF can still allow the use of Re-ID module for target re-association for longer-term robustness",
  and NVIDIA's `config_tracker_NvDCF_accuracy.yml` as shown on the page carries a `ReID:` block with `reidType: 2`
  ("# need customization"; "No vehicle Re-ID models are included in DeepStream so far") and `enableReAssoc: 1`,
  `reidExtractionInterval: 2` under `TrajectoryManagement`. For NvDeepSORT association the **detections** are cropped
  and resized to the network input (`inferDims`, `keepAspc` choosing whether the aspect is kept); for re-association
  the **targets'** features are extracted every `reidExtractionInterval` frames (-1: only a target's first frame) and
  kept in a per-target gallery (`reidHistorySize`). The similarity of a detection and a target is the **maximum cosine
  similarity** (dot product of L2-normalised features) between the detection's feature and the target's gallery, in
  [0, 1]; `addFeatureNormalization` normalises an encoder output that is not. Key table defaults: `reidType` 0,
  `reidFeatureSize` 128, `reidHistorySize` 100, `addFeatureNormalization` 0, `keepAspc` 1, `outputReidTensor` 0,
  `inferDims` [128, 64, 3]; the inference keys (`batchSize`, `networkMode`, `inferDims`, `colorFormat`, `offsets`,
  `netScaleFactor`, `onnxFile`, `modelEngineFile`) are the "Model Inference" module's.
- **ReID output.** `outputReidTensor: 1` "Output Re-ID features to user meta for downstream usage"; supported
  "whenever NvDeepSORT or Re-ID based re-association is used"; features are extracted only on frames the detector
  produced boxes on unless the detector interval is 0. The page's file dump writes one object per line: the object id,
  then its feature.
- **Score (NvDeepSORT).** The pair score is the weighted sum of IoU, size similarity, ReID similarity and visual
  similarity, each with its own floor. The NvDeepSORT key table spells the weight `matchingScoreWeight4ReIDSimilarity`
  (default 0.0) and the floor `minMatchingScore4ReidSimilarity` (default 0.0, "Min Re-ID threshold to match targets
  and tentative detection"); NVIDIA's shipped NvDeepSORT sample spells the weight `matchingScoreWeight4ReidSimilarity`.
  TK2b reads the page and the sample again and accepts exactly NVIDIA's documented spellings (both appear in NVIDIA's
  documentation), no others.
- **NvDeepSORT.** A detection-target pair is gated by the **Mahalanobis distance** of the detection to the target's
  predicted state and its uncertainty (`thresholdMahalanobis`); ReID similarity as above; NVIDIA's cascaded
  association replaces DeepSORT's matching by track age. `dist_ij = (D_i - Y_j)^T S_j^-1 (D_i - Y_j)` over the
  detection and the target's predicted measurement and its covariance; `thresholdMahalanobis` defaults to -1 (off)
  and counts as set above 0; the page recalls the original DeepSORT value 9.4877 (the 95 % chi-square bound for 4
  degrees of freedom).
- **Target re-association** (`TrajectoryManagement`; "can be effective only when the state estimator is enabled").
  Five documented steps: **tracklet prediction** (when a target is lost, its predicted path is stored), **ReID
  feature extraction** (at the interval, into the gallery), **target id acquisition** (a new target is checked against
  the stored tracklets for a reappearance), **tracklet matching** (motion and ReID similarity combined into a total
  score), **tracklet fusion** (matched tracklets merged into one). The page documents the keys and their meanings, not
  the algorithm. Keys and defaults from the page's key table: `useUniqueID` 0, `enableReAssoc` 0,
  `minMatchingScore4Overall` 0.4, `minTrackletMatchingScore` 0.4, `minMatchingScore4ReidSimilarity` 0.8 ("Min ReID
  score for re-association"), `matchingScoreWeight4TrackletSimilarity` 1.0, `matchingScoreWeight4ReidSimilarity` 0.0,
  `minTrajectoryLength4Projection` 20, `prepLength4TrajectoryProjection` 10, `trajectoryProjectionLength` 90,
  `maxAngle4TrackletMatching` 40, `minSpeedSimilarity4TrackletMatching` 0.3,
  `minBboxSizeSimilarity4TrackletMatching` 0.6, `maxTrackletMatchingTimeSearchRange` 20,
  `trajectoryProjectionProcessNoiseScale` 1.0, `trajectoryProjectionMeasurementNoiseScale` 1.0,
  `trackletSpacialSearchRegionScale` 0.0, `reidExtractionInterval` 0. The page's two tables disagree on the default of
  `minMatchingScore4ReidSimilarity` (0.0 for the data associator, 0.8 for re-association); our files always set it.
- **Shadow tracking.** A target in shadow mode is not reported downstream; `outputShadowTracks: 1`
  (`TargetManagement`, parsed today) reports it as miscellaneous data.
- **Per-class configuration: none.** One configuration per tracker instance; sub-batches split by stream (each may
  have its own file), not by class; `checkClassMatch` (default 1) keeps classes from associating and re-associating;
  `operate-on-class-ids` filters classes. Per-class sizes exist only for SV3DT's `modelInfo`.
- **The page has no accuracy table** of NVIDIA's trackers on MOT17 or any set; it compares them only qualitatively.

**Parity target** [P]: our tracker accepts NVIDIA's documented keys of every module above (except the ones a served
model owns, 4.3, and the legacy and PVA backends), with the documented meaning; where the page documents only a key's
meaning (re-association's algorithm), our implementation is written from that meaning and the published open
trackers, and the private side-by-side (D rows) shows how close it comes. Parity is a refusal-free load of NVIDIA's
NvDCF accuracy, NvDCF perf, NvDeepSORT and NvSORT samples (with the `ReID` block's model keys replaced by our profile's
served encoder), checked by a test per sample (TK2b, TK10).

### 2.2 Open-source trackers and ReID projects (survey of 11 Dec 2026, extended 12 Dec)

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
of different appearance (vehicles in queues, a person leaving and coming back), exactly the residual splits of 1.3.
So ReID is measured per class, with and without, not assumed.

**ReID models and projects.**

| Item | Licence, activity | Weights and their training data | Use here |
|---|---|---|---|
| Meta Perception Encoder, PE-Core ([facebookresearch/perception_models](https://github.com/facebookresearch/perception_models)) | Apache-2.0 code; `LICENSE.PE` is Apache-2.0 for the models; timm's `vit_pe_core_base_patch16_224.fb` card states apache-2.0 | image-text pairs, no ReID set; Bolya et al., arXiv 2504.13181. Released sizes (README, read 12 Dec 2026, zero-shot IN-1k): **T16-384** 62.1, **S16-384** 72.7, **B16-224** 78.4, **L14-336** 83.5, G14-448 85.4 | the search-encoder candidates (section 5): L14 (today's crop encoder) and the light B16, S16, T16 |
| Token Merging, ToMe (Bolya et al., ICLR 2023, arXiv 2210.09461) | the algorithm from the paper; the reference repository's licence is [U] (TK7c checks it before reading its code) | training-free: merges similar tokens between attention and MLP | a "pruned L14" candidate, screened in PyTorch first (E4) |
| NVIDIA TAO ReIdentificationNet (ResNet-50) | NGC card "ready for commercial use", no licence name on the card; NVIDIA model terms | Market-1501 (751 ids) plus AI City 2023 people (partly synthetic); input 3 x 256 x 128; 256-d in the TAO config | evaluation-only comparison in the screen (owner, 12 Dec: compare against published ReID models); a shipped fallback only on the owner's yes (section 10) |
| FastReID ([JDAI-CV/fast-reid](https://github.com/JDAI-CV/fast-reid)) | Apache-2.0 code, stale | person and vehicle zoos trained on Market-1501, DukeMTMC, MSMT17, VeRi, VehicleID, VERI-Wild (non-commercial sets) | evaluation-only comparison in the screen (SBS-R50 VeRi and MSMT17); never shipped |
| Torchreid / OSNet ([KaiyangZhou/deep-person-reid](https://github.com/KaiyangZhou/deep-person-reid)) | MIT code | Market, Duke, MSMT variants (non-commercial data); ImageNet-only variants exist | evaluation-only comparison (OSNet x1.0 MSMT17, BoxMOT's default family); an ImageNet-only OSNet is the only licence-clean person-ReID fallback |
| CLIP-ReID, TransReID | MIT code, stale | per-dataset weights (MSMT17, Market, VeRi, VehicleID) | evaluation-only comparison (CLIP-ReID ViT-B/16 on VeRi and MSMT17: the published "CLIP fine-tuned for ReID" yardstick against our zero-shot PE); never shipped |
| A permissive vehicle ReID model with clean training data | none found | VeRi-776 and VehicleID are non-commercial, on request | hence the search encoder zero-shot for vehicles |

### 2.3 Licences: what each allows in this AGPL-3.0 repository

- **MIT and Apache-2.0** (ByteTrack, BoT-SORT, OC-SORT, Deep OC-SORT, Hybrid-SORT, BoostTrack, roboflow/trackers,
  PE-Core, TrackEval, py-motmetrics, `pathfinding`, `lapjv`): may be ported into AGPL-3.0 code, keeping the copyright and
  licence notice and stating changes (Apache-2.0 also its NOTICE). **This plan ports only from these** (ByteTrack and
  BoT-SORT for TK4a) and writes the NVIDIA-equivalent parts from the public page.
- **GPL-3.0** (DeepSORT, StrongSORT, SMILEtrack): GPLv3 and AGPLv3 section 13 allow combining into an AGPL-3.0 work,
  but this plan does not copy them: the DeepSORT filter is written from its paper, and its reference code is only a
  test oracle run out of tree (TK1).
- **AGPL-3.0** (Ultralytics' trackers, BoxMOT): the same licence as ours, so copying would be allowed with notices,
  but their trackers derive from the MIT originals, which are the cleaner source; not copied.
- **Weights:** a code licence does not cover weights. Weights trained on Market-1501, DukeMTMC (withdrawn by its
  authors), MSMT17, VeRi-776, VehicleID or CityFlow carry those sets' non-commercial terms; CityFlow's licence also
  covers "any models developed using the DATASET". **Evaluation-only comparisons** (the screen, R2) load such weights
  in the research script out of the engine, for internal measurement and the research paper; they are never served,
  shipped, committed or used to fit a default.
- **NVIDIA's samples** (Apache-2.0 headers) may be read and their key names and values used; the shipped
  `tracker_nvdcf_perf.yml` already is.

### 2.4 Evaluation tools

- **TrackEval** ([JonathonLuiten/TrackEval](https://github.com/JonathonLuiten/TrackEval), MIT; last push Jul 2024,
  stale but the reference implementation of HOTA, used by MOTChallenge, KITTI and BDD): HOTA (DetA, AssA, LocA),
  CLEAR (MOTA, ID switches, fragmentation), Identity (IDF1, IDP, IDR), Count; MOTChallenge 2D, KITTI 2D and BDD100K
  formats. Not released on PyPI under its own name: TK7a pins it by commit (`git+https://...@<sha>` in
  `requirements-test.txt`, the lock-file exception of the lane rules) after checking it runs on the venv's Python
  (its README says tested on Python 3.7; numpy deprecations are a known issue to check, not patch silently).
- **py-motmetrics** (MIT, PyPI 1.4.0 of Dec 2022, repository active; `requirements-test.txt` pins `motmetrics==1.4.0`):
  CLEAR and identity measures, no HOTA. It stays the scorer of the registered RV6 rows.
- **Retrieval metrics** for the encoder screen: ROC AUC of same-identity pairs, mAP and rank-1 of a query split
  (the ReID convention of Market-1501 and VeRi papers); computed with numpy and scikit-learn's `roc_auc_score` and
  `average_precision_score` (in the test venv [U]: TK7c checks and uses them rather than writing its own).
- **HOTA:** Luiten et al., "HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking", IJCV 2021, arXiv
  2009.07736. **CLEAR MOT:** Bernardin and Stiefelhagen 2008. **Identity measures:** Ristani et al. 2016, arXiv
  1609.01775.

## 3. The gaps, against the documented NvDCF and NvDeepSORT and against the open trackers

| # | Gap | Today | What closes it | Lane |
|---|---|---|---|---|
| G1 | **ReID appearance seam** (features, a gallery per target, max cosine) and **ReID in the association score** (`reidType` 1, NvDeepSORT's term) | none; the `ReID:` group is refused | `gpu_track` appearance module (4.2) and the score term; features extracted by the frame engine (4.3) | TK2a, TK2b, TK5 |
| G2 | **Target re-association** (`reidType` 2 or 3, `enableReAssoc: 1`, the `TrajectoryManagement` keys): a lost target re-found by motion and appearance (rebirths after cuts, re-entries elsewhere); NvDCF's documented ReID use | the recovery stage, bounded at 15 detector frames, by overlap alone; `TrajectoryManagement` skipped | the five documented steps (4.2a); **replaces** the 11 Dec plan's own "appearance recovery" rule | TK10 |
| G3 | **Height-proportional noise** (`noiseWeightVar4Loc`, `noiseWeightVar4Vel`) | refused | DeepSORT's published form (4.4) | TK1 |
| G4 | **REGULAR estimator and the aspect-ratio state** (`stateEstimatorType: 2`, `useAspectRatio: 1`) | refused | an 8-state filter with `w` or `a` (4.4) | TK1 |
| G5 | **Mahalanobis gating** (`thresholdMahalanobis`, NvDeepSORT) | none | the filter's gating distance (TK1) and the DeepSORT-equivalent mode (TK4a), its key (TK4b) | TK1, TK4a, TK4b |
| G6 | **Per-class configuration** | one configuration for all classes | class groups by name, one tracker per group, one id space per video (4.6) | TK3a, TK3b |
| G7 | **Optimal assignment** (ByteTrack, BoT-SORT, OC-SORT use a linear assignment solver) | greedy only (correct for the NvDCF-equivalent: NVIDIA documents greedy) | a maintained Rust solver crate (4.5) | TK4a |
| G8 | **ByteTrack and BoT-SORT modes** | none (ByteTrack's buffer and OC-SORT's recovery are borrowed as rules) | modes beside the cascade (4.5) | TK4a, TK4b |
| G9 | **Face identity as ReID** (ArcFace on aligned faces) | the engine computes ArcFace for photos and stills only; the track thread drops face landmarks | carry the landmarks through `settle`, warp and embed with the photo path's `faces::align` (4.3) | TK5 |
| G10 | **ReID output per object** (`outputReidTensor`) | none | the per-object feature of each reported target (4.2) | TK2b |
| G11 | **Camera motion compensation** (BoT-SORT's GMC; handheld phone video) | none | deferred until BoT-SORT without it shows a gain (question 6) | later |
| G12 | **Track appearance vector, stored and searchable** (one per object track, in the search encoder's space; plan 15's input) | none leaves the engine; no registry target | `TrackEnded` carries it, a `video_track` registry target stores it (4.8) | TK11a, TK11b |
| G13 | **Per-shape profiles** (tractor-trailers, tall people): per-group crop aspect for ReID, per-group motion noise | one square crop rule (photos), one noise | the group's crop geometry (4.3, 4.6) and its own NVIDIA-format file (TK1's keys); rectangular PE buckets (TK8) | TK3a, TK5, TK8 |
| G14 | **ReID by the search encoder** (one pass) with light, pruned and quantized PE candidates and a dedicated ReID fallback | no ReID encoder served | candidates served (TK6a), a generic dedicated-ReID family (TK6b), the screen (TK7c), the adoption rule (7.5) | TK6a, TK6b, TK7c, TK9 |
| G15 | **A host wait at the end of every correlation-filter learn call** (`dcf/device.rs` `learn_batch`) | the host waits for the tracker stream each detector frame; the slot is released by the `TrackerStepReturned` host contract | an event recorded on the tracker stream after the learn, the slot released `Release::After(event)`, the pinned upload block reused only after its copy's event (4.9) | TK12 |

The refusal of `visualTrackerType: 1` (legacy NvDCF) stays: our correlation filter is the equivalent of type 2, and a
file that asks for type 1 is refused rather than silently run as 2. Comparison profiles are written from NVIDIA's
public samples (section 7), never from the owner's file.

## 4. Design [P]

### 4.1 Shape of the change

```text
frame_engine (track thread)                        gpu_track
  settle -> detections (+ face landmarks)
  per group with ReID: crops at the group's
  geometry -> TrackCard::embed (served encoders,
  batched through gpu_sched)
  features ----------------------------------------> ClassTrackers::step(detections, features, visual)
                                                       group "vehicle": Cascade (+DCF) + re-association (reidType 2)
                                                       group "long_vehicle": own crop aspect and motion noise
                                                       group "person": Cascade | ByteTrack | BotSort | DeepSort
                                                       group "face": Cascade (+DCF) + ArcFace gallery
                                                       one IdSource per video
  <-------------------------------------------------- per-object features (outputReidTensor),
                                                       track appearance on termination
  TrackEnded { ..., appearance, appearance_model } --> Python: video_track vectors (registry target video_track)
```

`gpu_track` stays free of models and of the card: it receives features as plain `f32` vectors, exactly as it receives
the correlation filter's answers through the `Visual` seam today. The frame engine owns crops, encoders and batching.

### 4.2 Appearance (ReID) in `gpu_track` (G1, G10)

- **Seam (TK2a, new files only).** `gpu_track/src/appearance.rs`: `Feature` (an L2-normalised `Box<[f32]>`, dimension
  checked against the group's `reidFeatureSize`), `Gallery` (per target: a ring of at most `reidHistorySize` features;
  the similarity to a detection is the maximum dot product over the ring, NVIDIA's documented rule;
  `GalleryRule::Ema { alpha }` is the BoT-SORT form, a moving average with its paper's `alpha`, used only by that
  mode), `Gallery::summary()` (the L2-normalised mean of the ring, the track vector of 4.8 [P]; the screen compares it
  with the best-box feature, R2), and `normalize` for `addFeatureNormalization: 1`. A feature whose norm is zero or
  not finite is refused (no feature for that detection), never divided. `gpu_track/src/ids.rs`: `IdSource`, the one
  id counter a video's trackers draw from (moved out of `SortTracker::next_id` by TK3b; the modes of TK4a use it from
  the start).
- **Input (TK2b).** A new `SortTracker` entry takes `features: &[Option<Feature>]`, one per detection, `None` where the
  class has no ReID or the crop was empty. The existing `step*` methods keep their signatures and code, so a group
  without ReID runs exactly today's code (bit-equal replay, a guard test).
- **Score (TK2b; `reidType` 1 or 3).** `ScoreRule` gains `weight_reid` and `min_reid`; `score_with` adds
  `weight_reid * similarity` for a pair whose target has a gallery and whose detection has a feature, and refuses the
  pair under `min_reid`. A pair missing either side is scored as today. Used in the cascade's first stage (validated
  targets against confirmed detections), as NVIDIA documents for NvDeepSORT; the IoU-only stages stay IoU-only. In a
  `cascade` group with the visual tracker on, this is a combination the page does not describe; it runs only as arm
  A4, never in the parity arm.
- **Gallery update (TK2b).** A target's gallery takes the feature of the detection matched to it, at most every
  `reidExtractionInterval + 1` detector frames (0 = every matched frame, -1 = only the target's first), read from
  `TrajectoryManagement`, which stops being skipped whole: TK2b reads `useUniqueID` and `reidExtractionInterval` and
  refuses every other `TrajectoryManagement` key as "re-association is not built yet" until TK10 adds them (the
  refusal names the key; TK10 replaces the refusal with the keys, no shim).
- **Output (TK2b; G10).** With `outputReidTensor: 1`, `FrameResult` gains `features: Vec<(u64, Feature)>` (each
  reported target's feature on a frame it was extracted, NVIDIA's per-object output) and `ended_appearance:
  Vec<(u64, Feature)>` (each terminated target's `Gallery::summary`). Both are new fields; `terminated: Vec<u64>` is
  unchanged, so the frame engine compiles untouched until TK5 and TK11b read them.

### 4.2a Target re-association (G2, TK10)

Written from the page's five steps and key meanings (2.1); where the page is silent, the choice follows the cited open
tracker and is marked [P].

- **Tracklet prediction.** When a reported target is first missed (lost), its last
  `prepLength4TrajectoryProjection` states seed a constant-velocity projection over `trajectoryProjectionLength`
  frames, with the process and measurement noise of the group's filter scaled by
  `trajectoryProjectionProcessNoiseScale` and `trajectoryProjectionMeasurementNoiseScale`; a target with fewer than
  `minTrajectoryLength4Projection` frames of history is not projected. The tracklet is kept in a store (new module
  `gpu_track/src/reassoc.rs`) until `maxTrackletMatchingTimeSearchRange` frames after the target terminates.
- **ReID feature extraction.** The target's gallery (4.2) is frozen into the tracklet when it is lost.
- **Target id acquisition.** A target is checked once, when it is validated (leaves probation), against the stored
  tracklets of its class (`checkClassMatch`) whose projection reaches the frames the target has shown. The page says
  a new target "gets an ID only after it is validated", and TK10 follows it (the plan's first text checked at creation
  and, at `reidType` 3, during probation); the new target's own id is therefore never reported.
- **Tracklet matching** [P]: candidates must pass the documented floors: the projected box against the new target's
  first boxes, angle of motion within `maxAngle4TrackletMatching`, speed similarity at least
  `minSpeedSimilarity4TrackletMatching`, box size similarity at least `minBboxSizeSimilarity4TrackletMatching`, inside
  a search region grown by `trackletSpacialSearchRegionScale`; the tracklet similarity (mean IoU of the projected and
  observed boxes over the overlap, [P], OC-SORT's virtual-trajectory idea) at least `minTrackletMatchingScore`; the
  ReID similarity (gallery max cosine) at least `minMatchingScore4ReidSimilarity` when ReID is on. Total score =
  `matchingScoreWeight4TrackletSimilarity * tracklet + matchingScoreWeight4ReidSimilarity * reid`, at least
  `minMatchingScore4Overall`. Greedy, best total first (NVIDIA documents greedy matching for its stages).
- **Tracklet fusion.** The new target takes the matched tracklet's id (`useUniqueID` keeps NVIDIA's meaning for the id
  numbering), its gallery is merged (ring order by time), its trail starts with the tracklet's, and the tracklet leaves
  the store; the target the tracklet came from, if it is still tracked in shadow mode, is dropped. `FrameResult`
  reports the fused id. The visual tracker knows a target by an internal key that fusion does not change.
- **Reports and expiry.** A terminated target is reported as terminated only when its tracklet leaves the store, so
  the video service never writes a `TrackEnded` it later has to reopen. `TrackerConfig::check_expiry` grows to
  require the expiry net to exceed `maxShadowTrackingAge + maxTrackletMatchingTimeSearchRange` (TK10), and the video
  service's per-group expiry (TK5) follows it unchanged.
- **Motion-only re-association** (`enableReAssoc: 1`, `reidType` 0 or 1) uses the same path with the ReID term off,
  so each ReID arm has its no-ReID twin (7.4).
- The plan 05 §3.5 recovery stage (overlap, where last seen, 15 detector frames) stays as the short-gap rule; it runs
  before acquisition, so re-association sees only what recovery left. The guards are `recovery_other_person.jsonl`
  (a different object at the same place, with a different feature, is not taken) and the existing split fixtures.

### 4.3 Feature extraction in the frame engine (G1, G9, G13; TK5)

- **Where.** On the track thread, between `settle` and the tracker step (`TrackHalf::track`), only on frames a
  detector ran on, only for detections whose class group has ReID. A new `TrackCard::embed(slot, calls, halt) ->
  Result<Vec<Answer>, StageError>` writes each encoder's input from the held slot with one `Resample` per crop and
  submits the calls through the shared batcher (`gpu_sched`) like the detector calls, so crops of several videos batch
  together. The answer is waited for within the stage's answer bound, looking at `halt`. The stub cards of the
  analyser tests (`video/test_support.rs`) implement it with fixed features.
- **Crop geometry per group** (G13). The profile gives each group's `crop`:
  - `box_rule` (the default for a group whose encoder is the library's crop encoder): exactly the photo crop rule of
    `branches/embed.rs` for that encoder (PE: `letterbox_geometry` into the square; MobileCLIP: the centred square),
    so a track feature is made by the same method as a photo's box vector;
  - `letterbox` (NVIDIA's `keepAspc: 1`) or `squash` (`keepAspc: 0`) into the encoder's input;
  - `rect { height, width }`: the box resampled to a rectangular input (tall people, tractor-trailers), accepted only
    when the served model has that bucket (TK8's rectangular PE buckets; refused at load otherwise, naming the
    model and the bucket).
  `keepAspc` in a group's YAML must agree with its `crop` or the profile is refused.
- **Faces.** `settle` keeps each face's five landmarks (the photo branch's `faces::settle` already returns them); a
  face crop is the ArcFace warp of `branches/faces/align.rs` (`warp_params`) and the ArcFace session the photo path
  uses (`arcface_w600k_r50`). No new face model.
- **Slots.** With any group's ReID on, a detector frame's slot is held until its crops are written (as the visual
  tracker holds every frame's slot today): `DecodeHalf` keeps the slot when ReID is on, and `ring_target` counts it.
  VRAM per slot is unchanged; the number of held slots on detector frames rises only with the visual tracker off. The
  embed call's reads of the slot release it by the same event rule as TK12's tracker release (`Release::After`).
- **Encoders are served models.** Each group names a model of the repository (`ModelRepository::is_ready`). The video
  service preloads the encoders its profile names (beside the detectors, `wiring.rs` `load_models`), `Status` lists
  them in `models`, and readiness requires them. Batch and precision come from the model's own serving config, not
  from the tracker file: `batchSize`, `networkMode`, `onnxFile`, `modelEngineFile`, `tltEncodedModel`, `tltModelKey`
  and `useVPICropScaler` other than 0 are refused in our files with the reason "the encoder is a served model named by
  the tracker profile"; `inferDims`, `colorFormat`, `offsets`, `netScaleFactor` and `reidFeatureSize` must equal the
  served model's manifest (input size, RGB, the model's own normalisation, output width) or the profile is refused at
  load, naming both values. The engine always feeds uint8; for a model that normalises in its graph, `offsets` and
  `netScaleFactor` are compared against that normalisation (`offsets` = 255 x mean per channel, `netScaleFactor` =
  1 / (255 x std) when the three std values agree), so NVIDIA's own tracker files stay valid (settled 13 Dec after the
  TK5 review; a dedicated `reid` network whose manifest gives per-channel std is compared per channel or refused). A quantized encoder (E3) is a served model with its
  own precision; the tracker file's `networkMode: 2` stays refused.
- **Cost.** One encoder call per detector frame per video with ReID (rows = ReID-eligible detections, capped by
  `maxTargetsPerStream`), on the shared batcher. Every ReID-eligible detection of a detector frame is embedded, because
  association needs the detections' features and which targets are due an extraction is known only after the step;
  `reidExtractionInterval` therefore governs the gallery update only (settled 13 Dec after the TK5 review). Only the
  slots of detector frames are held for an encoder. Measured in R6 (section 8).

### 4.4 The filter (G3, G4, part of G5; TK1)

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
  copied. The reference is used as a **test oracle only** (values computed out of tree into a committed fixture with
  its provenance), never copied, whatever its licence allows.
- **Per-group motion noise** (G13) needs no further filter code: each group's NVIDIA-format file sets its own
  `processNoiseVar4Loc/Size/Vel`, `noiseWeightVar4Loc/Vel` and `useAspectRatio`. A tractor-trailer group takes the
  aspect-ratio state with a larger aspect-velocity noise (its box swings as the trailer turns); a tall-person group
  takes height-proportional noise (TK9 writes the adopted values from the comparison).
- **Gating distance.** `BboxKalman::gating_distance(z)`: the squared Mahalanobis distance of a measured box to the
  predicted measurement, with the innovation covariance the update already forms. Used by the DeepSORT-equivalent
  mode (4.5) with `thresholdMahalanobis`.

### 4.5 Association modes (G5, G7, G8; TK4a, TK4b)

A group's `mode` (a profile field, 4.6, not a YAML key, since NVIDIA's format has none):

| Mode | What it is | From | Visual tracker | ReID |
|---|---|---|---|---|
| `cascade` | today's NvSORT/NvDCF-equivalent cascade, greedy, with the recovery stage, and re-association when the group's file enables it (4.2a) | Gst-nvtracker (documented), plan 05 §3.5 rules | optional (DCF) | optional: re-association (`reidType` 2), association term (`reidType` 1 or 3) |
| `deepsort` | the NvDeepSORT-equivalent: Mahalanobis gate, the cascade, ReID score, REGULAR filter with aspect ratio | Gst-nvtracker NvDeepSORT; DeepSORT paper | no | required |
| `bytetrack` | two associations per frame: high-score detections against all tracks, then low-score detections against the tracks left, IoU cost, linear assignment; lost-track buffer | ByteTrack (2.2, MIT) | no | no |
| `botsort` | ByteTrack's two associations with BoT-SORT's filter (`x, y, w, h` and their velocities, i.e. REGULAR) and its fused cost: IoU distance, appearance distance gated by IoU proximity and an appearance floor, the minimum of the two; EMA gallery | BoT-SORT (2.2, MIT) | no | optional |

- **Solver.** A maintained crate, not a hand-written Hungarian or Jonker-Volgenant (rule: libraries before
  hand-rolling). Candidates read on crates.io on 11 Dec 2026: `pathfinding` 4.17.0 (Apache-2.0 OR MIT, 0.73 M recent
  downloads; `kuhn_munkres` over integer weights, rows at most columns) and `lapjv` 0.3.0 (MIT, Jonker-Volgenant over a
  square `f64` matrix, much less used). TK4a reads both crates' docs at their newest versions and picks one, with
  thresholds applied by masking invalid pairs and dropping assigned pairs over the threshold (ByteTrack's own
  `linear_assignment` with `cost_limit` does the same).
- **Mode parameters** (ByteTrack's `track_thresh`, `match_thresh`, `track_buffer`, the new-track threshold; BoT-SORT's
  `proximity_thresh`, `appearance_thresh`, `alpha`) live in a `[mode]` table of the group's profile entry, with the
  papers' published defaults cited at each field. The lifecycle (probation, shadow age) is shared, so every mode
  reports through the same `FrameResult`.
- **Built in two steps so they code in parallel with the class groups:** TK4a writes each mode as a standalone tracker
  type over the shared parts (`kalman`, `lifecycle`, `appearance`, `ids`, the solver) with the same step signature as
  the ReID-aware `SortTracker` entry; TK4b adds them to `ClassTrackers`' group enum, the profile's mode names and the
  `thresholdMahalanobis` key.
- **OC-SORT** is not a separate mode: its observation-centric recovery is already the cascade's recovery where last
  seen (`sort.rs`). Its observation-centric re-update (ORU) and momentum term (OCM) are arms only if the comparison
  shows rebirths left after G2 (question 3).

### 4.6 Per-class and per-shape profiles (G6, G13)

- **Class groups by name**, never by index (class identity is the name, CLAUDE.md): a profile lists groups, each with
  the class names it takes (`person`; `car`, `bus`, `motorcycle`, `bicycle`; `truck` in its own `long_vehicle` group in
  the research profiles; `face`), its mode, its NVIDIA-format tracker file (thresholds, filter kind, motion noise), its
  ReID encoder (a served model name, or none) and its crop geometry (4.3). A detector class in no group goes to the
  profile's `default` group. Names are resolved against the video's detector labels when its `AnalyserConfig` is built
  (`analysers.rs` `config_for`, since each video chooses its detector); a name the detector lacks is allowed, a class
  in two groups is refused, and a profile with no `default` group is refused. A deployment whose detector has its own
  long-vehicle or tall-person classes writes its own profile file naming them (no such name in the tracked tree).
- **One tracker per group, one id space.** `gpu_track/src/classes.rs` `ClassTrackers` holds one tracker per group (an
  enum over the modes, so no trait objects and no generic visual parameter across groups) and the video's `IdSource`,
  routes each detection and its feature to its group's tracker, steps every group, and merges the reports in id order.
  With `checkClassMatch: 1` (all shipped profiles) classes never associate across groups, so splitting by group changes
  no pairing; it only lets each group have its own thresholds, noise, feature size, crop, mode and encoder.
  `maxTargetsPerStream` becomes per group. The video service's expiry check runs per group against that group's
  shadow age (and re-association window, 4.2a).
- **The correlation filter per group.** One `Dcf` per group that enables it (its feature size may differ per group);
  ids are unique across groups, so the filters never collide.
- **File format.** The profile is TOML (the workspace already pins `toml` 1.2.3); each group's tracker settings stay
  in NVIDIA's OpenCV YAML subset, so NVIDIA's samples and our files read the same way. Shipped profiles live in a new
  home, `engine/crates/frame_engine/configs/tracker/` (plan 05 §3.4 moves `tracker_nvdcf_perf.yml` out of
  `engine/video_engine/` when DeepStream is deleted; the copy read today stays there until then, and the new home holds
  our own files only). Every comparison arm of section 7 is one profile file there or in the research tree
  (`scripts/research/video/tracker_profiles/`).

### 4.7 Settings, defaults and refusals (TK5)

- **One setting:** `OP_VIDEO_TRACKER_PROFILE`, a shipped profile name (`default`, plus the research arms) or a path.
  It replaces `OP_VIDEO_TRACKER`, `OP_VIDEO_TRACKER_FEATURE_LEVEL` and `OP_VIDEO_FACE_TRACKING`, which are deleted in
  the same change (code, `env.template` lines about 992 to 999, docs) and added to `contracts/json/retired_env.json`
  (refused at start, CLAUDE.md "No dead code or shims"); the arms they selected become profiles (`sort.toml`,
  `previous.toml`). Documented in `env.template`'s video block and the video docs.
- **Default profile until the comparison decides** (question 5): every group in `cascade` mode with today's adopted
  rules and visual tracker and no ReID, i.e. today's behaviour split by group with today's values in every group (a
  guard: the golden dumps, `video/analyser/tests/golden.rs`, and the 12 capture clips' dumps are bit-equal to before
  with the default profile). ReID, re-association and per-group values change the default only by section 7.5's rule.
- **Fail closed** (each a refusal naming the setting, the group and the reason; the service then reports not ready
  with that reason, as for a missing detector):
  - a profile that does not parse, a class in two groups, no `default` group, an unknown mode, an unknown key in any
    group's YAML (as today);
  - a mode with a setting it cannot use (`bytetrack` with a visual tracker or ReID; `deepsort` without ReID;
    re-association without the state estimator);
  - a ReID encoder that is not in the repository, not built for this card, or whose manifest disagrees with
    `reidFeatureSize`, `inferDims`, `colorFormat`, `offsets` or `netScaleFactor`; a `crop` the served model has no
    bucket for; a `keepAspc` that contradicts `crop`;
  - `networkMode: 2` (INT8 belongs to the served model, not the tracker file).

### 4.8 The track appearance vector, stored once and searchable (G12; the seam with plan 15)

**The contract both plans keep** [P]:

- **One vector per object track**, in the **space of the library's crop encoder** wherever possible (the `box` target's
  model version: `pe_crop_encoder` for `OP_CORE_ENCODER=pe`, MobileCLIP2-S2 for `mobileclip`), so a track is
  comparable with photo box vectors, with other tracks, and with text through that space's text tower.
- **How it is made.** When a group's ReID encoder is the crop encoder with `crop = box_rule`, or an in-space variant
  that passed the parity bar (5.2), the track vector is `Gallery::summary` (one pass: the ReID features are the search
  features). Otherwise (a dedicated ReID model, a light PE that was not adopted as the library's encoder, or a
  non-box crop geometry that failed parity) the engine makes the track vector itself with the crop encoder and the box
  rule: on a detector frame where the track's best score improves, at most once every `reidExtractionInterval + 1`
  detector frames [P], one crop of the track's box goes to the crop encoder in the same batched call, and the last one
  is kept. Either way a track's vector costs at most its ReID crops plus one extra crop per improvement, never a
  second decode.
- **On the wire.** `TrackEnded` gains `repeated float appearance = 9;` (L2-normalised; empty when the track's group has
  no vector) and `string appearance_model = 10;` (the served model name that made it). A field is added through the
  proto's change-note rule; the C++ engine leaves both empty.
- **In the database.** A new registry target `video_track` (`src/domain/embedding_spaces.py` `Target.VIDEO_TRACK`,
  `SPACE_TARGETS` widened by a migration, as 0037 did for `video_frame`) whose space uses the crop encoder's model
  version (as `box` does); one vector table per space keyed by `(project_id, photo_key, track_no)`, a row of
  `video_object_tracks`; written once by the window writer when the `TrackEnded` arrives; erased with the video; the
  VectorChord index every space gets, with a query-plan test run as `op_app`. A track whose `appearance_model` is not
  the space's model version is stored without a vector and counted (fail closed: never a vector in the wrong space).
  An encoder switch marks the `video_track` space as needing re-analysis of the videos (a track vector cannot be
  recomputed from a stored still), the way the switch already treats spaces it cannot rebuild.
- **Readers.** Repository functions in `src/db/repos/video_track_vectors.py`: write, read one track's vector, and
  nearest tracks to a vector within a project (cursor-paged, bounded `k`). `vector_search.py` gains the `video_track`
  target so text and example search can return tracks. **Plan 15 reads these functions** (track to track, box to track,
  the same vehicle in another video) and owns the "following" logic and its routes; plan 14 owns emission and storage.
  If plan 15's draft also plans a track-vector store, the coordinator keeps this one (one store) and plan 15 points to
  it.
- **Faces** stay on their existing path: video face tracks group the stills' ArcFace vectors (`video_face_tracks`);
  the face group's ArcFace gallery is for the tracker only and is not stored.

### 4.9 No host wait after the correlation filter learns (G15, TK12)

What the wait at `dcf/device.rs:485` protects, from its own comment: (a) the frame is the card side's slot buffer,
which the next conversion overwrites on its own stream, and (b) the pinned upload block the next call writes from the
host. Both are ordering needs, not host needs, and CUDA's documented tools for them are events (CUDA Programming Guide,
"Events" and stream synchronization; `cuEventRecord`, `cuStreamWaitEvent`, `cuEventSynchronize`), which the video ring
already speaks: `Release::After(F)` ("the reader's stream recorded `F` after its last read of the slot",
`video/ring.rs`), with `Event` as the GPU slots' fence (`video/card.rs`).

- **Learn.** `learn_batch` enqueues its upload and kernels as today and records an event on the backend's stream instead
  of calling `finish`. The backend keeps the event of its last call (`GpuBackend::last_fence` [P name]), so a step that
  learns hands the card the event recorded after its last read of the frame.
- **The slot.** `GpuTrack::release_of_step` returns `Release::After(event)` from the backend's last fence;
  `HostContract::TrackerStepReturned` and the `HostCompleteStep` marker are deleted with their tests (no shim); the host
  backend (`CpuBackend`, whose calls are synchronous) is covered by the stub card's own `Release` in
  `video/test_support.rs`. The ring's existing `After` path waits on the event before the slot's next write (a stream
  wait on the converting stream, no host wait).
- **The pinned upload block.** It may be rewritten only after the copy that read it has completed: the backend records
  an `uploaded` event right after each host-to-device copy and, before writing the block again, synchronizes on that
  event (it completes early in the previous call, so this wait is normally already over), or keeps two blocks and
  alternates [P: TK12 picks the one the `cudakit` docs make simpler, citing them]. Never a stream-wide wait.
- **Localize keeps its read.** `localize_live` must have the responses on the host for the association, so its
  read-back wait stays; on the same in-order stream it now also covers the previous learn, so a detector frame keeps
  one tracker wait (the read) instead of two.
- **Errors and drop** keep `finish` (`run` drains the stream on a failed call; `Drop` before the pinned blocks are
  freed), as today.
- **Bytes.** The same kernels in the same order on the same stream: the tracks, the filters and the responses are
  byte-identical (guards in TK12; device rows R11).

## 5. Encoders: ReID by the search encoder, with a dedicated fallback (G14)

### 5.1 Candidates

| Code | Encoder | In the search space? | How it runs in our engine | Licence |
|---|---|---|---|---|
| E1 | **`pe_crop_encoder`** (PE-Core L14 at 224, today's crop encoder, 1024-d), `crop = box_rule` | **yes, by construction** (the `box` space) | served today (native `vit_rs`, FP16); zero work | Apache-2.0 (2.3) |
| E2 | L14 at a **smaller bucket** (160 or 112: fewer tokens, "pruned by resolution") | only if parity against E1 passes (5.2) | the same weights at a new square bucket: manifest buckets, no `vit_rs` change (TK6a) | as E1 |
| E3 | L14 **quantized** (INT8 post-training quantization through the TensorRT executor; FP8 is not available on the Ampere cards) | only if parity passes | an INT8 engine built by the export toolchain with NVIDIA ModelOpt PTQ, calibrated on public crops (COCO), opt-in as every INT8 model is (TK6a recipe; the build is a wave row) | as E1 |
| E4 | L14 with **token merging** (ToMe, training-free) | only if parity passes | **screened in PyTorch first** (R2); a native `vit_rs` change only if the screen shows it ahead (a new card then) | as E1; ToMe from its paper |
| E5 | **PE-Core-B16-224** (the owner's production choice; its own space; width 768 as the brief states, the served output width recorded from the manifest's `output_dim`) | its own space: searchable through its own text tower (TK6a also serves `pe_b16_text_encoder` [P]); comparable with photo boxes only if the library's crop space moved to it (question 2) | the PE family as is (`vit_rs` takes any width with head widths up to its maximum; B16 is 12 heads of 64) at 224, then the 192 x 256 landscape bucket (TK8) | Apache-2.0 |
| E6 | **PE-Core-S16-384, PE-Core-T16-384** (light; run at 224 or 256 and at their own 384) | as E5 | as E5 (head and pooling-head widths [U]: TK6a checks every variant against `vit_rs`'s `attention_head`; a missing width is a kernel-writer card, not a TK6a change) | Apache-2.0 |
| E7 | **two heads, one pass**: the PE tower's pooled feature before the final projection as the ReID vector, the projected output as the search vector, from the same forward [P] | the search half yes; the ReID half is not searchable | screened in PyTorch first; served as a second output of the PE program only on evidence (a `vit_rs` `Stop` change, a new card) | as the tower's |
| E8 | **MobileCLIP2-S2** image encoder (the library's other encoder) | yes for `mobileclip` installs (box rule = its centred square) | served today | apple-amlr (already shipped) |
| E9 | **Dedicated ReID fallback**: a generic `reid` family (an ONNX ReID network with its manifest: input size, normalisation, output width) served on the TensorRT executor (TK6b); candidate weights ReIdentificationNet (people) or an ImageNet-only OSNet | no (the track vector then comes from the crop encoder, 4.8) | TK6b; tested on a tiny generated ONNX; real weights only on the owner's yes | per weights (2.2, 2.3) |
| face | **ArcFace w600k r50** (already served) on the five-point warp | the `face` space already | `faces_rs` ArcFace session, `faces::align` warp, 112 x 112 | already shipped |

**Evaluation-only comparisons** (screen only, never served): CLIP-ReID ViT-B/16 (VeRi, MSMT17), FastReID SBS-R50
(VeRi, MSMT17), OSNet x1.0 (MSMT17), ReIdentificationNet. They give the published-model yardstick the owner asked for:
how far a zero-shot search encoder is from models trained for ReID on the same crops.

### 5.2 How the choice is measured (in our stack)

1. **Screen (R2, PyTorch, research script TK7c).** Retrieval on track crops, no tracker run: vehicles on CityFlow's ReID
   split (AIC21 Track 2, evaluation only) and same-track crop pairs from UA-DETRAC train, split into cars and long
   vehicles (truck, bus) by class; people on MOT17 train and DanceTrack val track crops (same-track positives,
   other-track negatives in the same sequence); faces need none (ArcFace). Per candidate, per group and per crop
   geometry (box rule, letterbox, squash, the group's rectangle): ROC AUC, mAP, rank-1. Also **in-space parity** of E2,
   E3, E4 and of each non-box geometry: the cosine of each crop's vector against E1's box-rule vector of the same crop,
   and text-to-crop recall@10 on COCO val boxes against E1's (the search half must not degrade beyond the registered
   bar). The track-vector rule (gallery summary against best-box feature) is screened here too.
2. **Served parity (R2b, our engine).** Every served candidate against its PyTorch tower on the screen's crops:
   cosine at the PE rows' bar (plan 09's PE parity rows), so the screen's ranking holds for what we serve.
3. **Identity in the tracker (R4, R5, our engine).** Captures (R3) record each surviving candidate's served features;
   the host replay scores every arm with each encoder: IDF1, AssA, HOTA per group, each with its no-ReID twin.
4. **Speed (R6, our engine).** Encoder time per call at batch 1, 8, 32 and 64 crops per candidate and executor
   (native FP16, TensorRT FP16, TensorRT INT8), and video hours per wall hour at 1, 6 and 16 videos with ReID on.
5. **Decision (7.5, TK9).** Per group: among the search-space candidates (E1, and E2 to E4 that passed parity), the
   fastest one whose identity rows are not worse than the best candidate's (paired bootstrap, 7.2) wins; E5 to E7 win
   only if they beat that one on identity beyond the interval or on speed at equal identity, and then question 2
   applies; E9 is used for a group only if **no** search candidate reaches the identity bar (not worse than the best
   evaluation-only comparison model by more than the registered margin), and then on the owner's yes for its weights.

## 6. Truth sets for the comparison

### 6.1 What is on the owner's NAS share already (listed read-only, 11 Dec) [E]

| Set | Classes | Identity truth | Licence | State |
|---|---|---|---|---|
| **Set V, RV6, 91 clips** | faces (identities per clip, judged frames every 2 s), people letters (no boxes) | faces | per file (`ATTRIBUTION.txt` of set V; public Commons clips) | in use; scorer in tree |
| **UA-DETRAC** | car, bus, van, other (vehicles), 100 sequences (60 train, 40 test), 960 x 540, 25 fps, about 1.27 M boxes, ignore regions | full MOT track ids, train and test annotations both present | **no published licence**: research use with citation; an absent licence is all rights reserved, so evaluation only, never redistributed, never used to fit a shipped default | original zips, an extracted copy and an H.264 transcode already exist on the share |
| **CityFlowV2** (AI City 2022 Track 1, multi-camera vehicles) and **AIC21 Track 2** (vehicle ReID crops) | vehicles | per-camera track ids (train and validation; test truth not public); ReID query and gallery ids | NVIDIA Dataset License AIC2022: non-commercial research only, no sharing, and "any models developed using the DATASET" may not be used commercially; evaluation only, never used to fit a shipped default | zips, an extracted copy and an H.264 transcode (its `.avi` files are MPEG-4 Part 2, which NVDEC cannot decode) |
| **MEVA** (Kitware / IARPA) | people and vehicles, fixed campus cameras | object tracks in the annotation repository (not fetched yet; completeness for MOT scoring [U]) | **CC BY 4.0** (attribution: Kitware Inc. and IARPA) | 727 of 1,073 clips of one date on the share; annotations not fetched |
| Fisheye8K | vehicles, people (detection) | no track ids [U] | CC BY-NC-SA 4.0 | detection only; not a tracking set |
| COCO, Objects365, Open Images, Stanford Cars, VMMRdb, CUB and the other `eval/` and `op-bench-data/` sets | still photos | no tracks | various | not usable for tracking; COCO val boxes serve the text-to-crop parity check (5.2); Stanford Cars and VMMRdb are make-model classification, not identity |

**S-clean** is the licence-clean tuning pool: set V (faces) and MEVA (people and vehicles, once its annotations are
fetched and checked to have every object tracked in the chosen clips). Shipped defaults are fitted only on S-clean
and on train splits of sets whose terms allow it; UA-DETRAC and CityFlow test and evaluate, never fit.

**Long vehicles and tall people** (G13): UA-DETRAC's bus and "other" classes and CityFlow's trucks are the
long-vehicle rows; MOT17/MOT20 pedestrians are the tall-person rows. No public set labels tractor-trailers as such; the
per-shape rows are scored on those classes, and a deployment's own detector classes are tuned on its own data outside
this repository.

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
- **S-vehicle:** UA-DETRAC test (40 sequences) per class (cars; long vehicles) and pooled; CityFlowV2 validation per
  camera. Every frame scored, ignore regions honoured.
- **S-person:** MOT17 train (7 sequences, the ByteTrack half split for tuning against scoring), MOT20 train and
  DanceTrack validation once fetched (6.2); MEVA people once its annotations are checked.

## 7. The comparison harness

### 7.1 Two levels, so each check runs once

1. **Capture once per set (GPU, a wave row).** A device test of `frame_engine/tests/video_gate_device.rs`,
   `capture_detections_and_features` (TK7d), runs the real decode and detectors over a clip list and writes per clip one
   JSONL: per detector frame the detections (box, class **name**, score, face landmarks) and, per named encoder and crop
   geometry, each detection's feature (FP16, base64). Detector and encoder versions and the profile are recorded in a
   header line. Only the encoders that survive the screen (R2) are captured. Size [P]: UA-DETRAC test about 56 k
   frames, at about 15 vehicles a frame and 1024 FP16 values, is about 1.7 GB per encoder at detector interval 1 (half
   the frames); kept under the main checkout's `artifacts_local/`.
2. **Replay every non-visual arm on the host (CPU, deterministic, no GPU).** A `gpu_track` example binary,
   `gpu_track/examples/replay_arms.rs` (TK7b), reads a capture and a profile and writes MOTChallenge text per clip
   (`frame, id, left, top, width, height, score, class`) and, when the profile asks, the track vectors. Every arm
   without the correlation filter (all of `bytetrack`, `botsort`, `deepsort`, and `cascade` without DCF, each with and
   without ReID, with and without re-association) runs from the same capture, so the arms differ only in the tracker
   and the encoder. Seconds per arm per set; any number of arms; no GPU booking.
3. **Device arms only where pixels are needed.** Arms with the correlation filter need the frames: they run through
   `analyse_clips_to_a_dump` with `OP_VIDEO_TRACKER_PROFILE` set to the arm's profile, one wave slot each.

### 7.2 Scoring

- **TrackEval** (2.4) for HOTA (with DetA and AssA), CLEAR (MOTA, ID switches, fragmentation) and Identity (IDF1, IDP,
  IDR), per class and per class group (person, vehicle, long vehicle, face), in MOTChallenge 2D format; UA-DETRAC's and
  CityFlow's annotations are converted to it by `scripts/research/video/mot_sets.py` with ignore regions as
  distractors. **motmetrics** stays for the registered RV6 rows (`trackers_eval.py`, `video_gate.py`), which are not
  re-registered.
- **Statistics:** per-sequence scores; differences between two arms by a paired bootstrap over sequences (10,000
  resamples, seed 14, as RV6); an arm is better when the 95 % interval of (arm minus its reference) lies wholly on the
  better side.
- **Rank:** identity first (IDF1 and AssA; on S-face purity first, as registered), then HOTA, then cost (7.3).
- **Registration:** the arm list, the encoders, the sets, the splits and the bars are committed
  (`scripts/research/video/tracker_arms.json`) before any arm is scored; a change after a score is seen is a new
  registration with its reason. Every ReID arm is registered **with its no-ReID twin** as a pair.

### 7.3 Cost of each mode and encoder

- **Host tracker time** per detector frame against the number of live targets (10, 50, 150), single thread, from the
  replay binary's own timer on a quiet host; reported per mode, with and without re-association (the correlation
  filter excluded; its kernels have their own timing test, `gpu_nn/tests/gpu/track_speed.rs`).
- **Encoder time** per call at batch 1, 8, 32 and 64 crops, per encoder and executor, in the booked hold (plan 06
  §5.2).
- **End to end:** video hours per wall hour at 1, 6 and 16 videos for A0 and the adopted profile (ABAB, plan 06 §5.2),
  and the slot count VRAM allows with ReID on (plan 06's memory rows).
- **Speed against accuracy:** per group, a table of each encoder's identity rows against its encoder time and its
  end-to-end rate; the decision of 5.2 step 5 reads it.

### 7.4 Arms (registered before scoring; no full factorial)

| Arm | Profile | Twin | Where |
|---|---|---|---|
| A0 | today: one group, cascade, DCF, adopted rules (the `default` profile before any change) | | device |
| A1 | A0 split into person, vehicle, long vehicle, face, default groups with A0's values in each (must equal A0: a guard) | | device |
| A2 | A1 with per-group values: REGULAR filter with aspect ratio and height-proportional noise for person, vehicle and long vehicle (long vehicle with a larger aspect-velocity noise); values from NVIDIA's public samples for the starting point, tuned on S-clean | | device |
| A3 | **the parity arm**: A2 + re-association (`reidType` 2, `enableReAssoc: 1`, NVIDIA's NvDCF accuracy sample's `TrajectoryManagement` values as the start) with E1 for vehicle, long vehicle and person, ArcFace for faces | A3n: A2 + motion-only re-association | device |
| A4 | A3 with the ReID term in the association too (`reidType` 3) | A3 | device |
| A5 | A3 without the visual tracker (does ReID replace DCF?) | A5n | host |
| A6 | `deepsort` (NvDeepSORT-equivalent) for person and vehicle, A3's encoders | (requires ReID) | host |
| A7 | `bytetrack` for person and vehicle | (no ReID) | host |
| A8 | `botsort` with A3's encoders, no camera motion compensation | A8n: `botsort` without ReID | host |
| A9 | encoder sweep: the best of A3, A5, A6, A8 per group with each surviving candidate E2 to E8 in place of E1 | its arm with E1 | host |
| A10 | per-group crop geometry: A9's winner with the group's rectangle (tall person, long vehicle) or squash against the box rule | its arm with the box rule | device or host (needs TK8) |
| A11 | the dedicated fallback E9 for a group where no search candidate reaches the identity bar (only on the owner's yes for its weights) | the best search-encoder arm | host |
| A12 | the adopted profile per group (written by TK9 from A0 to A11) | A0 | device |
| D1 (private) | DeepStream NvDCF without ReID, a configuration written from NVIDIA's public NvDCF accuracy sample, the same detector engine and clips | against A2 and A3n | coordinator only |
| D2 (private) | DeepStream NvDCF with ReID re-association (`reidType` 2) on the same encoder (E1 exported to ONNX, or E5 at 192 x 256 for the owner's own layout), same clips | against A3 and A12 | coordinator only |

Staging: A0, A1 first (A1 = A0 or stop); then the host arms on every set (cheap); then A2, A3, A3n, A4 on the device;
then A9 and A10 (encoders and geometry); then A11 only if needed; then A12. D1 and D2 run on the same captures' clips
after A3 and A12; their results go only into the coordinator's private RESULTS file, and no tracked file, commit or
issue states them or ranks against them.

### 7.5 Adoption

An arm becomes a group's default when, on that group's sets, it is **not worse than A0 on any registered row** (the
95 % interval of arm minus A0 not wholly on the worse side, on S-face's purity, coverage and tracks per appearance at
40 and 96 px on both clocks and both truths, and on IDF1 and HOTA on S-vehicle and S-person) and **better on at least
one identity row**, at a cost the budget of plan 05 §3.2 holds. Purity on S-face is never traded for coverage (RV6's
rank). ReID (and re-association) is adopted for a group only if the arm beats **its no-ReID twin** on an identity row.
The encoder is chosen by 5.2 step 5. A mode, an encoder path or a crop geometry that is better nowhere is deleted with
its tests after the comparison (no dead code), unless the owner keeps it as a selectable option (question 3).

## 8. Wave rows owed (coordinator, after all coding; GPU per the wave's booking, timing only in the booked hold)

| Row | What | After |
|---|---|---|
| R1 | A0 and A1 on the 12 capture clips: dumps bit-equal (guard of TK3b and TK5) | TK3b (host replay via TK7b) and TK5 (device) |
| R2 | encoder screen (PyTorch, `reid_screen.py`): E1 to E8 and the evaluation-only comparison models, every group and crop geometry, in-space parity, the track-vector rule | TK7c; weights fetched by the coordinator |
| R2b | served parity of every served candidate against its PyTorch tower; the E3 INT8 engine built and checked | TK6a, TK6b (and TK8 for rectangles) |
| R3 | captures: set V 91 clips, UA-DETRAC test, CityFlowV2 validation, MOT17 train (once fetched), with the encoders that survived R2 | TK7d |
| R4 | host replay of every host arm on every set, scored, with twins | TK7a, TK7b, TK4b, TK10 |
| R5 | device arms A0, A2, A3, A3n, A4, A10, A12 on set V and UA-DETRAC test | TK5 (TK8 for A10) |
| R6 (timed hold) | encoder time per batch per candidate and executor; end-to-end video hours per wall hour at 1, 6, 16 videos for A0 and the adopted profile; VRAM per slot with ReID | R5 |
| R7 (private) | D1 and D2 against A2, A3n, A3, A12 on the same clips (coordinator only; results in the private RESULTS file) | R5 |
| R8 | NVIDIA sample loads: the NvDCF accuracy, NvDCF perf, NvDeepSORT and NvSORT samples parse with our profile's encoder (host tests in TK2b and TK10, re-run in the wave) | TK10 |
| R9 | track vectors end to end: a video analysed with a ReID profile stores one `video_track` vector per track in the crop space; text search and nearest-track queries return them; the query plan uses the index as `op_app` | TK11a, TK11b |
| R10 | DB-tier tests TK11a lists as pending (migration, repository, query plan) | TK11a |
| R11 | TK12's device guard: `gpu_track/tests/device.rs` (feature `gpu-tests`) and the golden visual-tracker dumps of the 12 capture clips byte-identical before and after; the host waits per detector frame counted (stage clock or Nsight Systems), timing in the booked hold only | TK12 |

## 9. Lanes

### 9.1 Order and overlap with the open lanes

Checked on 12 Dec 2026 with `git worktree list` and `git -C .claude/worktrees/<lane> status --short` (all open lanes are
based on `6bef0dc7a3`):

| Open lane | Files it holds or its card names | Overlap with this plan |
|---|---|---|
| `v8-trk-kalman` (TK1, **started**) | staged at 12 Dec: `gpu_track/src/{kalman,config,lib}.rs`, `gpu_track/README.md`, `gpu_track/tests/{kalman,config,sort}.rs`, `gpu_track/tests/fixtures/kalman_regular.json` and its generator, `ATTRIBUTION.md` | TK2b, TK4a wait for it; TK2a and TK3a add one module line each to `lib.rs` (hunk-by-hunk merge); TK12 shares no file with it |
| `v8-trk-harness` (TK7a, **started**; this file lives in its worktree) | `scripts/research/video/{mot_sets,tracker_compare}.py`, `tracker_arms.json`, their tests, `requirements-test.txt` | TK7c writes a different script; TK7a registers the arm list of 7.4 as updated 12 Dec |
| `v8-round-reds` | the test files listed in the wave 7 rules, `tests/schemas/test_engine_contracts.py`, the pose seed | none |
| `v8-fuse-gelu` (plan 12 F6) | `gpu_nn/src/kernels/linear.rs`, `gpu_nn/src/net/cuda/*`, `gpu_nn/src/net/fp16.rs`; its card also names `vit_rs/src/arch/graph.rs` | TK8 (rectangular buckets in `vit_rs/src/arch/`) starts after it merges |
| `v8-fuse-k2` (K2, the wave's kernel writer) | `convmma` PReLU, DyT, SE (`gpu_nn` kernels, `faces_rs/src/arcface/graph.rs`, `vit_rs/src/cct/`) | none (no TK card edits kernel sources; a card that finds it needs one stops and reports) |
| `v8-fuse-reader` (F4) | `vit_rs/src/cct/{graph,weights,reference}.rs` | none |
| `v8-fuse-siblings` (F5) | `yolors/src/arch/`, `yolors/src/weights/`, `faces_rs/src/scrfd/` | none |
| `v8-release-docs` | `docs-site/docs/guides/processing.mdx`, `cropwright/user-guide/*`, `developer-guide/curation-internals.mdx` | TK5 and TK11 document in `docs-site/docs/guides/library-videos.mdx` and the image-engine developer page, not in these |
| plan 15 planner | `docs/design/v080_rust/15_*.md` only | the seam of 4.8 |

**Waves.** Cards in one wave edit disjoint files, except the one-line `gpu_track/src/lib.rs` module declarations
(TK1, TK2a, TK3a in wave 1), `gpu_track/README.md` module notes and `ATTRIBUTION.md` entries (append-only), and
`gpu_track/Cargo.toml` dependency lines (TK3a, TK4a), which the coordinator merges hunk by hunk.

| Wave | Lane | Start condition | Model, effort |
|---|---|---|---|
| 1 | TK1 `v8-trk-kalman` | **started 12 Dec** | Sonnet, high |
| 1 | TK7a `v8-trk-harness` (Python half of the harness) | **started 12 Dec** | Sonnet, medium |
| 1 | TK2a `v8-trk-appearance` (new `appearance.rs`, `ids.rs`) | now | Sonnet, medium |
| 1 | TK3a `v8-trk-profile` (new `profile.rs`, shipped profile files) | now | Sonnet, high |
| 1 | TK6a `v8-trk-pe-variants` (PE variants, smaller L14 buckets, the INT8 recipe) | now (plate names merged; F6 does not touch these files) | Sonnet, high |
| 1 | TK7c `v8-trk-reid-screen` (PyTorch encoder screen script) | now | Sonnet, medium |
| 1 | TK11a `v8-trk-track-store` (proto field, registry target, store, Python reader) | now | Sonnet, high; Opus review (migration, RLS, query plan) |
| 1 | TK12 `v8-trk-dcf-fence` (no host wait after the filter learns) | now: no file shared with TK1 or any open lane; merges before TK5 (both edit `video/{card,analyser,test_support}.rs`) | Sonnet, high; Opus review of the fence ordering |
| 2 | TK2b `v8-trk-reid-assoc` (config split, `ReID` group, score term, output) | TK1 and TK2a merged | Sonnet, high |
| 2 | TK4a `v8-trk-modes` (standalone modes, solver) | TK1 and TK2a merged | Sonnet, high |
| 2 | TK6b `v8-trk-reid-family` (generic dedicated-ReID family) | TK6a merged (both add to `export/model_sources.py` and the model family table) | Sonnet, medium |
| 2 | TK8 `v8-trk-vit-rect` (rectangular PE buckets) | `v8-fuse-gelu` and TK6a merged | Sonnet, high |
| 3 | TK3b `v8-trk-classes` (`ClassTrackers`, `IdSource` in `SortTracker`) | TK2b and TK3a merged | Sonnet, high |
| 4 | TK4b `v8-trk-modes-wire` | TK3b and TK4a merged | Sonnet, medium |
| 4 | TK10 `v8-trk-reassoc` (target re-association) | TK3b merged | Sonnet, high; Opus review of the matching rule |
| 4 | TK5 `v8-trk-engine` (profiles and ReID in the video service) | TK3b merged (TK11a and TK12 merged before it: they touch `video/sampling.rs` and `video/{card,analyser,test_support}.rs`) | Sonnet, high; Opus review of the track-thread change |
| 4 | TK7b `v8-trk-replay` (replay binary) | TK3b merged (modes and re-association appear through the profile, no rewrite) | Sonnet, medium |
| 5 | TK11b `v8-trk-track-vectors` (engine emits the track vector) | TK5 and TK11a merged | Sonnet, high |
| 5 | TK7d `v8-trk-capture` (device capture test) | TK5 merged | Sonnet, medium |
| 6 | TK9 `v8-trk-adopt` (defaults, deletions, docs) | every card merged, R1 to R11 scored, the owner's answers | Sonnet, medium |

TK4b, TK10, TK5 and TK7b run in parallel in wave 4: TK4b edits `classes.rs`, `profile.rs` and
`gpu_track/src/config/association.rs`; TK10 edits `sort.rs`, the new `reassoc.rs`, `gpu_track/src/config/trajectory.rs`
and `config/mod.rs` `check_expiry`; TK5 edits only `frame_engine`, `env.template`, `contracts/json/retired_env.json`
and docs; TK7b adds only `gpu_track/examples/replay_arms.rs` and its test.

Every card below follows plan 13 §6's lane rules and its corner-cut checklist (names from the code, no shim, fail
closed, red first with the red output quoted in the commit body, guards marked, docs checked by
`check_docs_vs_code.py`), the wave 7 common rules (`taskset`/`nice`, `CARGO_BUILD_JOBS=6`, a `CARGO_TARGET_DIR` per
lane outside the checkout as the wave rules name it, pytest at most `-n 8`, GPU 1 only for any short device check,
through the host lock wrapper), and light checks only: `cargo fmt`, `clippy -D warnings`, `cargo doc` with warnings
denied, `cargo test -p <crate> --locked` for touched crates; hooks on touched files; no DB tier, Docker, e2e or full
suites. Every brief starts: read the Gst-nvtracker page and the paper or repository the card ports, cite them with
version and commit in the commit body; ported code carries a header (source repository, licence, commit) and an
`ATTRIBUTION.md` entry in the same commit. No timing claims: timing rows are owed (section 8).

### TK1 `v8-trk-kalman` (**started 12 Dec**): estimator kinds, height-proportional noise, gating distance

- **Files:** `gpu_track/src/kalman.rs`, `gpu_track/src/config.rs` (`apply_estimator`, `StateEstimatorConfig`,
  `noise_params`), `gpu_track/src/sort.rs` (`create`, the restart in `step_with_classes`: build the filter from the
  config's kind), `gpu_track/src/lib.rs`, `gpu_track/README.md`, `gpu_track/tests/{kalman,config,sort}.rs`, a new
  fixture `gpu_track/tests/fixtures/kalman_regular.json` with its out-of-tree generator's provenance, `ATTRIBUTION.md`
  (the files staged in its worktree on 12 Dec).
- **Scope:** 4.4: SIMPLE unchanged; REGULAR; REGULAR with `useAspectRatio`; `noiseWeightVar4Loc` and
  `noiseWeightVar4Vel` (negative = unset, as today; zero or above = height-proportional); `gating_distance`. Reads
  NVIDIA's NvDeepSORT and NvSORT samples (as shipped in the DeepStream 9.2 SDK, quoted in the commit) for which keys
  and values exist. `thresholdMahalanobis` is parsed in TK4b, not here (no key read before its user). Per-group motion
  noise (G13) needs nothing more from this card. TK1 does not split `config.rs` (TK2b does).
- **Tests (red first):** `useAspectRatio: 1` and `stateEstimatorType: 2` parse (red: `Unsupported` today); a REGULAR
  filter predicts a growing box's size forward (red: SIMPLE keeps the size); the aspect-ratio filter returns
  `width = a * h` boxes; the noise of a box twice as tall is four times the variance (squared standard deviation) for
  position and velocity; prediction, update and gating distance match the fixture computed out of tree from DeepSORT's
  published filter (provenance in the fixture header). **Guards:** SIMPLE's state, covariance and every existing
  replay fixture unchanged.
- **Pending wave:** none.

### TK2a `v8-trk-appearance`: the appearance seam and the id source (new files only)

- **Files:** new `gpu_track/src/appearance.rs`, new `gpu_track/src/ids.rs`, `gpu_track/src/lib.rs` (two module lines),
  new `gpu_track/tests/appearance.rs`, new `gpu_track/tests/ids.rs`.
- **Scope:** 4.2's seam: `Feature` (checked dimension, refusal of zero or non-finite norms), `normalize`, `Gallery`
  (ring of at most `reidHistorySize`, max-cosine similarity, `GalleryRule::Max` and `GalleryRule::Ema { alpha }` with
  BoT-SORT's published `alpha` cited, `summary`, `merge` by time order for TK10's fusion), `IdSource` (monotonic ids
  from 1, shared by reference). No change to `sort.rs`, `config.rs` or `assoc.rs`.
- **Tests (red first):** the gallery keeps at most `reidHistorySize` features and scores the maximum cosine; the EMA
  rule matches BoT-SORT's update on a hand-computed sequence; `summary` is unit-norm and equals the normalised mean; a
  zero or NaN feature and a wrong dimension are refused; `merge` keeps the newest `reidHistorySize` by time; two
  holders of one `IdSource` never get the same id.
- **Pending wave:** none.

### TK2b `v8-trk-reid-assoc`: the `ReID` group, the association term and the ReID output

- **Files:** `gpu_track/src/config.rs` becomes `gpu_track/src/config/{mod,base,targets,association,visual,estimator,
  reid,trajectory}.rs` (first commit: a pure move by group, no behaviour change, tests unchanged and green);
  `gpu_track/src/{assoc,sort}.rs`; `gpu_track/tests/{assoc,config,sort,replay}.rs`; fixtures: the existing crossing and
  split fixtures gain a `feat` field per object (small synthetic vectors, documented in each fixture's header), or
  sibling fixtures if the reader must stay unchanged; a test fixture per NVIDIA sample (the samples' key names and
  values, Apache-2.0 header kept).
- **Scope:** 4.2: the `ReID:` group (keys of 2.1; `reidType` 0, 1 and 3 accepted, 2 refused here with "re-association
  is not built yet" until TK10; the served-model keys refused as 4.3 says), the two NvDeepSORT DataAssociator ReID keys
  in NVIDIA's documented spellings, `TrajectoryManagement` read (`useUniqueID`, `reidExtractionInterval`; every other
  key of that group refused naming it until TK10), the ReID-aware `SortTracker` entry, the score term, the gallery
  update, `outputReidTensor` (the two new `FrameResult` fields of 4.2).
- **Tests (red first):** two crossing targets with distinct features do not swap with `reidType: 1`
  (`crossing.jsonl` with features; red if today's overlap-only cascade swaps them, else a guard); a pair under
  `minMatchingScore4ReidSimilarity` is refused; the gallery takes a feature at most every `reidExtractionInterval + 1`
  detector frames and only the first at -1; `outputReidTensor: 1` reports each target's extracted feature and each
  terminated target's summary; the `ReID:` group parses and refuses `reidType: 2` (until TK10), `onnxFile`,
  `networkMode: 2`; NVIDIA's NvDeepSORT and NvSORT samples load with the model keys replaced (R8, host half).
  **Guards:** every replay fixture without features gives the same ids as before; the moved config parses every
  existing test file identically.
- **Pending wave:** R4 (via TK7a, TK7b).

### TK3a `v8-trk-profile`: the profile file and the shipped profiles (new files only)

- **Files:** new `gpu_track/src/profile.rs`; `gpu_track/src/lib.rs` (one module line); `gpu_track/Cargo.toml` (`toml`
  as a workspace dependency); new `engine/crates/frame_engine/configs/tracker/{default.toml,default_group.yml}`
  (today's values, NVIDIA's perf sample content with its Apache-2.0 header), `sort.toml`, `previous.toml`; new
  `scripts/research/video/tracker_profiles/` with the research arms' profiles that need no later card (A1, A2);
  `gpu_track/tests/profile.rs`.
- **Scope:** 4.6's file format: groups (class names, mode, tracker file path relative to the profile, ReID encoder name
  or none, `crop` = `box_rule` | `letterbox` | `squash` | `rect { height, width }`, a `[mode]` table kept as raw TOML for
  TK4b), the `default` group rule, resolution of class names against a label list passed in (returns the group of each
  label, and the face group); `mode` accepts only `cascade` here (TK4b adds the rest to the same enum). It parses each
  group's YAML with `TrackerConfig::parse`; the `keepAspc`-against-`crop` check is TK3b's (it needs TK2b's `ReID`
  group).
- **Tests (red first):** a profile with person and car groups resolves a label list to the right groups (red: no
  profile); a class in two groups, a missing `default` group, an unknown mode, an unknown field and an index-keyed
  class field are refused naming the group; a class the labels lack is allowed; the shipped `default.toml` resolves
  COCO's labels to the one default group with today's file.
- **Pending wave:** none.

### TK3b `v8-trk-classes`: class groups, one tracker per group, one id space

- **Files:** new `gpu_track/src/classes.rs`; `gpu_track/src/sort.rs` (`next_id` replaced by an `IdSource` reference;
  `create`); `gpu_track/src/profile.rs` (the `keepAspc`-against-`crop` check); `gpu_track/src/lib.rs`;
  `gpu_track/tests/classes.rs`, `gpu_track/tests/profile.rs`.
- **Scope:** 4.6: `ClassTrackers` (group enum with the `Cascade(SortTracker)` variant; TK4b adds the others), routing of
  detections and features by group, per-group `Dcf`, merged reports in id order, per-group `check_expiry` and
  `maxTargetsPerStream`, the merged `FrameResult` including TK2b's feature fields.
- **Tests (red first):** a person and a car with different `probationAge` in their groups are confirmed after their own
  ages (red: one config today); ids are unique and increasing across groups; per-group expiry check; a group with ReID
  and one without step together. **Guard:** the `default` profile replays every existing fixture to the same ids as a
  single `SortTracker`.
- **Pending wave:** R1 (host half, via TK7b).

### TK4a `v8-trk-modes`: DeepSORT-equivalent, ByteTrack and BoT-SORT as standalone trackers

- **Files:** new `gpu_track/src/modes/{mod,deepsort,bytetrack,botsort}.rs`, new `gpu_track/src/lap.rs` (the solver
  crate's adapter); `gpu_track/src/lib.rs` (two module lines); `gpu_track/Cargo.toml` and `engine/Cargo.lock` (the
  solver crate, newest version, docs cited); `gpu_track/tests/modes_{deepsort,bytetrack,botsort}.rs`; fixtures
  generated out of tree from the reference implementations (ByteTrack's `byte_tracker.py`, BoT-SORT's `bot_sort.py` at
  their pinned commits) on three short synthetic sequences, committed with provenance; `ATTRIBUTION.md`.
- **Scope:** 4.5: each mode a tracker type over `kalman` (TK1's REGULAR filter and gating distance), `lifecycle`,
  `appearance`, `ids` and the solver, with the ReID-aware step signature; mode parameters as typed structs with the
  papers' defaults cited. No change to `sort.rs`, `config`, `classes.rs` or `profile.rs` (TK4b wires them).
- **Tests (red first):** ByteTrack keeps a track through frames where only a low-score detection overlaps it (red: no
  such mode); BoT-SORT's fused cost refuses a pair under the appearance floor; the DeepSORT mode refuses a pair outside
  the Mahalanobis gate; each mode's ids on the three fixtures equal the reference implementation's.
- **Pending wave:** R4 (after TK4b).

### TK4b `v8-trk-modes-wire`: the modes in the class groups and the profile

- **Files:** `gpu_track/src/classes.rs` (the group enum's mode variants), `gpu_track/src/profile.rs` (mode names and
  their `[mode]` tables), `gpu_track/src/config/association.rs` (`thresholdMahalanobis`), new profiles under
  `scripts/research/video/tracker_profiles/` (A6, A7, A8, A8n), `gpu_track/tests/{classes,profile}.rs`.
- **Scope:** 4.5's wiring and 4.7's mode refusals.
- **Tests (red first):** a profile with a `bytetrack` person group steps it (red: unknown mode); `bytetrack` with a
  visual tracker or ReID, and `deepsort` without ReID, are refused at load naming the group; `thresholdMahalanobis`
  parses and reaches the DeepSORT mode's gate. **Guard:** `cascade` groups unchanged.
- **Pending wave:** R4.

### TK10 `v8-trk-reassoc`: target re-association (NVIDIA's documented NvDCF ReID use)

- **Files:** new `gpu_track/src/reassoc.rs`; `gpu_track/src/sort.rs` (lost targets to the store, acquisition at
  `create`, fused ids, held reports); `gpu_track/src/config/{trajectory,reid}.rs` (every `TrajectoryManagement` key of
  2.1 with the page's defaults; `reidType` 2 and 3 accepted; the "not built yet" refusals of TK2b removed);
  `gpu_track/src/config/mod.rs` `check_expiry` (expiry above shadow age plus the time search range);
  `gpu_track/tests/reassoc.rs`, `gpu_track/tests/{config,replay}.rs`; fixtures with features (a target that leaves
  for 30 detector frames and reappears 200 px away; a cut; a re-entry at the opposite edge); the NvDCF accuracy sample
  fixture; profiles A3, A3n, A4, A5, A5n under `scripts/research/video/tracker_profiles/`.
- **Scope:** 4.2a whole.
- **Tests (red first):** a target lost for 30 detector frames that reappears 200 px away along its projected path with
  the same feature keeps its id (red: a new id today); with a different feature it gets a new id; motion-only
  re-association (`reidType` 0) re-finds a target on its projected path and not one off it at the angle floor;
  `recovery_other_person.jsonl` with distinct features keeps two ids (guard); a terminated target is reported only
  when its tracklet leaves the store; `check_expiry` refuses an expiry net under shadow age plus the time search range;
  NVIDIA's NvDCF accuracy and perf samples load with the model keys replaced (R8). **Guards:** every fixture with
  `enableReAssoc` off gives the same ids as before.
- **Pending wave:** R4, R5, R8.

### TK5 `v8-trk-engine`: profiles and ReID in the video service

- **Files:** `frame_engine/src/video/{analyser,analysers,card,settings,wiring,stage,models,sampling,slots}.rs` and
  their tests (`video/analyser/tests.rs`, `video/analyser/tests/{golden,tasks,inputs}.rs`, `video/settings/tests.rs`,
  `video/service/tests/{stages,call}.rs`, `video/models/tests.rs`, `video/card/tests.rs`, `video/sampling/tests.rs`);
  `frame_engine/src/video/test_support.rs`; `contracts/json/retired_env.json`; `env.template` (the video block);
  `docs-site/docs/guides/library-videos.mdx` (user) and `docs-site/docs/developer-guide/image-engine.mdx` (developer);
  the device legs of `frame_engine/tests/{video_analyse_device,video_gate_device}.rs` compile only.
- **Scope:** 4.3 and 4.7: `OP_VIDEO_TRACKER_PROFILE` (three variables retired in the same commit), the profile resolved
  per video in `analysers.rs` `config_for` against the chosen detector's labels, `ClassTrackers` in `TrackHalf`,
  `TrackCard::embed` on the real card and the stubs, the crop geometries (box rule reusing `branches/embed.rs`'s
  functions, letterbox, squash, rect), face landmarks through `settle`, the slot rule (the embed reads released by
  event, as TK12 does for the tracker), encoder preload, `Status` and readiness, per-group shadow age and expiry
  (`counted_shadow_age`, `sampling.rs`), every refusal of 4.7. The per-object features and ended-track summaries of
  `FrameResult` are passed on to `sampling.rs`'s track state for TK11b (read, not yet put on the wire).
- **Tests (red first):** with a profile whose vehicle group has a (stub) encoder, a detector frame makes one embed call
  holding exactly that group's detections, and none on other frames (red: no call); a `box_rule` crop of a PE group
  equals the photo path's crop square for the same box; a `rect` crop to a model without that bucket is refused at
  load; a face group's crops are the warp of its landmarks; the slot of a detector frame is held until the embed call
  is written; a profile naming an encoder that is not loaded makes the service not ready with that reason and refuses
  analysis; `OP_VIDEO_TRACKER` is refused at start as retired; a manifest whose output width disagrees with
  `reidFeatureSize` is refused naming both. **Guards:** the `default` profile's golden dump (`golden.rs`) is bit-equal
  to before.
- **Pending wave:** R1 (device half), R3, R5.

### TK6a `v8-trk-pe-variants`: light PE variants, smaller L14 buckets and the INT8 recipe as served models

- **Files:** `export/download_pe_weights.py` (`PINS` for PE-Core-B16-224, S16-384, T16-384, from the Hub API, revisions
  pinned), `export/weights/pe.py` and `export/weights/pe_text.py` (the variants through the existing `--variant`; any
  variant-specific field they lack), `export/model_sources.py` (recipes: `pe_b16_crop_encoder`, `pe_b16_text_encoder`,
  `pe_s16_crop_encoder`, `pe_t16_crop_encoder` [P names, following `pe_crop_encoder`]; the L14 crop encoder at extra
  square buckets 160 and 112, as extra manifest buckets or a sibling model name, whichever follows the repository's
  convention for one weight file at two sizes (`pe_image_encoder`/`pe_crop_encoder` is the precedent); the INT8
  TensorRT recipe `pe_crop_encoder_int8` built with ModelOpt PTQ on public COCO crops); new `models/<name>/config.pbtxt`
  per model; `frame_engine/src/models/{families,pe}.rs` only if a family table needs a name; tests beside each
  (`tests/export/` and `frame_engine` model tests); `ATTRIBUTION.md`; `docs/design/v080_rust/02_sources.md`.
- **Scope:** E2, E3, E5, E6 of 5.1 as servable models; no `vit_rs` change (a head or pooling-head width `vit_rs` lacks
  is reported, not patched); no export run (the model-export container is a wave step, R2b).
- **Tests (red first):** the manifest of a B16 model loads with width 768 and 12 layers (red: no B16 entry); S16 and T16
  manifests load or are refused naming the width `vit_rs` lacks; the L14 manifest serves the 160 and 112 buckets; each
  recipe names its pinned source; the INT8 recipe is opt-in like the other INT8 models.
- **Pending wave:** R2b, R3.

### TK6b `v8-trk-reid-family`: a dedicated ReID model family (the fallback E9)

- **Files:** new `frame_engine/src/models/reid.rs` (manifest: input height and width, mean and scale, output width;
  TensorRT executor session); `frame_engine/src/models/families.rs` (a `reid` family for architecture `reid`);
  new `export/weights/reid_onnx.py` (wraps a given ONNX ReID network with its manifest; no weights fetched);
  `export/model_sources.py` (no recipe with weights until the owner's yes; the converter only); tests with a tiny ONNX
  generated in the test (a conv and a pool) for manifest and routing; `docs/design/v080_rust/02_sources.md` (the
  candidates and their terms).
- **Scope:** E9 servable from any ONNX ReID network; nothing shipped.
- **Tests (red first):** a `reid` manifest routes to the family (red: unknown architecture); a manifest whose output
  width or input size is missing is refused; the tiny ONNX converts with its manifest.
- **Pending wave:** R2b (device session), A11 only on the owner's yes.

### TK7a `v8-trk-harness` (**started 12 Dec**, Python): converters, TrackEval runner, registration

- **Files:** new `scripts/research/video/{mot_sets,tracker_compare}.py`, new `scripts/research/video/
  tracker_arms.json` (the registration), `tests/research_scripts/test_{mot_sets,tracker_compare}.py`; TrackEval as a
  pinned test dependency (`requirements-test.txt`, the lane may install once as the lock-file exception allows; its
  install form and pin from 2.4).
- **Scope:** converters (UA-DETRAC XML to MOTChallenge with ignore regions; CityFlow per-camera ground truth; MOT17),
  the TrackEval runner per class group (person, vehicle, long vehicle, face), the paired bootstrap with twins, the cost
  table and the speed-against-accuracy table (7.3), reading the MOTChallenge files the replay binary and the device
  dumps write. **Registration as updated 12 Dec:** arms A0 to A12 with their twins (7.4), encoders E1 to E9, the D rows
  named by method only (no private figure, no result field for them in the tracked file); if the 11 Dec arm list was
  already committed, a follow-up commit registers the new list (no score has been seen, so it is free).
- **Tests (red first):** a two-sequence toy truth and hypothesis with a known HOTA and IDF1 from TrackEval's own test
  data; an ignore region removes a hypothesis box from the false positives; the bootstrap's interval on identical arms
  contains 0; an arm registered without its twin is refused by the registration reader.

### TK7b `v8-trk-replay`: the host replay binary

- **Files:** new `gpu_track/examples/replay_arms.rs`; a tiny committed capture under `gpu_track/tests/fixtures/`;
  `gpu_track/tests/replay_arms.rs` (runs the example's library function).
- **Scope:** 7.1 level 2: reads a capture (JSONL of 7.1, FP16 base64 features) and a profile, runs `ClassTrackers`,
  writes MOTChallenge lines per clip and, when asked, the track vectors and the host tracker time per frame.
- **Tests (red first):** the replay on the tiny capture writes the expected MOTChallenge lines (red: no binary); a
  capture without the profile's encoder is refused naming it.
- **Pending wave:** R1 (host), R4.

### TK7c `v8-trk-reid-screen`: the encoder screen (PyTorch, research)

- **Files:** new `scripts/research/video/reid_screen.py` (crops cut from MOTChallenge-format truth and AIC21 Track 2,
  candidates loaded through `timm` and `perception_models` at any patch-multiple size, ToMe written from its paper
  into the script, the two-head readout, evaluation-only comparison models loaded from their published weights, every
  group and crop geometry, the in-space parity and text-to-crop recall of 5.2 step 1, the track-vector rule); new
  `tests/research_scripts/test_reid_screen.py` (metric and crop functions on synthetic vectors and boxes, no weights).
- **Scope:** 5.2 step 1, run by the coordinator (R2) in a research environment with the weights it fetches; the lane
  fetches no weights and runs no model. It reads MOTChallenge-format truth directly, so it does not import TK7a's
  module and codes in parallel with it.
- **Tests (red first):** ROC AUC and mAP on a hand-built similarity matrix equal scikit-learn's; same-track positives
  and other-track negatives come from the same sequence only; the box-rule crop equals the photo crop rule's geometry
  (`letterbox_geometry` values of `branches/embed.rs` for a few sizes, as the region tests compare); a rectangle crop
  keeps the box aspect within one pixel.
- **Pending wave:** R2.

### TK7d `v8-trk-capture`: the device capture test

- **Files:** `frame_engine/tests/video_gate_device.rs` (`capture_detections_and_features`), `frame_engine/tests/
  video_rig/` as needed.
- **Scope:** 7.1 level 1 with the profile's encoders and crop geometries.
- **Tests:** the device test compiles; its host-side writer (JSONL lines from a fixed detection list) is unit-tested.
- **Pending wave:** R3.

### TK8 `v8-trk-vit-rect`: rectangular shape buckets for the PE tower

- **Files:** `vit_rs/src/arch/spec.rs` (a bucket becomes `(height, width)`; square buckets keep their manifest form),
  `vit_rs/src/{plan,exec,reference}` as the grid shape reaches them, the rotary tables per grid,
  `frame_engine/src/models/pe.rs` (a rectangular bucket served), tests.
- **Start:** after `v8-fuse-gelu` (F6, which edits `vit_rs/src/arch/graph.rs`) and TK6a merge. Built now, not on the
  screen's evidence, because per-group crop aspect is the owner's ask (G13) and arm A10 needs it; if A10 shows no gain
  anywhere, TK9 deletes the rectangular path with its tests. A kernel change (a token count the attention kernels do
  not take) is not this card's: stop and report.
- **Tests (red first):** a 192 x 256 bucket's reference forward equals the PyTorch tower at that size within the PE
  tolerance (fixture computed out of tree); a 128 x 384 bucket (long vehicle) and a 256 x 128 bucket (tall person) plan
  and lower; square buckets unchanged (guard).
- **Pending wave:** R2b, R5 (A10).

### TK11a `v8-trk-track-store`: the track vector on the wire and in the database (Python half)

- **Files:** `engine/video_engine/proto/video_engine_v1.proto` (`TrackEnded.appearance = 9`,
  `TrackEnded.appearance_model = 10`, with the change note); the regenerated `src/clients/_video_engine_pb/*` (through
  `scripts/codegen/video_engine_stubs.py`); `frame_engine/src/video/sampling.rs` (`summary`: the two fields left empty,
  a mechanical edit so the Rust build stays green); `src/domain/embedding_spaces.py` (`Target.VIDEO_TRACK`);
  `src/db/models/embeddings.py` (`SPACE_TARGETS`); a new migration at the next free revision (one Alembic head) that
  widens the target check; `src/db/vector_ddl.py` (the table prefix and key columns); new
  `src/db/repos/video_track_vectors.py` (write, read, nearest within a project, cursor-paged, bounded `k`);
  `src/db/repos/video_frames.py` (`TrackWrite` carries the vector and model); `src/services/library/video/
  {analyse_job,analyse_window}.py` (read the fields); `src/services/embedding_spaces/{spaces,switch,encoder_guard}.py`
  (the crop encoder's version for `video_track`, re-analysis on a switch); `src/db/repos/{vector_search,reindex_reads}.py`;
  `src/services/erasure/runner.py`; `src/services/core_library.py`; `src/domain/display_names.py`; tests beside each
  (offline unit tests; DB-tier tests written and listed as pending R10).
- **Scope:** 4.8's wire, registry, store and readers. A track whose `appearance_model` is not the space's model version
  is stored without a vector and counted. No route change (search routes already take a target; if a route's model
  changes, `make contracts` in the same commit).
- **Tests (red first):** a `TrackEnded` with an appearance writes one `video_track` vector row (red: the field does not
  exist); a mismatched model writes none and counts it; erasing the video removes the vectors; `vector_search` builds
  the `video_track` query; the target vocabulary lists `video_track` everywhere `video_frame` is listed (a guard test
  over the vocabularies). **Pending wave:** R9, R10 (migration, repository, query plan as `op_app`).

### TK11b `v8-trk-track-vectors`: the engine emits the track vector

- **Files:** `frame_engine/src/video/{sampling,analyser,card}.rs` and their tests; `frame_engine/src/video/
  test_support.rs`.
- **Scope:** 4.8's "how it is made": the gallery summary for an in-space group; the box-rule crop to the crop encoder
  on best-score improvements (rate-capped) for any other group with `outputReidTensor`; `TrackEnded.appearance` and
  `appearance_model` filled in `sampling.rs` `summary`.
- **Tests (red first):** an ended track of an in-space group carries its gallery summary and the encoder's name (red:
  empty); a dedicated-ReID group's track carries the crop encoder's vector, not the ReID feature; improvements are
  rate-capped; a group without ReID or output leaves both fields empty.
- **Pending wave:** R9.

### TK12 `v8-trk-dcf-fence`: no host wait after the correlation filter learns

- **Files:** `gpu_track/src/dcf/device.rs` (`learn_batch` records an event instead of `finish`; the upload block's
  reuse rule; the last-fence accessor), `gpu_track/src/dcf/{backend,mod}.rs` only if the fence must be reachable
  through the backend type, `gpu_track/tests/device.rs` (feature `gpu-tests`; compiles in the lane, runs on GPU 1 or in
  R11); `frame_engine/src/video/card.rs` (`GpuTrack::release_of_step` returns `Release::After` with the backend's
  fence; the `TrackCard` method gains access to the backend if it needs it), `frame_engine/src/video/analyser.rs`
  (`HostCompleteStep` deleted; `TrackCard::release_of_step`'s doc), `frame_engine/src/video/ring.rs`
  (`HostContract::TrackerStepReturned` deleted with its test), `frame_engine/src/video/test_support.rs` and the
  `video/card/tests.rs` and ring tests that name the contract.
- **Scope:** 4.9. No kernel source changes (the `track` kernels and their launches are unchanged; only the host-side
  wait and the release change). If the coordinator counts `dcf/device.rs` as a kernel crate's device code under the wave
  rule, this card runs as, or after, the wave's kernel writer.
- **Tests (red first):** a host test of the release: the GPU track card's `release_of_step` after a learning step is
  `Release::After` (red: `HostComplete(TrackerStepReturned)` today); the ring's `After` path makes the next write of
  that slot wait on the event (existing ring tests extended, stub fence); the upload block is never rewritten before its
  copy's event (a stub-stream test of the reuse rule); a failed call still drains the stream. **Guards:** the host
  backend's tracks and every replay fixture unchanged; `gpu_track/tests/device.rs`'s device-against-host comparison
  byte-identical (run on GPU 1 through the host lock wrapper if the lane can book it, else owed as R11).
- **Pending wave:** R11 (byte-identical device dumps; host waits per detector frame counted; no timing claim).

### TK9 `v8-trk-adopt`: defaults, deletions and docs

- **Files:** `engine/crates/frame_engine/configs/tracker/default.toml` and its group files, `docs-site/docs/` video
  pages, `docs/research/video_trackers.md` (a dated record of the comparison, numbers only for our own arms; never a D
  row), `CHANGELOG.md`; deletion of any mode, encoder path, crop geometry or rectangular bucket section 7.5 drops, with
  its tests.
- **Scope:** the adopted per-group profile, written from R4, R5, R6 and the owner's answers.

## 10. Owner questions, each with a recommendation (the plan proceeds on the recommendation)

Answered by the owner on 11 and 12 Dec and folded in: the encoder question (ReID by the search encoder, light,
pruned or quantized PE candidates, a dedicated fallback, decided by measurement in our stack: section 5); NVIDIA's
re-association (build it, for parity: TK10); the per-track appearance vector (now, as plan 15's input: 4.8); comparison
against published ReID models (evaluation-only, 5.1); with and without ReID and DeepStream side by side (7.4).

Still open:

1. **Weights for the dedicated fallback, if no search encoder reaches the identity bar for a group.** Recommend: decide
   only if R4 shows it; for people accept NVIDIA's ReIdentificationNet under its NGC terms (its data includes
   Market-1501); for vehicles no licence-clean ReID model exists, so keep the best search encoder and accept its
   accuracy. TK6b builds the code path now; no weights ship without your yes.
2. **If a light PE (B16, S16 or T16) wins ReID clearly, should it also become the library's crop (box) search
   encoder?** Recommend: **no switch in v0.8.0.** The library's crop space stays on its encoder (photo search quality:
   the L14 tower is well ahead zero-shot), track vectors stay in that space (so plan 15 can match a vehicle across
   photos and videos), and a winning light PE is used as the ReID encoder with the track vector made by the crop
   encoder (4.8). Revisit after v0.8.0 with the R2 text-to-crop rows.
3. **Ship ByteTrack and BoT-SORT?** Recommend: **build both** (permissive licences, small), run them as arms; keep a
   mode as a selectable option only where it wins a class or ties at lower cost, and delete it otherwise. OC-SORT's
   remaining parts only if rebirths remain after re-association.
4. **Datasets:** use UA-DETRAC and CityFlow (non-commercial or unlicensed) for **evaluation only**, never to fit a
   shipped default; fit on set V, MEVA (CC BY 4.0) and train splits whose terms allow it; fetch MOT17, MOT20 and
   DanceTrack for people. Recommend yes.
5. **Default mode?** Recommend: keep the NvDCF-equivalent **cascade with the correlation filter** in every group, add
   per-group values, re-association and ReID, and change a group's mode only where 7.5's rule shows a win.
6. **Camera motion compensation for BoT-SORT on handheld video:** recommend **defer** until BoT-SORT without it shows a
   gain on set V.

## 11. Standards this plan applies, and how each is checked

| Standard | How |
|---|---|
| Rust gates (fmt, clippy `-D warnings`, doc, tests per touched crate) | lane hooks; the coordinator's wave |
| Python gates (ruff, mypy, the ratchets, the naming-leak scan) | hooks on touched files in TK7a, TK7c, TK11a; the wave's `--all-files` run |
| Database (integer keys inside, UUIDs outside, SQL only in repositories, cursor paging, an index and a query-plan test per query, every project query in `project_tx`) | TK11a's repository and migration; R10 runs the plan tests as `op_app` |
| No dead code, no shims | retired variables in `retired_env.json`; TK2b's "not built yet" refusals replaced by TK10, not aliased; TK12 deletes the host contract it replaces; a dropped mode, encoder path or bucket deleted with its tests (7.5, TK9) |
| Fail closed | 4.7's refusals and 4.8's wrong-space rule, each a test in TK3a to TK5 and TK11a |
| Class identity by name | 4.6; TK3a's tests refuse an index-keyed profile field |
| Libraries before hand-rolling | the assignment solver crate (4.5), TrackEval (7.2), scikit-learn's retrieval metrics (2.4), `toml` (4.6), ModelOpt for INT8 (E3), timm and perception_models for the screen, CUDA events for TK12; custom code only for the tracker logic itself, ported with attribution, and re-association written from NVIDIA's documented key meanings |
| Licences | 2.3; headers and `ATTRIBUTION.md` per ported file; datasets per 6.1; evaluation-only weights never served or committed |
| No DeepStream figure, no disassembly-derived detail | this file's rules; D rows only in the private RESULTS file; reviews ask it |
| Tests red first, guards marked | each card |
| Code first, benchmarks after | every screen, capture, replay, device arm and timing is a section 8 row |

## 12. Sources

- NVIDIA, Gst-nvtracker, DeepStream 9.2 developer guide:
  https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvtracker.html (read 11 Dec 2026; the
  ReID, re-association, ReID output and sample-configuration sections read again 12 Dec 2026).
- NVIDIA sample tracker configurations shipped with the DeepStream 9.2 SDK (`config_tracker_NvDCF_perf.yml`,
  `config_tracker_NvDCF_accuracy.yml`, `config_tracker_NvDeepSORT.yml`, `config_tracker_NvSORT.yml`,
  `config_tracker_IOU.yml`; Apache-2.0 headers), key names and values only.
- NVIDIA, CUDA Programming Guide, "Streams", "Events" and stream synchronization; CUDA Driver API `cuEventRecord`,
  `cuStreamWaitEvent`, `cuEventSynchronize` (TK12 cites the versions it reads, and the `cudakit` event docs).
- Bewley et al., "Simple Online and Realtime Tracking", ICIP 2016, arXiv 1602.00763.
- Wojke, Bewley, Paulus, "Simple Online and Realtime Tracking with a Deep Association Metric", ICIP 2017, arXiv
  1703.07402.
- Bolya et al., "Perception Encoder", arXiv 2504.13181; facebookresearch/perception_models README (variants and
  zero-shot figures, read 12 Dec 2026).
- Bolya et al., "Token Merging: Your ViT But Faster", ICLR 2023, arXiv 2210.09461.
- crates.io API, `pathfinding` 4.17.0 and `lapjv` 0.3.0 (read 11 Dec 2026); docs.rs `pathfinding::kuhn_munkres`.
- Repository at `6bef0dc7a3`: `gpu_track` (all modules, `dcf/device.rs` included), `frame_engine/src/video/`
  (`analyser.rs`, `analysers.rs`, `card.rs`, `ring.rs`, `wiring.rs`, `settings.rs`, `sampling.rs`),
  `frame_engine/src/branches/{embed,crops}.rs`, `frame_engine/src/models/{pe,families}.rs`, `vit_rs/src/arch/spec.rs`,
  `engine/video_engine/proto/video_engine_v1.proto`, `src/db/models/{library_video,embeddings}.py`,
  `src/domain/embedding_spaces.py`, `src/services/core_encoder.py`,
  `src/services/library/video/{analyse_window,analyse_stills}.py`, `export/{model_sources,download_pe_weights}.py`,
  `export/weights/{pe,pe_text}.py`, `env.template`; plans 05, 06, 06a, 09, 12, 13; `docs/research/video_trackers.md`;
  `scripts/research/video/{trackers_eval,video_gate}.py`.
- The owner's NAS dataset share (listed read-only 11 Dec 2026; dataset cards for UA-DETRAC, CityFlow and MEVA
  quoted for licence and size).
- Survey of 11 Dec 2026 (repositories, licences, papers and quoted figures): the links in sections 2.2, 2.3, 2.4 and
  6.2 tables; GitHub API licence ids and last-push dates read that day.
