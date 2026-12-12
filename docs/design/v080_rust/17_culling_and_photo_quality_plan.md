# Plan 17: culling and photo quality for 0.8.0

Status: **plan only; nothing here is built.** Written 12 Dec 2026 on `lane/v8-plan17` (base `int/v080` at
`8584f17d16`) from the owner's decision of 12 Dec 2026, the research runs R5 and R5b, and a read of the code at that
base. A fresh implementation agent runs it from this file plus the files it names. Paths are relative to the
repository root; find code by symbol, because line numbers drift.

Marks: **[E]** read in the code or measured (source given), **[P]** this plan's design or arithmetic, **[U]** unknown
until a lane reads it or a wave measures it. Codes are local to this file: features A to I, steps Q0, Q3 and QD0,
lanes CQ1 to CQ15.

## 0. The job, and the owner's decision

OpenProcessor and Cropwright are a self-hosted professional photo library and an image-labelling and
model-training workspace on one engine. An existing detector finds the objects; the user labels them in their own
classes, cluster by cluster, and trains a model. Culling and photo quality serve both halves of that job:

- In the library, the person goes through a shoot and keeps the good frames: sharp, well exposed, eyes open,
  the best of each burst. Then the person exports copies that carry their tags.
- In a project, the person keeps blurry, dark or eyes-closed crops out of review and out of a training export, so
  the trained model learns from clean examples.

The native frame engine decodes each photo once and runs every branch from that frame. Every new signal here comes
from that decode: no second decode and no CPU model.

**Owner's decision, 12 Dec 2026 (binding):**

- Every item A to I goes into 0.8.0. Nothing is deferred to a later release, and nothing is pushed or published.
- The goal is a professional app that is better than Immich in every regard: more features, faster and more
  accurate, measured with our current standards and benchmarks.
- A lightweight model for blink, smile and face expression is allowed. It runs in our native Rust model engine
  (`engine/crates/gpu_nn`, `faces_rs`, ...) inside the frame engine.

Extras that go beyond A to I are listed in section 12 and marked **proposed, needs owner yes**.

## 1. Summary: what exists today, what is new

| Feature | What exists today [E] | What this plan adds [P] |
|---|---|---|
| A. Eyes closed and smile, per face | `faces.eyes_open` boolean (`src/db/models/items.py`, `Face.eyes_open`) is always written `None` (`src/services/curation/ingest_library.py` `_face_rows`). R5 and R5b closed lanes Q2a and Q2b (`docs/research/photo_quality_eval.md` decision lines 3 and 5). `TIERS` in `src/domain/stack_pick.py` says "Closed eyes and smiles are not here". The only landmarks anywhere are SCRFD's 5 points (`export/weights/scrfd.py`, output `face_landmarks`) | Step Q0: a registered operating point on CEW. The MediaPipe Face Landmarker (FaceMesh V2 plus Blendshape V2, Apache-2.0) converted from the upstream bundle and run natively as an engine branch `expressions` on face crops warped by the existing `warp_faces` kernel. Scores stored on `faces`, counts on `photo_signals`. An "Eyes closed" culling reason, `eyes_open` and `smiles` tiers in the best pick, a library filter, smile in memory scoring, face filters in projects |
| B. Jump to the face | `PhotoViewer.svelte` zooms 1 to 4 times the fit size and has no pan (`MIN`, `MAX`, `STEP`, `zoomBy`). Its "100%" menu item means fit to screen. The preview is at most 1,600 px (`PREVIEW_SIDE` in `src/routers/curation/library_photos.py`). Whole-frame cuts of 2,048, 4,096 and 8,192 px exist for the editor (`GET /curation/projects/{project}/images/{image_id}/file`, `EditorCanvas.svelte` `LEVELS`) | `PhotoDetail.focus` (served targets: faces by sharpness, then the main detection box) and `PhotoDetail.levels` (a picture pyramid). A deep-zoom viewer that zooms to true 1:1 on the target with one key, and the next key moves to the next target |
| C. Compare 2 to 4 photos | `NearDupGroupModal.svelte` shows a group side by side with a keep radio, but zoom is not synced. `DuplicatesView.svelte` lists groups, and stacks have `StackScreen.svelte` | `CompareView.svelte` with 2 to 4 panes, synced zoom and pan, and a subject-synced mode, opened from a stack, a near-duplicate group or a selection. It is fed by one compare route that serves each member's facts |
| D. Why blurry | One blur reason, "Blurry: it is less sharp than your culling limit allows" (`_SENTENCES` in `src/domain/culling.py`). Whole-picture sharpness comes from `quality_sums` and per-face sharpness from `face_blur_sums` (`src/domain/quality_signals.py`). `lap_sums` in `engine/crates/frame_engine/kernels/prep.cu` already sums any list of rectangles | A coarse sharpness grid (32 columns on the long side of the 1,024 px signals picture), computed by the `signals` branch through `lap_sums`. It needs no new kernel. A served blur cause ("faces soft, background sharp", "soft everywhere", "subject soft"), a focus overlay rendered by the frontend from served cell values, and step QD0 |
| E. RAW+JPEG as one photo | A RAW with a still of the same stem in the same folder is already a member file of the still's photo (`is_member_raw`, `src/services/library/metadata/bundles.py`; plan 08 §4.9). Stack reasons are `near_copy` and `edited_copy` (`src/domain/stack_words.py`, `STACK_REASONS` in `src/db/models/near_dup.py`) | A stack reason `raw_pair` for the pairs the bundle rule cannot see: two card slots, two folders, renamed files. Matched by camera body and capture time, confirmed by aspect or vector, with the still as the cover |
| F. Per-camera clock offset | A per-photo time edit exists (`src/services/library/metadata/edits.py` `TimeChange`, operation `capture_edit`, folded in `src/domain/fold_photo.py`). `photo_capture.camera_serial`, `camera_make` and `camera_model` are stored. No invalidation of events, memories or stacks follows a time edit [E, unverified hook search] | A `camera_clocks` table (offset per body, optionally per time range) applied in the fold under per-photo human edits. An apply job re-folds, re-opens the events ledger and re-runs the time-based stack passes and memories. A "clock from a reference pair" helper. Undoable |
| G. Tags into exported copies | The library zip writes no tag into a copy, only optional `.xmp` sidecars (`src/services/library/zip_job.py` `_sidecars`, `_add_sidecar`). Copies are only rewritten for place (`PhotoPathClient.location_copy`). Favourites are not written (`src/domain/sidecar_tags.py` docstring). There is no IPTC writing | Exported copies carry keywords, people, title, caption, the rating (favourite and reject), GPS under the place choice, the effective capture time and an export template (creator, rights, credit), written by ExifTool in the Rust front into the copy. The original is never opened for writing. RAW originals get an XMP sidecar |
| H. A visible undo list | `GET /library/operations` and `POST /library/operations/{op_id}/undo` exist (`src/routers/curation/library_organise.py`). The frontend calls only undo, from toasts (`frontend/src/lib/api_library.ts`) | A History panel in the library and the culling screen: newest first, served sentences, an Undo button on any row, a kind filter, operation detail with its photos, and `ctrl+z` |
| I. Box quality in projects | `detections.blur_lap_var`, `blur_lap_ratio` and `blur_full_var` per detection, with the filter `min_blur_ratio` (`src/domain/item_filter.py`, `src/db/queries/item_filter/core.py`). There is no exposure per box, and `region_boxes` has no quality columns | Dark and bright shares per box from a new per-rectangle kernel (the only kernel change in this plan). Absolute sharpness and exposure filters in the shared filter, review and the training export. The same measures for region boxes |

## 2. Standards this plan applies, and how each is checked

| Rule | Applied here | Check |
|---|---|---|
| Lock rule: a person's decision is never overwritten | Culling stays a suggestion (`cull_act` skips a set mark). A per-photo time claim beats a camera clock. A person's stack top and unstack beat `raw_pair`. A machine never writes a box state | Red-first tests per lane (cards) |
| Suggestions never auto-applied | Eyes closed and blur cause are reasons on a suggestion. `POST /library/culling/apply` still needs the person's `accept` | Service tests: no claim is written without apply |
| Fail closed | An unknown camera key, an overlapping clock range, an ambiguous RAW pair, a faces-off library, an unjudged face or an absent grid are each refused or treated as unknown, never guessed | Refusal tests per card |
| No dead code, no shims | `faces.eyes_open` is dropped and replaced by scores in the same change, with every reader switched. `location_copy` is replaced by `export_copy`, not kept beside it. `TIERS` changes once | `rg eyes_open` is empty after CQ1. Unused-code ratchet |
| Class identity by name | Blendshape outputs are read by name from `model.json` (`eyeBlinkLeft`, `eyeBlinkRight`, `mouthSmileLeft`, `mouthSmileRight`), never by index. Box filters keep class names | Converter structure test. Engine host test with the names reordered |
| Privacy closure | With faces off (`faces_on`, `src/services/library/people/face_switch.py`, ceiling `OP_FACES_ENABLED`) no expression is computed, stored or served. The faces purge and a photo's erase remove the new columns and counts. People names enter exported copies only with faces on, and share zips never get them | Canary tests in CQ7 and CQ4, the erasure catalogue test |
| Database: integer keys inside, public ids outside; SQL in repositories; no query per row; cursor paging; an index and a query-plan test as `op_app` for every new query; one session per request | Each new read has a named index and a plan test written with `tests/db/_app_plan.py` (pattern `tests/db/test_media_trash_plans.py`) | Wave DB tier |
| Migrations: one head, RLS | One revision, `0078_culling_and_photo_quality` (or the next free number when CQ1 starts, see CQ1), with RLS policies on the new table as `schema_0010/security.py` does, and every project query inside `project_tx` | `tests/db/test_migrations.py`, offline statement test |
| API: thin handlers, long work to jobs, bounds, contract from code | Camera clock apply, raw-pair passes and expression backfill are jobs. Compare takes at most 4 ids, and the grid is at most 32 x 32 | Route tests, `make contracts-check` |
| Frontend: Svelte 5, `$lib` aliases, Lucide icons, no emoji, served words | Every sentence comes from the server (reasons, tiers, causes, operation labels, camera names). The frontend holds only wire-enum wording, as `stackLabels.ts` does | `npm run check`, `npm run build`, vitest. Opened in a browser in the wave |
| Docs before hand-rolling | OpenSeadragon for deep zoom and sync, ExifTool with MWG for tag writing, MediaPipe's own graph sources for the crop and the landmark subset | Cited in section 17 and in every commit body |

## 3. A. Eyes closed and smile

### 3.1 Step Q0: the operating point, registered here before any scoring

**Why.** In R5 and R5b the E0 blendshape rule had an AUC of 0.987 and a recall of about 0.97, but its threshold was
fitted for precision 0.90 on the fit half. That threshold dropped to 0.878 to 0.880 on the scoring half in 3 of 10
half-directions. The gap between the fitted and the scored precision was at most 0.022 [E,
`docs/research/photo_quality_eval.md` R5b table]. A stricter fitted precision trades unused recall for that margin.

**Registered (12 Dec 2026, this file):**

| Item | Value |
|---|---|
| Data | CEW, the R5b protocol: 2,386 usable faces (1,160 closed, 1,226 open). The landmarker's largest face of 64 px or more. A face is closed only when both eyes are closed; closed is the positive class |
| Scores | The archived per-face E0 scores from R5b: closed score = the lower of `eyeBlinkLeft` and `eyeBlinkRight`. If the archive lacks per-face scores, they are re-extracted with `scripts/research/photo_quality/eyes.py` (MediaPipe 1.3.0, as R5b), CPU only |
| Arm | **E0 only.** E1 (eye aspect ratio) is reported beside it and decides nothing. Choosing between arms after scoring would be a second test |
| Threshold rule | On the fit half: the threshold with the highest recall at precision **at least 0.95** (on a tie, the higher threshold). Scored on the other half. 5 split seeds, both directions, 10 half-directions, splits exactly as R5 |
| Bar (unchanged from R5, never widened) | Precision at least 0.90 **and** recall at least 0.80 on the scoring half, in **all 10** half-directions. Share of faces not found at most 0.10 |
| Reported | Per direction: precision, recall, Wilson 95% intervals. The recall this costs against R5b's mean of 0.970. The full-set cut at precision 0.95, which becomes `EYES_CLOSED_CUT` |
| Smile | Not refitted. Cut 0.3236 (R5, full `genki4k`, best accuracy; the line passed at 0.937 to 0.949). Re-checked on the product path in Q3 |

**Honest limit.** The 0.95 target was chosen after R5 and R5b were seen, so Q0 is a re-analysis, not a fresh
confirmation. The confirmation is Q3 (3.3): a different detector, crop and runtime, with the cut frozen and no
fitting. A second public set with per-face eye labels would make it stronger. If one is obtained before Q3 runs
(HUST-LEBW on request to its authors, owner question 4), the same bar applies to it.

**If Q0 fails** (any direction misses): no second threshold is tried, and the bar is not moved. The plan then takes
the fail branch of owner question 1: the "Eyes closed" culling reason and the eyes filter are not built. The scores
are still computed and stored with faces on, and they are used only by the `eyes_open` tier of the stack best pick.
There an error at most changes which near-copy is on top, and the person sees it and can change it. Smile ships
either way.

**Where it runs.** A coordinator step on the CPU before wave 1 merges, a few minutes on archived scores. Results go
into `docs/research/photo_quality_eval.md` as a new section "R5c": the registration above copied word for word,
then numbers only. `EYES_CLOSED_CUT` and `SMILE_CUT` enter `src/domain/face_expressions.py` (CQ1).

### 3.2 The model path

**Candidates and licences.**

| Model | Licence | Result on CEW (R5b) | Verdict |
|---|---|---|---|
| MediaPipe Face Landmarker: BlazeFace, FaceMesh V2 (478 points, 256 x 256 input), Blendshape V2 (52 scores from 146 points, input 1 x 146 x 2) | Apache-2.0, per the bundled Google model cards (litert-community model card; R5 recorded both cards) | AUC 0.987, 7 of 10 at the old point | **Chosen.** It gives smile and blink from one pass, and the blendshape model is tiny |
| OCEC (24 x 40 eye crops) | MIT | 0 to 5 of 10 | Worse |
| open-closed-eye-0001 | Apache-2.0 | 0 of 10 | Worse |
| dima806 ViT-B/16 | Apache-2.0 | 6 of 10, about 86 M parameters | Worse and heavy |
| RT-BENE models, MichalMlodawski mobilev2 | CC BY-NC-SA, CC-BY-NC-ND | not run | Licence not usable |
| InsightFace 106-point landmarks | pretrained weights for non-commercial research | not run | Licence not usable |

The model card's out-of-scope uses are identity recognition and surveillance. We use only expression scores, never
an identity; the face identity stays ArcFace's job, under the same privacy switch.

**Conversion (lane CQ3, Opus).** The 00_plan §6.6 converter pattern, one new file pair
`export/weights/face_landmarker.py` and `export/weights/face_landmarker_numpy.py`:

1. Read the **upstream** bundle `face_landmarker.task` (a zip) from Google's model storage at a versioned float16
   URL, never a mirror. Pin its sha256 in the converter and record it in `ATTRIBUTION.md`. A public mirror lists
   sha256 `64184e22...` for the bundle and the hashes of its three `.tflite` members. The converter compares its own
   hashes with those as a sanity check and fails closed on a mismatch, naming both values.
2. Unzip `face_landmarks_detector.tflite` and `face_blendshapes.tflite`. BlazeFace is not used, because SCRFD finds
   our faces.
3. Convert each to ONNX with tf2onnx (opset 17; the published conversion of these three graphs reports a largest
   difference against TFLite of 4.1e-4 on landmarks in 256 px units and 1.1e-6 on blendshapes). Then reuse the ONNX
   readers in `export/weights/face_onnx.py` to fold, dequantise float16 to FP32 and write `model.safetensors` and
   `model.json` with `write_model` (`export/weights/common.py`).
4. `model.json` for the blendshape model carries the 52 output names in model order, read from the model's own
   metadata (the R5 dry run read them from the output). The engine reads scores by name.
5. Verify (`verify_model`, rtol 1e-4, at least one module, two images): the NumPy forward against the **LiteRT
   interpreter** (`ai-edge-litert`, Apache-2.0, the upstream runtime) and against ONNX Runtime CPU on the tf2onnx
   graph. Both must agree. The inputs are public crops from `export/weights/public_images.py` plus 16 CEW crops held
   locally.
6. The tools run only in the export image, as every converter does. Nothing enters a serving image.

The ONNX files are kept as export artifacts, for the TensorRT executor option of plan 09 and as a second reference.

**Native branch (lane CQ2, Opus).** The design follows how `faces` and `face_embed` already work [E, report of the
engine read]:

- **Branch.** A new branch `expressions` in `BUILT` (`engine/crates/frame_engine/src/branches/mod.rs`, ten today),
  with `NEEDS` `("expressions", "faces")` in ingest mode (`photo/late.rs`), a `Runs` flag (`photo/mod.rs`), stage
  clock entries (`photo/clock.rs` `ALL`, `STAGE_BRANCH` and the Python twin it names) and the wire contract test
  (`wire/contract.rs`).
- **Plan.** A new `ExpressionSpec` in `wire/plan.rs` with the fields `landmarker`, `blendshapes`, `batch`,
  `min_side_px` (64, R5's smallest face) and an optional `given` list of stored faces (pixel box plus the 10 SCRFD
  landmark floats). With `given`, the branch runs without the `faces` branch. That is backfill mode: no SCRFD
  re-run, so the face rows keep their keys. The Python mirrors are `src/domain/processing_plan.py` (`Branch`,
  `BRANCHES`) and `src/domain/frame_engine_wire.py`.
- **Crop.** `landmark_warp_params` in `branches/faces/align.rs` computes MediaPipe's landmark crop from the SCRFD box
  and eye points. The rotation, scale and square rule are read from MediaPipe's own graph sources at a pinned tag:
  `mediapipe/tasks/cc/vision/face_landmarker/face_landmarker_graph.cc` and `face_landmarks_detector_graph.cc`, the
  detection-to-rect and rect-transformation steps [U: the lane cites the lines]. The existing `warp_faces` kernel
  (`kernels/faces_warp.cu`) takes any inverse matrix and output side, so the 256 x 256 crop needs **no kernel
  change**. The uint8 CHW slot feeds the landmarker's first layer, with the 1/255 scale folded in.
- **Forwards.** Two new architectures in `faces_rs`: `facemesh_v2` and `blendshape_v2` (`faces_rs/src/manifest.rs`
  `ARCHITECTURES`, `models/families.rs` `of_architecture` to `Faces`, a `Network` variant each in `models/faces.rs`,
  constructors in `models/device.rs` `CudaSessions::faces`, graphs in `faces_rs/src/facemesh/` and
  `faces_rs/src/blendshape/` with `lower`, weights and an f64 host reference). CUDA graphs are captured per batch
  size, as the face networks do. **First step of the lane:** dump every op of both `.tflite` graphs and map each to
  an existing `gpu_nn` block (conv, depthwise conv, PReLU, add, linear, layer norm, GELU, reshape). An op with no
  block **stops the lane** and becomes a card for the wave's kernel writer (section 14.1).
- **Between the two models (host).** Take the 146-point subset (MediaPipe's index list in
  `face_blendshapes_graph.cc`, cited) and apply the same coordinate transform the graph applies before
  `face_blendshapes.tflite` [U: read from the graph]. The face-presence score below MediaPipe's default
  `min_face_presence_confidence` of 0.5 means "not judged".
- **Reduction by name.** `eyes_closed = min(eyeBlinkLeft, eyeBlinkRight)` and
  `smile = mean(mouthSmileLeft, mouthSmileRight)`, R5's definitions. `*Left` and `*Right` refer to the subject's
  face (model card), so no mirroring is applied.
- **Outputs (contract `contracts/json/frame_engine_v1.json`):** `face_expressions` FP32 `[faces, 2]` (columns
  `eyes_closed`, `smile`, named in the contract) and `face_expressed` BOOL `[faces]` (false: under `min_side_px`, no
  presence, or not run). They are in the same face order as `face_boxes`, or the `given` order.
- **Executor.** `rust` only. Plan 09's seam must run a family with no TensorRT engine under `auto` on `rust`; the
  lane confirms that in `09_tensorrt_executor_plan.md`'s settings code, or refuses with a reason.

### 3.3 Step Q3: the product path, and the parity rows (wave, GPU 0 or GPU 1, untimed)

| Row | Compared | Bar |
|---|---|---|
| A-R3 (rung 3) | native FP32 against the LiteRT FP32 reference, captured uint8 crops | landmarks max abs at most 1e-3 crop px; blendshape scores max abs at most 1e-4; BI-1 (two runs, batch 1 against 8, bit-identical) |
| A-R4 (rung 4) | native FP16 against native FP32 on CEW and `genki4k` faces | `eyes_closed`, `smile` max abs at most 0.01; the decision at each cut identical on at least 0.995 of judged faces |
| Q3 eyes | the product path: each CEW image centred at native size on a 320 x 320 mid-grey canvas, then SCRFD, our crop, the native models and the frozen `EYES_CLOSED_CUT` | SCRFD not-found at most 0.10. Precision at least 0.90 and recall at least 0.80 on each of the 10 scoring halves of Q0's splits (no fitting) |
| Q3 smile | the same path on `genki4k`, faces of at least 64 px and yaw at most 0.35 rad (`src/domain/face_geometry.py` `yaw_deg`) | agreement at least 0.85 on each scoring half with the frozen `SMILE_CUT` |

The script `scripts/research/photo_quality/product_path.py` (new, CQ3) runs the engine client with a plan of
`faces` plus `expressions`. A Q3 miss means the product path (crop or detector) differs from MediaPipe's own. One
fix lane may correct the crop rule to MediaPipe's source; the bar does not move. Still missing after that, Q3 takes
Q0's fail branch.

### 3.4 Storage (in migration 0078, lane CQ1)

- `faces`: **drop** `eyes_open`. Add `eyes_closed real NULL` and `smile real NULL`, each with a check of 0 to 1.
  `NULL` means not judged. The scores are stored, not a boolean, so a re-registered cut needs no recompute of the
  model, only of the counts below.
- `photo_signals`: add `judged_faces`, `closed_faces` and `smiling_faces smallint NULL`. They count main faces only:
  faces whose side is at least `MAIN_FACE_SHARE = 0.5` of the photo's largest face and that were judged. A stranger
  in the background never makes a photo "eyes closed". Partial indexes for the filters:
  `ix_photo_signals_eyes_closed (project_id, photo_key) WHERE closed_faces > 0`,
  `ix_photo_signals_eyes_open (project_id, photo_key) WHERE judged_faces > 0 AND closed_faces = 0`,
  `ix_photo_signals_smiling (project_id, photo_key) WHERE smiling_faces > 0`. The final form is set by the plan
  tests.
- The cuts and `MAIN_FACE_SHARE` live in `src/domain/face_expressions.py` (new) with the pure rules: `judged`,
  `is_closed`, `is_smiling` and `photo_counts`.
- Video faces (`faces.video_frame_key`) stay `NULL` in this plan. `src/db/repos/video_signal_reads.py` and
  `src/domain/video_highlight.py` (`_NO_EYES_PENALTY`) switch to `eyes_closed >= EYES_CLOSED_CUT` with the same
  meaning, so their outputs are unchanged on today's data. Expressions on video stills are in section 12.

### 3.5 Product use

- **Processing stage `expressions`** (CQ7): `src/domain/processing_choice.py` `ProcessingStage`, `STAGE_REQUIRES`
  (`expressions` needs `faces`), `KIND_ALLOWED` (library; workspace only on owner question 3),
  `_STAGE_BRANCHES['expressions'] = ('expressions',)` and `FEATURE_NEEDS`. It is in the `full` preset and **not** in
  `like_immich`, so plan 10's stage-matched Immich cell stays matched (Immich has no blink or smile; plan 10 §4).
  Words go in `src/domain/processing_words.py`. Backfill uses plan 10's reprocess with `given` faces read from
  `faces` per chunk.
- **Culling reason "Eyes closed"** (CQ8, built only if Q0 and Q3 pass): `src/domain/culling.py` gains
  `EYES_LABEL = 'Eyes closed'` and a sentence such as "Eyes closed: 1 of 3 faces looks closed". The library
  `culling_profile` (`src/schemas/curation/culling_profile.py`) gains a switch `eyes_closed`, on by default. The
  reason is a reject reason on a suggestion, like blur. `src/services/library/culling.py` gains an `_eyes_pass`.
  Apply is unchanged.
- **Best-pick tiers** (CQ8): `TIERS` becomes `('utility', 'eyes_open', 'smiles', 'face_sharpness', 'exposure',
  'face_size', 'sharpness', 'pixels', 'taken')`.
  - `eyes_open`'s key is `-closed_faces`. It counts 0 when the stage ran and found no face, and it is `None` only when
    the stage did not run (faces off, not yet processed). A photo with no faces therefore never loses to one with
    closed eyes.
  - `smiles`' key is `smiling_faces`.
  - Both are integers, so they decide only on a real difference and fall through to `face_sharpness` on a tie. They
    must come before `face_sharpness`, which is continuous and decides almost every pair.
  - The fixed-order rule holds: a profile can turn either off (weight 0) but never reorder the tiers. Changing `TIERS`
    once is the deliberate change; stored profiles name tiers by key, so the new tiers are on by default.
  - `TIER_LABELS` gets "Eyes open in more faces" and "More smiling faces". The docstring note about R5 goes.
  - Member facts come from `src/services/library/stack_ranking.py` `member_of`. A rank job runs for libraries that
    gain the stage.
  - Honest limit: whether leading with eyes picks the frame people prefer was never measured on face bursts (R5 had
    1 face group). The tier stays because a closed-eyes frame is a known reject reason in every cull tool, and a
    person's pick always wins.
- **Library filter** (CQ9): `LibraryFilter` (`src/schemas/curation/library_organise.py`) gains
  `eyes: Literal['open', 'closed'] | None` and `smiling: bool | None`. `LibraryFilterSpec` (`src/domain/library_filter.py`)
  and a new family module `src/db/queries/library_filter/expressions.py` (`FIELDS`, `RULE_FIELDS`, `condition`,
  `clauses`, registered in `__init__.py` like `quality`) read `photo_signals` through the partial indexes. With faces
  off the family adds no clause and the route answers the same 409 the people filters give [U: the lane mirrors
  `people.py`]. The URL mapping goes in `frontend/src/lib/library/libraryUrl.ts`. The `eyes` filter exists only if
  Q0 and Q3 pass.
- **Memories** (CQ9): `QualityWeights` in `src/domain/memory_scoring.py` gains `smile` with default 0, like `look`.
  `photo_quality` adds `smile * smile_share`, where the share is smiling over judged main faces. It is fed in
  `src/services/library/memories/shots.py`, and the default weight is set in `src/services/library/memories/profile.py`
  (recommended 1, as `look`) [P]. The cover rule in `src/domain/memory_selection.py` reads `quality`, so a smiling
  cover wins on a tie of favourite.

### 3.6 Face filters in projects

Faces are library-only today: `KIND_ALLOWED` has no `faces` for workspaces, and the send-to-project guide says faces
do not cross. A face filter in a project therefore needs faces in that project. The recommended design (owner
question 3, lane CQ15):

- A workspace stage `face_traits` with the branches `faces` and `expressions`. It has **no `face_embed`**, so there
  is no identity vector, no person and no clustering of people.
- It is off by default, under the deployment ceiling `OP_FACES_ENABLED`, and the faces purge covers workspace faces.
- `ItemFilter` (`src/domain/item_filter.py`) gains `face_eyes: Literal['open', 'closed'] | None`,
  `face_smiling: bool | None` and `min_face_sharpness: float | None`. A face belongs to an item when its centre lies
  inside the item's detection box on the same photo. The SQL goes in a new family module
  `src/db/queries/item_filter/faces.py`, registered in `FAMILIES`. Review filters and the training export take it
  through `item_filter_sql`.
- The use is a person-detector or portrait dataset where crops with closed eyes or soft faces should stay out.

### 3.7 Privacy closure (each item is a test seen red first, lane CQ7)

1. With faces off, a plan never carries `expressions`. `resolve_choice` refuses it like `faces`.
2. A library with faces off stores no score through the ingest or backfill write path.
3. With faces turned off and scores stored, no route, filter, tier or memory reads them: every read goes through
   `faces_on`.
4. The faces purge (`faces_all` in `src/services/erasure/purges.py`) deletes the face rows, which hold the scores,
   and sets the three `photo_signals` counts to `NULL`. The counts get a row in `src/services/erasure/catalogue.py`,
   checked by `tests/storage/test_erasure_catalogue.py`.
5. A photo's erase removes its `photo_signals` row as today, since it cascades from `photos`.
6. Shares never serve scores or counts. Add their wire names to the forbidden set of the share wire test
   (`tests/sharing/test_share_wire.py`).
7. Landmarks are never stored or logged, only the two scores per face.

## 4. B. Jump to the face

- **Served targets** (CQ5): `PhotoDetail` gains `focus: list[FocusTarget]`. `FocusTarget` has `kind` (`face` or
  `subject`), `box` (normalised x1, y1, x2, y2) and `label` (a served sentence, for example "Sharpest face" or "Main
  subject: car").
  - Faces come first, ordered by `faces.sharpness`, then side, then face key. They are included only with faces on
    and only faces of at least 32 px.
  - Then the main detection box: the largest area times confidence among the photo's detections. Its class name is
    the detector's class, by name.
  - The builder is a pure function `focus_targets` in `src/domain/focus_targets.py`. The detail service reads faces
    and detections in its existing photo query [U: the lane reads the detail service].
- **Picture pyramid**: `PhotoDetail.levels: list[ImageLevel]` (`url`, `width`, `height`). It holds the 1,600 px
  preview, then the whole-frame cuts that `GET /curation/projects/{project}/images/{image_id}/file` already serves at
  2,048, 4,096 and 8,192 px, up to the first level at or above the photo's long side. If that route refuses a library
  project, the card stops and asks the coordinator, with no client-side workaround.
- **Viewer** (CQ5): `PhotoViewer.svelte`'s scaled box is replaced by a deep-zoom stage on OpenSeadragon 5
  (BSD-3-Clause). Its `legacy-image-pyramid` tile source takes exactly such a list of levels with url, width and
  height. Wrap it in `$lib/components/library/viewer/DeepZoomStage.svelte` with a small `$lib/library/zoomPan.ts`
  (viewport state, 1:1 maths, sync), shared by the viewer, compare and the editor's level choice. Move `LEVELS` out
  of `EditorCanvas.svelte` so the levels are not kept in two places.
  - **"100%" means one image pixel per device pixel**: OpenSeadragon's `imageToViewportZoom(1)` divided by
    `devicePixelRatio`.
  - The menu item "Fit to screen (100%)" is renamed to two items, "Fit" and "100%".
  - Panorama photos keep `PanoramaView.svelte`.
- **Keys**: a new keymap action `library.viewer_focus` ("Zoom to the sharpest face or the subject", key `e`, the
  key Sift uses to zoom to the eye; `e` is free in the library context [E, `keymapFallback.ts`]). Pressing it again
  moves to the next target. `library.viewer_fit` (key `0`) goes back to fit. Add both to `src/routers/curation/_keymap_models.py`
  and `frontend/src/lib/keymapFallback.ts`. A toolbar button uses the Lucide `ScanFace` icon, added to
  `iconRegistry.ts`.
- **Tests**: `tests/library/test_focus_targets.py` (order, faces off, no faces, no detections, a tie). A route test
  that `focus` and `levels` are served. Vitest for `zoomPan.ts` (1:1 maths at DPR 1 and 2, target centring, clamping).
  The viewer is opened in a browser in the wave, desktop and 430 px.

## 5. C. Compare 2 to 4 photos

- **Route** (CQ5): `GET /library/compare` with `image_ids` (2 to 4, repeated query parameter; 422 outside that
  range, 404 `photo_not_found` for an id not in the library). It answers `CompareMember` per id: `image_id`, `width`,
  `height`, `levels`, `focus`, `taken`, and `facts`. `facts` is a list of `{label, value, text}` served sentences:
  sharpness, face sharpness, exposure, and later eyes, smile and blur cause (added by CQ13, additive). It comes from
  one read of `photo_signals`, `faces` and `photo_state` for the ids (no query per row), in
  `src/services/library/compare.py` (new).
- **Opened from**: a stack (`StackScreen.svelte`, "Compare" on 2 to 4 selected members, or the top 4 by rank), a
  near-duplicate group (`NearDupGroupModal.svelte` gains "Compare", which keeps its keep flow), the culling screen,
  and a library selection of 2 to 4 photos. The selection entry is wired by CQ13 in wave 3, so CQ5 and CQ6 do not
  both edit the library toolbar in wave 1. Bursts are not a stored group (`photo_capture.burst_id` is never written
  [E]); near-copy stacks cover them (Immich study, row 21). See section 12 for camera burst tags.
- **View**: `$lib/components/library/compare/CompareView.svelte`, with 2 to 4 `DeepZoomStage` panes in a responsive
  grid (2 side by side, 3 in a row, 4 as 2 x 2; on 430 px, panes stack and swipe).
  - **Synced** mode: every pane follows the same normalised viewport through `zoomPan.ts` sync.
  - **Subject** mode: each pane zooms to its own first focus target at the same 1:1 level, so the same face is
    compared at 100% across members.
  - Keys inside compare: `1` to `4` focus a pane, `p` and `x` mark the focused pane (the existing pick and reject
    acts, so they are undoable), `s` toggles synced or subject mode, `e` jumps to the subject, `escape` closes.
  - Each pane shows its served facts and its rank reasons when opened from a stack.
- **Tests**: route tests (bounds, a foreign id gives 404, a locked photo follows the library's locked rule [U]).
  Vitest for sync (a pan in one pane moves the others in synced mode and none in subject mode). A Playwright row is
  owed to the wave.

## 6. D. Why blurry, and the focus overlay

- **Grid in the engine** (CQ2): in the `signals` branch (`branches/signals.rs`, `photo/quality.rs`), after
  `quality_sums` on the 1,024 px picture, call `Kernels::lap_sums` (`engine/crates/frame_engine/src/kernels.rs`)
  with the cell rectangles.
  - `cols = 32` on the long side and `rows = max(1, round(32 * short / long))`, so a cell is about 32 px.
  - The output is `sharpness_grid` INT64 `[rows, cols, 3]` (pixels, Laplacian sum, sum of squares), named in the
    contract and in `photo/photo_pixels.rs`.
  - **Invariant test:** if `lap_sums` reads true neighbours across a rectangle's edge (mirroring only at the frame
    border), the cell sums add up exactly to `quality_sums`' Laplacian sums. That is an exact integer test. If it
    mirrors at each rectangle's edge, the test documents the difference instead [U: the lane reads `lap_sums`].
  - **Launch shape:** `lap_launch` uses 64 blocks of 256 threads per rectangle. For 768 cells of 1,024 pixels that is
    wasteful. If `lap_launch` lets the host pass fewer blocks per rectangle, use 1. If not, the grid stays on
    today's launch and its cost is measured (bar in section 15). A `lap_grid` kernel is a card for the next kernel
    writer only if the bar fails.
- **Storage and ingest** (CQ1 columns, CQ7 write): `photo_signals.focus_cols smallint`, `focus_rows smallint` and
  `focus_grid bytea`, with a check that `octet_length(focus_grid) = focus_cols * focus_rows` and both are 1 to 32.
  - Each cell is stored as `q = round(255 * clamp(log1p(v) / log1p(GRID_VMAX), 0, 1))`, where `v` is the cell's
    Laplacian variance from `sharpness_from_sums`.
  - `GRID_COLS = 32`, `GRID_VMAX = 4096` [P], the cell geometry and `quantise` live in a new pure module
    `src/domain/focus_grid.py`, written by CQ1 so that CQ7 (the write in `ingest_library.py` `_signals`) and CQ8
    (the blur cause) both import it in wave 2. A Python geometry test pins the same cells as CQ2's Rust test.
  - It costs 768 bytes per photo at most.
- **Blur cause** (CQ8, pure, `src/domain/blur_cause.py`): its inputs are the grid, the photo's main face boxes (or,
  with no face, the main detection box of 4), and the library's `blur_max` from the culling profile.
  - Face score: the median `q` of the cells whose centre lies inside the main face boxes. Faces covering fewer than
    2 cells are not judged.
  - Background score: the 90th percentile `q` of the other cells.
  - `faces_soft`: face score below `SOFT_Q` and background score at or above `q(blur_max)`. The sentence is "The
    faces are soft and the background is sharp: the focus missed the faces".
  - `subject_soft`: the same rule with the main detection box, for a photo with no faces. "The subject is soft and
    the background is sharp".
  - `all_soft`: the 90th percentile of all cells below `q(blur_max)`. "Soft everywhere: camera shake, motion or
    missed focus".
  - None of these is a defect when the face is sharp and the background soft; that is shallow depth of field, and no
    cause is served.
  - In culling, `faces_soft` and `subject_soft` are **new reject reasons even when the whole-picture sharpness
    passes**. Detail in the background keeps the whole-picture variance high on a back-focused portrait, which
    today's rule misses.
- **Step QD0** (registered here; coordinator; public data; before CQ8 merges): WIDER FACE validation faces of at
  least 64 px on the 1,024 picture, not occluded. Truth: blur label 2 (heavy) is soft, label 0 (clear) is sharp, and
  label 1 is left out.
  - `SOFT_Q` is fitted on one half for the highest recall at precision at least 0.90, then scored on the other. 5
    seeds, both directions.
  - **Bar:** precision at least 0.85 and recall at least 0.50 on every scoring half [P].
  - Pass: `faces_soft` is a reject reason. Fail: the cause is served only as words on the overlay, never as a reject
    reason, and the bar is not moved.
  - Numbers go into `docs/research/sharpness_thresholds.md` as a new dated section. The labels come from
    `scripts/native_parity/real_faces.py`'s reader of the WIDER FACE annotations.
- **Route** (CQ13): `GET /library/photos/{image_id}/focus` answers `cols`, `rows`, `cells` (the bytes as integers 0
  to 255, row-major), `regions` (the boxes the cause used, each with its served label), `cause` (code plus served
  sentence, or none) and `legend` (served words for the two ends of the scale). It is 404 when the photo has no grid
  (`grid_absent`, not processed); nothing is computed on demand.
- **Overlay** (CQ13): `$lib/components/library/viewer/FocusOverlay.svelte` draws the cells on a canvas over
  `DeepZoomStage`, transformed with the viewport. The colour ramp comes from the design tokens. Toggle with key `o`
  (keymap action `library.viewer_focus_overlay`), with a toolbar button using the Lucide `Focus` icon. **The backend
  serves data, the frontend renders.** No server-drawn picture.

## 7. E. RAW+JPEG as one photo

- **What exists stays.** A RAW beside a still of the same stem in the same folder, confirmed by capture time within
  `LIVE_PAIR_WINDOW_S`, is one photo whose member file is the RAW (`bundles.py`, plan 08 §4.9: "the JPEG is the
  photo, and the RAW is its member file and is not decoded"). This plan does not change it.
- **What is new** (CQ10): a stack reason `raw_pair` for a RAW photo and a still photo that the bundle rule did not
  join. Examples: two card slots copied into two folders, files renamed on import, a phone's DNG and HEIC in
  different albums. The rule is pure, in `src/domain/raw_pairs.py`:
  1. The RAW photo's original kind is `raw` and the other's is a still (JPEG, HEIC, HEIF).
  2. Same camera body: equal `camera_serial` when both have one, else equal non-empty `camera_make` and
     `camera_model`.
  3. Raw capture time (`photo_capture.taken_utc`, or `taken_local` when there is no offset) equal to the second, and
     equal to the subsecond when both have `time_precision = 'subsecond'`.
  4. Confirmed by an equal orientation-corrected aspect within 1%, or else by the near-copy vector cosine at or
     above the per-encoder cut `src/domain/edited_copies.py` uses. A camera set to a different JPEG aspect is caught
     by the vector.
  5. **Exactly one** candidate on each side. Two stills or two RAWs in the same second with no subsecond to separate
     them is ambiguity: no stack (fail closed). The miss is counted in the job's result.
  - Cover: the still, through `auto_top_key`. A person's stack top and unstack win as for `edited_copy`: the pass
    never re-creates a stack the person broke [U: the lane mirrors the edited-copy rule in
    `src/services/library/edited_copies.py`].
- **Where it runs:** `src/services/library/stack_chain.py` `after_image_run` runs the raw-pair pass after the
  edited-copy pass. A new `after_time_change(project, photo_keys)` re-runs both passes for photos whose time moved;
  F calls it. The query goes in `src/db/repos/library_raw_pairs.py`, keyset by `photo_key`, one statement per
  chunk, on an index over `(project_id, camera_serial, taken_utc)` and `(project_id, camera_make, camera_model,
  taken_utc)` [U: the plan test decides whether `ix_photo_capture_serial` already serves it].
- **Words and wire:** `REASON_LABELS['raw_pair'] = 'RAW and JPEG'` (`src/domain/stack_words.py`) and
  `StackReason` gains `'raw_pair'` (`src/schemas/curation/library_curate.py`). `STACK_REASONS` and the check on
  `near_dup_groups.reason` change in 0078 (CQ1).
- **Download and export:** the stack does not hide the RAW. Its photo stays downloadable, and the zip exports both
  members when both are selected.
- **Tests:** `tests/library/test_raw_pairs.py` (pure: serial match, make and model fallback, subsecond ambiguity, the
  vector fallback, never a still with a still). A job test that an unstacked pair is not re-created. A plan test as
  `op_app` for the candidate query.

## 8. F. Per-camera clock offset

- **Table** `camera_clocks` (0078, CQ1):
  - Columns: `camera_clock_key bigint identity`, `camera_clock_id uuid` (public), `project_id` (RLS project
    policy), `camera_key text NOT NULL`, `raw_from timestamp NULL`, `raw_to timestamp NULL`, `offset_seconds integer
    NOT NULL`, `created_by`, `created_at`.
  - `camera_key` is normalised: `serial:<serial>` when a serial exists, else `model:<make>|<model>`, made only by
    `camera_key_of` in `src/domain/camera_clock.py`.
  - Checks: offset non-zero and within plus or minus 366 days; `raw_from < raw_to` when both are set.
  - Unique `(project_id, camera_key, raw_from)` with `NULLS NOT DISTINCT`, and an index `(project_id, camera_key)`.
  - `btree_gist` is not installed [E, `0019c_media_track_span.py`], so overlap is refused in the service under a
    Postgres advisory lock per project (`src/config/advisory_locks.py`), never in-process.
- **Fold** (CQ12):
  - `fold_photo` (`src/domain/fold_photo.py`) gains `clock: timedelta | None`. The base time is the read capture
    time plus the clock, when the photo's camera key matches and its read time lies in the range.
  - `time_source` becomes a new `CAMERA_CLOCK_TIME_SOURCE`.
  - The per-photo `capture_corrected` claims then apply as today. They hold an absolute `taken_local`, so **a
    person's per-photo edit always wins** over a camera clock, before or after it.
  - The only fold caller (`src/db/repos/photo_state.py`) loads the library's clocks once per chunk (one query).
- **Apply job** `library_camera_clock_apply` (job kind in `src/config/job_kinds/`, route in
  `src/config/task_routes/`, queue `jobs`; idempotent; checkpoint per chunk of 500, keyset by `photo_key`):
  1. Re-fold `photo_state` for the photos of that camera key.
  2. Collect the keys whose effective time changed.
  3. Re-open their `events` ledger rows, so the incremental events build re-cuts events (`src/services/library/events.py`).
  4. Call `stack_chain.after_time_change` (E), because edited copies use a 2-second window on `taken_local`.
  5. Start `library_memory_refresh`.
  - The timeline and calendar read `photo_state` at query time, so they follow at once.
  - Bursts are not stored groups; memory `thin_lookalikes` reads `taken_utc` at build time and follows the refresh.
- **Routes** (CQ12):
  - `GET /library/cameras` (bodies in the library: `camera_id`, served name, serial if any, photo count, segments;
    cursor paged; one grouped read on the capture indexes, with a plan test).
  - `PUT /library/cameras/{camera_id}/clock` (body: segments, `revision`, `dry_run`). A dry run answers the photos
    and events affected and writes nothing. Otherwise it writes an operation of the new kind `camera_clock` with the
    before and after segments in `params`, then starts the job. Answers: 409 on a stale revision, 422 on overlap.
  - `POST /library/cameras/clock_from_pair` (body: `reference_image_id` from the body with the right clock, and
    `image_id` from the body to fix, taken at the same moment). It answers the suggested offset and a served
    sentence, and writes nothing. This is the documented method of Photo Mechanic users and of Lightroom's Edit
    Capture Time.
- **Undo:** `operations.undo_operation` gains a branch for `camera_clock`: it writes the "before" segments back and
  starts the apply job. `LIBRARY_OPERATION_KINDS` and the sentence ("Set the clock of Canon EOS R5 (serial ...) 3 min
  12 s later") go in `src/domain/library_operations.py`.
- **Files are never written.** The offset lives only in the database. Exported copies carry the effective time, as
  `sidecar_tags` already writes it (G).
- **Frontend:** `$lib/components/library/metadata/CameraClocksPanel.svelte` on the metadata page
  (`frontend/src/routes/p/[project]/library/metadata/`): bodies, offsets, a reference-pair picker, the dry-run
  preview, Apply.
- **Tests:** `tests/library/test_camera_clock.py` (pure: key normalisation, range match, offset bounds, a per-photo
  claim wins). A fold test that a clock does not move a photo with a per-photo `set_taken_local`. A job test that
  events are re-opened and a stack re-check runs. Route tests (409, 422, dry run writes nothing). An undo test.
  `tests/db/` plan tests (pending wave).

## 9. G. Tags into exported copies

- **One front operation** (CQ4): `location_copy` (front, `engine/crates/op_media/src/sidecar/location.rs` and its
  route [U: `rg location_copy engine/crates`]; client `PhotoPathClient.location_copy` in `src/clients/photo_path.py`)
  is **replaced** by `export_copy`. Per item it takes the place choice (`keep`, `coarse`, `drop`, `strip`, as today)
  and an optional tag set. It writes both in **one** ExifTool run with `-o <destination>`, which writes a new file
  and never touches the source. Destinations stay confined to `projects/<key>/derived/exports/` (today's guard).
  With `keep` and no tags, the original's bytes are sent as today.
- **Tags** (`src/domain/sidecar_tags.py`, extended; one builder for sidecars and copies):

  | What | Written as | Rule |
  |---|---|---|
  | Keywords | `XMP-dc:Subject`, `XMP-lr:HierarchicalSubject`; IPTC `Keywords` through MWG | IPTC IIM only where the file already holds IPTC (the MWG rule ExifTool follows with `-use MWG`) |
  | Title, caption | `XMP-dc:Title`, `XMP-dc:Description` (MWG `Description` also sets EXIF `ImageDescription` and IPTC `Caption-Abstract` when present) | from `photo_state.title`, `caption` |
  | People | `XMP-iptcExt:PersonInImage` (names), MWG regions (`RegionInfo`, `Type` Face, normalised area) for named faces | faces on only, and regions only when the library setting `face_regions_export` is on (today's rule for sidecars) |
  | Favourite, reject | `XMP-xmp:Rating`: 5 for a favourite, -1 for a reject (the XMP spec: -1 means rejected) | owner question 2 |
  | GPS | `GPS*` and `XMP-exif:GPS*` | under the place choice, as today |
  | Capture time | `DateTimeOriginal` with `OffsetTimeOriginal`, `XMP-photoshop:DateCreated` | the effective time (after camera clocks and edits) |
  | Export template (C9) | `XMP-dc:Creator`, `XMP-dc:Rights`, `XMP-photoshop:Credit`, `XMP-xmpRights:UsageTerms` | a new config kind `export_template` (revisioned document, added to the config kinds in 0078), edited in Settings |

  Plate text is never written into a copy unless the existing include rule says so; the lane keeps today's rule in
  `sidecar_tags`.
- **Reads, one per chunk**: `src/db/repos/library_sidecars.py` `sidecar_rows` (`SidecarRow` gains `favourite` and
  `pick` from `photo_state`), `src/db/repos/library_metadata.py` `keyword_paths`, and
  `src/db/repos/face_regions.py` `named_faces` and `photo_sizes`. No query per photo.
- **Zip** (`src/services/library/zip_job.py` `_copies`, `_sidecars`): `ZipExportRequest`
  (`src/schemas/curation/library_tidy.py`) gains `embed_tags: bool = True` and `raw_sidecars: bool = True`.
  - Formats ExifTool writes (JPEG, HEIC/HEIF, TIFF, PNG, WebP, DNG [U: checked against ExifTool's writable list at the
    pinned version]) get tags inside.
  - A RAW original gets an XMP sidecar beside it in the zip, named as `_add_sidecar` names sidecars today. Its
    contents are written by the same builder; the RAW itself is never written.
  - Videos keep the sidecar option only.
  - Share zips keep their allow-list copies (`engine/crates/op_media/src/sidecar/allow_list.rs`) and get no tags: the
    share path passes no tag set, and a test plants a person name and a keyword and searches every entry of a share
    zip for them.
- **Tests:**
  - The original's sha256 is unchanged after an export with every option on.
  - Tags read back with ExifTool (`-j -G1`) from each format's copy match the builder.
  - Faces off means no person name in any entry.
  - A reject reads back as Rating -1.
  - The template appears in the copy.
  - Rust tests in `op_media` for `export_copy`'s refusal rules (destination outside the folder, a tag outside the
    allow-list of names the builder may send).
- **Speed:** one ExifTool run per photo through the stay-open process. Bar in section 15.

## 10. H. A visible undo list

- **Backend** (CQ6):
  - `GET /library/operations` gains `kinds` (repeatable; values from `LISTED_OPERATION_KINDS`) and `mine` (only the
    caller's), both validated.
  - A new `GET /library/operations/{op_id}` answers `OperationDetail`: the row's served label, time, `undone`, and
    a cursor page of the photos it touched, with their thumbnails [U: the members are the subjects of the
    operation's claims; the lane reads `undo_gallery_operation` in `src/services/record/human.py` for how it finds
    them].
  - Indexes: `(project_id, kind, created_at DESC, id DESC)` for the filtered list if the plan test needs it, and the
    claims index by operation for the detail [U].
- **Frontend** (CQ6): `$lib/components/library/history/HistoryPanel.svelte`, a side drawer opened from the library
  toolbar, the viewer and the culling screen (Lucide `History`).
  - Newest first, each row with the served sentence, time, photo count, an Undone badge and an **Undo** button on
    any row.
  - Undoing an older step keeps later changes to the same photos, as the backend already does, and the panel shows
    the served note.
  - A row expands to its photos.
  - `ctrl+z` / `meta+z` (keymap action `library.undo_last`) undoes the caller's newest operation that is not undone.
    The key is wired by CQ13 in wave 3, so the wave-1 lanes do not share the keymap files; CQ6 exports the panel's
    `undoLast` function for it.
  - The cull reason in the sentence ("Rejected 12 photos suggested as blurry") comes from CQ8: `apply` records the
    accepted reasons in `params`, and `_annotate` words them.
- **Tests:** route tests for `kinds`, `mine` and detail paging, with a 404 for another library's op. Vitest for the
  panel's paging and undo state. Browser check in the wave.

## 11. I. Box quality in projects

- **Kernel** (CQ11, the only kernel change of this plan): `exposure_rects(src, H, W, rects, nrects, out)` in
  `engine/crates/frame_engine/kernels/signals.cu`.
  - It counts grey values at or below `EXPOSURE_LOW` and at or above `EXPOSURE_HIGH` per rectangle, with the same
    grey weights as `exposure_counts`.
  - Host side: `Kernels::exposure_rects` in `kernels.rs`. `frame_engine_cubins` is rebuilt with
    `cargo xtask kernels frame-cubins`, and the hashes go in `engine/kernels/frame_cubins.toml`.
  - Engine outputs: `box_exposure` INT64 `[1 + n, 3]` (pixels, dark, bright), frame row first like `blur_sums`, for
    detections (`branches/detect.rs` `blur_rects`) and for given boxes (`blur_rects_given`). Python constant
    `BOX_EXPOSURE` in `frame_engine_wire.py`.
- **Storage** (0078, CQ1): `detections.exposure_dark`, `exposure_bright real NULL` with an index
  `ix_detections_exposure (project_id, analyser_id, greatest(exposure_dark, exposure_bright), item_key)`, and
  `ix_detections_sharpness (project_id, analyser_id, blur_lap_var, item_key)` for the absolute filter. On
  `region_boxes`: `sharpness`, `exposure_dark`, `exposure_bright real NULL`.
- **Write** (CQ14): `src/services/curation/ingest_gpu_decode.py` (reader beside `box_var`),
  `src/services/curation/ingest_index.py` and `src/services/curation/ingest_objects.py` (beside `blur_lap_var`).
  Region boxes get theirs where the given-box sums are read for them [U: the lane traces the region writer to its
  `blur_rects_given` call].
- **Filters** (CQ14): `ItemFilter` gains `min_box_sharpness: float | None` and `max_box_exposure: float | None` (the
  larger of the two shares). `min_blur_ratio` stays. `BoxPageFilter` (`src/db/queries/item_filter/boxes.py`) gains
  `min_sharpness` and `max_exposure`. `ReviewFilters` (`src/services/curation/review_filters.py`) takes the same
  fields.
  - The training export already takes `item_filter` (`src/services/curation/export.py`). A test proves the new
    fields keep boxes out of the manifest (`src/db/repos/export_reads.py` `export_cohort`).
  - Served words: `exposure_label` ("Dark", "Bright", "Well exposed") beside `clarity_label` in
    `src/services/curation/wire_record.py`.
  - Frontend: the workspace filter controls next to the existing blur control [U: `rg min_blur_ratio frontend/src`].
- **Tests:** a host emulation of `exposure_rects` with exact counts (red first: the function absent). A device test
  of exact equality is owed to the wave. Filter SQL tests, plan tests as `op_app` on both indexes, and an export
  manifest test.

## 12. Gaps against Immich and the cull tools that A to I do not cover

From the Immich study of 26 Nov 2026, `docs/market/11-photo-library-apps-comparison.md` (rows B7, I1 to I9, O1 to
O3) and the public vendor pages in section 17. Immich has no blink, smile, focus overlay, compare view or camera
clock; its duplicates keep the larger file. After A to I we lead on every culling row Immich has. The remaining
gaps, each **proposed, needs owner yes** unless marked:

| Gap | Who has it | Recommendation |
|---|---|---|
| Star ratings and colour labels | Immich (ratings), Photo Mechanic, Capture One, digiKam | Keep the owner's decision (favourites and pick or reject, no ratings). G writes favourite and reject as `xmp:Rating` so other tools still see them. **Not proposed** |
| Burst groups from camera tags (Apple `BurstUUID`, maker-note continuous-shooting tags) | Narrative Select, Aftershoot, Pelli Instant group bursts | Proposed: fill `photo_capture.burst_id` (always `NULL` today) in the metadata read, and add a burst stack reason. Small; it rides on CQ10's reason work |
| Clipping overlay (blown and crushed areas) | FastRawViewer, Sift | Proposed: add dark and bright counts per grid cell through CQ11's `exposure_rects` on the grid rectangles. It costs one launch, and the overlay of D gains a second layer |
| Autofocus point from maker notes | Sift shows AF points | Proposed: read the AF point with ExifTool where the camera writes it, and draw it on the focus overlay. It complements D's measured grid |
| Faces strip (each face of a photo as a crop with its eye state) | Narrative Select "Close-ups" | Proposed: a strip under the viewer from `PhotoDetail.focus`. Small once B and A exist |
| Merge metadata into the kept duplicate | Immich v2.7 (albums, favourite, tags, description) | Proposed for 0.8.0 (it was "planned later", market row I7): one undoable operation that never trashes a photo a trained model used or a lock holds |
| Compare more than 4 | Narrative Select (12), Aftershoot (16) | Not proposed: the owner asked 2 to 4. Above 4 the duplicates grid serves |
| Expressions on video stills | none | Proposed: add `expressions` to the video choice of plan 13 so video faces fill `eyes_closed` and the highlight penalty fires |
| Delivery export presets (resized per set, renamed) | Picturesque, Sift | Proposed: zip presets for size and file naming on top of G |
| Verified card import with a backup copy | Photo Mechanic, Cullimingo | Proposed later: outside culling. Listed so it is not lost |

## 13. Migration 0078 and the contract, in one place

Revision `0078_culling_and_photo_quality`, with `down_revision = '0077_video_still_boxes'`. If another lane (plan 14's
TK lane names "the next free revision") merges a 0078 first, CQ1 takes the next number and updates `down_revision`
and `tests/db/_schema_head.py` `HEAD`; only that line changes. The layout is `versions/0078_*.py`, which imports
`src/db/migrations/schema_0078/{__init__,apply,changes}.py`. ORM models, `engine/crates/op_db/schema/head.sql` (if
the head dump is regenerated there, as other revisions do [U]) and the statement test are in the same commit.

| Table | Change |
|---|---|
| `faces` | drop `eyes_open`; add `eyes_closed`, `smile` (real, 0 to 1) |
| `photo_signals` | add `judged_faces`, `closed_faces`, `smiling_faces` (smallint), `focus_cols`, `focus_rows` (smallint), `focus_grid` (bytea), with checks; three partial indexes |
| `detections` | add `exposure_dark`, `exposure_bright` (real); indexes `ix_detections_exposure`, `ix_detections_sharpness` |
| `region_boxes` | add `sharpness`, `exposure_dark`, `exposure_bright` (real) |
| `camera_clocks` | new; RLS project policy (`FORCE ROW LEVEL SECURITY`, `p_camera_clocks_project`), indexes as section 8 |
| `near_dup_groups` | the `reason` check gains `raw_pair` |
| config documents | the kind check gains `export_template` [U: where `src/db/models/config.py`'s kind list is enforced] |

New routes, all under `/curation/projects/{project}` (contract regenerated with `make contracts` in the lane that adds
each; `docs/design/curation_api_contract.md` updated in the same commit):

| Route | Lane |
|---|---|
| `GET /library/compare` | CQ5 |
| `GET /library/photos/{image_id}/focus` | CQ13 |
| `GET /library/cameras`, `PUT /library/cameras/{camera_id}/clock`, `POST /library/cameras/clock_from_pair` | CQ12 |
| `GET /library/operations/{op_id}` (and `kinds`, `mine` on the list) | CQ6 |
| changed bodies: `PhotoDetail` (`focus`, `levels`), `LibraryFilter` (`eyes`, `smiling`), `ZipExportRequest` (`embed_tags`, `raw_sidecars`), `ItemFilter` and `ReviewFilters` (box and face fields), `StackReason` (`raw_pair`), culling profile (`eyes_closed`) | CQ5, CQ9, CQ4, CQ14 and CQ15, CQ10, CQ8 |

Engine contract (`contracts/json/frame_engine_v1.json`): branch `expressions`; outputs `face_expressions`,
`face_expressed`, `sharpness_grid` (CQ2) and `box_exposure` (CQ11).

## 14. Lanes

Every lane: its own worktree `.claude/worktrees/<lane>` on `lane/<lane>` from `int/v080`; the main checkout's `.venv`
and `node_modules` (a lane that changes `package.json` installs once, in that lane, after the coordinator put the pin
in the main checkout); Rust through `scripts/dev/native_cargo.sh` with its own `CARGO_TARGET_DIR`; one commit per
concern, hooks on, never `--no-verify`; no push, no merge, no `git stash`. **No database, compose, GPU, e2e or full
suite in a lane.** Those tests are written and listed "pending wave". Red-then-green at unit level, with the red
output quoted in the commit body. Every brief starts with: read the docs of each package touched at its pinned
version and cite the pages in the commit body.

**Corner-cut checklist (every brief):**
1. Names come from the code, checked with `rg`. A mismatch with this plan is reported, not guessed.
2. No shim, alias or retired field stays readable. Superseded code is deleted in the same change.
3. `make contracts` and `contracts/` go in the same commit as a route or wire change.
4. Run `check_docs_vs_code.py` on every touched doc.
5. User text is in US English and served by the backend.
6. Fail closed: a refusal with a reason, nothing guessed.
7. No bar in this plan, `tolerances.toml` or a test is widened, ever.
8. Every behaviour change has a test seen red. A test that pins today's behaviour (marked **guard**) passes before
   and after and is not the red proof.
9. Report: commits, tests added (red seen), tests pending the wave, anything refused.

### 14.1 Order

```text
Q0 (coordinator, CPU) ──┐
Wave 1 (parallel): CQ1 schema · CQ2 engine · CQ3 weights · CQ5 viewer+compare · CQ6 history
   wave-1 sweep: A-R3, A-R4, Q3, grid invariant (GPU 0 or 1); QD0 (CPU/GPU, public data)
Wave 2 (after CQ1 and CQ2 merged): CQ4 export tags · CQ7 expressions · CQ8 cull · CQ9 filters+memories · CQ10 raw pairs
   CQ11 kernel (the wave's only kernel writer; starts only after K2 `lane/v8-fuse-k2` has merged)
Wave 3: CQ12 camera clock (after CQ10) · CQ13 focus UI (after CQ5, CQ7, CQ8) · CQ14 box quality (after CQ11)
        · CQ15 workspace faces (after CQ7 and the owner's answer to question 3)
```

**The kernel writer rule** ([11_build_test_once_plan.md](11_build_test_once_plan.md) §2.1, enforced by
`scripts/codegen/check_kernel_writer.py` over `engine/kernels/`, `crates/gpu_kernels_ptx_*`, `crates/frame_engine_cubins`,
`crates/frame_engine/kernels` and `gpu_nn/src/kernels/embedded.rs`):

- **K2** (plan 12, `lane/v8-fuse-k2`, not merged at `8584f17d16` [E]) is the current kernel writer.
- CQ2 uses `warp_faces` and `lap_sums` unchanged and touches no kernel path. If its op inventory finds a missing op,
  that op becomes a card for the wave's kernel writer after K2, never an edit inside CQ2.
- CQ11 is the only lane here that writes a kernel. It starts after K2 has merged, as the next wave's single kernel
  writer.

### 14.2 Cards

**CQ1 `v8-cq-schema`** (Sonnet, effort medium; wave 1)
- Files: `src/db/migrations/versions/0078_culling_and_photo_quality.py`, `src/db/migrations/schema_0078/` (new);
  `src/db/models/items.py` (`Face`, `Detection`), `gallery.py` (`PhotoSignal`), `boxes.py` (`RegionBox` model),
  `near_dup.py` (`STACK_REASONS`), `config.py` (kind list), a new `src/db/models/camera_clocks.py` (registered where
  models are imported); `tests/db/_schema_head.py`; `src/domain/face_expressions.py` (constants from Q0:
  `EYES_CLOSED_CUT`, `SMILE_CUT`, `MAIN_FACE_SHARE`, `MIN_FACE_SIDE_PX`); `src/domain/focus_grid.py` (section 6: grid
  geometry, `quantise`, with its unit test).
- Switch every `eyes_open` reader in the same commit: `src/services/curation/ingest_library.py` (`_face_rows` writes
  `eyes_closed`/`smile` `None` until CQ7), `src/db/repos/video_signal_reads.py`, `src/domain/video_highlight.py`,
  `src/services/library/video/highlights.py`, `src/services/library/metadata/face_regions.py`,
  `src/db/repos/faces_drawn.py`, `contracts/json/fold_oracle/0010_storage_record.sql` only if it is regenerated [U],
  and the tests that name it (`tests/library/test_library_ingest.py`, `test_video_highlight_job.py`,
  `test_video_window_store_db.py`, `tests/db/test_photo_signals_plan.py`, `tests/db/_storage_plan.py`).
- Tests: an offline statement test of `schema_0078` (columns, checks, indexes, RLS on `camera_clocks`, downgrade
  mirror), seen red before the folder exists; **guard:** the video highlight score of a fixed fixture is unchanged;
  `rg eyes_open src tests` is empty.
- Pending wave: migration up and down on a copy (`tests/db/test_migrations.py`).

**CQ2 `v8-cq-engine`** (Opus, effort high; wave 1; Rust plus the Python wire mirrors)
- Files: `engine/crates/frame_engine/src/branches/{mod.rs,signals.rs,faces/align.rs,faces/mod.rs}`, a new
  `branches/expressions.rs`, `photo/{quality.rs,faces.rs,late.rs,mod.rs,clock.rs,photo_pixels.rs}`,
  `wire/{plan.rs,contract.rs}`, `models/{families.rs,device.rs,faces.rs}`, `engine/crates/faces_rs/src/{manifest.rs,
  facemesh/,blendshape/}`, `engine/crates/gpu_nn/src/net/faces.rs` (graph blocks only), `contracts/json/frame_engine_v1.json`,
  `src/domain/processing_plan.py`, `src/domain/frame_engine_wire.py`, and the Python twin of `STAGE_BRANCH` [U:
  where the clock comment says].
- Commits: (1) `sharpness_grid` in `signals` (section 6), (2) the op inventory of both graphs (a short note under
  `docs/design/v080_rust/` only if an op is missing, else in the commit body), (3) `facemesh_v2` and `blendshape_v2`
  families with host references, (4) the `expressions` branch with ingest and `given` modes.
- Tests (host, red first): the grid's cell geometry and the sum invariant on the CPU reference (`host_sums`);
  `landmark_warp_params` against MediaPipe's rule on fixed boxes; lowering tests of both graphs against the f64
  reference on tiny synthetic weights; the plan refusals (`expressions` without `faces` in ingest mode; `given` with a
  malformed face); the reduction by name with a reordered name list; the contract tests (`BUILT` has 11 branches; the
  output names). Device tests owed: A-R3, A-R4, BI-1, the grid invariant on the device, `compute-sanitizer` on the
  short set.
- Rows owed: section 15.

**CQ3 `v8-cq-landmarker-weights`** (Opus, effort high; wave 1; Python, export image only)
- Files: `export/weights/face_landmarker.py`, `export/weights/face_landmarker_numpy.py` (new), the model install
  entry next to the other faces models [U: `rg arcface_w600k export scripts/lib models` for the install list],
  `ATTRIBUTION.md` (MediaPipe models, tf2onnx, LiteRT), `tests/export/test_face_landmarker.py` (new),
  `scripts/research/photo_quality/product_path.py` (new), and `docs/research/photo_quality_eval.md` (R5c section
  with the registration, numbers left for Q0).
- Tests: structure (every tensor, the 52 names, fail closed on a missing name or an extra tensor), the sha256 pin,
  and the NumPy forward against a recorded LiteRT output on a committed tiny input (red first). Full verification
  runs in the export image in the wave.

**CQ4 `v8-cq-export-tags`** (Sonnet, effort high; wave 2: originals at risk)
- Files: `engine/crates/op_media/src/sidecar/{location.rs,allow_list.rs,mod.rs}` and the front route
  [U: `rg location_copy engine/crates`], `src/clients/photo_path.py` (`export_copy` replaces `location_copy`),
  `src/domain/sidecar_tags.py`, `src/services/library/zip_job.py`, `src/db/repos/library_sidecars.py`,
  `src/schemas/curation/library_tidy.py`, the `export_template` config kind's schema and service
  (`src/services/config_store/`, a `src/schemas/curation/export_template.py`), Settings UI for the template
  [U: the settings page component], `docs-site/docs/guides/library-import-export-health.mdx`,
  `docs-site/docs/guides/privacy-and-location.mdx`.
- Tests: section 9; every caller of `location_copy` moved (`rg location_copy` empty).

**CQ5 `v8-cq-viewer`** (Sonnet, effort high; wave 1; B and C)
- Files: `src/domain/focus_targets.py` (new), `src/schemas/curation/library_organise.py` (`PhotoDetail.focus`,
  `levels`, `FocusTarget`, `ImageLevel`, `CompareMember`), the photo detail service [U], `src/services/library/compare.py`
  and a `src/routers/curation/library_compare.py` (new, mounted where library routers are), `_keymap_models.py`;
  frontend: `package.json` and `package-lock.json` (`openseadragon`), `$lib/library/zoomPan.ts`,
  `$lib/components/library/viewer/DeepZoomStage.svelte`, `PhotoViewer.svelte`, `EditorCanvas.svelte` (levels moved),
  `$lib/components/library/compare/CompareView.svelte`, `StackScreen.svelte`, `NearDupGroupModal.svelte`,
  `CullingScreen.svelte` (open compare), `keymapFallback.ts`, `iconRegistry.ts`; `docs-site/docs/guides/library-gallery.mdx`,
  `library-curate.mdx`, `developer-guide/library-gallery-dev.mdx`.
- Tests: sections 4 and 5.

**CQ6 `v8-cq-history`** (Sonnet, effort medium; wave 1; H)
- Files: `src/routers/curation/library_organise.py` (list params, detail route), `src/services/library/operations.py`,
  the operations repo [U: `list_library_operations`], `src/schemas/curation/library_metadata.py` (`OperationDetail`),
  frontend `$lib/components/library/history/HistoryPanel.svelte` (exports `undoLast`), `api_library.ts`, the library
  layout toolbar, `docs-site/docs/guides/label-operations-and-undo.mdx`. No keymap file (CQ13 adds
  `library.undo_last`).
- Tests: section 10.

**CQ7 `v8-cq-expressions`** (Sonnet, effort high; wave 2; privacy)
- Files: `src/domain/face_expressions.py` (rules), `src/domain/processing_choice.py`, `src/domain/processing_words.py`,
  `src/services/engine_inference.py` (`face_result` reads `face_expressions`, `face_expressed`),
  `src/services/curation/ingest_library.py` (`_face_rows`, `_signals`: scores, counts, grid),
  the grid reduction through `src/domain/focus_grid.py` (CQ1), the backfill step of plan 10
  (`src/services/curation/processing_backfill.py`) with `given` faces, `src/services/erasure/purges.py`,
  `src/services/erasure/catalogue.py`, `tests/sharing/test_share_wire.py` (forbidden names),
  `docs-site/docs/guides/library-people.mdx`, `developer-guide/library-people-dev.mdx`,
  `docs-site/docs/architecture/frame-engine-and-ingest.mdx`.
- Tests: section 3.7 items 1 to 7; the counts rule (main faces, unjudged faces); the grid quantisation; a backfill
  that writes scores to existing face keys without new face rows.

**CQ8 `v8-cq-cull`** (Sonnet, effort high; wave 2)
- Files: `src/domain/culling.py`, `src/domain/blur_cause.py` (new), `src/domain/stack_pick.py`,
  `src/services/library/stack_ranking.py`, `src/services/library/culling.py` (`_eyes_pass`, the cause in the blur
  pass, the accepted reasons in `apply` params), `src/schemas/curation/culling_profile.py`,
  `src/services/library/culling_profile.py`, `src/domain/library_operations.py` (`_annotate` words for reasons),
  `docs-site/docs/guides/library-curate.mdx`,
  `developer-guide/library-curate-dev.mdx`.
- Tests: `rank` with the new tiers (a no-face member does not lose to a closed-eyes one; a weight of 0 turns a tier
  off; the order is fixed); `blur_cause` on synthetic grids for each cause and for "face sharp, background soft"
  (no cause); culling suggestions with eyes and cause; a set mark is never overwritten; apply params carry reasons.
- The coordinator states Q0's and Q3's results in the brief. On a fail, CQ8 builds no eyes reason and no profile
  switch, and CQ9 builds no `eyes` filter: there is no flag and no dormant code.

**CQ9 `v8-cq-filters-memories`** (Sonnet, effort medium; wave 2)
- Files: `src/schemas/curation/library_organise.py` (`LibraryFilter`), `src/domain/library_filter.py`,
  `src/db/queries/library_filter/{expressions.py,__init__.py}`, `src/services/library/query.py` (`spec_of`),
  `src/services/library/timeline.py` (`filter_of`), `frontend/src/lib/library/libraryUrl.ts`, the filter UI chips
  [U: where `quality` is rendered], `src/domain/memory_scoring.py`, `src/services/library/memories/shots.py`,
  `src/services/library/memories/profile.py`, `docs-site/docs/guides/library-memories.mdx`,
  `docs-site/docs/guides/library-browse-and-tidy.mdx`.
- Tests: the filter SQL (open, closed, smiling, faces off); plan tests as `op_app` on the partial indexes (pending
  wave); memory quality with the smile term (the weight 0 default is a **guard**: unchanged scores).

**CQ10 `v8-cq-raw-pairs`** (Sonnet, effort medium; wave 2)
- Files: `src/domain/raw_pairs.py` (new), `src/domain/stack_words.py`, `src/schemas/curation/library_curate.py`
  (`StackReason`), `src/services/library/stack_chain.py` (`after_image_run`, new `after_time_change`),
  `src/db/repos/library_raw_pairs.py` (new), `src/services/library/raw_pairs.py` (new),
  `docs-site/docs/guides/library-curate.mdx` (stacks section).
- Tests: section 7.

**CQ11 `v8-cq-box-exposure-kernel`** (Sonnet, effort high; wave 2; **the wave's only kernel writer, after K2 merged**)
- Files: `engine/crates/frame_engine/kernels/signals.cu`, `engine/crates/frame_engine_cubins` (regenerated),
  `engine/kernels/frame_cubins.toml`, `engine/crates/frame_engine/src/kernels.rs`, `branches/detect.rs`,
  `photo/photo_pixels.rs`, `contracts/json/frame_engine_v1.json`, `src/domain/frame_engine_wire.py`.
- Build once in the lane: `cargo xtask kernels frame-cubins`, then `check --rebuild` (byte for byte).
- Tests: the host emulation counts exactly (red first); the contract name; device exactness owed to the wave.

**CQ12 `v8-cq-camera-clock`** (Sonnet, effort high; wave 3)
- Files: `src/domain/camera_clock.py` (new), `src/domain/fold_photo.py`, `src/db/repos/photo_state.py`,
  `src/db/repos/camera_clocks.py` (new), `src/services/library/camera_clocks.py` (new), the job kind and task route,
  a `src/tasks/` module for the job [U: the module per job family], `src/routers/curation/library_cameras.py` (new),
  `src/schemas/curation/library_cameras.py` (new), `src/services/library/operations.py` (undo branch),
  `src/domain/library_operations.py` (kind and sentence), frontend `CameraClocksPanel.svelte` and the metadata page,
  `docs-site/docs/guides/library-settings.mdx` or the metadata guide [U].
- Tests: section 8.

**CQ13 `v8-cq-focus-ui`** (Sonnet, effort medium; wave 3)
- Files: the focus route (in `src/routers/curation/library_photos.py` beside the detail, or a new module),
  `src/services/library/focus.py` (new), the `CompareMember.facts` additions (eyes, smile, cause),
  `FocusOverlay.svelte`, `PhotoViewer.svelte` (overlay toggle, the eyes and smile chips in the info panel from
  served facts), `CompareView.svelte` (facts), `keymapFallback.ts` and `_keymap_models.py` (`library.viewer_focus_overlay`
  and `library.undo_last`, which calls CQ6's `undoLast`), `iconRegistry.ts`.
- Tests: route (404 `grid_absent`, faces off hides face regions, bounds); vitest for the overlay transform;
  browser check in the wave.

**CQ14 `v8-cq-box-quality`** (Sonnet, effort medium; wave 3)
- Files: section 11's write, filter and words files; `docs-site/docs/guides/projects.mdx`,
  `docs-site/docs/guides/multi-box-regions.mdx`.
- Tests: section 11.

**CQ15 `v8-cq-workspace-faces`** (Sonnet, effort high; wave 3; after the owner's answer to question 3)
- Files: `src/domain/processing_choice.py` (`face_traits`, `KIND_ALLOWED`), `src/domain/item_filter.py`,
  `src/db/queries/item_filter/{faces.py,registry.py}`, `src/services/curation/review_filters.py`, the workspace
  ingest write of faces [U: the workspace answer path in `ingest_gpu_decode.py`], the faces purge's project list
  (`erasure_purges.projects_with_faces`), `docs-site/docs/guides/projects.mdx`.
- Tests: section 3.6; faces off in a workspace stores nothing; purge covers workspace faces; no `face_embed` branch
  in any workspace plan.

## 15. Test wave, owed rows and benchmarks (coordinator)

GPU rows run in the wave on **GPU 0 or GPU 1 (never GPU 2)**, under the shared host lock, with `docker compose -p
<test-name>`, public data only. Timed rows run only in a quiet window.

| Row | When | What | Bar |
|---|---|---|---|
| Q0 | before wave 1 merges, CPU | section 3.1 | registered there |
| QD0 | wave 1, CPU (grid on the CPU reference `host_sums`) | section 6 | registered there |
| A-R3, A-R4, Q3 | wave 1 sweep, GPU 0 or 1 | section 3.3 | there |
| Grid invariant | wave 1 sweep | cell sums against `quality_sums` on 200 `coco_va_200` photos | exact, or the documented edge rule |
| Box exposure exactness | wave 2 sweep | `exposure_rects` device against host on COCO boxes | exact |
| Speed: expressions | quiet window, ABAB | plan `full` with and without `expressions` on COCO 2,000 and the 200-photo set P slice; card time per judged face at batch 1, 8, 32 | the stage adds at most **3 %** of plan `full`'s card time per photo (about 0.75 ms on today's 24.8 ms [E, 00_plan §3]) and photos/s not below `full` minus the A-against-A spread minus 3 % [P]. A miss means one optimisation lane (graphs, batch), then report |
| Speed: grid | same window | `signals` with and without the grid | at most 0.1 ms card time per photo [P]; a miss opens the `lap_grid` kernel card |
| Speed: export tags | wave 2 sweep (no GPU) | zip of 1,000 COCO photos, `embed_tags` on and off | photos/s with tags at least half of without [P]; reported |
| Speed: camera clock apply | wave 3 sweep | 100,000-photo synthetic library on the test stack, one body | the apply job finishes in at most 5 minutes [P]; reported per 1,000 photos |
| Plan tests | every wave's DB tier | every new query, as `op_app` (`tests/db/_app_plan.py`) | named index used, no sequential scan of a large table, no JIT |
| Immich | the comparison run of plan 10 §5.4 | `default` cell re-measured (now with `expressions` and the grid); the `stage-matched` cell (`like_immich`) unchanged by this plan | `stage-matched` not slower than before; `default` reported with the stage cost from `scripts/bench/stage_cost.py` (new cell "full minus expressions") |
| UI | every wave with frontend | viewer, compare, overlay, history, camera clocks, filters: full-page screenshots desktop and 430 px, viewed | buttons work, served words, Lucide icons, no emoji |

`docs/market/11-photo-library-apps-comparison.md` rows I4 ("closed eyes and smiles not built"), B9, O2 and O3 are
updated from the wave's evidence, not before.

## 16. Owner questions (each with a recommendation)

1. **If the eyes step fails** (Q0 or Q3 below the bar), what ships? *Recommended:* the eyes score is stored and used
   only by the best-pick tier; the "Eyes closed" culling reason and the eyes filter are not built; the bar is not
   moved; smile ships in full. The alternative (ship the reason labelled "may be wrong") contradicts the
   registered-bar rule.
2. **Favourite and reject in exported copies.** XMP has no favourite field; `xmp:Rating` defines -1 as rejected.
   *Recommended:* favourite writes Rating 5, reject writes Rating -1, a pick writes nothing, so Lightroom, digiKam,
   Capture One and Immich all see them. No star ratings enter the app (your decision stands).
3. **Face filters in projects** need faces in a workspace, which is off-limits today. *Recommended:* an opt-in
   workspace stage `face_traits` (face boxes plus eyes and smile, no identity vector, no people), off by default,
   under `OP_FACES_ENABLED` and the faces purge (section 3.6).
4. **A second eye-state set.** HUST-LEBW is on request from its authors and was never obtained. *Recommended:* you
   send the request (agents cannot); if it arrives before Q3 runs, the same bar applies to it. Without it, Q0 plus
   Q3 decide.

## 17. Sources

Repository (read at `8584f17d16`): every file named above; `docs/research/photo_quality_eval.md` (R5, R5b);
[plate_reading_plan.md](../plate_reading_plan.md) §5.2; [08_raw_and_formats_plan.md](08_raw_and_formats_plan.md) §4.9;
[10_selectable_pipeline_plan.md](10_selectable_pipeline_plan.md) §3, §4, §5.3, §5.4;
[11_build_test_once_plan.md](11_build_test_once_plan.md) §2.1; [12_native_fusion_plan.md](12_native_fusion_plan.md)
§7 (K2); [13_video_stage_choice_plan.md](13_video_stage_choice_plan.md); [14_tracker_reid_plan.md](14_tracker_reid_plan.md);
[docs/market/11-photo-library-apps-comparison.md](../../market/11-photo-library-apps-comparison.md);
[sharpness_thresholds.md](../../research/sharpness_thresholds.md); the Immich study of 26 Nov 2026 (private, not
quoted); the competitor and market research of December 2026 (private, another repository; only public vendor pages
are cited below).

Models, licences and conversion (read 12 Dec 2026):
- MediaPipe Face Landmarker guide (models, input sizes, 52 blendshapes, the left and right note):
  https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker
- Model card and licence (Apache-2.0 per the bundled Google model-card PDFs; out-of-scope uses):
  https://huggingface.co/litert-community/MediaPipe-FaceLandmarker
- Blendshape V2 ONNX conversion (input `input_points` [1, 146, 2], output [52]):
  https://github.com/PINTO0309/PINTO_model_zoo/tree/main/390_BlendshapeV2
- tf2onnx conversion of all three Face Landmarker graphs (opset 17, measured TFLite differences, member hashes):
  https://huggingface.co/thedemons/mirayu-models
- MediaPipe graph sources (the crop rule and the 146-point subset, read by CQ2 at a pinned tag):
  https://github.com/google-ai-edge/mediapipe/tree/master/mediapipe/tasks/cc/vision/face_landmarker
- tf2onnx: https://github.com/onnx/tensorflow-onnx ; LiteRT: https://ai.google.dev/edge/litert
- Candidates and their licences surveyed in R5b (OCEC, open-closed-eye-0001, dima806, RT-BENE, HUST-LEBW): the R5b
  table in `docs/research/photo_quality_eval.md`.

Metadata standards and tools:
- IPTC Photo Metadata 2025.1 (`dc:subject`, `dc:description`, `Iptc4xmpExt:PersonInImage`, image regions):
  https://www.iptc.org/std/photometadata/specification/IPTC-PhotoMetadata-2025.1.html
- XMP `xmp:Rating` (-1 rejected, 0 unrated, 1 to 5): https://github.com/adobe/xmp-docs/blob/master/XMPNamespaces/xmp.md
- XMP `exif` namespace (GPS coordinates): https://github.com/adobe/xmp-docs/blob/master/XMPNamespaces/exif.md
- ExifTool MWG tags (regions, composite Keywords, Description, Rating; IPTC only where present):
  https://exiftool.org/TagNames/MWG.html
- ExifTool metadata sidecar files (`-o`, `-tagsfromfile`): https://exiftool.org/metafiles.html
- darktable sidecar naming: https://docs.darktable.org/usermanual/5.6/en/overview/sidecar-files/sidecar/

Viewer:
- OpenSeadragon legacy image pyramid tile source: https://openseadragon.github.io/examples/tilesource-legacy/ ;
  licence (BSD-3-Clause, checked by CQ5 at the pinned npm version): https://openseadragon.github.io/license/

Cull tools (public vendor pages, for the gaps of section 12):
- Narrative Select (Close-ups, Scenes, Survey): https://narrative.so/select
- Capture One culling (Face Focus at 100%): https://support.captureone.com/hc/en-us/articles/7185822431645-Culling-images
- darktable culling mode (synchronised zoom and pan): https://docs.darktable.org/usermanual/5.6/en/lighttable/lighttable-modes/culling/
- Lightroom Classic assisted culling: https://helpx.adobe.com/lightroom-classic/help/assisted-culling.html
- Lightroom Classic metadata actions (Edit Capture Time): https://helpx.adobe.com/be_en/lightroom-classic/desktop/organize-photos-in-lightroom-classic/metadata-basics-actions.html
- Photo Mechanic preferences (RAW+JPEG as one thumbnail): http://wiki.camerabits.com/en/index.php/Preferences
- FastRawViewer (focus peaking, compare): https://www.fastrawviewer.com/
- Sift (eye zoom, 2 to 4 synced compare): https://github.com/kinyokun/sift
