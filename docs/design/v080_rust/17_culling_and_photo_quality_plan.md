# Plan 17: culling and photo quality for 0.8.0

Status: **open. Built: all of it except CQ15, merged. Open: CQ15, planned in plan 23 (F7).** Written 12 Dec 2026 on `lane/v8-plan17` (base `int/v080` at
`8584f17d16`) from the owner's decision of 12 Dec 2026, the research runs R5 and R5b, and a read of the code at that
base. **Fix pass, 12 Dec 2026:** every BLOCKING and SHOULD-FIX item of the independent review
(`.claude/work/reviews/plan17_review_2026-12-12.md`, private) and the coordinator's and owner's decisions of the same
day are applied; section 18 maps each item to its change. Plan 15
(`docs/design/v080_rust/15_plates_vehicles_privacy_plan.md`, merged on `int/v080` after this branch's base) and plan 14
([14_tracker_reid_plan.md](14_tracker_reid_plan.md)) were read for the cross-plan order. A fresh implementation agent
runs it from this file plus the files it names. Paths are relative to the repository root; find code by symbol,
because line numbers drift.

Marks: **[E]** read in the code or measured (source given), **[P]** this plan's design or arithmetic, **[U]** unknown
until a lane reads it or a wave measures it. Codes are local to this file: features A to I, steps Q0, Q3, QB and
QD0, lanes CQ1 to CQ15. Plan 15's lanes are PV0 to PV14, plan 14's are TK*, plan 12's are K2 and F5.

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

**Coordinator and owner decisions, 12 Dec 2026 (fix pass, binding):**

- **Scope is frozen.** No new features. The extras of section 12 are in no lane: each is **after 0.8.0, filed as a
  GitHub issue**. A fix that makes an in-scope feature work correctly is in scope.
- **Migration numbers are reserved:** plan 14's TK11a has `0080` (`0080_video_track_vectors`, coding now), plan 15's
  PV0 has `0081` and `0082`, plan 17 has `0083` and up (section 13). The coordinator relinks `down_revision` at merge
  time when the merge order differs.
- **Datasets:** only openly downloadable sets, never one that needs an emailed request. HUST-LEBW and mEBAL are out.
  Chinese sets are fine (CEW stays). The blink burst check uses Eyeblink8 (step QB, section 3.3).
- **Measurement integrity:** Q0 is a re-fit on the same CEW data (R5c); Q3 is a pipeline-equivalence check with a
  face-size sweep and a crop-parity row; QD0 scores the whole reject rule; the smile weights default to 0 until
  measured on bursts; no bar is ever widened.
- **Privacy follows plan 15** (section 3.7, section 9): copies that leave the app follow plan 15's burned copies and
  its `exports` faces action; faces off means no blink or smile is computed, served or written.
- **The converter reads the `.tflite` flatbuffer directly** (section 3.2); no TensorFlow, no tf2onnx, no protobuf pin
  enters any requirements file.

## 1. Summary: what exists today, what is new

| Feature | What exists today [E] | What this plan adds [P] |
|---|---|---|
| A. Eyes closed and smile, per face | `faces.eyes_open` boolean (`src/db/models/items.py`, `Face.eyes_open`) is always written `None` (`src/services/curation/ingest_library.py` `_face_rows`). R5 and R5b closed lanes Q2a and Q2b (`docs/research/photo_quality_eval.md` decision lines 3 and 5). `TIERS` in `src/domain/stack_pick.py` says "Closed eyes and smiles are not here". The only landmarks anywhere are SCRFD's 5 points (`export/weights/scrfd.py`, output `face_landmarks`) | Step Q0: a registered re-fit of the operating point on CEW (R5c). The MediaPipe Face Landmarker (FaceMesh V2 plus Blendshape V2, Apache-2.0) converted from the upstream bundle and run natively as an engine branch `expressions` on face crops warped by the existing `warp_faces` kernel. Scores stored on `faces`, per-photo counts in a new table `photo_face_traits`. An "Eyes closed" culling reason, `eyes_open` and `smiles` tiers in the best pick, a library filter, smile in memory scoring (weight 0 until measured), face filters in projects |
| B. Jump to the face | `PhotoViewer.svelte` zooms 1 to 4 times the fit size and has no pan (`MIN`, `MAX`, `STEP`, `zoomBy`). Its "100%" menu item means fit to screen. The preview is at most 1,600 px (`PREVIEW_SIDE` in `src/routers/curation/library_photos.py`). Whole-frame cuts of 1,280, 2,560, 4,096 and 8,192 px exist for the editor (`GET /curation/projects/{project}/images/{image_id}/file?max_dim=`, `EditorCanvas.svelte` `LEVELS = [1280, 2560, 4096, 8192]`; the route takes any `max_dim` from 128 to 8,192 and stores one derived file per distinct value) | `PhotoDetail.focus` (served targets: faces by sharpness, then the main detection box) and `PhotoDetail.levels` (a picture pyramid on the editor's four existing levels, so no new derived files). A deep-zoom viewer that zooms to true 1:1 on the target with one key, and the next key moves to the next target |
| C. Compare 2 to 4 photos | `NearDupGroupModal.svelte` shows a group side by side with a keep radio, but zoom is not synced. `DuplicatesView.svelte` lists groups, and stacks have `StackScreen.svelte` | `CompareView.svelte` with 2 to 4 panes, synced zoom and pan, and a subject-synced mode, opened from a stack, a near-duplicate group or a selection. It is fed by one compare route that serves each member's facts |
| D. Why blurry | One blur reason, "Blurry: it is less sharp than your culling limit allows" (`_SENTENCES` in `src/domain/culling.py`). Whole-picture sharpness comes from `quality_sums` and per-face sharpness from `face_blur_sums` (`src/domain/quality_signals.py`). `lap_sums` in `engine/crates/frame_engine/kernels/prep.cu` already sums any list of rectangles (sum and sum of squares per rectangle; pixel counts are computed on the host) | A coarse sharpness grid (32 columns on the long side of the 1,024 px signals picture), computed by the `signals` branch through `lap_sums` and stored in a new table `photo_focus_grids`. It needs no new kernel. A served blur cause ("faces soft, background sharp", "soft everywhere", "subject soft"), a focus overlay rendered by the frontend from served cell values, and step QD0 |
| E. RAW+JPEG as one photo | A RAW with a still of the same stem in the same folder is already a member file of the still's photo (`is_member_raw`, `src/services/library/metadata/bundles.py`; plan 08 §4.9). Stack reasons are `near_copy` and `edited_copy` (`src/domain/stack_words.py`, `STACK_REASONS` in `src/db/models/near_dup.py`) | A stack reason `raw_pair` for the pairs the bundle rule cannot see: two card slots, two folders, renamed files. Matched by camera body and capture time, confirmed by aspect or vector, with the still as the cover |
| F. Per-camera clock offset | A per-photo time edit exists (`src/services/library/metadata/edits.py` `TimeChange`, operation `capture_edit`, folded in `src/domain/fold_photo.py`). `photo_capture.camera_serial`, `camera_make` and `camera_model` are stored. A selection's capture time can be shifted by minutes (`src/services/library/metadata/batch_edit.py`, job `library_metadata_edit` above `INLINE_MAX = 200`). No invalidation of events, memories or stacks follows a time edit [E: `forget_ledger` in `src/db/repos/analysers.py` is called only by the plate pass and the video reopen] | A `camera_clocks` table (offset per body, optionally per time range) applied in the fold under per-photo human edits. An apply job re-folds, re-opens the events ledger and re-runs the time-based stack passes and memories. A "clock from a reference pair" helper. Undoable |
| G. Tags into exported copies | The library zip writes no tag into a copy, only optional `.xmp` sidecars (`src/services/library/zip_job.py` `_sidecars`, `_add_sidecar`). Copies are only rewritten for place (`PhotoPathClient.location_copy`; front operation `Call::new("location_copy")` in `engine/crates/op_api/src/photo_path/sidecar.rs`, rewrite in `op_media/src/sidecar/location.rs` `rewrite_copy`). Favourites are not written (`src/domain/sidecar_tags.py` docstring). There is no IPTC writing and no `PersonInImage` anywhere | Exported copies carry keywords, title, caption, the rating (favourite and reject), the effective capture time, an export template (creator, rights, credit), GPS only under the export's location choice, and people names and face regions only when plan 15's `exports` faces action is `show`. When a plan 15 redaction applies, the copy is made from the burned copy. Written by ExifTool in the Rust front into a new file. The original is never opened for writing. RAW originals get an XMP sidecar |
| H. A visible undo list | `GET /library/operations` and `POST /library/operations/{op_id}/undo` exist (`src/routers/curation/library_organise.py`). The frontend calls only undo, from toasts (`frontend/src/lib/api_library.ts`) | A History panel in the library and the culling screen: newest first, served sentences, an Undo button on any row, a kind filter, operation detail with its photos, and `ctrl+z` |
| I. Box quality in projects | `detections.blur_lap_var`, `blur_lap_ratio` and `blur_full_var` per detection, with the filter `min_blur_ratio` (`src/domain/item_filter.py`, `src/db/queries/item_filter/core.py`). There is no exposure per box, and `region_boxes` has no quality columns | Dark and bright shares per box from a new per-rectangle kernel (the only kernel change in this plan). Absolute sharpness and exposure filters in the shared filter, review and the training export. The same measures for region boxes |

## 2. Standards this plan applies, and how each is checked

| Rule | Applied here | Check |
|---|---|---|
| Lock rule: a person's decision is never overwritten | Culling stays a suggestion (`cull_act` skips a set mark). A per-photo time claim beats a camera clock. A person's stack top and unstack beat `raw_pair`. A machine never writes a box state | Red-first tests per lane (cards) |
| Suggestions never auto-applied | Eyes closed and blur cause are reasons on a suggestion. `POST /library/culling/apply` still needs the person's `accept` | Service tests: no claim is written without apply |
| Fail closed | An unknown camera key, an overlapping clock range, an ambiguous RAW pair, a faces-off library, an unjudged face or an absent grid are each refused or treated as unknown, never guessed | Refusal tests per card |
| No dead code, no shims | `faces.eyes_open` is dropped and replaced by scores in the same change, with every reader switched. `location_copy` is replaced by `export_copy`, not kept beside it. `TIERS` changes once. A pure module or constant lands with its first production caller (vulture scans `src scripts export docker`, not tests): `face_expressions.py` starts in CQ1 with `EYES_CLOSED_CUT` only (the video readers use it), the rest and `focus_grid.py` land in CQ7. Each migration lands with the lane that uses it (section 13), so no schema is dormant | `rg eyes_open src tests --glob '!src/db/migrations/schema_0010/**' --glob '!src/db/migrations/schema_0083/**'` is empty after CQ1. `scripts/codegen/check_vulture.py` |
| Class identity by name | Blendshape outputs are read by name from `model.json` (`eyeBlinkLeft`, `eyeBlinkRight`, `mouthSmileLeft`, `mouthSmileRight`), never by index. Box filters keep class names | Converter structure test. Engine host test with the names reordered |
| Privacy closure (plan 15 is the rule) | With faces off (`faces_on`, `src/services/library/people/face_switch.py`, ceiling `OP_FACES_ENABLED`) no expression is computed, written or served; what was stored before stays unserved until Purge faces removes it (plan 15 §4.2). The faces purge and a photo's erase remove the new columns and both new tables. A face whose in-app action is not `show` is no focus target and no overlay region. Exported copies follow plan 15 §4.10: names and face regions only under the `exports` faces action `show`, the burned copy when a redaction applies, and share zips get no tags | Canary tests per reader in CQ7, CQ8, CQ9, CQ13 and CQ4; the erasure catalogue test |
| Database: integer keys inside, public ids outside; SQL in repositories; no query per row; cursor paging; an index and a query-plan test as `op_app` for every new query; one session per request | Each new read has a named index and a plan test written with `tests/db/_app_plan.py` (pattern `tests/db/test_media_trash_plans.py`); the list is in section 15. New tables are registered in `src/db/table_use.py`, `tests/db/_storage_plan.py`, `tests/db/test_schema_matches_plan.py`, `tests/curation/cross_project_leak/_pg_rows.py` and the erasure `CATALOGUE`; new routes in `tests/curation/cross_project_leak/_route_bodies.py` | Wave DB tier; the schema and leak-sweep tests |
| Migrations: one head, RLS, safe on a live table | Revisions `0083` to `0086`, each with the lane that uses it (section 13). The 0079 pattern: `SET LOCAL lock_timeout`, idempotent steps (`ADD COLUMN IF NOT EXISTS`, `DROP COLUMN IF EXISTS`), a downgrade that mirrors each step; indexes on filled tables through `src/db/migrations/concurrent.py` (`CREATE INDEX CONCURRENTLY`). RLS on new tables as `schema_0010/security.py`; new statements use only leakproof operators so `scripts/codegen/check_rls_leakproof.py` passes with no new entry in its baseline (baselines only shrink). Every project query inside `project_tx` | `tests/db/test_migrations.py`, offline statement tests |
| File size (`scripts/codegen/check_file_size.py`: warn at 700, hard cap 1000 for app code) | Files at or near the cap are split by concern before anything is added: `src/schemas/curation/library_organise.py` (989), `src/domain/frame_engine_wire.py` (967), `src/services/engine_inference.py` (936), `engine/crates/frame_engine/src/kernels.rs` (930), `engine/crates/frame_engine/src/wire/plan.rs` (836). Over the warning and edited here: `PhotoViewer.svelte` (765), `src/services/curation/ingest_gpu_decode.py` (752), `src/db/table_use.py` (748) and `models/{families,device}.rs` (793, 710). A card that adds code to a file above the cap's reach names the split; a registry (`table_use.py`) gains one entry per table and stays whole (a warning never fails) | The file-size hook on touched files |
| API: thin handlers, long work to jobs, bounds, contract from code | Camera clock apply, raw-pair passes and expression backfill are jobs. Compare takes at most 4 ids, and the grid is at most 32 x 32 | Route tests, `make contracts-check` |
| Frontend: Svelte 5, `$lib` aliases, Lucide icons, no emoji, served words | Every sentence comes from the server (reasons, tiers, causes, operation labels, camera names). The frontend holds only wire-enum wording, as `stackLabels.ts` does | `npm run check`, `npm run build`, vitest. Opened in a browser in the wave |
| Docs before hand-rolling | OpenSeadragon for deep zoom and sync, ExifTool with MWG for tag writing, MediaPipe's own graph sources for the crop and the landmark subset, the TFLite flatbuffer schema through LiteRT's own generated reader for the conversion | Cited in section 17 and in every commit body |
| Measurement integrity | Every bar is registered in this file before scoring; a re-analysis is called one (Q0, R5c); a check of the product path is called a pipeline-equivalence check (Q3), not a confirmation of the cut; a fix lane after a miss is constrained (section 3.3); a ranking default with no burst measurement is 0 (smile) | Section 3.1, 3.3, 6; corner-cut item 7 |

## 3. A. Eyes closed and smile

### 3.1 Step Q0: a re-fit of the operating point (R5c), registered here before any scoring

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

**What Q0 is, stated plainly.** Q0 is a **re-fit on the same CEW data**, written up as R5c. The bar was missed once on
these data (R5b: 7 of 10 half-directions); this is the **second look**. The one free parameter, the fitted precision
of 0.95, was chosen after the R5b shortfall of at most 0.022 was seen. A pass is written "passes the R5 bar after a
re-fit", never "passes the registered bar". The 10 half-directions come from 5 splits of the same faces, so they are
not independent; requiring all 10 is the strict side. Q0 alone therefore cannot carry the eyes decision: it rests on
Q0, Q3 (a pipeline-equivalence check of the product path, section 3.3) and QB (a second, openly downloadable set with
blink bursts, section 3.3) together.

**If Q0 fails** (any direction misses): no second threshold is tried, and the bar is not moved. The plan then takes
the fail branch of owner question 1: the "Eyes closed" culling reason and the eyes filter are not built. The scores
are still computed and stored with faces on, and they are used only by the `eyes_open` tier of the stack best pick.
There an error at most changes which near-copy is on top, and the person sees it and can change it. Smile ships
either way, with its ranking weights at 0 (section 3.5).

**Where it runs.** A coordinator step on the CPU, **finished before CQ1 starts** (CQ1 writes `EYES_CLOSED_CUT`), a
few minutes on archived scores. Results go into `docs/research/photo_quality_eval.md` as a new section "R5c": the
registration above copied word for word, the sentence "a re-fit on the same data; second look", then numbers only.
`EYES_CLOSED_CUT` enters `src/domain/face_expressions.py` in CQ1 (its first callers are the video readers) and
`SMILE_CUT` in CQ7, each together with its first production caller.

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

**Licence evidence (read 12 Dec 2026, from Google's own storage, not a re-host).** Both model cards say
"LICENSED UNDER Apache License, Version 2.0": `https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf`
(3,476,420 bytes, sha256 `c6add060f4ebfb37b2690136b6c711c7e5fcb7038baa2649ae3338b83979565a`, dated September 15,
2022) and `https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Blendshape%20V2.pdf` (2,324,099 bytes, sha256
`c8e9cf60a39998f4b341740623917590e050d1c97004e2de4568d84e026445ae`). The bundle is
`https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task`
(3,758,596 bytes, last modified 3 May 2023; the `latest` path serves the same object, same MD5). CQ3 records the two
card URLs, their sha256, the licence line and the bundle's sha256 (computed by the converter on first download and
pinned) in `ATTRIBUTION.md`. Google's guide page states no licence and links to the litert-community card, which cites
the same PDFs.

The cards' out-of-scope and limits: "not intended for human life-critical decisions"; blendshapes "do not provide
facial recognition or identification and do not store any unique face representation"; faces "looking away from the
camera (more than 80°)", "only partially visible (less than 50% of the face)" or too small to rescale to 256 x 256 are
outside the model's range. We use only expression scores, never an identity; the face identity stays ArcFace's job,
under the same privacy switch. CQ7 copies these limits into the people guide (`docs-site/docs/guides/library-people.mdx`).

**Conversion (lane CQ3, Opus).** The 00_plan §6.6 converter pattern ("no framework in serving, small export
dependency"), one new file pair `export/weights/face_landmarker.py` and `export/weights/face_landmarker_numpy.py`.
**The route is the `.tflite` flatbuffer read directly; there is no ONNX step.** Chosen because tf2onnx cannot run in
the export image: the image is Python 3.13 (`Dockerfile`, `FROM python:3.13-slim-trixie`), tf2onnx 1.17.0 is tested on
Python 3.10 to 3.12 with TensorFlow 2.13 to 2.15, TensorFlow needs protobuf 3 or 4 against our `protobuf==6.33.6`
(`requirements.txt`), and opset 17 is one tf2onnx says it does not test.

1. Read the **upstream** bundle above, never a mirror. Pin its sha256 in the converter and record it in
   `ATTRIBUTION.md`. A public mirror lists sha256 `64184e22...` for the bundle and the hashes of its three `.tflite`
   members; the converter compares its own hashes with those as a sanity check and fails closed on a mismatch, naming
   both values.
2. Unzip `face_landmarks_detector.tflite` and `face_blendshapes.tflite`. BlazeFace is not used, because SCRFD finds
   our faces.
3. Parse each with LiteRT's generated reader of the TFLite schema, `ai_edge_litert.schema_py_generated` (object API:
   `ModelT`, `SubGraphT`, `OperatorT`, `BuiltinOperator`, `BufferT`; the schema is TensorFlow's
   `tensorflow/compiler/mlir/lite/schema/schema.fbs`, file identifier `TFL3`). The graph (operators, their builtin
   options, tensor shapes and wiring) comes from the subgraph; the weights come from the buffers, float16 buffers read
   as `numpy.float16` and widened to FP32 (the `DEQUANTIZE` ops of a float16 model are folded away). Write
   `model.safetensors` and `model.json` with `write_model` (`export/weights/common.py`). No hand-written flatbuffer
   parser and no generated schema code is committed.
4. `model.json` for the blendshape model carries the 52 output names in model order, read from the model's own
   metadata (the R5 dry run read them from the output). The engine reads scores by name.
5. Verify (`verify_model`, rtol 1e-4, at least one module, two images): the NumPy forward against the **LiteRT
   interpreter** (`ai_edge_litert.interpreter.Interpreter`, the upstream runtime). The inputs are public crops from
   `export/weights/public_images.py` plus 16 CEW crops held locally (never committed).
6. **Dependencies.** One new pin, `ai-edge-litert==2.4.1` (classifier "Apache Software License"; cp312 and cp313
   manylinux x86-64 wheels), in `requirements-export.txt` (the export image) and `requirements-test.txt` (the offline
   structure test). Its requirements are `flatbuffers` (pinned exact beside it at the version the coordinator resolves;
   `flatbuffers 25.12.19` is in the main `.venv` today as a dependency of ONNX Runtime), `numpy`, `ml_dtypes`, `tqdm`,
   `typing-extensions`, `backports.strenum` and an unconstrained `protobuf`, which the existing `protobuf==6.33.6`
   satisfies, so **no protobuf pin changes and no TensorFlow enters any file**. The coordinator installs the pins into
   the main checkout's `.venv` before CQ3 starts (lanes never install), records the resolved set in the CQ3 brief, and
   the export image's resolution is proven in the wave's image build. The tools run only in the export image; nothing
   enters a serving image.

No ONNX file is produced. A TensorRT executor for these two models (plan 09) would need its own export and is not in
this plan.

**Native branch (lane CQ2, Opus).** The design follows how `faces` and `face_embed` already work [E, report of the
engine read]:

- **Branch.** A new branch `expressions` in `BUILT` (`engine/crates/frame_engine/src/branches/mod.rs`, ten today),
  with `NEEDS` `("expressions", "faces")` in ingest mode (`photo/late.rs`), a `Runs` flag (`photo/mod.rs`), stage
  clock entries (`photo/clock.rs` `ALL`, `STAGE_BRANCH`, 28 entries today, and its Python twin
  `scripts/codegen/frame_engine_contract.py`, which pins them), `scripts/bench/stage_cost.py` and the wire contract
  test (`wire/contract.rs`). The engine stub (`src/stub.rs`) answers the new outputs.
- **Python side of the plan.** `src/domain/processing_plan.py`: `expressions` joins `BRANCHES`, `FACE_BRANCHES`
  (today `{'faces', 'face_embed'}`; the set that removes branches when faces are off) and `ALLOWED['library_ingest']`
  only (never `analyze` or `analyze_batch`). This module is mirrored into the frame-engine image, so it imports no
  settings.
- **Plan.** A new `ExpressionSpec` in `wire/plan.rs` with the fields `landmarker`, `blendshapes`, `batch`,
  `min_side_px` (64, R5's smallest face) and an optional `given` list of stored faces (pixel box plus the 10 SCRFD
  landmark floats). With `given`, the branch runs without the `faces` branch. That is backfill mode: no SCRFD
  re-run, so the face rows keep their keys. A given face with no SCRFD landmarks (a person-drawn face) is not judged.
  The Python mirrors are `src/domain/processing_plan.py` (`Branch`, `BRANCHES`) and `src/domain/frame_engine_wire.py`
  (its dtype table and branch tuple). `wire/plan.rs` (836 lines) takes `ExpressionSpec` in a new module
  `wire/plan_faces.rs` if the addition would pass 1,000 lines; `frame_engine_wire.py` (967 lines) is split first
  (section 14.2, CQ2).
- **Crop.** A **new** function `landmark_crop` in `branches/faces/align.rs`, beside the existing
  `warp_params(landmarks: &[f32; 10]) -> Result<FaceWarp, String>` (the ArcFace similarity estimate, unchanged),
  computes MediaPipe's landmark crop from the SCRFD box and eye points. The rotation, scale and square rule are read from MediaPipe's own graph sources at a pinned tag:
  `mediapipe/tasks/cc/vision/face_landmarker/face_landmarker_graph.cc` and `face_landmarks_detector_graph.cc`, the
  detection-to-rect and rect-transformation steps [U: the lane cites the lines]. The existing `warp_faces` kernel
  (`kernels/faces_warp.cu`) takes any inverse matrix and output side, so the 256 x 256 crop needs **no kernel
  change**. The uint8 CHW slot feeds the landmarker's first layer, with the 1/255 scale folded in.
- **Forwards.** Two new architectures in `faces_rs`: `facemesh_v2` and `blendshape_v2` (`faces_rs/src/manifest.rs`
  `ARCHITECTURES`, `models/families.rs` `of_architecture` to `Faces`, a `Network` variant each in `models/faces.rs`,
  constructors in `models/device.rs` `CudaSessions::faces`, graphs in `faces_rs/src/facemesh/` and
  `faces_rs/src/blendshape/` with `lower`, weights and an f64 host reference). CUDA graphs are captured per batch
  size, as the face networks do. **First step of the lane:** dump every op of both `.tflite` graphs (from the
  flatbuffer, as CQ3 reads it) and map each to an existing `gpu_nn` block (conv, depthwise conv, PReLU, add, linear,
  layer norm, GELU, reshape). An op with no block **stops the lane** and becomes a card for the wave's kernel writer
  (section 14.1). CQ2 edits nothing under `engine/crates/gpu_nn/src/net/cuda/` or `engine/kernels/`: the graphs are
  built from blocks in `faces_rs` and `gpu_nn/src/net/faces.rs` (graph blocks only).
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

### 3.3 Steps Q3 and QB: the product path, the parity rows and the blink bursts (wave, GPU 0 or GPU 1, untimed)

Every row below is **registered here, before scoring** (12 Dec 2026, this file). The parity bars are added as a new
profile `expressions` in `scripts/bench/parity_gates.json` (new check ids; no existing value is edited). CQ2 adds no
kernel, so `engine/kernels/tolerances.toml` gains no row.

**What Q3 is.** `EYES_CLOSED_CUT` is fitted on the full CEW set (Q0). Q3 scores the same CEW faces through another
detector (SCRFD), our crop and our runtime with the cut frozen. It therefore tests **pipeline equivalence**, not the
cut on new data, and it is named so in R5c. CEW faces are 100 x 100 crops, the smallest faces the product judges, so
Q3 adds a face-size sweep; and because A-R3 feeds captured crops, it cannot catch a crop-rule error, so Q3 adds a
crop-parity row against MediaPipe's own pipeline. The new data is QB.

| Row | Compared | Bar |
|---|---|---|
| A-R3 (rung 3) | native FP32 against the LiteRT FP32 reference, captured uint8 crops | landmarks max abs at most 1e-3 crop px; blendshape scores max abs at most 1e-4; BI-1 (two runs, batch 1 against 8, bit-identical) |
| A-R4 (rung 4) | native FP16 against native FP32 on CEW and `genki4k` faces | `eyes_closed`, `smile` max abs at most 0.01; the decision at each cut identical on at least 0.995 of judged faces |
| A-C1 crop parity | on every CEW image both find: MediaPipe's own Face Landmarker (`mediapipe` 1.3.0, CPU, its own detector and crop) against our path (SCRFD, `landmark_crop`, native FP32 models); the 478 landmarks mapped back into image coordinates | landmark error normalised by the inter-ocular distance: median at most 0.02 and 95th percentile at most 0.05 [P]; the `eyes_closed` decision at the frozen cut identical on at least 0.98 of faces [P] |
| Q3 eyes, pipeline equivalence | each CEW image centred at native size on a 320 x 320 mid-grey canvas, then SCRFD, our crop, the native models and the frozen `EYES_CLOSED_CUT` | SCRFD not-found at most 0.10, counted separately; precision at least 0.90 and recall at least 0.80 over the faces found, on each of the 10 scoring halves of Q0's splits (no fitting; the halves hold fewer faces than Q0's when SCRFD misses some, and the counts are reported) |
| Q3 eyes, face-size sweep | the same path with each CEW face resized to a side of 64, 128 and 256 px, centred on a mid-grey canvas of 320, 320 and 640 px | the Q3 eyes bar at each size, unchanged |
| Q3 smile | the same path on `genki4k`, faces of at least 64 px and yaw at most 0.35 rad (`src/domain/face_geometry.py` `yaw_deg`) | agreement at least 0.85 on each scoring half with the frozen `SMILE_CUT` |
| QB frames (Eyeblink8) | every annotated frame of the 8 Eyeblink8 videos through the product path, sampled at every 3rd frame (10 frames/s, a burst rate); truth: **closed** when both eyes' fully-closed flags are `C`, **open** when the frame is in no blink (blink id `-1`); half-closed blink frames and frames with an eye not visible are left out | precision at least 0.90 and recall at least 0.80 over the pooled frames, with Wilson intervals; per video reported. SCRFD not-found at most 0.10 |
| QB bursts (Eyeblink8) | each annotated blink as a burst: its frames plus 0.5 s before and after, at 10 frames/s; the `eyes_open` tier then `face_sharpness` pick a top frame | the top frame is truly open (blink id `-1`) in at least 0.95 of bursts [P] |

**Eyeblink8** (Drutarovsky and Fogelton, ECCV 2014 workshops): 8 videos of 4 people, 408 blinks in 70,992 annotated
frames at 640 x 480, 30 frames/s; faces about 140 px wide, the typical size of a face in a photo. Downloaded directly
as `eyeblink8.zip` from `https://www.blinkingmatters.com/research`; the page states "All data available here is
under GPL3 license" (read 12 Dec 2026), and the authors' page lists "Eyeblink8 dataset (under GPLv3 licence)". We use
it for measurement only: nothing from it is committed or redistributed, and R5c holds numbers only. The `.tag` format
(19 colon-separated fields from the `#start` line: frame id, blink id, non-frontal flag, left eye fully closed, left
eye not visible, right eye fully closed, right eye not visible, face box, eye corners) is the authors'. Limits, stated
in R5c: 4 people, so the frames and bursts are not independent; it is video, so frames carry motion blur a still may
not. [U: whether the archive holds the frames or the videos; the coordinator decodes a video with the existing ffmpeg
tooling to JPEG frames before scoring, and stops the row if the archive holds neither.] The **MRL Eye Dataset** was
considered as a second check and is **not used**: its page (`http://mrl.cs.vsb.cz/eyedataset.html`, read 12 Dec 2026)
offers a direct download but states no licence, and copies elsewhere carry conflicting labels.

**The eyes decision.** The "Eyes closed" culling reason and the `eyes` filter are built only when Q0, every Q3 eyes
row, A-C1 and QB frames all pass. The `eyes_open` tier keeps its default weight of 1 only when QB bursts passes;
otherwise its default weight is 0 (a person may still turn it on), and the reason and filter follow the rule before.

**A miss and the one fix lane.** The script `scripts/research/photo_quality/product_path.py` (new, CQ3) runs the
engine client with a plan of `faces` plus `expressions`. If A-C1 or a Q3 row misses, **one** fix lane may run, and it
may change only `landmark_crop` (and its unit test) so that the crop equals MediaPipe's graph source at the pinned tag
(`face_landmarker_graph.cc`, `face_landmarks_detector_graph.cc`: the detection-to-rect and rect-transformation steps,
cited by line), proven by A-C1. It may not change a cut, `min_side_px`, the presence threshold, the canvas, the
landmark subset, the reduction or the precision, and it may not look at CEW, `genki4k` or Eyeblink8 scores while
editing. Then **one** re-run of every row; a miss after that takes Q0's fail branch, and no bar moves.

**When.** The rows need CQ2 and CQ3 merged and the engine on a GPU: the wave-1 sweep. CQ7 may start on Q0 alone, but
no user-visible eyes surface (CQ8's reason and profile switch, CQ9's `eyes` filter) is built or merged before the
results are in.

### 3.4 Storage (in migration 0083, lane CQ1)

- `faces`: **drop** `eyes_open`. Add `eyes_closed real NULL` and `smile real NULL`, each with a check of 0 to 1.
  `NULL` means not judged. The scores are stored, not a boolean, so a re-registered cut needs no recompute of the
  model, only of the counts below. Both are fast on a filled table (a nullable column with no default; a dropped
  column is a catalogue change).
- **Counts in their own table, not on `photo_signals`** (review B7: `photo_signals.analyser_id` is NOT NULL and the
  row belongs to the signals writer, `ResultSpec(PhotoSignal, ('photo_key',))` in `src/db/repos/results.py`, so a
  library with faces on and `signals` off would have no row, and a `signals` re-run would overwrite counts).
  `photo_face_traits`: `photo_key bigint PRIMARY KEY REFERENCES photos ON DELETE CASCADE`, `project_id`
  (`project_column()`, forced row security as `schema_0010/security.py`), `analyser_id integer NOT NULL REFERENCES
  analysers` (the expressions analyser), `judged_faces`, `closed_faces`, `smiling_faces smallint NOT NULL` with checks
  (each at least 0, closed and smiling at most judged), `updated_at`. **One writer:** the expressions write of ingest
  and backfill (CQ7), in the same transaction as the face scores; `ResultSpec(PhotoFaceTrait, ('photo_key',))`. A
  row exists exactly when the stage ran on the photo with faces on; a photo with no face gets a row of zeros, so "no
  face" and "not judged" differ. The counts take main faces only: faces whose side is at least `MAIN_FACE_SHARE = 0.5`
  of the photo's largest face and that were judged. A stranger in the background never makes a photo "eyes closed".
  Partial indexes for the filters (created with the table, so not concurrently):
  `ix_photo_face_traits_closed (project_id, photo_key) WHERE closed_faces > 0`,
  `ix_photo_face_traits_open (project_id, photo_key) WHERE judged_faces > 0 AND closed_faces = 0`,
  `ix_photo_face_traits_smiling (project_id, photo_key) WHERE smiling_faces > 0`. The final form is set by the plan
  tests.
- **Analyser, ledger and scope** (review B6). `ANALYSER_KINDS` (`src/db/models/analysis.py`, a CHECK) gains
  `face_expressions`, and 0083 widens the check. The analysis ledger kind is `face_expressions` (the ledger has no kind
  check). The reprocess scope `expressions` joins `AnalysisScope` and `LEDGER_KIND` (`src/domain/staged_analysis.py`).
  The analyser's `params` are the two cuts, `MAIN_FACE_SHARE`, `min_side_px`, the presence threshold and the model
  sha256s, so a re-registered cut is a new analyser row.
- The cuts and `MAIN_FACE_SHARE` live in `src/domain/face_expressions.py` (new) with the pure rules: `judged`,
  `is_closed`, `is_smiling` and `photo_counts`. CQ1 creates the module with `EYES_CLOSED_CUT` only (from Q0, so Q0
  finishes before CQ1 starts), because its first production callers are the video readers below; CQ7 adds the rest
  with its own callers.
- Video faces (`faces.video_frame_key`) stay `NULL` in this plan. `src/db/repos/video_signal_reads.py` and
  `src/domain/video_highlight.py` (`_NO_EYES_PENALTY`) switch to `eyes_closed >= EYES_CLOSED_CUT` with the same
  meaning, so their outputs are unchanged on today's data (every stored value is `NULL`; a guard test pins it).
  Expressions on video stills are after 0.8.0 (section 12).

### 3.5 Product use

- **Processing stage `expressions`, governed by the faces switch** (CQ7, after plan 15's PV3; review B5). In
  `src/domain/stage_choice.py` `faces` is a switch stage today: never stored, added on read only when `library_faces`
  and `faces_allowed` both hold (`stored_stages`). An ordinary stored stage that requires `faces` would make a stored
  document fail `check_needs` with `missing_dependency` the moment a person turns faces off, and a stored document is
  "never repaired", so ingest would be refused. PV3 replaces that mechanism with `switched: Mapping[S, Switch]`,
  `allowed: frozenset[Switch]` and `on: frozenset[Switch]` ("No wrapper keeps the old parameters"). CQ7 codes against
  that API and adds one rule to it, a **stage that needs a switch**: `StageFamily.switch_needs: Mapping[S, Switch]`,
  photo family `{'expressions': 'faces'}`.
  - `expressions` is stored like an ordinary stage, so presets can differ on it: it is in `full` and **not** in
    `photo_library`, so plan 10's stage-matched Immich cell stays matched (Immich has no blink or smile; plan 10 §4).
  - On read it is kept only while its switch is in `on`; with faces off it is dropped from the run set (never a
    refusal of a stored document), and the stored value comes back when faces is turned on again.
  - A write naming it is refused `faces_disabled` when `faces` is not in `allowed` (the deployment ceiling), as a
    write naming `faces` is.
  - Preset meaning and preset naming leave it out while its switch is not in `on`, as PV3 does for switched stages,
    so a library with faces off still reads `full`.
  - `ProcessingStage` gains it; `KIND_ALLOWED['library']` only (workspace only on owner question 3);
    `_STAGE_BRANCHES['expressions'] = ('expressions',)`; `FEATURE_NEEDS` gains `eye_and_smile` needing
    `('expressions',)`. The plan builder drops it a second time through `FACE_BRANCHES` (section 3.2). Words go in
    `src/domain/processing_words.py` (the Processing page text goes to the round's release-docs lane, as plan 15's PV3 does).
  - **Backfill** (plan 10's reprocess): scope `expressions` joins `BackfillReprocess.scopes`
    (`src/schemas/curation/processing.py`), and `_reprocess_of('expressions')` in
    `src/services/curation/processing_backfill.py` selects `analysis_skipped=['expressions']` plus a new selector
    `analysis_absent=['expressions']`: photos whose `face_detector` ledger row is `done` and that have no
    `face_expressions` row (every photo ingested before 0.8.0). The anti-join goes beside `photos_not_run` in
    `src/db/repos/rerun_reads.py` (one statement per page, keyset by `photo_key`, on `pk_analysis_ledger`), with a plan
    test. The reprocess (`src/services/curation/reprocess_analysis.py`, `src/db/repos/pending_analysis.py`) runs a
    plan with `given` faces read from `faces` per chunk (pixel box plus landmarks; a face without landmarks is
    skipped and stays `NULL`). So "faces on, stage on, scores missing" (row absent or skipped) and "no face"
    (`photo_face_traits` row of zeros) are told apart.
- **Culling reason "Eyes closed"** (CQ8, built only on the eyes decision of section 3.3): `src/domain/culling.py`
  gains `EYES_LABEL = 'Eyes closed'` and a sentence such as "Eyes closed: 1 of 3 faces looks closed". The library
  `culling_profile` (`src/schemas/curation/culling_profile.py`) gains a switch `eyes_closed`, on by default. The
  reason is a reject reason on a suggestion, like blur. `src/services/library/culling.py` gains an `_eyes_pass`:
  `_PASSES` becomes `(_utility_pass, _blur_pass, _eyes_pass, _stack_pass)`, the labels `Verdict.earlier` keys on
  gain the eyes label, and `SORT_ID` changes so a cursor made before the change is refused rather than read against
  the wrong pass. Apply is unchanged.
- **Best-pick tiers** (CQ8): `TIERS` becomes `('utility', 'eyes_open', 'smiles', 'face_sharpness', 'exposure',
  'face_size', 'sharpness', 'pixels', 'taken')`.
  - `eyes_open`'s key is `-closed_faces` from `photo_face_traits`. It counts 0 when the stage ran and found no face,
    and it is `None` only when there is no row (faces off, stage off, not yet processed). A photo with no faces
    therefore never loses to one with closed eyes.
  - `smiles`' key is `smiling_faces`.
  - Both are integers, so they decide only on a real difference and fall through to `face_sharpness` on a tie. They
    must come before `face_sharpness`, which is continuous and decides almost every pair.
  - The fixed-order rule holds: a profile can turn either off (weight 0) but never reorder the tiers. `CullingWeights`
    (`src/schemas/curation/culling_profile.py`, `extra='forbid'`, one field per tier) gains `eyes_open` and `smiles`.
    **Defaults:** `eyes_open` 1 when QB bursts passes, else 0; `smiles` **0**, because no burst set measures whether
    more smiling faces is the frame people keep (R5 measured smile classification only). A person can set either.
  - `TIER_LABELS` gets "Eyes open in more faces" and "More smiling faces". The docstring note about R5 goes.
  - Member facts come from `src/services/library/stack_ranking.py` `member_of`, fed by `MemberFacts` and
    `member_facts` in `src/db/repos/library_stacks.py`, whose SQL gains a join of `photo_face_traits` (one read per
    stack page, plan test as `op_app`). It reads the counts only when `faces_on` holds (read once per job); today
    `member_facts` reads `faces` with no faces check, and CQ8 adds it. A rank job runs for libraries that gain the
    stage.
- **Library filter** (CQ9): `LibraryFilter` (in the schema module CQ5 splits out of
  `src/schemas/curation/library_organise.py`, section 14.2) gains `eyes: Literal['open', 'closed'] | None` and
  `smiling: bool | None`. `LibraryFilterSpec` (`src/domain/library_filter.py`) and a new family module
  `src/db/queries/library_filter/expressions.py` (`FIELDS`, `RULE_FIELDS = ()` like `quality.py`, `condition`,
  `clauses`, registered in `__init__.py` like `quality`, a separate hunk from PV5's plate family) read
  `photo_face_traits` through the partial indexes. **Faces off:** there is no faces flag in the filter path today
  (`409 faces_off` is a router dependency of the people routes only, `library_people.py`). CQ9 adds `faces_on: bool` to
  `LibraryScope` (`src/db/queries/library_filter/objects.py`), read once per request with the scope's other facts; the
  `eyes` and `smiling` family raises 409 `faces_off` with a served sentence when a filter names them with faces off.
  The URL mapping goes in `frontend/src/lib/library/libraryUrl.ts`. The `eyes` filter exists only on the eyes
  decision.
- **Memories** (CQ9): `QualityWeights` in `src/domain/memory_scoring.py` gains `smile` with default 0, like `look`.
  `photo_quality` adds `smile * smile_share`, where the share is smiling over judged main faces (0 with faces off).
  It is fed in `src/services/library/memories/shots.py` from a new field `quality_smile` of the memories profile
  (`src/schemas/curation/memories_profile.py`, beside `quality_look`), **default 0** until smile is measured on
  bursts; a person can raise it in the profile. The cover rule in `src/domain/memory_selection.py` reads `quality`.

### 3.6 Face filters in projects

Faces are library-only today: `KIND_ALLOWED` has no `faces` for workspaces, and the send-to-project guide says faces
do not cross. A face filter in a project therefore needs faces in that project. The recommended design (owner
question 3, lane CQ15):

- A workspace stage `face_traits` with the branches `faces` and `expressions`. It has **no `face_embed`**, so there
  is no identity vector, no person and no clustering of people.
- It is off by default, under the deployment ceiling `OP_FACES_ENABLED`, and the faces purge covers workspace faces.
  It is coded on PV3's switch API: `face_traits` needs the `faces` switch (`switch_needs`, section 3.5), with a
  workspace's own `on` set read by `stage_switches.switches` [U: PV3 reads no faces setting for a workspace; the lane
  reports how a workspace's faces flag is held before coding, and stops if it needs a new setting row].
- `ItemFilter` (`src/domain/item_filter.py`) gains `face_eyes: Literal['open', 'closed'] | None`,
  `face_smiling: bool | None` and `min_face_sharpness: float | None`. A face belongs to an item when its centre lies
  inside the item's detection box on the same photo. The SQL goes in a new family module
  `src/db/queries/item_filter/faces.py`, registered in `FAMILIES`. Review filters and the training export take it
  through `item_filter_sql`.
- The use is a person-detector or portrait dataset where crops with closed eyes or soft faces should stay out.

### 3.7 Privacy closure (each item is a test seen red first; lane named per item)

The rule is plan 15's (§4.2): turning faces off stops finding and showing faces; what was found stays until the
person runs Purge faces, which needs faces off. For expressions this means **with faces off no blink or smile is
computed, written or served**, and Purge faces and a photo's erase remove every new column and table.

1. With faces off, a plan never carries `expressions` (`FACE_BRANCHES`, and `switch_needs` drops the stage on read).
   (CQ7)
2. A library with faces off writes no score and no `photo_face_traits` row through the ingest or backfill write path.
   (CQ7)
3. With faces turned off and scores stored, nothing serves them. One `faces_on` read per request or job, and a canary
   test per reader (faces off, scores stored, nothing served): the library filter (CQ9), memory scoring and
   `library_memory_reads.py` (CQ9), best-pick facts `member_facts` (CQ8), the culling eyes pass (CQ8), the compare
   `facts` (CQ13), `focus` targets in `PhotoDetail` (CQ5), the focus route's face `regions` (CQ13) and
   `OperationDetail` (CQ6 serves no score; its test pins that).
4. **Purge faces** (`faces_all`, `src/services/erasure/purges.py` `_face_chunk`, `runner.take_faces`) deletes the face
   rows, which hold the scores, and, in the same chunk, the project's `photo_face_traits` rows through a new repo
   function in `src/db/repos/erasure_purges.py`; it also deletes the project's `face_expressions` ledger rows, so a
   later switch-on backfills. The purge test of plan 15's PV1 gains these (CQ7 starts after PV1). `photo_face_traits`
   and `photo_focus_grids` get `CATALOGUE` rows in `src/services/erasure/catalogue.py` (photo-subject rows, cascade
   from `photos`), checked by `tests/storage/test_erasure_catalogue.py`. New columns on `faces` need no row (the
   table is already there). (CQ7 for the traits, CQ1 for the catalogue rows)
5. A photo's erase removes its `photo_face_traits` and `photo_focus_grids` rows by cascade from `photos`. (CQ1 test)
6. Shares never serve scores, counts or grids. Their wire names join the forbidden set of the share wire test
   (`tests/sharing/test_share_wire.py`). (CQ7)
7. Landmarks are never stored or logged, only the two scores per face. (CQ2, CQ7)
8. **In-app redaction** (plan 15 PV2): a face whose `in_app` action is not `show` (`effective_action(values, 'faces',
   'in_app')` of `src/domain/privacy_display.py`, PV0) is no focus target, no compare subject and no region of the
   focus overlay. (CQ5, CQ13)
9. **Files that leave the app** follow plan 15 §4.10 and section 9 here. (CQ4)

## 4. B. Jump to the face

- **Served targets** (CQ5): `PhotoDetail` gains `focus: list[FocusTarget]`. `FocusTarget` has `kind` (`face` or
  `subject`), `box` (normalised x1, y1, x2, y2) and `label` (a served sentence, for example "Sharpest face" or "Main
  subject: car").
  - Faces come first, ordered by `faces.sharpness`, then side, then face key. They are included only with faces on,
    only faces of at least 32 px, and only faces whose `in_app` action (plan 15) is `show` (section 3.7 item 8).
  - Then the main detection box: the largest area times confidence among the photo's detections. Its class name is
    the detector's class, by name.
  - The builder is a pure function `focus_targets` in `src/domain/focus_targets.py`. The detail service
    (`src/services/library/photo_detail.py`) reads faces and detections in its existing photo query; the lane reads it
    first and adds no query per face.
- **Picture pyramid**: `PhotoDetail.levels: list[ImageLevel]` (`url`, `width`, `height`). It holds the 1,600 px
  preview, then the editor's existing whole-frame levels (1,280, 2,560, 4,096 and 8,192 px, the `max_dim` values
  `EditorCanvas.svelte` already asks the image file route for), those above 1,600 only, up to the first level at or
  above the photo's long side. Using the editor's values makes no new derived files (the route stores one file per
  distinct `max_dim`). If that route refuses a library project, the card stops and asks the coordinator, with no
  client-side workaround.
- **Viewer** (CQ5): `PhotoViewer.svelte`'s scaled box is replaced by a deep-zoom stage on OpenSeadragon 6.1.1 (npm
  metadata `license: BSD-3-Clause`, no dependencies; the licence page is a three-clause BSD text). Its
  `legacy-image-pyramid` tile source takes such a list of levels with url, width and height [U: CQ5 confirms the tile
  source in the 6.x documentation before coding]. Wrap it in `$lib/components/library/viewer/DeepZoomStage.svelte`
  with a small `$lib/library/zoomPan.ts` (viewport state, 1:1 maths, sync), shared by the viewer, compare and the
  editor's level choice. Move `LEVELS` out of `EditorCanvas.svelte` into `zoomPan.ts` so the levels are kept in one
  place. CQ5 adds the OpenSeadragon entry (version, licence, notice) to `ATTRIBUTION.md` beside the Lucide entry, since
  BSD needs the notice in the shipped build.
  - **A redaction slot.** `DeepZoomStage` exposes one overlay slot that receives the viewport transform, so a layer
    drawn in image coordinates follows zoom and pan. Plan 15's PV10 mounts `RedactLayer.svelte` in it (viewer and
    every compare pane), CQ13 mounts `FocusOverlay.svelte` beside it. CQ5 merges before PV10 starts.
  - **Split by concern.** `PhotoViewer.svelte` is 765 lines and is edited by CQ5, CQ13 and PV10: CQ5 splits it into
    the stage (`DeepZoomStage`) and the chrome (toolbar, menu, info panel) as part of the rewrite, so each later lane
    edits one concern.
  - **"100%" means one image pixel per device pixel**: OpenSeadragon's `imageToViewportZoom(1)` divided by
    `devicePixelRatio`.
  - The menu item "Fit to screen (100%)" is renamed to two items, "Fit" and "100%".
  - Panorama photos keep `PanoramaView.svelte`.
- **Keys**: a new keymap action `library.viewer_focus` ("Zoom to the sharpest face or the subject", key `e`, the
  key Sift uses to zoom to the eye; `e` is free in the library context [E, `keymapFallback.ts`]). Pressing it again
  moves to the next target. `library.viewer_fit` (key `0`; `0` is taken only in the `editor` context) goes back to
  fit. The source of keymap actions is `src/config/keymap_actions.json` (where `library.viewer_next` is today);
  `make contracts` copies it to `contracts/json/keymap_actions.json` (`scripts/codegen/export_api_contracts.py`
  `render_keymap_actions_json`), and the frontend twin `frontend/src/lib/keymapFallback.ts` is pinned to it by
  `frontend/src/lib/contract/keymapFallbackParity.test.ts`. All three change in the same commit. A toolbar button uses
  the Lucide `ScanFace` icon, already registered in `iconRegistry.ts`.
- **Tests**: `tests/library/test_focus_targets.py` (order, faces off, an in-app `blur` or `hide` face left out, no
  faces, no detections, a tie). A route test that `focus` and `levels` are served (levels are the editor's values). Vitest for `zoomPan.ts` (1:1 maths at DPR 1 and 2, target centring, clamping).
  The viewer is opened in a browser in the wave, desktop and 430 px.

## 5. C. Compare 2 to 4 photos

- **Route** (CQ5): `GET /library/compare` with `image_ids` (2 to 4, repeated query parameter; 422 outside that
  range, 404 `photo_not_found` for an id not in the library, including another project's id under row security). It
  answers `CompareMember` per id: `image_id`, `width`,
  `height`, `levels`, `focus`, `taken`, and `facts`. `facts` is a list of `{label, value, text}` served sentences:
  sharpness, face sharpness, exposure, and later eyes, smile and blur cause (added by CQ13, additive). It comes from
  one read of `photo_signals`, `faces` and `photo_state` for the ids (no query per row, plan test as `op_app`), in
  `src/services/library/compare.py` (new). The wire models `CompareMember` and its fact go in a new schema module
  `src/schemas/curation/library_compare.py`, not in `library_organise.py` (989 lines, section 2). A locked photo
  follows the detail route's locked rule, reused, not copied.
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
  - Keys inside compare: `1` to `4` focus a pane; the existing actions `library.pick` (`p`) and `library.reject`
    (`x`) mark the focused pane (no new action and no new key; the existing acts, so they are undoable); `s` toggles
    synced or subject mode; `library.viewer_focus` (`e`) jumps to the subject; `escape` closes.
  - Each pane carries the `DeepZoomStage` redaction slot, so PV10's `RedactLayer` covers every pane (plan 15 lists
    tile, viewer, analyst, following and video; compare is new and is named to PV10 in the coordinator's brief).
  - Each pane shows its served facts and its rank reasons when opened from a stack.
- **Tests**: route tests (bounds, a foreign id gives 404, a locked photo follows the detail route's locked rule; the
  route joins the leak sweep, `tests/curation/cross_project_leak/_route_bodies.py`).
  Vitest for sync (a pan in one pane moves the others in synced mode and none in subject mode). A Playwright row is
  owed to the wave.

## 6. D. Why blurry, and the focus overlay

- **Grid in the engine** (CQ2): in the `signals` branch (`branches/signals.rs`, `photo/quality.rs`), after
  `quality_sums` on the 1,024 px picture, call `Kernels::lap_sums` (`engine/crates/frame_engine/src/kernels.rs`)
  with the cell rectangles.
  - `cols = 32` on the long side and `rows = max(1, round(32 * short / long))`, so a cell is about 32 px.
  - The output is `sharpness_grid` INT64 `[rows, cols, 3]` (pixels, Laplacian sum, sum of squares), named in the
    contract and in `photo/photo_pixels.rs`. `lap_sums` returns `[i64; 2]` per rectangle (sum and sum of squares,
    `kernels.rs`, kernel in `prep.cu`); the pixel column is filled on the host from the rectangle's size.
  - The `signals` picture is built and measured inside the launch job, so CQ2 also edits `photo/device.rs` (the
    `LaunchJob.signals` path), `kernels.rs::quality_sums` (which calls `lap_sums`), `src/stub.rs`,
    `branches/signals_tests.rs` and `photo/quality_tests.rs`.
  - **Exactness test (decided by the code):** `lap_sums` mirrors at each rectangle's own edge (`refl(x - 1, w)` inside
    the rectangle, `prep.cu`), so cell sums do **not** add up to `quality_sums`' whole-picture Laplacian sum. The test
    is: each cell equals the host reference of the same rectangle with the same mirroring (`signals::host_sums` on the
    sub-picture), exactly. The pixels on each cell's edge differ from the whole-picture Laplacian by design, and a cell
    value is a per-cell variance, not on the same scale as `blur_max` (a whole-picture variance); section 6's rule
    compares the two only through the registered QD0 check.
  - **Launch shape:** `lap_launch` uses 64 blocks of 256 threads per rectangle. For 768 cells of 1,024 pixels that is
    wasteful. If `lap_launch` lets the host pass fewer blocks per rectangle, use 1. If not, the grid stays on
    today's launch and its cost is measured (bar in section 15). A `lap_grid` kernel is a card for the next kernel
    writer only if the bar fails.
- **Storage** (0083, CQ1; review B7). Not on `photo_signals` (a 768-byte value inline would make that hot table,
  which the blur index, culling, stacks and memories read for two numbers, about 30 times wider per row: about 770 MB
  of heap at 1M photos). A new table `photo_focus_grids`: `photo_key bigint PRIMARY KEY REFERENCES photos ON DELETE
  CASCADE`, `project_id` (`project_column()`, forced row security), `analyser_id integer NOT NULL REFERENCES
  analysers` (the grid's analyser, below), `cols smallint`, `rows smallint`, `grid bytea NOT NULL`, with checks that
  `octet_length(grid) = cols * rows` and both are 1 to 32. Registered in `CATALOGUE`, `table_use.py`, the storage plan
  and the leak sweep (section 2).
  - Each cell is stored as `q = round(255 * clamp(log1p(v) / log1p(GRID_VMAX), 0, 1))`, where `v` is the cell's
    Laplacian variance from `sharpness_from_sums`.
  - `GRID_COLS = 32`, `GRID_VMAX = 4096` [P], the cell geometry and `quantise` live in a new pure module
    `src/domain/focus_grid.py`, written by CQ7 with its first production caller (the write); CQ8 (the blur cause)
    imports it after CQ7 merges. A Python geometry test pins the same cells as CQ2's Rust test.
  - It costs 768 bytes per photo at most, in its own table.
- **Analyser and backfill of the grid** (review B6). The `signals` analyser (`signals_analyser` in
  `src/db/repos/analysers.py`, whose rule is "a changed constant is a new row") is also used for video stills
  (`src/services/library/video/analyse_ports.py`), which get no grid, so the grid does **not** join its `params`. It has
  its own analyser kind `focus_grid` (0083 widens `ANALYSER_KINDS`), `params` = `GRID_COLS`, `GRID_VMAX`, the long
  edge and the cell rule, a ledger kind `focus_grid` and a reprocess scope `focus` (in `AnalysisScope`, `LEDGER_KIND`,
  `BackfillReprocess.scopes`). Ingest with `signals` on writes the grid row and its ledger row beside `photo_signals`
  in the same transaction (CQ7, `ingest_library.py` `_signals`); `photo_signals` is written exactly as today. Existing
  photos have no grid: `_reprocess_of('signals')` offers the `focus` scope with `analysis_absent=['focus']` (photos
  with a `signals` ledger row `done` and no `focus_grid` row), which runs a plan with the `signals` branch and writes
  only the grid. Until then the focus route answers `grid_absent` and the blur cause is not served (unknown, never
  guessed). Workspaces get no grid (library only).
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
  - In culling, `faces_soft` is a **new reject reason even when the whole-picture sharpness passes** (only on a QD0
    pass). Detail in the background keeps the whole-picture variance high on a back-focused portrait, which today's
    rule misses. `subject_soft` and `all_soft` are served as words only (the overlay and the existing blur reason's
    sentence), never as a new reject reason: no labelled set measures them.
- **Step QD0: the whole `faces_soft` rule, registered here** (12 Dec 2026; coordinator; public data; after CQ2 merges,
  on the grid from the host reference `signals::host_sums`; before CQ8 merges). The rule is scored as a whole, face
  half and background half together, with every constant but `SOFT_Q` fixed before scoring: the 90th percentile, the
  2-cell minimum, `GRID_VMAX = 4096`, the main-face rule and `q(blur_max)` at the library default `blur_max`.
  - **Data:** WIDER FACE validation photos with WIDER's per-face blur labels (0 clear, 1 normal, 2 heavy), read by
    `scripts/native_parity/real_faces.py`'s reader. Faces counted only when not occluded; main faces as section 3.4,
    at least 64 px on the 1,024 picture.
  - **Truth.** Positive ("the focus missed the faces"): every main face is label 2 **and** at least one other face of
    at least 32 px on the 1,024 picture is label 0, so something else in the frame is truly sharp. Negatives: (a) every
    main face label 0 (sharp faces), (b) every face in the photo label 2 (soft everywhere: the right cause is
    `all_soft`, not `faces_soft`). Photos that fit none are left out.
  - `SOFT_Q` is fitted on one half (split by photo) for the highest recall at precision at least 0.90, then scored on
    the other. 5 seeds, both directions; the halves share no photo but come from one set, so they are not independent.
  - **Bar:** precision at least 0.85 and recall at least 0.50 on every scoring half [P], never widened. Reported: the
    counts of each class per half, Wilson intervals, and the false-fire rate on each negative kind separately. Fewer
    than 100 positives in a half means the row cannot be scored and takes the fail branch.
  - Pass: `faces_soft` is a reject reason. Fail: the cause is served only as words on the overlay, never as a reject
    reason, and the bar is not moved.
  - Numbers go into `docs/research/sharpness_thresholds.md` as a new dated section, numbers only, with the WIDER FACE
    licence line as R5's sets carry theirs [U: the WIDER FACE and CEW pages could not be read in this pass (one did
    not answer, one served a certificate for another host); the coordinator records each licence line from its own
    page before scoring].
- **Route** (CQ13): `GET /library/photos/{image_id}/focus` answers `cols`, `rows`, `cells` (the bytes as integers 0
  to 255, row-major), `regions` (the boxes the cause used, each with its served label), `cause` (code plus served
  sentence, or none) and `legend` (served words for the two ends of the scale). It is 404 when the photo has no grid
  (`grid_absent`, not processed); nothing is computed on demand. With faces off, or for a face whose `in_app` action
  is not `show`, no face region is served and the cause falls back to the subject rule. A locked photo follows the
  detail route's rule; another project's photo is 404 (row security), checked by the leak sweep.
- **Overlay** (CQ13): `$lib/components/library/viewer/FocusOverlay.svelte` draws the cells on a canvas in
  `DeepZoomStage`'s overlay slot, transformed with the viewport. The colour ramp comes from the design tokens. Toggle with key `o`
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
  3. Effective capture time (`photo_state.taken_local`, after camera clocks and per-photo edits, as the edited-copy
     pass reads it) equal to the second, and equal to the subsecond when both have `time_precision = 'subsecond'`. The
     effective time is used so that a camera clock or a time edit moves the pair, which `after_time_change` assumes.
  4. Confirmed by an equal orientation-corrected aspect within 1%, or else by the near-copy vector cosine at or
     above the per-encoder cut `src/domain/edited_copies.py` uses. A camera set to a different JPEG aspect is caught
     by the vector.
  5. **Exactly one** candidate on each side. Two stills or two RAWs in the same second with no subsecond to separate
     them is ambiguity: no stack (fail closed). The miss is counted in the job's result.
  - Cover: the still, through `auto_top_key`. A person's stack top and unstack win as for `edited_copy`: the pass
    never re-creates a stack the person broke (the lane mirrors the edited-copy rule in
    `src/services/library/edited_copies.py`).
  - **Every reader that keys on the reason** treats `raw_pair` as it treats `edited_copy` (review B10):
    `src/db/repos/library_stacks.py` picks groups to rank with `reason <> 'edited_copy'`, which becomes a named tuple
    of unranked reasons holding both, so a `raw_pair` group is never tier-ranked and a `redo` never moves its cover;
    `src/domain/cleanup.py` (`MERGED_REASON = 'near_copy'`, `SkipReason` gains `raw_pair`) and
    `src/domain/cleanup_words.py` (a served sentence: a RAW and its JPEG are one photo's two files, never a duplicate)
    keep it out of the clean-up merge; `src/services/near_duplicates/grouping.py` keeps the reason when the stack gains
    a photo; `src/db/queries/library_filter/stacks.py` never lists a `raw_pair` member as "not the best".
- **Where it runs:** `src/services/library/stack_chain.py` `after_image_run` runs the raw-pair pass after the
  edited-copy pass. A new `after_time_change(project, photo_keys)` re-runs both passes for photos whose time moved;
  F calls it. The query goes in `src/db/repos/library_raw_pairs.py`, keyset by `photo_key`, one statement per chunk,
  on the edited-copy pass's own pattern (`src/db/repos/library_edited_copies.py`, statements EC1 and EC2): each named
  photo's candidates are one probe of `ix_photo_state_taken (project_id, taken_local DESC, photo_key DESC)` over the
  one-second window, then `photo_capture` by primary key for the body. **No new index**; the plan test as `op_app`
  proves it.
- **Words and wire:** `REASON_LABELS['raw_pair'] = 'RAW and JPEG'` (`src/domain/stack_words.py`) and
  `StackReason` gains `'raw_pair'` (`src/schemas/curation/library_curate.py`). `STACK_REASONS` and the check on
  `near_dup_groups.reason` change in 0083 (CQ1; the value is data, read by CQ10's code in wave 2).
- **Download and export:** the stack does not hide the RAW. Its photo stays downloadable, and the zip exports both
  members when both are selected.
- **Tests:** `tests/library/test_raw_pairs.py` (pure: serial match, make and model fallback, subsecond ambiguity, the
  vector fallback, never a still with a still). A job test that an unstacked pair is not re-created. Red-first tests
  that a `raw_pair` group is never ranked by tiers, never offered to the clean-up merge, keeps its reason when it
  gains a photo, and is never "not the best" in the filter. A plan test as `op_app` for the candidate query.

## 8. F. Per-camera clock offset

- **Table** `camera_clocks` (revision 0084, written by CQ12 itself, so no table is dormant):
  - Columns: `camera_clock_key bigint identity`, `camera_clock_id uuid` (public), `project_id` (`project_column()`:
    `ON DELETE CASCADE` from `projects`, so a project delete removes it; forced row security,
    `p_camera_clocks_project`), `camera_key text NOT NULL`, `raw_from timestamp NULL`, `raw_to timestamp NULL`, `offset_seconds integer
    NOT NULL`, `created_by`, `created_at`.
  - `camera_key` is normalised: `serial:<serial>` when a serial exists, else `model:<make>|<model>`, made only by
    `camera_key_of` in `src/domain/camera_clock.py`.
  - Checks: offset non-zero and within plus or minus 366 days; `raw_from < raw_to` when both are set.
  - Unique `(project_id, camera_key, raw_from)` with `NULLS NOT DISTINCT`, and an index `(project_id, camera_key)`.
  - `btree_gist` is not installed [E, `0019c_media_track_span.py`], so overlap is refused in the service under a
    Postgres advisory lock per project (`src/config/advisory_locks.py`), never in-process.
  - Registered in `src/db/table_use.py`, `tests/db/_storage_plan.py`, `tests/db/test_schema_matches_plan.py`,
    `tests/curation/cross_project_leak/_pg_rows.py`; its statements pass `scripts/codegen/check_rls_leakproof.py`
    with no new baseline entry. A body's serial identifies a camera, so `camera_key` is never written to a log line, a share or an
    exported file; the wire carries `camera_id` (the public uuid of a body, below). No phone mark is needed: no view
    rule or tile reads it (the fold writes `photo_state`, which is watched; `src/db/phone_marks.py`).
- **Fold** (CQ12):
  - `fold_photo` (`src/domain/fold_photo.py`) gains `clock: timedelta | None`. The base time is the read capture
    time plus the clock, when the photo's camera key matches and its read time lies in the range.
  - `time_source` becomes a new `CAMERA_CLOCK_TIME_SOURCE`.
  - The per-photo `capture_corrected` claims then apply as today. They hold an absolute `taken_local`, so **a
    person's per-photo edit always wins** over a camera clock, before or after it.
  - The only fold caller (`src/db/repos/photo_state.py`) loads the library's clocks once per chunk (one query).
- **Apply job** `library_camera_clock_apply`, added to the existing library metadata modules so no shared list is
  touched (as plan 15's PV4a does): kind in `src/config/job_kinds/library_metadata.py`, route in
  `src/config/task_routes/library_metadata.py`, task in `src/tasks/library_metadata.py`; queue as the
  `library_metadata_edit` job; idempotent; checkpoint per chunk of 500, keyset by `photo_key`; every step inside
  `project_tx`:
  1. Re-fold `photo_state` for the photos of that camera key.
  2. Collect the keys whose effective time changed.
  3. Re-open their `events` ledger rows with `forget_ledger(session, project, keys, 'events')`
     (`src/db/repos/analysers.py`; `LEDGER_KIND = 'events'` in `src/services/library/events.py`, whose incremental run
     takes "the photos the ledger has not closed"), so the next events run re-cuts their windows.
  4. Call `stack_chain.after_time_change` (E), because edited copies use a 2-second window on `taken_local`.
  5. Start `library_memory_refresh`.
  - The timeline and calendar read `photo_state` at query time, so they follow at once.
  - Bursts are not stored groups; memory `thin_lookalikes` reads `taken_utc` at build time and follows the refresh.
- **Routes** (CQ12), each inside `project_tx`:
  - `GET /library/cameras` (bodies in the library: `camera_id`, served name, the last four characters of the serial
    if any, segments; cursor paged). It is a loose index scan of `ix_photo_capture_serial` and
    `ix_photo_capture_camera` (the distinct bodies, as statement U4 of revision 0032 reads makes and models) **with no
    photo count**: a count per body would read the whole library. A budget: at most 200 bodies per page; plan test as
    `op_app`. The photo count of one body comes from the dry run below.
  - `camera_id` is a public uuid derived from the project and the normalised `camera_key` (uuid5 over a fixed
    namespace) [P], so a body has an id before any clock exists and the id never carries the serial.
  - `PUT /library/cameras/{camera_id}/clock` (body: segments, `revision`, `dry_run`). A dry run answers the photos
    (one index-only count of that body on `ix_photo_capture_serial` or `ix_photo_capture_camera`, plan test) and the
    events affected, and writes nothing. Otherwise it writes an operation of the new kind `camera_clock` with the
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
- **Why a stored offset beside the batch shift.** `batch_edit.py` already shifts a selection's capture time by minutes
  (`library_metadata_edit`). That is a one-time edit of the photos chosen; a camera clock is a fact about a body, so
  photos of that body imported later get it too, and it can be undone as one operation. A photo already shifted by a
  person holds a `capture_corrected` claim with an absolute time, which wins over the clock, so the two never add up;
  the panel shows, per body, how many photos hold a person's own time and are therefore not moved by the clock.
- **Frontend:** `$lib/components/library/metadata/CameraClocksPanel.svelte` on the metadata page
  (`frontend/src/routes/p/[project]/library/metadata/`): bodies, offsets, a reference-pair picker, the dry-run
  preview, Apply.
- **Tests:** `tests/library/test_camera_clock.py` (pure: key normalisation, range match, offset bounds, a per-photo
  claim wins). A fold test that a clock does not move a photo with a per-photo `set_taken_local`. A job test that
  events are re-opened through `forget_ledger` and a stack re-check runs. Route tests (409, 422, dry run writes
  nothing, the serial never in an answer beyond its last four characters, another project's `camera_id` is 404). An
  undo test. The three routes join the leak sweep. An offline statement test of revision 0084. `tests/db/` plan tests
  for the cameras list, the dry-run count and the re-fold read (pending wave).

## 9. G. Tags into exported copies

**Plan 15 governs every file that leaves the app** (§4.2 surfaces, §4.10 burned copies, §4.12 zips). CQ4 starts
after plan 15's PV12 has merged: PV12 owns `src/services/library/zip_job.py`, `zip_writer.py`, `zip_export.py` and
`src/services/sharing/share_zip.py` in plan 15's wave D, and CQ4 builds on its burned entries.

- **Which file a copy is made from.** For each photo entry of a library zip, the source is decided by plan 15 first:
  when a redaction applies under the zip's styles (`styles(values, sends)` with the library zip's `exports` action,
  `src/domain/redaction.py`, PV8), the source is the burned `full.jpg` of the photo's outbound copy
  (`src/services/privacy/outbound.py` `copy_for`); otherwise it is the **original, opened read-only**. A RAW whose
  entry is burned is a JPEG entry and gets no RAW sidecar.
- **One front operation** (CQ4): `location_copy` (client `PhotoPathClient.location_copy` in
  `src/clients/photo_path.py`; front operation `Call::new("location_copy")` and its handler in
  `engine/crates/op_api/src/photo_path/sidecar.rs`, item wire in `op_api/src/photo_path/wire.rs`; the rewrite in
  `engine/crates/op_media/src/sidecar/location.rs` `rewrite_copy`; the Python test double in
  `tests/library/_zip_world.py`) is **replaced** by `export_copy`. Per item it takes the source key (original or
  burned copy), the location choice (`keep`, `coarse`, `drop`, `strip`, as `ZipExportRequest.location` today), the
  stored position (needed when the source is a burned copy, which holds no EXIF) and an optional tag set. It writes
  both in **one** ExifTool run with `-o <destination>`, which writes a new file and never touches the source.
  Destinations stay confined to `projects/<key>/derived/exports/` (today's guard). With `keep` and no tags, the
  source's bytes are sent as today. `op_api` is shared with other plans' lanes; CQ4 adds one operation and edits no
  other handler.
- **What `strip` means.** Today `strip` "removes every tag and keeps only the colour profile and the orientation"
  (`LocationChoice::Strip`) and the copy is refused while any detail remains (`LocationError::DetailsRemain`).
  That stays: with `strip` **no tag is written**, whatever `embed_tags` says, and the export's served sentence says so.
- **Tags** (`src/domain/sidecar_tags.py`, extended; one builder for sidecars and copies, so the existing `.xmp`
  sidecars follow the same rules):

  | What | Written as | Rule |
  |---|---|---|
  | Keywords | `XMP-dc:Subject`, `XMP-lr:HierarchicalSubject`; IPTC `Keywords` through MWG | not with `strip`; IPTC IIM only where the file already holds IPTC (the MWG rule ExifTool follows with `-use MWG`) |
  | Title, caption | `XMP-dc:Title`, `XMP-dc:Description` (MWG `Description` also sets EXIF `ImageDescription` and IPTC `Caption-Abstract` when present) | not with `strip`; from `photo_state.title`, `caption` |
  | People (**new**: `PersonInImage` is written nowhere today) | `XMP-iptcExt:PersonInImage` (names), MWG regions (`RegionInfo`, `Type` Face, normalised area) for named faces | only when **all** hold: faces on; `effective_action(values, 'faces', 'exports')` is `show` (plan 15 `src/domain/privacy_display.py`); the location choice is not `strip`. Regions additionally need the library setting `face_regions_export` (today's sidecar rule, default false) |
  | Favourite, reject | `XMP-xmp:Rating`: 5 for a favourite, -1 for a reject (the XMP spec: -1 means rejected) | not with `strip`; owner question 2 |
  | GPS | `GPS*` and `XMP-exif:GPS*` | only under the location choice, never more than the library's location policy allows: `keep` the stored position, `coarse` rounded as today, `drop` and `strip` none |
  | Capture time | `DateTimeOriginal` with `OffsetTimeOriginal`, `XMP-photoshop:DateCreated` | not with `strip`; the effective time (after camera clocks and edits) |
  | Export template (C9) | `XMP-dc:Creator`, `XMP-dc:Rights`, `XMP-photoshop:Credit`, `XMP-xmpRights:UsageTerms` | not with `strip`; a new config kind `export_template` (revisioned document; `CONFIG_KINDS` in `src/db/models/config.py` is a CHECK, widened by revision 0086, CQ4's own), edited in Settings |

  Plate text is never written into a copy (a burned copy holds none, plan 15 §4.7, and the builder sends no plate
  field). With a redaction applied, no name or region of a covered subject is written, by the rule above.
- **Reads, one per chunk**: `src/db/repos/library_sidecars.py` `sidecar_rows` (`SidecarRow` gains `favourite` and
  `pick` from `photo_state`), `src/db/repos/library_metadata.py` `keyword_paths`, and
  `src/db/repos/face_regions.py` `named_faces` and `photo_sizes`. The privacy row is read once per job. No query per
  photo.
- **Zip** (`src/services/library/zip_job.py` `_copies`, `_sidecars`, after PV12): `ZipExportRequest`
  (`src/schemas/curation/library_tidy.py`) gains `embed_tags: bool = True` and `raw_sidecars: bool = True`.
  - Formats ExifTool writes (JPEG, HEIC/HEIF, TIFF, PNG, WebP, DNG [U: checked against ExifTool's writable list at the
    pinned version]) get tags inside.
  - A RAW original (no redaction) gets an XMP sidecar beside it in the zip, named as `_add_sidecar` names sidecars
    today. Its contents are written by the same builder under the same rules; the RAW itself is never written.
  - Videos keep plan 15 §4.12's rule and the sidecar option only.
  - Share zips keep their allow-list copies (`engine/crates/op_media/src/sidecar/allow_list.rs`) and PV12's burned
    entries, and get no tags: the share path passes no tag set, and a test plants a person name and a keyword and
    searches every entry of a share zip (as PV12 builds it) for them.
- **Tests (red first):**
  - The original's sha256 is unchanged after an export with every option on.
  - Tags read back with ExifTool (`-j -G1`) from each format's copy match the builder.
  - Faces off: no person name or region in any entry or sidecar.
  - `exports` faces action `blur` or `hide`: no person name or region in any entry or sidecar, and the entry is the
    burned copy when the photo holds a face box.
  - `strip`: no tag in any entry, even with `embed_tags`.
  - `drop` with a GPS-bearing tag set is refused by `export_copy` (the read-back check finds a place).
  - A burned source gets GPS only from the stored position under `keep` or `coarse`.
  - A reject reads back as Rating -1. The template appears in the copy.
  - Rust tests in `op_media` and `op_api` for `export_copy`'s refusal rules (destination outside the folder, a tag
    outside the allow-list of names the builder may send).
  - Every caller of `location_copy` moved (`rg location_copy src engine tests` empty).
- **Speed:** one ExifTool run per photo through the stay-open process. Bar in section 15.

## 10. H. A visible undo list

- **Backend** (CQ6):
  - `GET /library/operations` gains `kinds` (repeatable; values from `LISTED_OPERATION_KINDS`) and `mine` (only the
    caller's), both validated.
  - A new `GET /library/operations/{op_id}` answers `OperationDetail`: the row's served label, time, `undone`, and
    a cursor page of the photos it touched, with their thumbnails. The members are the subjects of the operation's
    claims; the lane reads `undo_gallery_operation` in `src/services/record/human.py` for how it finds them and reuses
    that read. It serves no face score (section 3.7 item 3). Another project's `op_id` is 404; the route joins the
    leak sweep.
  - Indexes: the list reads `ix_label_operations_recent` and `ix_label_operations_project_kind` (both exist; a
    project holds at most about 6,000 operations), so **no new index** unless the plan test as `op_app` shows a
    sequential scan, in which case the lane stops and reports (no lane here owns a migration for it). The detail reads
    the claims by operation on the index `undo_gallery_operation` already uses [U: the lane names it].
- **Frontend** (CQ6): `$lib/components/library/history/HistoryPanel.svelte`, a side drawer opened from the library
  toolbar (Lucide `History`, added to `iconRegistry.ts`). The entry points in the viewer and the culling screen are
  wired by CQ13, so CQ5 and CQ6 never share `PhotoViewer.svelte` or `CullingScreen.svelte`.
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
- **Storage** (revision 0085, written by CQ14 itself, so no column is dormant): `detections.exposure_dark`,
  `exposure_bright real NULL` with an index `ix_detections_exposure (project_id, analyser_id,
  greatest(exposure_dark, exposure_bright), item_key)`, and `ix_detections_sharpness (project_id, analyser_id,
  blur_lap_var, item_key)` for the absolute filter. `detections` is a multi-million-row workspace table, so both
  indexes are built with `CREATE INDEX CONCURRENTLY` through `src/db/migrations/concurrent.py` (plan 15's lookalike
  revision is the pattern), each in its own autocommit block. On `region_boxes`: `sharpness`, `exposure_dark`,
  `exposure_bright real NULL`.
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
clock; its duplicates keep the larger file. After A to I we lead on every culling row Immich has. **Scope is frozen
(12 Dec 2026): no row below is in any lane.** Each row marked "after 0.8.0" is filed as a GitHub issue by the
coordinator (titles and bodies from this table, no private names); the others are not proposed.

| Gap | Who has it | Recommendation |
|---|---|---|
| Star ratings and colour labels | Immich (ratings), Photo Mechanic, Capture One, digiKam | Keep the owner's decision (favourites and pick or reject, no ratings). G writes favourite and reject as `xmp:Rating` so other tools still see them. **Not proposed** |
| Burst groups from camera tags (Apple `BurstUUID`, maker-note continuous-shooting tags) | Narrative Select, Aftershoot, Pelli Instant group bursts | After 0.8.0, filed as a GitHub issue: fill `photo_capture.burst_id` (always `NULL` today) in the metadata read, and add a burst stack reason |
| Clipping overlay (blown and crushed areas) | FastRawViewer, Sift | After 0.8.0, filed as a GitHub issue: dark and bright counts per grid cell through CQ11's `exposure_rects` on the grid rectangles |
| Autofocus point from maker notes | Sift shows AF points | After 0.8.0, filed as a GitHub issue: read the AF point with ExifTool where the camera writes it, and draw it on the focus overlay |
| Faces strip (each face of a photo as a crop with its eye state) | Narrative Select "Close-ups" | After 0.8.0, filed as a GitHub issue: a strip under the viewer from `PhotoDetail.focus` |
| Merge metadata into the kept duplicate | Immich v2.7 (albums, favourite, tags, description) | After 0.8.0, filed as a GitHub issue (market row I7, "planned later"): one undoable operation that never trashes a photo a trained model used or a lock holds |
| Compare more than 4 | Narrative Select (12), Aftershoot (16) | Not proposed: the owner asked 2 to 4. Above 4 the duplicates grid serves |
| Expressions on video stills | none | After 0.8.0, filed as a GitHub issue: add `expressions` to the video choice of plan 13 so video faces fill `eyes_closed` and the highlight penalty fires |
| Smile measured on face bursts | none | After 0.8.0, filed as a GitHub issue: find an openly downloadable face-burst set with smile labels and measure the `smiles` tier and the memory smile weight, both 0 until then |
| Delivery export presets (resized per set, renamed) | Picturesque, Sift | After 0.8.0, filed as a GitHub issue: zip presets for size and file naming on top of G |
| Verified card import with a backup copy | Photo Mechanic, Cullimingo | After 0.8.0, filed as a GitHub issue: outside culling. Listed so it is not lost |

## 13. Migrations 0083 to 0086 and the contract, in one place

**Reserved numbers (coordinator and owner, 12 Dec 2026).** `0080` is plan 14's TK11a (`0080_video_track_vectors`,
`down_revision = '0079_video_still_boxes'`, coding now). `0081` and `0082` are plan 15's PV0 (its plan text still says
0080 and 0081; the coordinator renumbers it when PV0 merges). Plan 17 has `0083` and up, one revision per lane that
uses it, so no schema is dormant between waves:

| Revision | Lane (wave) | `down_revision` when the lane starts |
|---|---|---|
| `0083_culling_faces_and_focus` | CQ1 (wave 1; starts after PV0 and TK11a merged) | PV0's second revision (`0082_...`) |
| `0084_camera_clocks` | CQ12 (wave 3) | the head on `int/v080` when the lane starts |
| `0085_box_quality` | CQ14 (wave 3) | the head on `int/v080` when the lane starts |
| `0086_export_template_kind` | CQ4 (after plan 15's PV12) | the head on `int/v080` when the lane starts |

Each revision carries its number in four places: `versions/00NN_*.py`, the folder
`src/db/migrations/schema_00NN/{__init__,apply,changes}.py`, its docstring and `tests/db/_schema_head.py` `HEAD`.
When two lanes run in parallel (CQ12 and CQ14) or merge out of the reserved order, **the coordinator relinks
`down_revision` and renumbers the later one at merge time**, all four places together; one head
(`tests/db/test_migrations.py`). ORM models and the offline statement test go in the lane's commit.
`engine/crates/op_db/schema/head.sql` is a dump that **the coordinator regenerates** in the sweep with
`scripts/codegen/dump_schema.py` ("a lane commits no hand-written dump"). The fold oracle
(`contracts/json/fold_oracle/0010_storage_record.sql`, sha256 in `contracts/json/fold_oracle/manifest.json`, checked by
`tests/domain/test_fold_recorded.py`) is **frozen**: no lane edits it, and its `eyes_open` line stays.

Every revision follows 0079: `SET LOCAL lock_timeout`, idempotent steps (`ADD COLUMN IF NOT EXISTS`,
`DROP COLUMN IF EXISTS`, `CREATE TABLE IF NOT EXISTS`; the installed-database catch-up replays them), a downgrade that
mirrors each step (0083's downgrade re-adds `faces.eyes_open boolean NULL`), and indexes on filled tables through
`src/db/migrations/concurrent.py`. New tables get row security as `schema_0010/security.py` does; new statements pass
`scripts/codegen/check_rls_leakproof.py` without a new baseline entry. A new direct pin is named in `ATTRIBUTION.md`
(`tests/release/test_attribution_covers_pins.py`; `scripts/codegen/baselines/attribution_unlisted.txt` only shrinks).

| Revision | Table | Change |
|---|---|---|
| 0083 | `faces` | drop `eyes_open`; add `eyes_closed`, `smile` (real, 0 to 1) |
| 0083 | `photo_face_traits` | new (section 3.4); three partial indexes; row security; `CATALOGUE` row |
| 0083 | `photo_focus_grids` | new (section 6); row security; `CATALOGUE` row |
| 0083 | `analysers` | the `kind` check gains `face_expressions` and `focus_grid` (`ANALYSER_KINDS`) |
| 0083 | `near_dup_groups` | the `reason` check gains `raw_pair` (`STACK_REASONS` in `src/db/models/near_dup.py`) |
| 0084 | `camera_clocks` | new; forced row security (`p_camera_clocks_project`), indexes as section 8 |
| 0085 | `detections` | add `exposure_dark`, `exposure_bright` (real); `ix_detections_exposure`, `ix_detections_sharpness` built concurrently |
| 0085 | `region_boxes` | add `sharpness`, `exposure_dark`, `exposure_bright` (real) |
| 0086 | config documents | the `kind` check (`CONFIG_KINDS`, `src/db/models/config.py`) gains `export_template` |

New routes, all under `/curation/projects/{project}` (contract regenerated with `make contracts` in the lane that adds
each; `docs/design/curation_api_contract.md` updated in the same commit; each route joins
`tests/curation/cross_project_leak/_route_bodies.py`):

| Route | Lane |
|---|---|
| `GET /library/compare` | CQ5 |
| `GET /library/photos/{image_id}/focus` | CQ13 |
| `GET /library/cameras`, `PUT /library/cameras/{camera_id}/clock`, `POST /library/cameras/clock_from_pair` | CQ12 |
| `GET /library/operations/{op_id}` (and `kinds`, `mine` on the list) | CQ6 |
| changed bodies: `PhotoDetail` (`focus`, `levels`), `LibraryFilter` (`eyes`, `smiling`), `ZipExportRequest` (`embed_tags`, `raw_sidecars`), `ItemFilter` and `ReviewFilters` (box and face fields), `StackReason` (`raw_pair`), culling profile (`eyes_closed`, the `eyes_open` and `smiles` weights), memories profile (`quality_smile`), `BackfillFilter` (`analysis_absent`), `BackfillReprocess.scopes` (`expressions`, `focus`) | CQ5, CQ9, CQ4, CQ14 and CQ15, CQ10, CQ8, CQ9, CQ7 |

Engine contract (`contracts/json/frame_engine_v1.json`, generated; a conflict is resolved by regenerating on the
integration branch): branch `expressions`; outputs `face_expressions`, `face_expressed`, `sharpness_grid` (CQ2) and
`box_exposure` (CQ11). The keymap contract (`contracts/json/keymap_actions.json`) changes with CQ5 and CQ13.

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

### 14.1 Order, start conditions and the cross-plan order

Plan 17's lanes start on conditions, not on dates: each starts from `int/v080` when every lane it names has merged.
The waves group lanes that may run at once with disjoint files. **The lanes of other plans named below are running or
planned now** (12 Dec 2026): plan 12's K2 (`v8-fuse-k2`, the current kernel writer) and F5 (`v8-fuse-siblings`); plan
14's TK6a (`v8-trk-pe-variants`), TK11a (`v8-trk-track-store`, migration 0080) and later TK6b; plan 15's PV0
(`v8-pv-schema`, wave A) and then its waves B to E (plan 15 §8).

```text
now:     Q0 (coordinator, CPU) · QB data fetch (coordinator) · CQ6 history
wave 1:  CQ3 weights      after TK6a
         CQ2 engine       after K2, F5 and TK6a
         CQ1 schema 0083  after Q0, PV0 and TK11a
         CQ5 viewer       after PV2 (plan 15 wave B); merges before PV10 starts
  sweep: A-R3, A-R4, A-C1, Q3 rows, QB, grid exactness on the device (GPU 0 or 1); QD0 (host grid)   after CQ2 + CQ3
wave 2:  CQ7 expressions  after CQ1, CQ2, CQ3, PV1 and PV3
         CQ10 raw pairs   after CQ1
         CQ9 filters      after CQ1, CQ5 and the wave-1 sweep results
         CQ11 kernel      after K2 and CQ2 (the only kernel writer of its wave)
         CQ8 cull         after CQ7, CQ10 and the wave-1 sweep results
wave 3:  CQ12 clock 0084  after CQ10
         CQ14 boxes 0085  after CQ11
         CQ13 focus UI    after CQ5, CQ6, CQ7 and CQ8; never in parallel with PV10
         CQ15 workspace   after CQ7, CQ14, PV3 and the owner's answer to question 3
plan 15: CQ4 tags 0086    after PV12 (plan 15 wave D)
```

| Lane | Starts when merged | Why (shared file or name) |
|---|---|---|
| Q0 | now | constants for CQ1 and CQ7 |
| CQ6 `v8-cq-history` | now | disjoint from every running lane: the operations router, service, repo and `library_metadata.py` schema, `HistoryPanel.svelte`, `api_library.ts`, the library layout toolbar |
| CQ3 `v8-cq-landmarker-weights` | TK6a; the coordinator's install of `ai-edge-litert` into the main `.venv` | `export/model_sources.py` (TK6a; TK6b adds after it, so CQ3's entry and TK6b's are separate append-only hunks the coordinator merges) |
| CQ2 `v8-cq-engine` | K2, F5, TK6a | K2: the graphs lower through `gpu_nn` blocks K2 is changing (CQ2 edits nothing under `gpu_nn/src/net/cuda/` or `engine/kernels/`); F5: `faces_rs/src/{lib.rs,builder.rs,recipe.rs}`; TK6a: `models/families.rs`. `contracts/json/frame_engine_v1.json` is also touched by the video lanes and TK11b: regenerated on the integration branch at merge |
| CQ1 `v8-cq-schema` | Q0, PV0, TK11a | migration chain (TK11a 0080, PV0 0081 and 0082, CQ1 0083); `src/db/models/analysis.py` `ANALYSER_KINDS` (PV0 adds kinds); `table_use.py`, `_storage_plan.py`, `_pg_rows.py`, `catalogue.py` (PV0's registries; PV1 edits `PLATE_TEXT_TABLES` in `catalogue.py`, a separate hunk) |
| CQ5 `v8-cq-viewer` | PV2 (and so PV0) | PV2 owns `src/schemas/curation/library_organise.py`, `src/services/library/tiles.py` and `photo_detail.py` in plan 15 wave B; CQ5 then splits `library_organise.py`; CQ5 reads PV0's `privacy_display`. CQ5 must merge **before PV10 starts**, so PV10 mounts `RedactLayer` in CQ5's slot |
| wave-1 sweep | CQ2, CQ3 | the rows need the engine and the weights |
| CQ7 `v8-cq-expressions` | CQ1, CQ2, CQ3, PV1, PV3 | PV3 rewrites `stage_choice.py`, `processing_choice.py`, `processing_words.py` and the `faces_allowed` callers (CQ7 codes on its `Switch` API); PV1 owns the purge and erasure code CQ7 extends |
| CQ10 `v8-cq-raw-pairs` | CQ1 | the `raw_pair` reason check |
| CQ9 `v8-cq-filters-memories` | CQ1, CQ5, wave-1 sweep results | `photo_face_traits`; the schema module CQ5 splits; the `eyes` filter only on the eyes decision. `library_filter/__init__.py` is shared with PV5 (a separate hunk) |
| CQ11 `v8-cq-box-exposure-kernel` | K2, CQ2 | the kernel writer rule; `kernels.rs`, `photo_pixels.rs`, `detect.rs`, `frame_engine_wire.py` after CQ2's split |
| CQ8 `v8-cq-cull` | CQ7, CQ10, wave-1 sweep results | `face_expressions.py`, `focus_grid.py` (CQ7); `library_stacks.py` (CQ10 edits the rank query, CQ8 `member_facts`, about 15 lines apart); Q0, Q3, A-C1, QB and QD0 decide what CQ8 builds |
| CQ12 `v8-cq-camera-clock` | CQ10 | `stack_chain.after_time_change` |
| CQ14 `v8-cq-box-quality` | CQ11 | the `box_exposure` output |
| CQ13 `v8-cq-focus-ui` | CQ5, CQ6, CQ7, CQ8 | the overlay slot, the History panel, the grid, the blur cause; `PhotoViewer.svelte` chrome and `CompareView.svelte` are also edited by PV10, so CQ13 and PV10 never run at once (whichever is ready first merges before the other starts) |
| CQ15 `v8-cq-workspace-faces` | CQ7, CQ14, PV3, owner question 3 | `item_filter.py`, `review_filters.py` (CQ14); the switch API (PV3) |
| CQ4 `v8-cq-export-tags` | PV12 | PV12 owns `zip_job.py`, `zip_writer.py`, `zip_export.py`, `share_zip.py` and makes the burned entries CQ4 builds on |

**Shared files between plan 17 lanes and other plans' lanes** (one writer at a time; the other side's hunk merged by
the coordinator): `tests/curation/cross_project_leak/_route_bodies.py` (PV1, PV6; CQ5, CQ6, CQ12, CQ13 add their route
bodies as separate hunks); `ATTRIBUTION.md` (append-only: CQ3, CQ5; TK lanes); `contracts/` (regenerated on the
integration branch); `docs-site/docs/guides/privacy-and-location.mdx` (PV1 first, CQ4 later, its own heading); the
Processing page text (`docs-site/docs/guides/processing.mdx`) belongs to the round's release-docs lane, to which CQ7
hands its sentences in its report, as plan 15's PV3 does.

**The kernel writer rule** ([11_build_test_once_plan.md](11_build_test_once_plan.md) §2.1, enforced by
`scripts/codegen/check_kernel_writer.py` over `engine/kernels/`, `crates/gpu_kernels_ptx_*`, `crates/frame_engine_cubins`,
`crates/frame_engine/kernels` and `gpu_nn/src/kernels/embedded.rs`):

- **K2** (plan 12, `lane/v8-fuse-k2`, not merged at `8584f17d16` [E]) is the current kernel writer.
- CQ2 uses `warp_faces` and `lap_sums` unchanged and touches no kernel path. If its op inventory finds a missing op,
  that op becomes a card for the wave's kernel writer after K2, never an edit inside CQ2.
- CQ11 is the only lane here that writes a kernel. It starts after K2 has merged, as its wave's single kernel writer;
  the coordinator confirms no other plan's lane holds a kernel path at that time.

### 14.2 Cards

Each card's first step: read the sections it names, check every name with `rg`, and stop on a mismatch.

**CQ1 `v8-cq-schema`** (Sonnet, effort medium; wave 1; after Q0, PV0 and TK11a)
- Files: `src/db/migrations/versions/0083_culling_faces_and_focus.py`, `src/db/migrations/schema_0083/` (new);
  `src/db/models/items.py` (`Face`), `src/db/models/analysis.py` (`ANALYSER_KINDS`), `near_dup.py`
  (`STACK_REASONS`), new models `PhotoFaceTrait` and `PhotoFocusGrid` (in `gallery.py` beside `PhotoSignal`, or a new
  module registered in `src/db/models/__init__.py`), `src/db/repos/results.py` (`ResultSpec` entries);
  `tests/db/_schema_head.py`; registries: `src/db/table_use.py`, `tests/db/_storage_plan.py`,
  `tests/db/test_schema_matches_plan.py`, `tests/curation/cross_project_leak/_pg_rows.py`,
  `src/services/erasure/catalogue.py` (`CATALOGUE` rows for both tables; a separate hunk from PV1's
  `PLATE_TEXT_TABLES`); `src/domain/face_expressions.py` with `EYES_CLOSED_CUT` only (from Q0).
- Switch every `eyes_open` reader in the same commit: `src/services/curation/ingest_library.py` (`_face_rows` stops
  writing the column; CQ7 adds the scores), `src/db/repos/video_signal_reads.py`, `src/domain/video_highlight.py`,
  `src/services/library/video/highlights.py`, `src/services/library/metadata/face_regions.py`, and the tests that name
  it (`tests/library/test_library_ingest.py`, `test_video_highlight_job.py`, `test_video_window_store_db.py`,
  `tests/db/test_photo_signals_plan.py`, `tests/db/_storage_plan.py`). **Never** the fold oracle
  (`contracts/json/fold_oracle/`, frozen) and never `engine/crates/op_db/schema/head.sql` (the coordinator regenerates
  it).
- Tests: an offline statement test of `schema_0083` (columns, checks, indexes, row security on both tables, the
  kind and reason checks, downgrade mirror re-adding `eyes_open`), seen red before the folder exists; a catalogue test
  for both tables; **guard:** the video highlight score of a fixed fixture is unchanged;
  `rg eyes_open src tests --glob '!src/db/migrations/schema_0010/**' --glob '!src/db/migrations/schema_0083/**'` is
  empty (the command and its empty output in the commit body).
- Pending wave: migration up and down on a copy (`tests/db/test_migrations.py`); erase of a photo removes its rows.

**CQ2 `v8-cq-engine`** (Opus, effort high; wave 1; after K2, F5 and TK6a; Rust plus the Python wire mirrors)
- Files: `engine/crates/frame_engine/src/branches/{mod.rs,signals.rs,signals_tests.rs,faces/align.rs,faces/mod.rs}`,
  a new `branches/expressions.rs`, `photo/{quality.rs,quality_tests.rs,faces.rs,late.rs,mod.rs,clock.rs,photo_pixels.rs,device.rs}`,
  `kernels.rs` (`quality_sums` only: the grid's `lap_sums` call; no kernel source), `src/stub.rs`,
  `wire/{plan.rs,contract.rs}` (or `wire/plan_faces.rs` if `plan.rs` would pass 1,000 lines),
  `models/{families.rs,device.rs,faces.rs}`, `engine/crates/faces_rs/src/{manifest.rs,lib.rs,facemesh/,blendshape/}`,
  `engine/crates/gpu_nn/src/net/faces.rs` (graph blocks only), `contracts/json/frame_engine_v1.json`,
  `src/domain/processing_plan.py` (`BRANCHES`, `FACE_BRANCHES`, `ALLOWED['library_ingest']`),
  `src/domain/frame_engine_wire.py`, `scripts/codegen/frame_engine_contract.py`, `scripts/bench/stage_cost.py`,
  `scripts/bench/parity_gates.json` (new profile `expressions`, rows added, none edited).
- **Split first:** `src/domain/frame_engine_wire.py` (967 lines) moves its output-name constants and dtype table into a
  new module by concern (for example `src/domain/frame_engine_outputs.py`, re-exported by no shim: every importer is
  switched) in its own commit before any name is added. `models/families.rs` (793) and `models/device.rs` (710) take
  their additions in new submodules if either would pass 1,000.
- Never: anything under `engine/crates/gpu_nn/src/net/cuda/` or `engine/kernels/`.
- Commits: (1) the wire split, (2) `sharpness_grid` in `signals` (section 6), (3) the op inventory of both graphs (a
  short note under `docs/design/v080_rust/` only if an op is missing, else in the commit body), (4) `facemesh_v2` and
  `blendshape_v2` families with host references, (5) the `expressions` branch with ingest and `given` modes.
- Tests (host, red first): the grid's cell geometry and the per-cell exactness against `host_sums` with the same
  mirroring; `landmark_crop` against values computed from MediaPipe's cited graph lines on fixed boxes; lowering tests
  of both graphs against the f64 reference on tiny synthetic weights; the plan refusals (`expressions` without `faces`
  in ingest mode; `given` with a malformed face; a given face with no landmarks is not judged); the reduction by name
  with a reordered name list; the contract tests (`BUILT` has 11 branches; `STAGE_BRANCH` and its Python twin; the
  output names). Device tests owed: A-R3, A-R4, BI-1, the grid exactness on the device, `compute-sanitizer` on the
  short set.
- Rows owed: sections 3.3 and 15.

**CQ3 `v8-cq-landmarker-weights`** (Opus, effort high; wave 1; after TK6a; Python, export image only)
- Files: `export/weights/face_landmarker.py`, `export/weights/face_landmarker_numpy.py` (new), the model install entry
  next to the other faces models (`export/model_sources.py`, as `arcface_w600k` is listed; `scripts/lib/model_groups.sh`
  if the faces group names its models), `requirements-export.txt` and `requirements-test.txt` (`ai-edge-litert==2.4.1`
  and the exact pins the coordinator resolved), `ATTRIBUTION.md` (the MediaPipe models with the two card URLs, their
  sha256, the licence line and the bundle sha256; LiteRT `ai-edge-litert` and `flatbuffers` as direct pins),
  `tests/export/test_face_landmarker.py` (new), `scripts/research/photo_quality/product_path.py` (new), and
  `docs/research/photo_quality_eval.md` (R5c section with the registrations of sections 3.1 and 3.3, numbers left for
  the coordinator).
- No TensorFlow, no tf2onnx, no ONNX file, no protobuf pin change.
- Tests: structure (every tensor, the 52 names, fail closed on a missing name or an extra tensor, an unknown builtin
  operator refused by name), the sha256 pin, and the NumPy forward against a recorded LiteRT output on a committed tiny
  input (red first). Full verification runs in the export image in the wave.

**CQ4 `v8-cq-export-tags`** (Sonnet, effort high; after plan 15's PV12; originals at risk, privacy surface)
- Files: `engine/crates/op_api/src/photo_path/{sidecar.rs,wire.rs}` (the `export_copy` operation replaces
  `location_copy`), `engine/crates/op_media/src/sidecar/{location.rs,allow_list.rs,mod.rs}`, `src/clients/photo_path.py`,
  `tests/library/_zip_world.py` (the test double), `src/domain/sidecar_tags.py`, `src/services/library/zip_job.py`
  (after PV12), `src/services/library/metadata/sidecars.py` (the same builder rules for `.xmp` sidecars),
  `src/db/repos/library_sidecars.py`, `src/schemas/curation/library_tidy.py`, revision
  `0086_export_template_kind` (`src/db/migrations/versions/`, `schema_0086/`, `src/db/models/config.py`
  `CONFIG_KINDS`, `tests/db/_schema_head.py`), the `export_template` config kind's schema and service
  (`src/services/config_store/`, a `src/schemas/curation/export_template.py`), Settings UI for the template [U: the
  settings page component], `docs-site/docs/guides/library-import-export-health.mdx`,
  `docs-site/docs/guides/privacy-and-location.mdx` (its own heading after PV1's).
- Tests: section 9; `rg location_copy src engine tests` empty.

**CQ5 `v8-cq-viewer`** (Sonnet, effort high; wave 1; after PV2; merges before PV10 starts; B and C)
- Files: `src/domain/focus_targets.py` (new); **split first:** `src/schemas/curation/library_organise.py` (989 lines)
  moves the photo-detail models (`PhotoDetail` with PV2's `redact` fields, and their parts) into a new
  `src/schemas/curation/library_photo_detail.py` and the filter models (`LibraryFilter` and its parts) into a new
  `src/schemas/curation/library_filter.py` (names checked against existing modules before writing), every importer
  switched, no re-export; then `FocusTarget` and `ImageLevel` go in the photo-detail module and `CompareMember` in a
  new `src/schemas/curation/library_compare.py`; `src/services/library/photo_detail.py`, `src/services/library/compare.py`
  and a `src/routers/curation/library_compare.py` (new, mounted where library routers are);
  `src/config/keymap_actions.json` (`library.viewer_focus`, `library.viewer_fit`); frontend: `package.json` and
  `package-lock.json` (`openseadragon` 6.1.1, pinned in the main checkout by the coordinator first), `ATTRIBUTION.md`
  (OpenSeadragon), `$lib/library/zoomPan.ts` (with the levels moved from the editor),
  `$lib/components/library/viewer/DeepZoomStage.svelte` (with the overlay slot), `PhotoViewer.svelte` split into stage
  and chrome, `EditorCanvas.svelte` (levels from `zoomPan.ts`), `$lib/components/library/compare/CompareView.svelte`,
  `StackScreen.svelte`, `NearDupGroupModal.svelte`, `CullingScreen.svelte` (open compare only), `keymapFallback.ts`;
  `make contracts` (`contracts/json/keymap_actions.json`); `tests/curation/cross_project_leak/_route_bodies.py`;
  `docs-site/docs/guides/library-gallery.mdx`, `library-curate.mdx`, `developer-guide/library-gallery-dev.mdx`.
- Tests: sections 4 and 5; the keymap parity test (`keymapFallbackParity.test.ts`); a compare read plan test as
  `op_app` (pending wave).

**CQ6 `v8-cq-history`** (Sonnet, effort medium; now; H)
- Files: `src/routers/curation/library_organise.py` (list params, detail route), `src/services/library/operations.py`,
  `src/db/repos/library_operations.py` (`list_library_operations`), `src/schemas/curation/library_metadata.py`
  (`OperationDetail`), frontend `$lib/components/library/history/HistoryPanel.svelte` (exports `undoLast`),
  `api_library.ts`, the library layout toolbar, `iconRegistry.ts` (`History`),
  `tests/curation/cross_project_leak/_route_bodies.py`, `docs-site/docs/guides/label-operations-and-undo.mdx`. No
  keymap file, no `PhotoViewer.svelte`, no `CullingScreen.svelte` (CQ13 adds `library.undo_last` and those entry
  points).
- Tests: section 10; plan tests as `op_app` for the filtered list and the detail (pending wave).

**CQ7 `v8-cq-expressions`** (Sonnet, effort high; wave 2; after CQ1, CQ2, CQ3, PV1 and PV3; privacy)
- Files: `src/domain/face_expressions.py` (rules, `SMILE_CUT`, `MAIN_FACE_SHARE`), `src/domain/focus_grid.py` (new),
  `src/domain/stage_choice.py` (`switch_needs`, section 3.5), `src/domain/processing_choice.py`,
  `src/domain/processing_words.py`, `src/domain/staged_analysis.py` (scopes `expressions` and `focus`),
  `src/schemas/curation/processing.py` (`BackfillFilter.analysis_absent`, `BackfillReprocess.scopes`),
  `src/services/curation/processing_backfill.py`, `src/services/curation/reprocess_analysis.py`,
  `src/db/repos/pending_analysis.py`, `src/db/repos/rerun_reads.py` (the absent-row selector),
  `src/db/repos/analysers.py` (the `face_expressions` and `focus_grid` analysers), `src/services/engine_inference.py`
  (**split first**, 936 lines: the face spec and result readers move to a new module by concern, every importer
  switched, then `face_result` reads `face_expressions` and `face_expressed`), `src/services/curation/ingest_library.py`
  (`_face_rows`: the scores in the same row when the plan carried `expressions`, and the two columns left out of the
  update when it did not, so a refresh never erases stored scores; `_signals`: the grid row and its ledger row),
  `src/services/erasure/purges.py`, `src/services/erasure/runner.py` (`take_faces`), `src/db/repos/erasure_purges.py`
  (delete the project's `photo_face_traits` and `face_expressions` ledger rows in the faces chunk),
  `tests/sharing/test_share_wire.py` (forbidden names), `docs-site/docs/guides/library-people.mdx` (the model's limits),
  `developer-guide/library-people-dev.mdx`, `docs-site/docs/architecture/frame-engine-and-ingest.mdx`.
- Tests: section 3.7 items 1, 2, 4, 6 and 7; the counts rule (main faces, unjudged faces, a no-face photo gets a row of
  zeros); the grid quantisation; `switch_needs` (a stored `expressions: true` with faces off reads without refusal and
  runs nothing; faces back on restores it; preset naming unchanged; a write with faces above the ceiling is refused
  `faces_disabled`); a backfill that writes scores to existing face keys without new face rows and skips a drawn face;
  a refresh with the stage off keeps the stored scores; the absent-row selector (pending-wave plan test).

**CQ8 `v8-cq-cull`** (Sonnet, effort high; wave 2; after CQ7, CQ10 and the wave-1 sweep results)
- Files: `src/domain/culling.py`, `src/domain/blur_cause.py` (new), `src/domain/stack_pick.py`,
  `src/services/library/stack_ranking.py`, `src/db/repos/library_stacks.py` (`MemberFacts`, `member_facts` SQL with
  `photo_face_traits` and the `faces_on` read), `src/services/library/culling.py` (`_eyes_pass`, `_PASSES`, `SORT_ID`,
  the cause in the blur pass, the accepted reasons in `apply` params), `src/schemas/curation/culling_profile.py`
  (`CullingWeights.eyes_open`, `smiles`; the `eyes_closed` switch), `src/services/library/culling_profile.py`,
  `src/domain/library_operations.py` (`_annotate` words for reasons), `docs-site/docs/guides/library-curate.mdx`,
  `developer-guide/library-curate-dev.mdx`.
- Tests: `rank` with the new tiers (a no-face member does not lose to a closed-eyes one; a weight of 0 turns a tier
  off; the order is fixed; the defaults follow section 3.5); `blur_cause` on synthetic grids for each cause and for
  "face sharp, background soft" (no cause); culling suggestions with eyes and cause; a set mark is never overwritten;
  an old cursor is refused; apply params carry reasons; canaries: faces off with traits stored gives no eyes reason and
  no eyes tier. Plan test for `member_facts` with the new join (pending wave).
- The coordinator states the results of Q0, Q3, A-C1, QB and QD0 in the brief. On a fail, CQ8 builds no eyes reason
  and no profile switch (and no `faces_soft` reject reason on a QD0 fail), and the tier defaults follow section 3.5:
  there is no flag and no dormant code.

**CQ9 `v8-cq-filters-memories`** (Sonnet, effort medium; wave 2; after CQ1, CQ5 and the wave-1 sweep results)
- Files: the filter schema module CQ5 split out (`LibraryFilter`), `src/domain/library_filter.py`,
  `src/db/queries/library_filter/{expressions.py,objects.py,__init__.py}` (`LibraryScope.faces_on`),
  `src/services/library/query.py` (`spec_of`, and the scope read), `src/services/library/timeline.py` (`filter_of`),
  `frontend/src/lib/library/libraryUrl.ts`, the filter UI chips [U: where `quality` is rendered],
  `src/domain/memory_scoring.py`, `src/services/library/memories/shots.py`, `src/db/repos/library_memory_reads.py`
  (the smile share, gated on `faces_on`), `src/schemas/curation/memories_profile.py` (`quality_smile`, default 0),
  `docs-site/docs/guides/library-memories.mdx`, `docs-site/docs/guides/library-browse-and-tidy.mdx`.
- Tests: the filter SQL (open, closed, smiling); 409 `faces_off` from the family with faces off; plan tests as
  `op_app` on the partial indexes (pending wave); memory quality with the smile term (the weight 0 default is a
  **guard**: unchanged scores); canary: faces off, traits stored, the smile share is 0.

**CQ10 `v8-cq-raw-pairs`** (Sonnet, effort medium; wave 2; after CQ1)
- Files: `src/domain/raw_pairs.py` (new), `src/domain/stack_words.py`, `src/schemas/curation/library_curate.py`
  (`StackReason`), `src/services/library/stack_chain.py` (`after_image_run`, new `after_time_change`),
  `src/db/repos/library_raw_pairs.py` (new), `src/services/library/raw_pairs.py` (new),
  `src/db/repos/library_stacks.py` (the unranked reasons), `src/domain/cleanup.py`, `src/domain/cleanup_words.py`,
  `src/services/near_duplicates/grouping.py`, `src/db/queries/library_filter/stacks.py`,
  `docs-site/docs/guides/library-curate.mdx` (stacks section).
- Tests: section 7.

**CQ11 `v8-cq-box-exposure-kernel`** (Sonnet, effort high; wave 2; **its wave's only kernel writer, after K2 and CQ2**)
- Files: `engine/crates/frame_engine/kernels/signals.cu`, `engine/crates/frame_engine_cubins` (regenerated),
  `engine/kernels/frame_cubins.toml`, `engine/crates/frame_engine/src/kernels.rs` (930 lines: the new host function
  goes in a new submodule by concern if the file would pass 1,000), `branches/detect.rs`, `photo/photo_pixels.rs`,
  `contracts/json/frame_engine_v1.json`, the output-name module CQ2 split out of `frame_engine_wire.py`.
- Build once in the lane: `cargo xtask kernels frame-cubins`, then `check --rebuild` (byte for byte).
- Tests: the host emulation counts exactly (red first); the contract name; device exactness owed to the wave.

**CQ12 `v8-cq-camera-clock`** (Sonnet, effort high; wave 3; after CQ10)
- Files: revision `0084_camera_clocks` (`versions/`, `schema_0084/`, `tests/db/_schema_head.py`), a new
  `src/db/models/camera_clocks.py` (registered in `src/db/models/__init__.py`) and its registries (section 8),
  `src/domain/camera_clock.py` (new), `src/domain/fold_photo.py`, `src/db/repos/photo_state.py`,
  `src/db/repos/camera_clocks.py` (new), `src/services/library/camera_clocks.py` (new), the job in the existing
  `src/config/job_kinds/library_metadata.py`, `src/config/task_routes/library_metadata.py` and
  `src/tasks/library_metadata.py`, `src/routers/curation/library_cameras.py` (new),
  `src/schemas/curation/library_cameras.py` (new), `src/services/library/operations.py` (undo branch),
  `src/domain/library_operations.py` (kind and sentence), `tests/curation/cross_project_leak/_route_bodies.py`,
  frontend `CameraClocksPanel.svelte` and the metadata page, `docs-site/docs/guides/library-settings.mdx`.
- Tests: section 8.

**CQ13 `v8-cq-focus-ui`** (Sonnet, effort medium; wave 3; after CQ5, CQ6, CQ7 and CQ8; never in parallel with PV10)
- Files: the focus route (in `src/routers/curation/library_photos.py` beside the detail, or a new module),
  `src/services/library/focus.py` (new), the `CompareMember.facts` additions (eyes, smile, cause; gated on `faces_on`),
  `FocusOverlay.svelte` (in the overlay slot), the viewer chrome (overlay toggle, the History entry, the eyes and smile
  chips in the info panel from served facts), `CompareView.svelte` (facts), `CullingScreen.svelte` (the History
  entry), `src/config/keymap_actions.json`, `keymapFallback.ts` (`library.viewer_focus_overlay` key `o`, and
  `library.undo_last` keys `ctrl+z`, `meta+z`, which calls CQ6's `undoLast`), `iconRegistry.ts` (`Focus`),
  `make contracts`, `tests/curation/cross_project_leak/_route_bodies.py`.
- Tests: route (404 `grid_absent`, faces off and in-app-covered faces give no face regions, bounds, the leak sweep);
  canary for compare facts with faces off; vitest for the overlay transform; the keymap parity test; browser check in
  the wave.

**CQ14 `v8-cq-box-quality`** (Sonnet, effort medium; wave 3; after CQ11)
- Files: revision `0085_box_quality` (`versions/`, `schema_0085/` with the concurrent indexes, `src/db/models/items.py`
  `Detection`, `src/db/models/boxes.py` `RegionBox`, `tests/db/_schema_head.py`); section 11's write, filter and
  words files (`ingest_gpu_decode.py` is 752 lines: its new reader goes beside `box_var` only if the file stays under
  1,000, else in a new module by concern); `docs-site/docs/guides/projects.mdx`,
  `docs-site/docs/guides/multi-box-regions.mdx`.
- Tests: section 11; an offline statement test of 0085.

**CQ15 `v8-cq-workspace-faces`** (Sonnet, effort high; wave 3; after CQ7, CQ14, PV3 and the owner's answer to question 3)
- Files: `src/domain/processing_choice.py` (`face_traits`, `KIND_ALLOWED`, `switch_needs`), `src/domain/item_filter.py`,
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
| Q0 (R5c re-fit) | now, CPU, before CQ1 starts | section 3.1 | registered there |
| QD0 (whole `faces_soft` rule) | after CQ2 merges, CPU (grid on the host reference `host_sums`) | section 6 | registered there |
| A-R3, A-R4, A-C1, Q3 (pipeline equivalence, size sweep, smile) | wave-1 sweep, GPU 0 or 1 | section 3.3 | there |
| QB (Eyeblink8 frames and bursts) | wave-1 sweep, GPU 0 or 1 | section 3.3 | there |
| Grid exactness on the device | wave-1 sweep | each cell against the host reference of the same rectangle with the same mirroring, on 200 `coco_va_200` photos | exact |
| Box exposure exactness | wave 2 sweep | `exposure_rects` device against host on COCO boxes | exact |
| Speed: expressions | quiet window, ABAB | plan `full` with and without `expressions` on COCO 2,000 and the 200-photo set P slice; card time per judged face at batch 1, 8, 32 | the stage adds at most **3 %** of plan `full`'s card time per photo (about 0.75 ms on today's 24.8 ms [E, 00_plan §3]) and photos/s not below `full` minus the A-against-A spread minus 3 % [P], the spread measured in the same window. A miss means one optimisation lane (graphs, batch), then report |
| Speed: grid | same window | `signals` with and without the grid | at most 0.1 ms card time per photo [P]; a miss opens the `lap_grid` kernel card |
| Speed: export tags | wave 2 sweep (no GPU) | zip of 1,000 COCO photos, `embed_tags` on and off | photos/s with tags at least half of without [P]; reported |
| Speed: camera clock apply | wave 3 sweep | 100,000-photo synthetic library on the test stack, one body | the apply job finishes in at most 5 minutes [P]; reported per 1,000 photos |
| Plan tests | every wave's DB tier | every new query, as `op_app` (`tests/db/_app_plan.py`): the compare read (CQ5), the focus read (CQ13), `member_facts` with `photo_face_traits` (CQ8), the memory facts with the smile share (CQ9), the expressions filter on each partial index (CQ9), the absent-row selector (CQ7), the raw-pair candidates (CQ10), the cameras list, the dry-run count and the clock re-fold read (CQ12), the operations list with `kinds` and `mine` and the operation detail (CQ6), both box filters (CQ14) | named index used, no sequential scan of a large table, no JIT |
| Immich | the comparison run of plan 10 §5.4 | `default` cell re-measured (now with `expressions` and the grid); the `stage-matched` cell (`photo_library`, which holds no `expressions`, section 3.5) unchanged by this plan | `stage-matched` not slower than before; `default` reported with the stage cost from `scripts/bench/stage_cost.py` (new cell "full minus expressions") |
| UI | every wave with frontend | viewer, compare, overlay, history, camera clocks, filters: full-page screenshots desktop and 430 px, viewed | buttons work, served words, Lucide icons, no emoji |

`docs/market/11-photo-library-apps-comparison.md` rows I4 ("closed eyes and smiles not built"), B9, O2 and O3 are
updated from the wave's evidence, not before.

## 16. Owner questions (each with a recommendation)

Answered by the decisions of 12 Dec 2026 and removed: the second eye-state set (HUST-LEBW is out; QB uses Eyeblink8),
and every section 12 extra (after 0.8.0, filed as GitHub issues). Still open:

1. **If the eyes step fails** (Q0, a Q3 eyes row, A-C1 or QB frames below its bar), what ships? *Recommended, and the
   plan's default under the 12 Dec measurement rule unless you object:* the eyes score is stored and used only by the
   best-pick tier (default weight 1 only if QB bursts passes, else 0); the "Eyes closed" culling reason and the eyes
   filter are not built; no bar is moved; smile ships with its ranking weights at 0. The alternative (ship the reason
   labelled "may be wrong") contradicts the registered-bar rule.
2. **Favourite and reject in exported copies.** XMP has no favourite field; `xmp:Rating` defines -1 as rejected.
   *Recommended:* favourite writes Rating 5, reject writes Rating -1, a pick writes nothing, so Lightroom, digiKam,
   Capture One and Immich all see them. No star ratings enter the app (your decision stands).
3. **Face filters in projects** need faces in a workspace, which is off-limits today. *Recommended:* an opt-in
   workspace stage `face_traits` (face boxes plus eyes and smile, no identity vector, no people), off by default,
   under `OP_FACES_ENABLED` and the faces purge (section 3.6).

## 17. Sources

Repository (read at `8584f17d16`): every file named above; `docs/research/photo_quality_eval.md` (R5, R5b);
[plate_reading_plan.md](../plate_reading_plan.md) §5.2; [08_raw_and_formats_plan.md](08_raw_and_formats_plan.md) §4.9;
[10_selectable_pipeline_plan.md](10_selectable_pipeline_plan.md) §3, §4, §5.3, §5.4;
[11_build_test_once_plan.md](11_build_test_once_plan.md) §2.1; [12_native_fusion_plan.md](12_native_fusion_plan.md)
§7 (K2); [13_video_stage_choice_plan.md](13_video_stage_choice_plan.md); [14_tracker_reid_plan.md](14_tracker_reid_plan.md)
§9 (TK6a, TK6b, TK11a); `15_plates_vehicles_privacy_plan.md` §4.1, §4.2, §4.7,
§4.10 to §4.12, §7, §8 (read at `f94c2c7bdc` on `int/v080`);
[docs/market/11-photo-library-apps-comparison.md](../../market/11-photo-library-apps-comparison.md);
[sharpness_thresholds.md](../../research/sharpness_thresholds.md); the Immich study of 26 Nov 2026 (private, not
quoted); the competitor and market research of December 2026 (private, another repository; only public vendor pages
are cited below).

Models, licences and conversion (read 12 Dec 2026):
- MediaPipe Face Landmarker guide (models, input sizes, 52 blendshapes, the left and right note):
  https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker
- Google's model cards (the licence evidence, section 3.2):
  https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf ,
  https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Blendshape%20V2.pdf ; the bundle:
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
- litert-community model card (cites the same PDFs; out-of-scope uses):
  https://huggingface.co/litert-community/MediaPipe-FaceLandmarker
- Blendshape V2 input and output shapes (input `input_points` [1, 146, 2], output [52]), a reference only, no weights
  taken: https://github.com/PINTO0309/PINTO_model_zoo/tree/main/390_BlendshapeV2
- Member hashes of the bundle (a sanity check only, no weights taken): https://huggingface.co/thedemons/mirayu-models
- MediaPipe graph sources (the crop rule and the 146-point subset, read by CQ2 at a pinned tag):
  https://github.com/google-ai-edge/mediapipe/tree/master/mediapipe/tasks/cc/vision/face_landmarker
- The TFLite flatbuffer schema (file identifier `TFL3`):
  https://github.com/tensorflow/tensorflow/blob/master/tensorflow/compiler/mlir/lite/schema/schema.fbs ; LiteRT's
  generated reader `ai_edge_litert.schema_py_generated` in the published wheel, used as
  `from ai_edge_litert import schema_py_generated` in LiteRT's own issue reproductions (for example
  https://github.com/google-ai-edge/LiteRT/issues/10745); `ai-edge-litert` 2.4.1: https://pypi.org/project/ai-edge-litert/ ;
  LiteRT: https://ai.google.dev/edge/litert
- Why not tf2onnx (Python 3.10 to 3.12, TensorFlow 2.13 to 2.15, opsets tested): https://github.com/onnx/tensorflow-onnx ,
  https://pypi.org/project/tf2onnx/

Evaluation data (read 12 Dec 2026; measurement only, nothing committed or redistributed):
- Eyeblink8, direct download, "All data available here is under GPL3 license": https://www.blinkingmatters.com/research ;
  the authors' page ("Eyeblink8 dataset (under GPLv3 licence)"): http://www2.fiit.stuba.sk/~fogelton/acvr2014/index.html
- MRL Eye Dataset, not used (no licence stated): http://mrl.cs.vsb.cz/eyedataset.html
- CEW and WIDER FACE, as R5 used them; their licence lines are recorded by the coordinator before scoring (section 6).
- HUST-LEBW and mEBAL are not used (released on request only).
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
  licence (a three-clause BSD text; npm `openseadragon` 6.1.1 declares `BSD-3-Clause` and no dependencies):
  https://openseadragon.github.io/license/ , https://registry.npmjs.org/openseadragon/latest

Cull tools (public vendor pages, for the gaps of section 12):
- Narrative Select (Close-ups, Scenes, Survey): https://narrative.so/select
- Capture One culling (Face Focus at 100%): https://support.captureone.com/hc/en-us/articles/7185822431645-Culling-images
- darktable culling mode (synchronised zoom and pan): https://docs.darktable.org/usermanual/5.6/en/lighttable/lighttable-modes/culling/
- Lightroom Classic assisted culling: https://helpx.adobe.com/lightroom-classic/help/assisted-culling.html
- Lightroom Classic metadata actions (Edit Capture Time): https://helpx.adobe.com/be_en/lightroom-classic/desktop/organize-photos-in-lightroom-classic/metadata-basics-actions.html
- Photo Mechanic preferences (RAW+JPEG as one thumbnail): http://wiki.camerabits.com/en/index.php/Preferences
- FastRawViewer (focus peaking, compare): https://www.fastrawviewer.com/
- Sift (eye zoom, 2 to 4 synced compare): https://github.com/kinyokun/sift

## 18. Review resolution (fix pass, 12 Dec 2026)

Every BLOCKING (B) and SHOULD-FIX (S) item of the independent review, checked against the code with `rg` before the
change, and the NITs (N) taken. "Decision" rows are the coordinator's and owner's decisions of 12 Dec 2026.

| Item | Change | Where |
|---|---|---|
| B1 migration number taken | Numbers reserved: TK11a 0080, PV0 0081 and 0082, plan 17 0083 to 0086, one per lane that uses it; the coordinator relinks `down_revision` and renumbers at merge; the four places a number lives are named. Plan 15 §7 still says 0080 and 0081: the coordinator renumbers PV0 at its merge (this pass edits only plan 17) | §0, §13, §14.1 |
| B2 keymap source wrong | `src/config/keymap_actions.json`, `make contracts`, `keymapFallback.ts`, the parity test; compare reuses `library.pick` and `library.reject` | §4, §5, CQ5, CQ13 |
| B3 `rg eyes_open` cannot be empty | The acceptance command excludes `schema_0010/` and `schema_0083/`; the fold oracle is frozen and off the list; `head.sql` is the coordinator's; `faces_drawn.py` dropped | §2, §13, CQ1 |
| B4 tf2onnx cannot run in the export image | The converter reads the `.tflite` flatbuffer through `ai_edge_litert.schema_py_generated`; one new pin `ai-edge-litert==2.4.1` (plus exact transitive pins) in `requirements-export.txt` and `requirements-test.txt`; no TensorFlow, tf2onnx, ONNX file or protobuf change; licence evidence from Google's own card PDFs with sha256 | §3.2, CQ3, §17 |
| B5 `expressions` breaks the stored choice with faces off | A stage that needs a switch (`switch_needs`) on PV3's `Switch` API: stored, dropped on read while faces is off, refused above the ceiling, ignored by preset naming; `FACE_BRANCHES` and `ALLOWED['library_ingest']` gain it; CQ7 and CQ15 after PV3 | §3.2, §3.5, CQ7, §14.1 |
| B6 no analyser kind, ledger kind or scope | Analyser kinds `face_expressions` and `focus_grid` (0083 widens the check), ledger kinds of the same names, scopes `expressions` and `focus`, a new `analysis_absent` selector beside `photos_not_run`; the grid does not join the signals analyser (video stills share it) | §3.4, §3.5, §6, CQ7 |
| B7 counts and grid on `photo_signals` | New tables `photo_face_traits` (one writer: expressions) and `photo_focus_grids` (signals write, own analyser), both cascade from `photos`, in `CATALOGUE`; `photo_signals` unchanged | §3.4, §6, §13 |
| B8 `library_organise.py` at 989 lines | CQ5 splits the photo-detail and filter models out first; new models in `library_photo_detail.py` and `library_compare.py`; CQ2 splits `frame_engine_wire.py`; CQ7 splits `engine_inference.py`; `kernels.rs`, `wire/plan.rs`, `families.rs`, `device.rs`, `ingest_gpu_decode.py` named with their split rule; `PhotoViewer.svelte` split into stage and chrome | §2, §4, CQ2, CQ5, CQ7, CQ11, CQ14 |
| B9 plan 15's rules not applied to exports | CQ4 starts after PV12; source is PV12's burned copy when a redaction applies, else the original read-only; names and regions only with faces on, the `exports` faces action `show` and a location choice other than `strip`; GPS only under the location choice; `strip` writes no tag; the `.xmp` sidecars follow the same builder | §9, CQ4, §14.1 |
| B10 `raw_pair` would be ranked and merged | `library_stacks.py`, `cleanup.py`, `cleanup_words.py`, `grouping.py`, `library_filter/stacks.py` treat it as `edited_copy`; red-first tests | §7, CQ10 |
| B11 wrong or unverified names | `op_api/src/photo_path/sidecar.rs` and `wire.rs`, `_zip_world.py`; `landmark_crop` is new beside `warp_params`; `lap_sums` pixels on the host; the per-cell exactness test replaces the sum invariant; `faces_on` in `LibraryScope` with 409 `faces_off`; `ScanFace` already registered; `CullingWeights` and `member_facts` in CQ8; events re-opened with `forget_ledger(..., 'events')`; the editor's four levels; registrations (`table_use.py`, storage plan, schema test, `_pg_rows.py`, `_route_bodies.py`, `RULE_FIELDS = ()`, no phone mark); `photo_detail.py` exists | §1, §3.2, §3.5, §4, §6, §8, §9, cards |
| B12 CQ2's file list incomplete | `photo/device.rs`, `kernels.rs::quality_sums`, `src/stub.rs`, `signals_tests.rs`, `quality_tests.rs`, `frame_engine_contract.py`, `stage_cost.py`; parity rows as a new profile in `parity_gates.json`, none edited; no `tolerances.toml` row (no kernel) | §3.2, §3.3, §6, CQ2 |
| S1 privacy: data survives faces off | Every reader gated by one `faces_on` read per request or job, with a canary per reader (filter, memories, `member_facts`, culling, compare facts, focus targets, focus regions, operation detail) | §3.7 item 3, cards |
| S2 in-app redaction | A face whose `in_app` action is not `show` is no focus target, compare subject or overlay region | §3.7 item 8, §4, §6, CQ5, CQ13 |
| S3 RLS and `project_tx` | The apply job, dry run, `clock_from_pair` and the cameras read run in `project_tx`; `camera_clocks` registered | §8 |
| S4 indexes and plan tests | No new index for operations (existing two) or raw pairs (edited-copy pattern on `ix_photo_state_taken`); cameras list is a loose index scan without counts, counts only in the dry run; every new read has a named plan test | §7, §8, §10, §15 |
| S5 erase and purge | Catalogue rows for the two new tables (none for new columns); the faces purge deletes `photo_face_traits` and the expressions ledger rows in the same chunk; `camera_clocks` cascades from `projects`; `camera_key` never leaves the server | §3.7, §8 |
| S6 lock rule and refresh | Drawn faces (no landmarks) are not judged; `_face_rows` writes scores in the same row or leaves the columns out of the update | §3.2, §3.5, CQ7 |
| S7 culling cursor and labels | `_PASSES` order, `Verdict.earlier` labels, `SORT_ID` changes | §3.5, CQ8 |
| S8 class identity | Unchanged (already by name) | none |
| S9 blur cause unmeasured | QD0 registers the whole `faces_soft` rule with WIDER FACE truth for both halves; `subject_soft` and `all_soft` are words only | §6 |
| S10 smile unmeasured on bursts | `smiles` tier and memory `quality_smile` default 0; measurement filed after 0.8.0 | §3.5, §12 |
| S11 migration safety | 0079 pattern, idempotent steps, downgrade re-adds `eyes_open`, concurrent indexes on `detections`; no dormant schema (one revision per using lane) | §2, §11, §13 |
| S12 contracts and docs | Each route lane runs `make contracts`; keymap and engine contracts named; every docs-site page named in a card checked to exist (the metadata guide does not, so CQ12 uses `library-settings.mdx`) | §13, cards |
| S13 frontend licence | OpenSeadragon 6.1.1 `BSD-3-Clause` read from npm; `ATTRIBUTION.md` entry in CQ5 | §4, CQ5, §17 |
| S14 locked photo and other project | The detail route's locked rule reused; another project's id is 404; routes join the leak sweep | §5, §6, §13 |
| S15 tags and the read-back checks | `PersonInImage` is new; a `drop` copy with GPS in a tag set is refused | §9 |
| S16 clock vs batch shift; effective time | A paragraph on the batch shift; the raw-pair rule reads the effective `photo_state.taken_local` | §7, §8 |
| S17 raw-pair misses | Unchanged; counted in the job result | §7 |
| N1 branch counts | `BUILT` 10 to 11 and `STAGE_BRANCH` (28) with its Python twin | §3.2, CQ2 |
| N2 00_plan table lacks plan 17 | Not edited in this pass (scope: this plan and the design README only); for the coordinator | report |
| N3, N4, N5 | Confirmed names, no change | none |
| Licence NIT (WIDER FACE, CEW) | Licence lines to be recorded by the coordinator before scoring; both pages unreachable in this pass | §6, §17 |
| Decision 2 scope frozen | Section 12 rows are after 0.8.0, filed as GitHub issues; no lane builds them | §0, §12 |
| Decision 3 datasets | HUST-LEBW and mEBAL out; QB on Eyeblink8 (GPL3 page, direct download); MRL not used (no licence stated) | §3.3, §17 |
| Decision 4 measurement | Q0 called a re-fit and second look, halves not independent; Q3 a pipeline-equivalence check with a size sweep and the crop-parity row A-C1; the fix lane constrained; QD0 the whole rule; smile weights 0; no bar widened | §3.1, §3.3, §6 |
| Decision 6 ordering | CQ7 and CQ15 after PV1 and PV3; CQ2 after K2, F5, TK6a, out of `net/cuda` and `engine/kernels`; CQ5 before PV10 with the redaction slot; CQ5 and CQ6 share no viewer or culling file; CQ12's kind in `library_metadata` modules | §14.1 |
| Owner question 4 | Removed (answered by decision 3) | §16 |
