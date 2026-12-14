# Plate reading in the Library and the Projects workspace, a shippable plate detector, and the chapter 3 close-out

Status: **built and merged; kept as the design the plate plans cite** (checked 14 Dec 2026, `int/v080` at `b426208575`). Built: the write gate and purge, the schema, the reader pair, the library pass (`src/services/library/plate_pass.py`), reads, search and settings, the plate detector (`models/plate_detector`, `docs/research/plate_detector_eval.md`) and the user guide (`docs-site/docs/guides/plate-text.mdx`). The feature was renamed from identity text to plate text (`v080_rust/plate_names_rename_plan.md`) and continued in `v080_rust/15_plates_vehicles_privacy_plan.md`; read old names in this file through that rename. Not built: the conditional lanes L18-W3 (reader fine-tuning) and L18-R5B-DEL, and the HUST-LEBW eyes-closed arm of L18-R5B (no fetch script exists; eye state is plan 17's CQ lanes). Plan of 5 December 2026, revised the same day after an independent review and the owner's reading
decision. Written as if nothing were built. Base: `int/consolidate` at `0cc2ebbfc` (the deployment profiles plan
is merged). This file is written for an implementation agent with no conversation memory. Every name below
was read from the code at that commit. A name marked "(new)" does not exist yet.

**Owner decisions of 5 December, built in (they are not questions in section 8).**

- **Two readers, side by side.** A plate is found by our own open detector and read by the dedicated plate
  reader (`fast-plate-ocr`, Triton model `identity_text_reader`) and by PP-OCR, both on the same cut. When
  the two agree, the reading is marked confident. When they disagree, it is flagged for review and both
  texts are shown. When the plate reader is not installed (its weights have no stated licence), PP-OCR
  reads alone and the screen says so (section 2.3).
- **Free and open source; licences are shown with notices.** Each model's licence appears in the docs, the
  attribution file and the install and first-boot notices (the deployment plan's licence table, its
  sections 9.2 and 10.5). The plate reader stays an opt-in group until its weights' licence is known.

**What the independent review of 5 December changed** (each finding was checked against the code before
it was applied):

- The engine has no box-to-text chain, so the pass is a region call, an engine cut call and reader calls,
  with bounds (2.2).
- The write gate did not close a library, and the purge needed an active profile. A first lane, `L18-G0`,
  marks a library for both and runs before anything else is written (2.4).
- Whole-photo copy text already stores, shows and searches plate characters. What happens when plate
  reading is off is designed in 2.5 and is an owner question.
- Fuzzy search is one edit in the workspace; two edits are a new indexed design (2.6).
- Model loading, the idle-unload allow-list, readiness and the ONNX release asset use the deployment
  plan's mechanisms and lanes, and the lanes are ordered after theirs (2.8, 4.4, 6).

## 0. The user's job, and what this plan adds

OpenProcessor with Cropwright is a self-hosted photo Library (like Apple Photos) plus a Projects
workspace. In the workspace, a detector finds objects, the person labels their own classes cluster by
cluster, then trains and promotes a model. The owner's end goal for the workspace includes vehicles
(make and model). On 5 December the owner asked for plate reading in both places, the library and the
project space, so that the plates of the cars in the photos can be read. He also asked that every open
item from the chapter 3 research be finished in this chapter's work: set up, processing and complete in
the code base.

| Part | What a person gets | Section |
|---|---|---|
| Library | They turn on "Plate text" for a library. Each vehicle in a photo gets its plate box, and the text is read from it by two readers. They can search a plate (exact, a fragment, or up to two wrong characters), see the box, the text and whether the readers agree in the photo's info panel, and correct or remove a reading. Nothing reaches a share, a guest or an export. A purge erases it all | 2 |
| Workspace | The plate example profile works end to end: it runs our detector, then both readers. Readings show in review and can be edited. The vote is available. An export can carry the text if the person asks for it | 3 |
| Plate detector | A plate detector we trained on public data with our own trainer. It ships under its own licence with its attribution and installs as one model group | 4 |
| Chapter 3 close-out | Run R7's private-set half; a second eyes-closed run (R5b) on a public face-burst set; the search decision of R3, cited where the code applies it; an archive of the raw research outputs | 5 |

Not in scope, now or later (owner, 5 and 18 November): a lookup from a plate to a vehicle record, an
owner or a person. No lane builds it and no code calls a service for it. Blurring a plate in a served
picture is also out (it would be a new engine output).

Naming rule (chapter 5, decision D10, enforced by `scripts/codegen/check_naming_leaks.py` scan B):
code identifiers, tables, routes, wire fields and model names say `identity_text`. Never write the
two-word US term for the plate as one identifier, and never use a `plate`-prefixed snake_case literal.
"Plate" appears only in prose, docs and served sentences. The new detector is the Triton model
`identity_text_detector` (new), the twin of `identity_text_reader`. In new text "library" means a
project of kind `library` only; the identity-text code docs often say "library" for any project.

## 1. What exists today (verified at `0cc2ebbfc`)

### 1.1 Run R7 decision and the reader

- [plate_reading_eval.md](../research/plate_reading_eval.md) (run R7) is the decision record.
  - Plate boxes are read by `fast-plate-ocr` `cct-s-v2-global-model`: 401 of 444 public OpenALPR
    plates exact (90.3%, Wilson 87.2 to 92.7), +14.2 points over today's PP-OCR reader (338 of 444, 76.1%).
  - PP-OCR stays the reader of text over the whole image.
  - The set P half is parked, the confident tier is not shown, and the vote is not measured.
  - The 21 November amendment registers how set P is scored: boxes from a detector, truth from a
    two-model reference, a 200-crop public check, and bars 1 to 7.
- Triton model `models/identity_text_reader/config.pbtxt`:
  - `tensorrt_plan`, input `x` UINT8 `[3,64,128]`, outputs `indices` INT32 `[10]` and `scores` FP32 `[10]`.
  - Max batch 32, two GPU instances. Like every model it pins `gpus: [0]`; the per-card Triton generator
    of the deployment plan (its lane 3) places it, so the detector copies the same convention.
  - Built by `export/export_identity_text_reader.py`: a pinned ONNX from the publisher's release
    (`ankandrew/cnn-ocr-lp`), the graph wrapped with an argmax output, an fp32 plan.
- Selection: region profile fields `text_recognizer` (`ocr` or `line_reader`), `text_line_reader_model`
  and `text_line_reader_version`.
  - Defined in `src/config/detection_profile.py` and `src/routers/curation/_region_profile_models.py`.
  - Checked in `src/services/config_store/profile_field_checks.py` and `profile_dependency_checks.py`
    (the model must be READY on activation).
  - Planned in `src/services/engine_inference.py` (`LINE_READER_MODEL`, `line_reader_spec()`), run in
    the Rust engine `ocr` branch (`engine/crates/frame_engine/src/branches/ocr/`).
  - **The engine reads one whole picture as one line.** With a line reader "none of this runs: the
    picture is one line, read in one call" (`branches/ocr/mod.rs`, `docs/OCR.md`). The `ocr` plan has no
    region or box input, and the `region` branch only returns boxes inside each given box. Nothing
    feeds a region output into `ocr`. The product reads a box by cutting it (`ItemCuts`: one engine
    `cuts` request writes derived files, `src/services/curation/item_cuts.py`) and reading each cut with a
    separate engine call (`read_region_text`, `src/services/detection/region_text_read.py`).
  - `engine_inference.plan_models` lists the models of a plan for the on-demand load, but it ignores
    `plan.region_detector`, so today a region detector model is never loaded on demand.
- Install: group `identity_text` in `scripts/lib/model_groups.sh`, opt-in.
  - It is not in `MODEL_SETUP_ALL_GROUPS` (`preflight base yolo mobileclip faces ocr pe video`).
  - The command is `./openprocessor models install --only identity_text`.
  - Why opt-in: the weights' licence and training data are not stated by the publisher, and the owner
    has not cleared them (`ATTRIBUTION.md` weights table; `docs/OCR.md` "The opt-in line reader").
  - `INSTALLATION.md` does not list the group (a gap, fixed in lane L18-M1).
- Nothing preloads `identity_text_reader`: it is not in `docker-compose.yml`'s `--load-model` list.

### 1.2 Workspace plate text (chapter 5 lanes PT1, PT2, PT3a, PT-E, T1, all merged)

- Storage:
  - `region_boxes`, `box_texts` (primary key `(box_key, reader)`; `READERS = ('ocr','vlm','vote')`;
    `tier` `confident|partial|none`, `conf_char_min`, `n_frames`, `n_agree`; the model is named by the
    row's `analyser_id`) and `box_state`, all in `src/db/models/boxes.py`.
  - `region_text_runs` in `src/db/models/region_text.py` (`RUN_TRIGGERS = ('region_pass','reread','vote')`,
    an optional profile).
  - The trigram copy `txt.item_box_text` (one row per item: `folds` is the item's box folds joined by a
    space; GIN `ix_item_box_text_trgm`; written only by the definer function `txt.put_box_text`, read only
    through `txt.fragment_items`, `txt.fuzzy_items` and `txt.box_text_has`, each capped at 10,001 items;
    `src/db/sql/txt_search.sql`).
- The reader consensus of two readings already exists as a pure rule: `resolve_region_text`
  (`src/domain/text_consensus.py`) compares a VLM and an OCR reading (`TEXT_CHOICE_AGREE`,
  `text_disagreement`). It does not compare two machine readers; section 2.3 adds that.
- Jobs: `region_text_reread`, `region_text_vote` and `identity_text_purge` (`src/tasks/region_text.py`;
  the reread opens the engine pool with `open_pool(pool_size=2, max_concurrent=4)`). Routes are in
  `src/routers/curation/identity_text.py` and `identity_text_policy.py`.
- Search: the crops list takes `region_text`, `region_text_match` (`exact|fuzzy|fragment`) and
  `same_text_as` (`src/routers/curation/_crop_params.py`, `src/services/curation/region_text_search.py`).
  **Workspace fuzzy means one wrong character**: Damerau-Levenshtein distance at most 1
  (`distance1_variants`, `kept_folds`, `within_distance1` in `src/domain/region_text.py`). Two wrong
  characters is not an existing rule.
- Privacy:
  - The ceiling `OP_IDENTITY_TEXT_MAX_MODE` (`src/config/identity_text.py`, modes `off|raw`).
  - The per-project row `identity_text_policies` (`mode`, `raw_retention_days`; no row means `off`).
    `raw_retention_days` was stored with nothing to enforce it before L18-RET; the daily tick of 2.11 now does.
  - The write gate `src/services/curation/identity_text_gate.py` (`admit`, `texts_admitted`) and the
    mode hook `identity_text_mode.py`. **The gate strips readings only when the mode is `off` and the
    project's active region profile marks `identity_text`** (`marks_identity_text(profile)`;
    `text_admitted(mode, marked=...)`). A library has no active region profile, so for a library
    `marked` is false and every reading is admitted whatever the mode says. The same call decides
    `src/services/library/photo_text.py` (`_visible_rows`) and the project combine
    (`src/services/projects/combine/execute.py`).
  - The purge job `identity_text_purge` (`src/services/curation/identity_text_purge.py`, sinks S1 to S5:
    `box_texts`, `box_state` text columns, claim payloads, `txt` copy, whole-photo lines on a box and
    `photo_search`). It raises `IdentityTextNotMarkedError` unless the active profile marks identity
    text, and it scopes items by that profile's `parent_classes`. Its line rule is `LINE_OVERLAP = 0.5`
    (`src/db/repos/identity_text_purge.py`): a whole-photo line is "on" a box when at least half of the
    line's own area lies inside it, a box of any state counting.
  - Log redaction in `src/core/logging.py` (`REDACTED_KEYS`, `redact_identity_text`), the canary
    `tests/db/test_identity_text_canary.py`, the purge CLI `./openprocessor identity-text purge`.
  - Errors: `identity_text_off` is **400** (`IdentityTextOffError`, mapped in
    `src/routers/curation/_crop_params.py`, stated in `docs-site/docs/developer-guide/plate-text-dev.mdx`).
- Frontend: the project screen "Text on objects" with Groups, Search and Privacy tabs
  (`frontend/src/routes/p/[project]/identity_text/`), the review slot text row (`ReviewSlotPanel.svelte`,
  `IdentityTextReading.svelte`) and the region profile settings pages.
- Example profile: the plate example in `examples/region_profiles/` (the non-wheel file). It has an empty
  `detector_model`, so it runs the SAM 3 segmenter with a text prompt. It reads with PP-OCR (no
  `text_recognizer`), has no vote keys and sets `text_confident_char_min: 0.0`.
- Evaluation kit (PT-E): `scripts/bench/library_eval_identity_text.py`.

### 1.3 Library side

- One engine call per photo at ingest: `ingest_engine_plan(service, library=True)` in
  `src/services/curation/ingest_gpu_decode.py`. It adds `faces`, `face_embed`, `ocr` (whole-photo
  PP-OCRv6 copy text) and `signals`. The detector's boxes come from the same call, so a region branch
  cannot run inside them in that call.
- Detections land in `items` and `detections`, then the fold writes `item_state.detector_class_name`.
  The library's primary detector comes from `OP_INGEST_PRIMARY_*` (`yolov11_small_trt_end2end`, COCO).
- **Copy text already carries plate characters.** The whole-photo lines are stored in `text_lines`
  (`item_key IS NULL`), folded into `photo_search.doc` by `src/db/repos/search_copy.py`
  (`_REFRESH_SQL`, configuration `op_simple`) and served by
  `GET /curation/projects/{project}/library/photos/{image_id}/text` (`src/services/library/photo_text.py`,
  which hides a line on a *marked box* only). With no stored plate box and no marked profile, nothing hides
  a plate line. So today a library that never turns "Plate text" on can still find a car by its plate in
  the one search box.
- Analysis versions:
  - `analysers` and `analysis_ledger` (`src/db/models/analysis.py`, `ANALYSER_KINDS` CHECK;
    `src/db/repos/analysers.py`). The ledger primary key is `(photo_key, kind)`; an analyser's identity is
    (kind, name, version, `config_sha256`); `photos_needing` is a keyset scan of `photos` with an
    anti-join to the ledger by primary key (it does not use `ix_analysis_ledger_open`) and returns a photo
    whose ledger analyser differs or whose state is not `done`. Functions: `get_or_create_analyser`,
    `photos_needing`, `record_ledger`, `forget_ledger`.
  - A single analyser kind therefore cannot tell "the reader changed" from "the detector changed".
    Section 2.2 uses two kinds.
  - Pattern for the job: `library_meanings_build` (`src/services/library/meanings/build.py`, job kind in
    `src/config/job_kinds/library_meanings.py`; `src/config/job_kinds/` is a package) and the stage table
    `STAGES` in `src/domain/queue_words.py` behind
    `POST /curation/projects/{project}/library/stages/{stage}/run`. That job reads stored vectors and
    never calls the engine. The closest engine-calling precedent is `region_text_reread.py`.
- Libraries are guarded by `refuse_library_on_workspace_route` and `LIBRARY_OPEN_ROUTES`
  (`src/routers/curation/_library_routes.py`). `/region_profiles` and `/region_stage` are open. Every
  `/identity_text*` and `/region_text*` route is refused with 409 `project_is_library`
  (`tests/library/test_workspace_guard.py` lists them as workspace-only). So a library's effective mode is
  always `off` today, and `docs-site/docs/guides/plate-text.mdx` says "not a library one".
- The region worker (`curation-detection-worker`) is in compose profile `curation`. A library-only
  install does not run it. That is why the library pass is a library job and not the region worker.
- Settings: `src/services/library/settings.py` (`LibraryValues`, `_wire`, `patch_settings`) and the wire
  models `LibrarySettings` and `LibrarySettingsPatch`. The faces pattern: deployment switch
  `OP_FACES_ENABLED`, the library key `faces_enabled`, the served `faces_available`, 409 `faces_off`.
- Model status: `GET /curation/projects/{project}/models/status` returns `not_installed` for an
  optional model that is missing.
- Sharing is closed by construction: one read path `src/services/sharing/views.py`, closed wire models in
  `src/schemas/curation/sharing_reads.py`, the details allow-list `src/domain/share_details.py`, and the
  schema walk `tests/sharing/test_share_wire.py` with its `forbidden` set.
- Exports: the library zip (`src/services/library/zip_job.py`, sidecars from
  `src/domain/sidecar_tags.py` plus the native tag allow-list in `engine/crates/op_media/src/sidecar`), the
  standalone sidecar export with the opt-in precedent `face_regions_export`, prints captions. The
  workspace dataset export is a family of files (`export_writers.py`, `export_manifest.py`,
  `export_rows.py`, ...) and carries no text today; `src/db/repos/export_reads.py` never reads `box_texts`.
- Erasure: `src/services/erasure/catalogue.py` has `IDENTITY_TEXT_TABLES: tuple[Entry, ...] = ()`, an
  empty hook that `runner.erase_identity_text` consumes (it deletes by project, table by table). Purge
  audit rows go to `privacy_purges`, counts only.
- Accounts (chapter 13): a library has one owner (`project_members`, `membership.owns`). Others reach
  it only through shares and project roles (viewer, contributor, editor, link visitor, partner).

### 1.4 The deployment plan, as far as models are concerned

[deployment_profiles_plan.md](deployment_profiles_plan.md) is merged and owns how models load. This plan
uses its words and mechanisms and adds no second one:

- `OP_TRITON_PRELOAD` (the comma list Triton loads at start, written from the footprint table) and
  `OP_TRITON_ON_DEMAND` (replaces `OP_LOAD_PROFILE`; `model_residency.ensure_loaded` does nothing when it
  is false). Its lane 3 builds both and the readiness split of its section 6.6; its lane 4 builds idle
  unload (`src/services/models/idle_unload.py`, the explicit allow-list of base models, `OP_TRITON_IDLE_UNLOAD_S`,
  one bounded retry at the engine call site).
- Footprints `tiny|small|standard|scale` and the GPU budget table of its section 6.3 (`tiny` runs staged
  ingest: faces and OCR are follow-up passes that load their own models and let the idle unload free
  them; `tiny`'s limit is 3.2 GiB free, measured in its lane 10).
- The capability document `GET /curation/system/capabilities` (its lane 7), whose `reason` vocabulary is
  `tier_off`, `footprint_off`, `gpu_too_small`, `model_not_built`, `endpoint_not_configured`.
- ONNX release assets with each model's licence text beside them (its lane 12, its owner question 3), and
  the licence table of its section 10.5 that every image's notice screen is generated from.

## 2. Plate reading in the Library

### 2.1 Design (decisions, with the standard behind each)

| # | Decision | Why (standard or doc) |
|---|---|---|
| L-1 | Readings use the workspace tables (`region_boxes` on the vehicle item, `box_texts`, `box_state`). No new plate table. A library is **marked** as identity text by its kind, so the gate, the purge, the hide rules and the canary apply to it (2.4) | No duplicate of something that exists. The gate, purge (S1 to S5), canary, trigram search, vote and re-read already key on these tables |
| L-2 | A library job reads plates, not the region worker. Job kind `library_identity_text` (new, `src/config/job_kinds/library_identity_text.py`), queue `library`, a `Stage` entry `identity_text` (new) in `STAGES`. Two analyser and ledger kinds: `identity_text_boxes` (the detector pass) and `identity_text_read` (the reading pass) | Library-only installs do not run the curation workers. The meanings build is the documented pattern. Two kinds let a changed reader re-read stored boxes without re-detecting, and a changed detector re-detect without touching settled photos for other reasons |
| L-3 | The pass is **three bounded engine requests, not one** (2.2): a `region` call over the stored vehicle boxes, an engine `cuts` call for the plate boxes, and reader calls per cut. A new Rust "read the boxes a region call found" chain is not built now | The engine has no region-to-reader chain (1.1). The Rust chain would change the engine wire and the plan for a background stage that touches only photos with vehicles; ingest speed (photo in to stored and findable) is untouched either way. Reopen it only if G-9 shows the cut and reader calls dominate the pass |
| L-4 | Two readers on every plate cut: the plate reader (`identity_text_reader`) and PP-OCR. Agreement marks a reading confident; disagreement flags it; with the plate reader not installed, PP-OCR reads alone and the screen says so (2.3) | Owner decision, 5 December. PP-OCR is Apache-2.0 and ships. R7 measured both: 90.3% against 76.1% exact on public plates |
| L-5 | The detector is required. Without `identity_text_detector` the feature is unavailable: the setting cannot be turned on, the job's reading pass refuses, and the screen says why and gives the install command | Fail closed (project rule) |
| L-6 | Plate reading is **on by default** (owner decision, 6 Dec; it replaces the off-by-default rule of 5 Dec). A library, and a workspace, with no `identity_text_policies` row reads and stores plate text (mode `raw`) while the deployment ceiling `OP_IDENTITY_TEXT_MAX_MODE` (default `raw`) allows it; the ceiling `off` forces it off everywhere. The person can turn it off in Settings > Privacy (the row `off`), and the purge removes what is stored. The box pass and the reading pass both run by default. The reading is ordinary data of the person's own photos | Owner decision of 6 December: licence plates are in the images, and the person owns and uses these photos locally; only what leaves the owner's hands (a share, an export) is controlled (L-7) |
| L-7 | Plate text is visible to the people the library already serves, by their existing role (owner decision, 6 Dec). It is a field of a share, link, partner or guest answer, or a share zip or sidecar, only when that share's own switch "include plate text" is on (off for a new share; the switch needs a stored per-share flag, so it is a schema lane, not built by the lane that made the default). It is never in a send-to-project, a print or a log, and an export carries it only with the explicit include option. It can be erased (one route, one CLI). (2.7) | The share wire is closed by construction; extend the forbidden set and the canary rather than add a filter |
| L-8 | Correction is a person's claim (`box_text_set`, the existing workspace claim kind) through `src/services/record/human.py`. Removing a wrong box is the existing box reject. Drawing a missed box is `box_created` | The lock rule: automated writers never overwrite a person's text or box (`src/clients/occ_locks.py`, fold rank) |
| L-9 | Re-run on version change, by kind. Boxes: a changed detector, input size, floor or vehicle floor re-runs the box pass (the analyser config hash covers them). Reading: a changed reader set (the plate reader installed or removed, or a new reader version), PP-OCR version or text rules re-reads the stored boxes only. When a box pass changes a photo's boxes, it reopens that photo's reading ledger row (`forget_ledger`) | The library's analysis-version pattern (`places`, `meanings`) |
| L-10 | Bounded GPU cost (2.8) | Bounded work everywhere (`~/.claude/rules/api.md`) |
| L-11 | A reading is **confident** only through agreement of the two readers, never through a per-character probability cut. The vote is off until R7's set P half measures it (5.1) | Owner decision of 5 December replaces R7's registered per-character cut (the R7 note records the change before anything is scored) |
| L-12 | Plate text is **ordinary searchable text of the library** (owner decision, 6 Dec; it replaces the plate-search-path-only rule). The folded `box_state` text of a photo's boxes is part of `photo_search.doc` (`src/db/repos/search_copy.py`), so the library's word search and the text filter find it; `apply` rebuilds the document of a photo whose box text can change and the purge rebuilds it after removing the readings. The typed-plate search path (2.6) stays for exact, fragment and fuzzy matching | The person's own photos are fully searchable. The extra sink is covered by the purge's `photo_search` count and by a plan test |

### 2.2 The library pass (lane L18-L1)

The job pages `photos_needing` for photos (not videos) in key order, 500 per page, holds no transaction
across an engine call (LANE_RULES 3.10), is pausable, resumes from the ledger, keeps counts and codes only,
and retries when the engine is down. Finishing "with nothing" while the engine is down would fail open.
It opens the engine pool like `src/tasks/region_text.py` (`open_pool(pool_size=2, max_concurrent=4)`),
reuses `region_text_reread.py` as its engine-job reference, and the lane writes
`src/tasks/library_identity_text.py` (new) and `src/services/library/identity_text_pass.py` (new).
Any helper the job needs from `scripts/` (the reference writer is `scripts/curation/worker/bulk_writer.py`)
moves to `src/services/` in the lane's first commit; `src` never imports `scripts`.

Database statements are set-based, one per page, never per photo: the parent boxes
(`item_state` joined to `items` with `photo_key = ANY(:photos)`), the stored plate boxes and readings of the
page (`box_state` by item keys), the policy row (read once per page). Only the readings route reads one photo
at a time, and that is one photo.

**Pass A: boxes (`identity_text_boxes`), every mode, only when the detector is installed.**

1. Parent boxes: the photo's items whose `item_state.detector_class_name` is `car`, `truck`, `bus` or
   `motorcycle` (the COCO names the primary detector stores; the lane checks the stored names on a real
   ingest before relying on them), whose **long side is at least `IDENTITY_TEXT_VEHICLE_MIN_PX` native
   pixels** (a constant in `src/config/`, set in section 4.3). At most 16 boxes per photo, largest first.
   A photo with no parent box is settled `skipped`, with no engine call.
   **Change, 6 Dec 2026 (ch18 gate B3).** The vehicle search alone found 230 of 443 OpenALPR plates (EU 4 of
   108: a 576 x 432 photo's car is never 534 px long), against 0.95 for the detector on whole photos (R-DET).
   So every photo with a vehicle item (any size) is also searched whole, letterboxed to the detector's 640
   input as R-DET measured it, in the same engine call as the vehicle cuts (the whole photo is the last
   region). Vehicles at least the floor long are still cut out. A whole-photo plate overlapping a cut's plate
   by IoU 0.5 or more is that plate (the cut's is kept); any other is stored, clipped, on the smallest vehicle
   holding at least half of its area; one in no vehicle is counted `outside_vehicle` and not stored, because
   every stored plate hangs on a vehicle item (readings, edits and search name it). The constants
   `IDENTITY_TEXT_DUPLICATE_IOU` and `IDENTITY_TEXT_IN_VEHICLE_MIN` are in `src/config/library_identity_text.py` and in the
   box analyser's parameters, so the change searches every photo again.
2. One engine call through the product's existing `RegionDetector.detect_batch_multi`
   (`src/services/detection/cascade_detect/region_detector.py`: plan `region` only,
   `RegionDetectorSpec(model='identity_text_detector', input_size=640, letterbox_fill=114,
   confidence_floor=<fitted, 4.3>, output='fused')`, with the call's `deadline_s`). The library builds the
   detector from a built-in `DetectionProfile` constant (new, in `src/config/`, values copied from the
   shipped `config.pbtxt` and the registered operating point, never guessed), not from a stored profile.
3. Keep at most 2 plate boxes per vehicle, by score. Write them in one transaction through
   `src/services/record/apply.py` as machine `region_boxes` on the vehicle item with `detector` = the
   analyser name and **no text**, then refresh the photo's search document (the exclusion rule of 2.5), then
   `record_ledger(..., kind='identity_text_boxes', state='done')`. If the photo's boxes changed, reopen its
   `identity_text_read` ledger row.
4. A person-rejected box is never recreated and a person-drawn box is never replaced (the rules
   `region_text_reread.py` already follows).

**Pass B: reading (`identity_text_read`), only while the effective mode is `raw`.**

1. Work: photos whose box ledger row is `done` and that hold at least one stored plate box whose height is at
   least `IDENTITY_TEXT_READ_MIN_PX` native pixels (the constant of 4.3; a smaller box stays as a box with no
   reading). At most 16 plates per photo, highest score first. A photo with no such box settles `skipped`
   with no engine call.
2. Per vehicle item: `ItemCuts.load(boxes)` (one engine `cuts` call; the engine cuts and encodes, Python
   opens no picture) with the plate boxes in the vehicle's own frame, exactly the frame the `region`
   branch answers in.
3. Per plate cut: the shared pair read (2.3). It is the one function the region worker, the re-read job and
   this job call; there is no second implementation.
4. Write in one transaction through `apply`: `box_texts` rows (reader `line_reader` and reader `ocr`), the
   folded box (text, tier, agreement), the `txt` copy, then `record_ledger(..., kind='identity_text_read',
   state='done')`. `region_text_runs` rows come from `open_run` / `finish_run` with trigger `library_pass`
   (new value, B1) and no profile. A typed reading is never replaced.

**New ingest** is covered without a second call at ingest time. The commit group enqueues the stage for the
photos it stored, as the meanings stage is enqueued; the lane reads how `library_meanings_build` is
triggered after ingest and copies that trigger. It does not add a branch to `ingest_engine_plan`: the
vehicle boxes do not exist yet in that call. Every writer of whole-photo copy lines
(`text_lines` with `item_key IS NULL`: the ingest commit and any text re-read) also enqueues the stage, and
a test fails if a writer is added without it.

**Bounds** (each is a constant with a test):

| Bound | Value | Where |
|---|---|---|
| Parent boxes per photo | at most 16 | pass A step 1 |
| Plate boxes per vehicle, per photo read | at most 2, at most 16 read | pass A step 3, pass B step 1 |
| Engine requests per photo, worst case | A: 1 region call (the whole photo plus at most 16 vehicle cuts). B: at most 16 cuts calls and at most 32 reader calls (16 plates times 2 readers). The usual car photo: 1 + 1 + 2 | here |
| Deadline | every engine call carries `deadline_s` (the lane copies the region stage's value); the job has a per-page time budget and stops the page at it, leaving the rest `pending` | job |
| Concurrency and admission | `open_pool(pool_size=2, max_concurrent=4)`; engine back-pressure `OP_FRAME_ENGINE_MAX_IN_FLIGHT` (`RESOURCE_EXHAUSTED`, client backoff) | existing |
| Queue | `library`, pausable (`PAUSABLE_QUEUES`) | existing |

**The vehicle floor (decision).** A plate is about 6% (EU, 110 mm) to 8% (US, 152 mm) of a car's width in
height, so a plate 16 px high needs a vehicle about 270 px wide. A 96 px short-side floor would send most
small vehicles to the engine and produce plates of 9 to 15 px, which R7 counted as unreadable, and every
unreadable reading is junk a person must delete. So the floor is a **long-side width bound, starting at
280 px**, and the lane that sets it (L18-M1, from the note of L18-R-DET) fits it from data: the plate height
at which the readers' exact rate on OpenALPR hand boxes stays above their G-1 bars, divided by 0.06, rounded
up. Crops are **not upscaled**: an upscaled 12 px plate adds no information, and the region branch already
letterboxes a vehicle box to the detector's 640 input for finding. A plate box under
`IDENTITY_TEXT_READ_MIN_PX` (fitted by run R-DET: **32**) is kept as a box and not read. The vehicle floor `IDENTITY_TEXT_VEHICLE_MIN_PX` is fitted at **534** (`ceil(32 / 0.06)`), not 280.

### 2.3 Two readers on one cut (lane L18-P1, before the library and workspace lanes)

The rule, written once as a pure function `resolve_reader_pair` in `src/domain/text_consensus.py`
(new; it returns the same field dict as `resolve_region_text`, plus the agreement):

| Case | Stored and shown |
|---|---|
| Both read, normalised texts equal and valid by the text rules | text = that text, tier `confident`, `text_choice = readers_agree`, agreement `agree` |
| Both read, texts differ | text = the plate reader's, tier `partial`, `text_disagreement = true`, agreement `disagree`; both texts are served and the box is listed as "to check" |
| One reader only: the plate reader is not installed, or the other read nothing valid | the one text, tier `partial`, agreement `single`; the screen says "Read by PP-OCR alone" with the install command when the reader is not installed |
| Neither | no row, tier `none` |

- Normalisation is the profile's normaliser (uppercase, plate charset) through `texts_disagree`. The two
  readers see the same pixels, so their errors are correlated; agreement is therefore **measured as a tier**
  (bar G-2c) and not assumed.
- Storage: `box_texts.reader` gains the value `line_reader` (new, B1) beside `ocr` (PP-OCR), `vlm` and
  `vote`; the model and version of each row are its analyser. The fold (the closure `record/context.py`
  builds, `src/services/record/context.py`) reads both rows and calls the pair rule.
- The shared reader: `read_region_text` in `src/services/detection/region_text_read.py` gains the pair mode
  (two `PaddleOcrTextRecognizer` reads of the same cut, one with `text_recognizer = line_reader`, one general),
  used by the region worker, `region_text_reread.py` and the library pass. Profile field
  `text_recognizer` gains the value `pair` (new; `src/config/detection_profile.py`,
  `_region_profile_models.py`, `profile_field_checks.py`, `profile_dependency_checks.py`). Unlike
  `line_reader`, activating `pair` with the plate reader not installed is **allowed**: it degrades to PP-OCR
  alone and the profile status says `reader_missing` (owner decision; every other missing model still fails
  closed). `text_confident_char_min` is ignored for `pair`.
- Served words (never a string in a component): "Both readers agree", "The readers disagree: check it",
  "Read by PP-OCR alone", in `src/services/curation/identity_text_words.py`.

### 2.4 The write gate and the purge close for libraries (lane L18-G0, first)

This is the first code lane. Everything else writes through it, so it is not rewritten later.

- **One marking rule.** `identity_text_mode.py` gains `region_text_marked(session, project)`: true for a
  project of kind `library` (every library reading is an identity-text reading by construction), else
  `marks_identity_text(active_region_profile)`. The kind comes from the bound `ProjectRecord.kind` in
  requests and jobs, and from a one-row read by project id where no project is bound (the combine path
  calls `texts_admitted` for a target). `texts_admitted`, `photo_text._visible_rows`,
  `identity_text_scrub` and the purge all call it, so there is one rule. Unit tests, red first: a library
  with no policy row stores no `box_texts` row and strips a `box_text_set` claim (400 `identity_text_off`);
  the same library in `raw` stores them; a workspace without a marking profile is unchanged.
- **One purge.** The library purge is the existing `identity_text_purge` job (S1 to S5), not a second
  mechanism. For a library its scope is every item that holds a plate box or a reading (the items whose
  `region_boxes` carry the analyser name of the pass), not a profile's `parent_classes`, and the
  `IdentityTextNotMarkedError` check uses the rule above. It keeps its `off`-first rule
  (`identity_text_not_off`). `catalogue.IDENTITY_TEXT_TABLES` stays for whole-project tables only (it may
  remain empty); `erase_identity_text` is not the library purge. Test: after the purge, S1 to S5 are all 0
  (`box_texts`, `box_state` text columns, typed claim payloads, the `txt` copy, lines on a box, and
  `photo_search`).
- The purge's S5 step (whole-photo lines lying on a box are deleted and the search document rebuilt) is
  also what removes **existing stored plate text from copy text** when plate reading is off (2.5).

**Note, 6 Dec 2026 (lane L18-G0).** The owner decisions of 6 December (L-6, L-7, L-12 and "Owner answers,
6 Dec 2026") override this section where they differ, as built:

- A library with no `identity_text_policies` row reads as `raw` and **stores** readings while the ceiling
  `OP_IDENTITY_TEXT_MAX_MODE` (default `raw`) allows it (`effective_mode` in `src/config/identity_text.py`).
  The unit test above ("a library with no policy row stores no `box_texts` row and strips a `box_text_set`
  claim") is now the case of a row `off` or the ceiling `off`; with no row the reading is stored.
- `region_text_marked` is the one marking rule of the gate (`texts_admitted`), the purge scope and
  `lines_hidden`. `lines_hidden` is false in every library: the hide read of `photo_text._visible_rows`
  and the scrub of `identity_text_scrub` no longer apply to a library (its copy text is ordinary text);
  they still apply to a workspace whose profile marks identity text while its mode is `off`.
- The purge's scope in a library is every item of each chunk (no profile, no
  `IdentityTextNotMarkedError`), not only the items carrying the pass's analyser name; a library's
  region boxes come only from the plate pass, so the two scopes hold the same readings.
- The purge counts `photo_search` (the photos whose stored document differs from the one their record
  makes without the text on the scoped boxes, `search_copy.HOLDING_OBJECT_TEXT`) and rebuilds those
  documents. The `txt` copy (`txt.item_box_text`) has **no count**: the application role reaches it
  through definer functions only and none counts; the canary and the purge DB tests check it by search.
  A count needs a new definer function, which is schema work for a migration lane.
- A share whose "include plate text" switch is on serves no reading while the library's effective mode
  is `off` (readings stored before the change stay until a purge).
- **Superseded 12 Dec 2026 by plan 15b (owner decision): the weight, the two-argument function and the line-on-a-box exclusion below are removed; the word search reads every text.**
- **Decided, 7 Dec 2026 (lane c-ceilsearch, G-15; coordinator decision under the fail-closed rule): both fixes.**
  While a library is `off` with readings stored in `raw` and not yet purged (a row turned `off`, or the ceiling
  flipped and the API restarted), the word-search document still holds them.
  1. *Query side, the immediate guarantee* (revision `0067_plate_search_weight`). The text read on objects is
     stored in `photo_search.doc` under the tsvector weight `C` (`search_copy.IDENTITY_TEXT_WEIGHT`); everything else keeps
     the default weight. `op_photos_matching(query, plates)` (the definer function of 0024 with a second,
     required argument) matches `doc @@ op_search_query(query, plates)`, which with `plates = false` restricts every
     lexeme of the query to the weights `A`, `B`, `D`, so the plate text matches nothing: not alone, not in a
     phrase, not by `-word` (a negation does not reveal it). `op_search_doc(doc, plates)` is the document without
     its `C` positions, which every rank (`ts_rank`, `ts_rank_cd`) reads, so the plate text does not order the
     results either. The one GIN index `ix_photo_search_doc` serves both modes (a weight-restricted lexeme is
     rechecked on the heap row, only for the rows that already match); nothing is rebuilt when a mode changes.
     `library_scope` reads the effective mode once per request (`FilterScope.identity_text_searchable`, default `False`: a scope
     that did not read the mode hides plate text), the word filter, the exclusion rule of kind text, the ranked
     words and the core text search (`/search/ocr`) all pass it. The 0067 revision made the documents that hold
     box text again with the weight.
  2. *Background cleanup* is the one purge that already exists, not a second: `change_policy` queues
     `identity_text_purge` when a library turns `off`, and the beat tick `op.periodic.identity_text_purge` (ten
     minutes) queues it for a library found `off` through the ceiling that still holds a reading
     (`readings_left`); the job rebuilds the documents without the text. Nothing was added for this half; the lane
     checked the two entry points are covered by `tests/services/test_identity_text_policy.py` and
     `tests/periodic/test_identity_text_purge_tick.py`.
  Limit, stated plainly: whole-photo copy text (the lines of the OCR pass, `text_lines` with no item) is
  ordinary text of a library (L-12 and the note above) and is not weighted, so a plate that the copy-text pass also
  read as a line stays searchable by that line until the purge's S5 step deletes the lines lying on a box.
  **Closed, 7 Dec 2026 (lane c-ceilsearch2, section 2.5 below):** a line that lies on a stored box no longer enters
  the document at all.

### 2.5 Copy text when plate reading is off (the owner's decision, with a recommended answer)

**Superseded 12 Dec 2026 by plan 15b (owner decision): copy text is whole-photo text, always stored, shown and searchable; the line rule, the hide read and the purge's S5 step are removed.**

**Status, 7 Dec 2026 (lane c-ceilsearch2, G-15).** Built: the document half. `_REFRESH_SQL`'s `tx` lateral
(`src/db/repos/search_copy.py`) leaves out every whole-photo line that lies on a stored box, a box of any state, by
the one line rule now in `src/db/repos/line_on_box.py` (`LINE_OVERLAP = 0.5`, shared with the purge's S5 step and the
text route), in every mode; revision `0068_plate_line_search` makes the stored documents of photos with such a line
again; a box moved by a person (`box_moved`) now also rebuilds the document. Plate text reaches the word search
through the box reading under weight C, which the query leaves out while the mode is `off` (G-15, revision 0067);
a box with no reading, or a line a plate box covers, is therefore not searchable by that line in `raw` either.
Measured by `tests/db/test_plate_search_mode_db.py`. **Not built, by the owner's answer of 6 Dec:** the text route
and the info panel still serve every whole-photo line of a library, also while the mode is `off`
(`lines_hidden` is false in a library, "Owner answers, 6 Dec 2026"); hiding them while `off` needs the owner's word
(question 1 of this section). The purge's S5 step still deletes the lines on a box when plate reading goes `off`.

Today a library stores, shows and searches plate characters through whole-photo copy text (1.3), so the
default-off story of L-6 is false unless this closes. The recommended design (owner question 1) is that
**copy text skips text inside detected plate boxes while plate reading is off, and existing stored plate
text is purged**:

- Pass A runs in every mode (when the detector is installed) and stores plate **boxes with no text**
  (geometry only, no characters). The mode `off` stores no reading.
- A whole-photo line that lies on a stored plate box (the existing `LINE_OVERLAP` rule, a box of any state
  counting) is hidden: from `photo_search.doc` (the `tx` lateral of `_REFRESH_SQL` excludes it, in every
  mode, because plate text reaches search through the plate path of 2.6, not through the document), and
  from the text route and info panel while the mode is `off` (`photo_text._visible_rows`, through the
  marking rule of 2.4). While the mode is `raw` the person sees the line next to the reading.
- Existing stored lines on plate boxes are removed by the purge's S5 step when plate reading goes `raw` to
  `off`, and by pass A's refresh for photos it newly boxes (the lane decides between deleting the line and
  hiding it by measuring; hiding by the overlap rule is the default because a re-run of OCR then needs no
  second pass).
- **Window and limit, stated plainly.** Between a photo's ingest and its box pass the copy line is searchable;
  the stage is enqueued by the ingest commit, so it is minutes of queue time. When the detector is not
  installed the guard cannot run and copy text may contain plates; the settings sentence and SECURITY.md
  say so, which is one more reason the detector group should be installed by default (owner question 3).
- Cost: pass A is one small detector call inside at most 16 vehicle boxes, only for photos with a vehicle
  of the floor size; G-9 records it. Photos with no such vehicle make no call.

Alternatives not chosen: run the detector at ingest for every photo (contradicts the cost goal and cannot
chain in one engine call); drop every plate-shaped copy line on vehicle photos by shape alone (misses
plates and drops signs); or accept it and state it in SECURITY.md (the owner's choice if he says no to
question 1).

### 2.6 Reads, search, edit, settings (lanes L18-L2a, L18-L2b)

Routes. The prefix is `/curation/projects/{project}/library`. Every route is owner-only
(`membership.owns`), with scopes `library.read` / `library.write`, and an entry in `ROUTE_ACCESS`
(`src/routers/_access.py`).

| Route (new unless marked) | What | Refusals |
|---|---|---|
| `GET /curation/projects/{project}/library/photos/{image_id}/identity_text` | The photo's readings: `box_id`, `bbox_norm` (photo coordinates), `text`, `tier`, `agreement` (`agree`/`disagree`/`single`), `texts` (both readers' texts when they disagree), `reader` (served label), `source` (`machine`/`person`), `vehicle_item`. One statement for the photo | 400 `identity_text_off` while the effective mode is `off` |
| `PUT .../library/photos/{image_id}/identity_text/{box_id}` | Correct the text (claim `box_text_set`), including "use this reading" when the readers disagree | 400 `identity_text_off`; 422 text rules (`text_charset`, length) |
| `DELETE .../library/photos/{image_id}/identity_text/{box_id}` | "Not a plate": rejects the box (existing reject claim) | 400 `identity_text_off` |
| `POST .../library/photos/{image_id}/identity_text` | Draw a missed box on a vehicle (`box_created` with text) | 400 `identity_text_off`; 422 a box outside every vehicle |
| `POST /curation/projects/{project}/library/identity_text/purge` | Erase every reading of the library (the existing `identity_text_purge` job, library scope of 2.4) | 409 `identity_text_not_off` unless the mode is `off` first (mirrors `POST .../library/people/purge` and `faces_off`) |
| `GET`/`PUT /curation/projects/{project}/identity_text/policy` (exists) | Opened for libraries: add `/identity_text/policy` to `LIBRARY_OPEN_ROUTES`; update its router docstring (`identity_text_policy.py` says a library is refused), `WORKSPACE_ONLY` in `tests/library/test_workspace_guard.py` and the policy service. Every other `/identity_text*` and `/region_text*` route stays workspace-only | 422 `identity_text_mode_above_ceiling` (exists); 409 `identity_text_unavailable` (new) when `raw` is asked **for a library** and the detector is not installed (a workspace with its own detector is not refused) |
| `POST .../library/stages/identity_text/run` (the existing stage route, new stage) | Run the boxes and then, in `raw`, the reading pass over the photos not yet done | 400 `identity_text_off` for the reading pass, 409 `identity_text_unavailable`, queue paused |

**Error codes (decision).** `identity_text_off` is **400**, everywhere, as today: it is one exception class
(`IdentityTextOffError`) shared by the workspace routes, the library filter and the new library routes, and
`plate-text-dev.mdx` documents it. The library does not copy the faces pattern's 409 `faces_off` for it.
`identity_text_unavailable` and `identity_text_not_off` are 409 (a state of the deployment or of the
library, not a malformed request).

Wire changes (one serializer; `make contracts`; commit `contracts/` in the same commit):

- `PhotoDetail` gains `identity_text: PhotoIdentityText` (new): `available` (bool), `count`, `to_check`
  (readings whose readers disagree) and `state` (`off` | `unavailable` | `pending` | `done` | `none_found`).
  It is never the text itself. The text is served only by the readings route, so a photo answer that is
  cached or shared cannot carry it.
- `LibrarySettings` gains `identity_text_mode` (read from the policy row through
  `identity_text_policy.get_policy`, never stored in `project_settings.library`, so there is one source of
  truth), `identity_text_available`, `identity_text_unavailable_reason` (the capability vocabulary of the
  deployment plan: `model_not_built`, `footprint_off`, `gpu_too_small`, `tier_off`, plus the library's own
  `ceiling_off`) and `identity_text_reader` (`pair` | `ocr_only`). `tests/library/test_library_settings.py`
  keeps its single-reader rule. The feature also gets a row `identity_text` in the capability document
  (deployment lane 7), so the System page and the setting read one source.
- Library filter: a new rule field `identity_text` with operators `exact`, `fragment` and `fuzzy`, in
  `src/db/queries/library_filter/identity_text.py` (new), registered with the other families of
  `query.build()`. It is refused with 400 `identity_text_off` when the mode is `off`.
  - **Exact and fragment** reuse `region_text_search.py` over the folds. The txt functions return item
    keys capped at 10,001 (`total_unknown` when the cap is hit); the filter maps item to photo by joining
    `items.photo_key`, and the page is cut by cursor (never `OFFSET`) inside the capped candidate set.
    When the cap is hit the answer says "too many matches, narrow the search" (a served sentence); an
    exact plate rarely hits it.
  - **Fuzzy means at most two wrong characters (Levenshtein, a swap counts two).** This is a new design;
    the workspace's one-edit rule (`region_text.py`) stays as it is and the library passes `max_edits=2`
    into the same search function, so there is one implementation with one parameter. The pg_trgm
    facts (PostgreSQL 18, `pgtrgm`): GIN and GiST support `%`, `<%` and `LIKE`; a word has two leading and
    one trailing space, so a 7-character plate has about 8 trigrams and two edits can destroy up to 6, leaving
    a similarity floor near 0.25 that is not selective; `fuzzystrmatch`'s `levenshtein_less_equal` has no
    index support. So distance 2 uses a **deletion-neighbourhood key** (SymSpell style: every string with up
    to 2 characters removed from a token, about 29 keys for a 7-character token, 37 for 8):
    - `txt.item_box_text` gains `del_keys text[]` and a GIN index over `(project_id, del_keys)` (B1; the
      extension `fuzzystrmatch` joins the bootstrap in `src/db/roles.py`; backfill from `folds`, chunked);
    - `txt.put_box_text` writes the keys of each space-separated fold token of at most
      `VARIANT_MAX_KEY` (12) characters, through an immutable definer function `txt.deletion_keys(text, int)`;
    - a new definer function `txt.near_folds(q_key text, q_max_edits int, q_max int)` returns the distinct
      tokens `t` with `del_keys && txt.deletion_keys(q_key, 2)` that pass
      `levenshtein_less_equal(t, q_key, 2) <= 2`, capped at 10,001, bound to the project like the other
      functions; the library filter then keeps items whose `box_state.text_fold = ANY(tokens)`.
    - Plan tests as `op_app` (2.9): the key probe uses the new GIN index, the cap is honoured, a
      two-error variant is found, a three-error variant is not.
  - A plate under 3 characters after the fold cannot be searched (`FRAGMENT_MIN_CHARS = 3`); the typed-text
    sentence says so.
- Typed search (L-12): when the mode is `raw`, `src/services/library/search.py` adds one more ranked list to
  the fusion it already does (`fuse_ranked`, reciprocal rank, `SEARCH_DEPTH = 500`): the photos whose
  stored plate text equals the typed token after the fold (`ABC-123` folds to `ABC123`), by the exact
  form above. The mode is read at query time, so a `raw` to `off` switch or the environment ceiling set to
  `off` hides plates at once, and nothing about a plate sits in `photo_search.doc`. This follows run R3's
  decision (5.3): exact words in the text list, everything else vector plus exact filters.
- Logs: add every new key that can hold a reading to `REDACTED_KEYS` in `src/core/logging.py`, and add
  the filter's query field to the `StripQueryString` keys.

**Note, 6 Dec 2026 (lane L18-L2a).** As built, where it differs from the table and the bullets above:

- No route is owner-only: the code has no per-library role gate beyond project membership, so the routes are
  `member` routes under the existing prefix (a key needs `library.read` or `library.write`); another library's
  caller and a share link get the one `project_not_found`. A box id is unique only inside its vehicle, so
  `PUT` and `DELETE .../identity_text/{box_id}` take the `vehicle_item` the reading names as a query parameter.
  Every write answers the photo's readings again.
- `PhotoDetail.identity_text` has `state` (`off`, `pending`, `done`, `none_found`), `count` and `to_check`; it has
  no `available` (the setting carries the deployment's answer once, not per photo). `LibrarySettings.identity_text_mode`
  is the mode in force (the lower of the row and the ceiling).
- The plate filter is a filter field (`identity_text`, `identity_text_match`); no rule field names a plate, so a
  smart album cannot hold one. A refusal is a coded 400 raised as `RequestRejectedError` (`identity_text_off`,
  `text_too_short`, `fuzzy_not_supported`, `text_invalid`, `identity_text_too_many`) so the library routes that
  turn a `ValueError` into a plain 400 do not hide the code.
- The typed plate is one more ranked list of the search fusion; its plates are the whole typed text and each word
  of it, folded under the library's active region profile, exactly as the stored readings are folded.
- `/identity_text/policy` is the one `/identity_text` route open to a library; the capability document gains the
  feature `identity_text` (detector and PP-OCR built; the plate reader only chooses `pair` or `ocr_only`).

**Addition, 6 Dec 2026 (owner, lane L18-L2a): vehicles.** Plate reading is used like People. `GET {L}/vehicles` lists one
vehicle per folded plate text (count, first and last seen, cover photo, `q` and `match`, order by count or last seen,
keyset paged), `GET {L}/vehicles/{vehicle_id}` is one vehicle and `.../sightings` its sightings in photos and videos, each
with the reading's box (plan 15 replaced the first `.../photos` route, 13 Dec 2026). One grouping statement (`src/db/repos/library_vehicle_reads.py`), a plan test as `op_app`. It groups text
in the person's own photos: no lookup outside the library, none of make or model, and no share route serves it.

### 2.7 Privacy closure (lane L18-L2b; each item is a test that fails first)

1. Shares. Add `identity_text` and the new wire field names to the `forbidden` set of
   `tests/sharing/test_share_wire.py`. Add a test that `sharing/views.photo_detail` and `photo_page`, for
   a library with readings in `raw`, hold no planted reading in any answer (viewer, link visitor, partner).
   Add a row to `scripts/bench/_share_rows_privacy.py` that plants a reading and probes every share route
   and the share zip.
2. Exports. `sidecar_tags` and the native sidecar allow-list never take a reading. Test it: plant a
   reading, build the zip with sidecars on, then search every entry and the XMP for the marker. The same
   applies to prints captions and send-to-project. There is no opt-in for the library zip; the workspace
   dataset export opt-in is in section 3.
3. Erasure. The library purge is `identity_text_purge` (2.4). One photo's erase already cascades through
   `_PHOTO_CHAIN`; prove it with a test that reads 0 rows after, including the `txt` copy.
4. Canary. Add a library world to `tests/db/test_identity_text_canary.py`
   (`tests/db/_identity_text_world.py`). It plants through the library job's write path, then checks
   `STORING` and `TEXT_COLUMNS`, logs, job rows, events and the zip manifest. After the purge,
   `tables_holding` must be empty.
5. Ceiling and mode. With `OP_IDENTITY_TEXT_MAX_MODE=off`, or with no policy row, the setting is `off`
   whatever else is set, no reading is stored, the reading pass settles photos `skipped`, and a typed plate
   in the search box finds nothing. After the ceiling is flipped to `off` with readings stored, no route,
   filter or typed search returns one.
6. Who may call. A route test per role for every new route (`tests/auth/test_route_access.py` walks the
   classes only): the owner is served; a member (editor, contributor, viewer), a share-link visitor and a
   member of another library get the one 404 `project_not_found` or no route at all.
7. Library off. A library with the setting off stores no reading through the pass (a test on the job's
   write path), and its copy text hides lines on stored plate boxes (2.5).

### 2.8 GPU cost, loading and the deployment plan

The two models use the deployment plan's mechanisms. Nothing here edits `model_residency.py` a second time.

| Item | Rule | Where |
|---|---|---|
| Loading | Both models are **loaded on demand and unloaded when idle** wherever `OP_TRITON_ON_DEMAND=true` (`tiny`, `small`). In a footprint where it is false (`standard`), both are in that footprint's `OP_TRITON_PRELOAD` row **when installed** (the footprint writer already intersects the list with the install). So a pass never waits for a model that no mechanism loads. Neither is ever in `OP_REQUIRED_MODELS`: an opt-in feature never turns `/ready` red | `scripts/lib/footprint.sh`, `src/config/footprint.py`, `tests/test_footprint_tables.py` (deployment lane 2 files; L18-M1 adds the two names) |
| The call | Pass A and the reader calls run `ensure_loaded(plan_models(plan))` before the engine call. `plan_models` **must list `plan.region_detector.model`** (today it ignores it): a code change in L18-M1 with a red test that `plan_models` of a region plan names the detector and of an `ocr` plan with a line reader names the reader. The deployment plan's one bounded retry at the engine call site (its lane 4) covers an idle unload racing a call | `src/services/engine_inference.py` |
| Idle unload | Both names go on the explicit allow-list of base models (deployment lane 4's file, `src/services/models/idle_unload.py`). A model any active region profile names is never unloaded: the tick uses the `model_unload_guard` set, and a test keeps `identity_text_detector` loaded while a workspace profile names it | `src/services/models/idle_unload.py`, `model_unload_guard.py` |
| Readiness and status | The stage's availability reads model status and the loadable-or-ready split of the deployment plan's section 6.6, so an idle-unloaded model is "loadable", not "not built" | `src/services/models/model_readiness.py` |
| `tiny` | The stage is another follow-up pass of staged ingest, the same pattern as faces and OCR: it loads its own models by `ensure_loaded`, idle unload frees them. The pass is one pass at a time, never beside the faces or OCR pass | the deployment plan's section 6.3 |
| GPU budget | Both models are added to the deployment harness's model list (`scripts/bench/footprint/`, its lane 1) and to the measured budget rows of its lane 10, **by the Triton-reported memory of each model**, not an estimate (a TensorRT context is not its engine file's size). If lane 10 has run, G-9 measures with the same harness | gate row G-9 |
| Cloud box | The AMI carries the engines of the default install (deployment section 9.2). The detector is in the default install if owner question 3 says yes, so it is in the AMI with no extra edit (the build reads `MODEL_SETUP_ALL_GROUPS`). The reader group is not, so on a cloud box PP-OCR reads alone and the screen says so; G-8's "unavailable" is the default on a cloud box only when the detector group is opt-in | `scripts/lib/model_groups.sh` |

### 2.9 Plan tests

Every new SQL statement gets an `EXPLAIN` test as `op_app` through `tests/db/_app_plan.py` (row-level
security on, no JIT), sized like `tests/db/_plan_seed.py`, in a new `tests/db/_identity_text_library_plan.py`.
The statements:

- `photos_needing` for the two new kinds (a differing kind value; existing plan test
  `tests/db/test_meanings_build_plans.py` is the template);
- the parent-box read, page form (`= ANY(:photos)`, up to 500 keys, one statement per page);
- the stored plate boxes and readings read, page form;
- the policy row read in the job;
- the readings read for one photo (the route; one photo);
- the library filter: exact, fragment (trigram index) and fuzzy through `txt.near_folds` (the new GIN index),
  including the capped case;
- the typed-search plate list;
- the stage open-count query;
- the purge chunks for a library world.

Templates: `tests/db/test_region_text_plans.py`, `tests/db/test_identity_text_purge_plans.py`,
`tests/db/test_library_index_plans.py`.

### 2.10 Frontend (lane L18-F1)

Svelte with TypeScript, `$lib` aliases, `npm` only. Every sentence is a served word: add the library
words to `src/services/curation/identity_text_words.py`, never a string in a component. The user-visible
label is "Plate text". Text is in US English (`scripts/codegen/check_us_spelling.py`).

- `frontend/src/lib/components/library/viewer/InfoPanel.svelte`: a "Plate text" section after "Objects
  found". It shows each reading with its tier, "Both readers agree" or "The readers disagree: check it"
  (with both texts and a one-click "Use this reading"), "Read by PP-OCR alone" with the install command when
  the plate reader is missing, and a "Corrected by you" mark. It has an inline edit, a "Not a plate" action
  and a "Draw a box" action. In the `off`, `unavailable` and `pending` states it shows the served sentence.
- `PhotoViewer.svelte`: a box layer next to `TextLayer.svelte` and `FaceBoxes.svelte`
  (`IdentityTextBoxes.svelte`, new). It is toggled with the other overlays.
- Settings > Privacy: a "Plate text" toggle. It is disabled while `identity_text_available` is false, and
  says why. On "turn on" it shows an estimate (the photos with vehicles and the expected GPU time, from the
  stage's open count). It also has a "Remove all plate text" action (purge, with the same confirm as the
  face purge, only when off) and, if retention is set (L18-RET), the number of days.
- Search: a filter chip "Plate text" with exact, fragment and close match (up to two wrong characters),
  and a "To check" view of readings whose readers disagree.
- Queues page: the new stage shows through the existing `open_counts`.
- Browser check (user rule: type checks do not prove a feature works). Open the library, turn the feature
  on, and wait for the stage. Then check that a photo shows its box and text, the edit sticks, search finds
  it, and a share link of that photo shows none of it. Take full-page screenshots at desktop and 430 px,
  then the UX audit of every changed screen.

### 2.11 Retention (lane L18-RET)

`raw_retention_days` on the policy row is kept and **enforced** (the article the design follows names the
storage period). A periodic tick `op.periodic.identity_text_retention` (beat, once a day, on `periodic`)
enqueues `identity_text_purge` with an `older_than` argument for each project whose row has a retention;
age is the start of the reading's `region_text_runs` row (`box_texts.run_id`). The default is no retention
(readings live as long as the photo); the purge removes them at once on request. Without this lane the
column would be dead code, so if the owner declines enforcement (question 7) the lane removes the column
instead, in the migration of B1.

## 3. Plate reading in the Projects workspace

### 3.1 What works today

- A person activates a region profile in settings (`/region_profiles`).
- The region worker reads each region with PP-OCR, or with the line reader when the profile says
  `text_recognizer: line_reader`.
- Readings show in review and are editable. The Text on objects screen groups and searches them.
- The privacy tab sets the mode. Re-read and vote jobs exist, and the purge exists.

### 3.2 What is missing, and the lane that closes it

| Gap | Fix | Lane |
|---|---|---|
| The example profile has no detector (SAM 3 prompt only, needs the gated SAM 3 and the segmenter) | Set `detector_model: identity_text_detector` and keep the segmenter as an optional second leg. The example's input size and floor come from section 4.3 | L18-W1 |
| The example reads with PP-OCR only | `text_recognizer: pair` (2.3) with `text_line_reader_model: identity_text_reader`. With the plate reader not installed the profile still activates and reads with PP-OCR alone; the profile status says `reader_missing` and the review screen says so | L18-W1 (after L18-P1) |
| The vote keys are absent | Add `text_vote_method: off` (explicit), basis `capture_window`, window 5.0 s and min frames 2 to the example. The method stays `off` until R7's set P half measures the vote | L18-W1 |
| The confident tier is disabled (`text_confident_char_min: 0.0`) | For `pair` the tier comes from agreement (L-11); `text_confident_char_min` is ignored and stays 0.0 | L18-W1 |
| Export carries no text | A new export option `include_identity_text` (default false), accepted only while the project mode is `raw`. It writes `identity_text.jsonl` next to the labels (one line per exported box: `box_id`, class **name**, `text`, `tier`, `reader`, `agreement`) and, in COCO format, `attributes.identity_text` on the annotation. The export manifest records that the option was used, never the text. The writer is the family `src/services/curation/export_writers.py` and `export_manifest.py` (the lane names the exact functions), with `src/db/repos/export_reads.py` for the read. The canary's export-line check is extended: with the option off, no reading appears | L18-W2 |
| The plate detector is not trainable from the product | It already is: the plate class trains like any class (YOLO26 trainer) and promotes to a `detector_model`. Nothing to build; the gate walk W-1 proves it | gate |
| The reader is not trainable from the product | Fine-tuning the reader on a project's person-validated readings (fast-plate-ocr training CLI, MIT) is a separate, larger lane, conditional on the weights' licence being known | L18-W3 (conditional) |

Send-to-project from a library does not carry readings, as today. The workspace project reads its own,
under its own mode.

## 4. The shippable plate detector

### 4.1 Rules

- The detector run R7 used for set P is the owner's private model (a YOLO26-nano trained on a private
  photo store). It never ships, never enters an image, a release asset or a tracked file, and no export
  script fetches it. An earlier release leaked an untracked private model into an image. The release audit
  is a gate row (G-10), and its premise holds only if the training of the shippable detector never mounts
  the private store: the trainer job reads the public project only, and a test on the job spec asserts the
  mounts.
- We train our own detector on public data with permissive terms, using our own trainer, and ship it
  with the data attribution.

### 4.2 Data

| Set | What | Terms (official page) | Use |
|---|---|---|---|
| Open Images V7, class "Vehicle registration plate" (`/m/01jfm_`), train + validation + test boxes, images whose per-image `License` is CC BY 2.0 | Real photos from Flickr, varied countries, the closest match to library photos | "The annotations are licensed by Google LLC under CC BY 4.0 license. The images are listed as having a CC BY 2.0 license", with no warranty per image and "verify the license for each image yourself" ([Open Images V7 facts and figures](https://storage.googleapis.com/openimages/web/factsfigures_v7.html)). Restricting to CC BY 2.0 is right and in practice close to a no-op (the whole set is listed so). `scripts/datasets/fetch_openimages_plates.py` filters by the per-image `License` column and writes `ATTRIBUTION.csv` | train on train; fit the operating point on validation; bars on test (never trained on) |
| CCPD (ECCV 2018) | about 300,000 parking photos of Chinese plates | MIT ([detectRecog/CCPD](https://github.com/detectRecog/CCPD)), citation asked. One parking system, so the risk is bias, not licence | supplement only if the Open Images recall bar is missed; never in the test split |
| OpenALPR benchmark `endtoend` (444) | close-up car photos with plate box and text | image terms not stated; local only, numbers only (R7's rule) | end-to-end check only (gate rows G-1 and G-2), never trained on |
| Not used | UFPR-ALPR, RodoSol-ALPR (non-commercial, on request), UC3M-LP (terms conflict between the archive's custom terms and third-party claims), Roboflow mirrors (per-upload terms, often unclear provenance) | | |

Files. The existing fetcher reads the validation and test splits only, from v5 CSVs
(`fetch_openimages_plates.py`). The train mode needs the V7 train box CSV, the V7 train image-level human
label CSV (`Confidence` 1) and the train image CSV that carries the `License` column, plus the class
description file. Lane L18-D0 takes the exact file names from the
[V7 download page](https://storage.googleapis.com/openimages/web/download_v7.html) (this plan did not
re-fetch the page) and pins each file's SHA-256 in its manifest.

Counts. Open Images publishes no per-class table. A secondary source gives 7,852 train / 512 validation /
1,570 test boxes for this class in Open Images V4, and later versions raised validation and test density.
L18-D0 counts the real V7 numbers from the box CSVs after the CC BY 2.0 filter and after dropping
`IsGroupOf=1` boxes, and writes them into the registration of section 4.3 before any training. This plan
states no image count.

Train only on images where the class is human-verified present (image-level label, `Confidence` 1). Open
Images boxes are not exhaustive for every class on train images, so an unverified image would teach the
model that plates are background.

Inputs match inference. Each training image yields the whole frame, plus one cut per Open Images `Car`,
`Truck`, `Bus` or `Motorcycle` box that contains a plate box (the box grown by 10%). Library and workspace
inference run inside vehicle boxes, so the model must see that scale. The cuts are written as their own
images with their own YOLO labels. A cut and its frame always stay in the same split.

### 4.3 Training recipe and bars (lane L18-R-DET, a registered research run)

The registration is written first, in `docs/research/plate_detector_eval.md` (new, following
`docs/research/CLAUDE.md`: setup, method, results, findings, open issues, "Reproduce", the "Raw outputs"
line of 5.4), and committed before any training. The bars below are fixed there.

- Trainer: `docker/trainer` (Ultralytics YOLO26, `VALID_FAMILIES = {'yolo26'}`). Ultralytics' own page says
  "All Ultralytics YOLO trained models fall under the AGPL-3.0 License by default" and that the licence
  covers the training code and the models it produces ([Ultralytics licence](https://www.ultralytics.com/license)).
  So our trained weights are AGPL-3.0 by Ultralytics' terms; that is compatible with this project's
  AGPL-3.0-or-later. Anyone who wants closed use of the weights needs Ultralytics' Enterprise licence; the
  model card says so.
- Route: import the fetched set as a workspace project through the existing dataset import (`openimages`
  and `yolo` importers in `src/services/curation/dataset_import/`), then export, train and promote. This is
  the product path, so it is also the walk. The fallback, if the import is too slow for one GPU window, is
  to run the trainer image directly on the YOLO folder with the same `job.json`
  (`docker/trainer/job_spec.py`). Use one or the other, never both.
- Model: YOLO26n, imgsz 640, from `yolo26n.pt` (AGPL-3.0, Ultralytics). Train 100 epochs, early stop at
  patience 20, the trainer's default augmentation preset, seed `20261205`. Expect about 2 to 3 hours on one
  A6000 in the background. A run past twice that stops and reports.
- Operating point: the highest confidence floor on the validation split where recall is at least 0.90.
  Score on the test split at IoU 0.5.
- Bars (on the Open Images test split, boxes at least 16 px high in the image the model sees; those are the
  plates a reader can read). **A bar is on the point value**, with the Wilson 95% interval reported beside
  it (the detector is an upstream stage whose misses a person corrects; R7's lower-bound rule was for
  choosing between readers):
  1. Recall at least 0.90 and precision at least 0.90 at the fitted floor, reported for whole frames and for
     vehicle cuts separately. The bar applies to the cuts, the input of inference. Open Images test boxes
     are not exhaustive, so raw precision is understated: before the bar is judged, up to 200 false
     positives are checked by two independent passes of a hosted model (public photos, allowed), and
     precision is reported both raw and corrected; the corrected value is the one judged.
  2. On the OpenALPR 444 photos (whole frames, detector boxes against the hand boxes, IoU 0.5): recall at
     least 0.95. These are close-ups, so a lower number means a broken model, not a hard set.
  3. A miss on bar 1: add CCPD (only if owner question 8's recommended answer holds) and run once more. A
     second miss ships nothing; the feature stays unavailable and the owner decides.
- **Readable height and the vehicle floor** (the same note, using the PT-E kit): exact rate of each reader
  and of the pair by plate-height band on the OpenALPR hand boxes; from it the lane sets
  `IDENTITY_TEXT_READ_MIN_PX` (fitted by R-DET: 32) and `IDENTITY_TEXT_VEHICLE_MIN_PX` (the plate height at which
  the readers' exact rate stays above their G-1 bars, divided by 0.06, rounded up; fitted by R-DET: 534).
- Report mAP50 and mAP50-95 as information, not as bars. Report the private set's numbers never.

### 4.4 Export, ship and install (lane L18-M1)

Follow the existing pattern of `yolo26_small_trt` and `yolov11_small_trt_end2end`, in the deployment plan's
vocabulary:

- `models/identity_text_detector/config.pbtxt` and `labels.txt` (new). One class, named by name in
  `labels.txt`. The fused output `[300,6]` the profile check requires (`profile_dependency_checks.py`).
  UINT8 input, FP16 plan, `gpus: [0]` like every model.
- `export/export_identity_text_detector.py` (new). It downloads our released ONNX (NMS-free YOLO26 head;
  `nms_free_head_problem` of `src/domain/onnx_head.py` must pass, and the export reuses it),
  pinned by SHA-256, and builds the plan with `export/yolo_trt_build.py`. A separate export script is needed
  (even though `triton_promote.py` already turns a trained ONNX into a Triton model) because the shipped
  detector is installed from a prebuilt release asset, not from a project's training job. TensorRT practice
  ([Ultralytics TensorRT integration](https://docs.ultralytics.com/integrations/tensorrt/), [NVIDIA TensorRT
  documentation](https://docs.nvidia.com/deeplearning/tensorrt/latest/index.html)): build FP16 on the
  deployment GPU with the same TensorRT version (engines are not portable), no INT8 (the project's INT8 is
  opt-in and needs its own calibration and measurement).
- **One ONNX release-asset mechanism: the deployment plan's lane 12** (`scripts/release/`: ONNX files with
  checksums and each model's licence text beside them). Our detector's ONNX, `MODEL_CARD.md` and the
  `ATTRIBUTION.csv` of the training images are one more row of that publisher's manifest. This plan builds
  no second publisher. If the owner declines lane 12 (deployment question 3), L18-M1 builds the publisher
  with a one-row manifest that lane 12 would extend, so there is still one mechanism. The plate reader's
  weights are **not** mirrored (no stated licence): `export_identity_text_reader.py` keeps fetching the
  publisher's release. The asset never goes into a Docker image.
- Install group `identity_text_detector` (new) in `scripts/lib/model_groups.sh` and
  `scripts/lib/model_setup.sh`. Whether it is in `MODEL_SETUP_ALL_GROUPS` (default-installed) is owner
  question 3; the recommendation is yes. The reader group stays opt-in. Command:
  `./openprocessor models install --only identity_text_detector`.
  - Add its `EXPORT_TIMES` entry in `scripts/lib/export.sh`.
  - Add `Shipped(...)` in `src/services/training/builtin_engines.py`.
  - The seed: a model directory's `MODEL_VERSION` file (`VERSION_FILE` in `export/sync_model_seed.py`) holds
    its version; the new directory carries one, there is no number to bump elsewhere.
- Loading, preload rows, the allow-list and `plan_models`: section 2.8 (the lane adds the two names to the
  deployment lanes' files and the `plan_models` fix with its red test).
- Licence notices: `ATTRIBUTION.md` and the deployment plan's licence table (its section 10.5) gain rows,
  which the notice screens of every image are generated from:
  - our detector: AGPL-3.0, trained on Open Images V7 CC BY 2.0 images with CC BY 4.0 annotations, base
    `yolo26n.pt` AGPL-3.0, shipped with its attribution file;
  - the plate reader: code MIT, **weights licence and training data not stated by the publisher**, opt-in,
    not mirrored; PP-OCR: Apache-2.0, ships.
  - the CCPD paragraph only if CCPD is used.
- `INSTALLATION.md`: list both groups `identity_text` and `identity_text_detector` with one line each.
- Model card (in the release asset and in `docs/research/plate_detector_eval.md`): data and counts,
  licences, recipe, the bars and their results, the operating point, the known limits (country mix of Open
  Images, small plates, night photos), and the intended use. The intended use is reading plates in your own
  photos. It is not for surveillance and not for a lookup of owners. It states that the weights are released
  with the attribution file and that this plan asserts nothing more about whether weights are an
  adaptation of the training images (the law differs by jurisdiction).

### 4.5 If the reader stays opt-in

The detector ships clean. The reader does not until its terms are cleared. With the reader not installed,
PP-OCR reads alone in the library and the workspace example (2.3), the screen says so and gives the install
command, and no reading is ever called confident (agreement needs two readers). Who asks the publisher: the
owner opens an issue on the fast-plate-ocr repository asking for the weights' licence and training data,
and the date is recorded in `ATTRIBUTION.md` and the R7 note (an agent never posts it). Until the answer,
the group stays opt-in; the product does not wait on it.

## 5. Chapter 3 open items

### 5.1 R7, the private-set half (lane L18-R7P, a GPU window)

The protocol is already registered: the 21 November amendment in
[plate_reading_eval.md](../research/plate_reading_eval.md). The owner's decision of 5 December changes one
bar and nothing else, and the change is written into the note as a dated amendment **before anything is
scored**:

- Bar 3 (the confident tier by a per-character cut, which needed at least 1,227 agreed boxes at 30%
  coverage and was expected not to be measurable on 1,000 photos) is **dropped, not moved**. It is replaced
  by the pair rule: the confident tier is agreement of the two readers, with the registered bar G-2c below
  on public data, and on set P the agreement rate and the exact rate of agreed readings against the
  two-model reference are reported (not a decision bar there). So the GPU window is spent on what can be
  decided: the reader confirmation on set P, the pair's agreement measures, and the vote (at least 30
  groups of 3).
- Steps, all under `artifacts_local/research/R7/` (git-ignored), counts printed only:
  1. `scripts/research/identity_text/setp_inputs.py select`: the 1,000 reader photos and 120 vote bursts.
  2. `scripts/research/identity_text/detect_setp_plates.py` in the trainer image. It uses the registered
     detector of the amendment, the private weights pinned by SHA-256, which never leave the private
     store. Research use only; nothing here ships. A sensitivity row with our public detector (section 4)
     is registered as an addendum before anything is scored. It is reported and never used for a decision.
  3. `setp_inputs.py sheets`: the contact sheets with the 200 public-check crops mixed in blind.
  4. Two independent transcription passes by a hosted model, started by the coordinator. **Path:** the
     coordinator starts two subagents that open the shuffled sheet PNGs from the local sheets directory
     and write their transcription files; `setp_inputs.py reference --a <folder> --b <folder>` then builds
     the reference. This is **not** `visual_judge`: `scripts/research/judge_protocol.py` (`assert_may_send`,
     `HOSTED_FORBIDDEN_KINDS`) refuses face, identity-text and plate sheets to any hosted backend, and it
     stays that way. The owner's 17 November allowance for set P pictures is the exception for this one run
     and is carried in the R7 note. The owner may look at 50 random agreed crops if he wants; it is not a
     gate (owner, 3 December: no sittings, e2e evidence stands in).
  5. Run the product's readers (the plate reader, PP-OCR and the pair) on the same crops, then
     `scripts/research/identity_text/evaluate.py setp`. The other registered bars as registered.
  6. Throughput rule 5, only if the reader clears rules 1 and 2. It runs on a quiet card under the host
     lock, 3 repetitions at batch 32.
- Decisions this run makes, written into the R7 note's Decision line:
  - Reader: confirmed or not on set P. If it misses, the pair rule still ships (it needs no confirmation of
    the plate reader beyond G-1 and G-2) but the plate reader stays a choice and the default read is PP-OCR.
  - Vote: measured only with at least 30 groups of 3. It goes on by default (library and example profile)
    only if its gain is at least 2 points with the interval above 0. Otherwise it stays off.

GPU: about 15 minutes of detector and reader time, plus about 5 minutes of quiet card for rule 5.

### 5.2 R5b, eyes closed on a face-burst set (lane L18-R5B)

Why R5 missed ([photo_quality_eval.md](../research/photo_quality_eval.md)):

- The closed-eyes precision on CEW was 0.880 to 0.919 (under 0.90 in 3 of 10 half-directions).
- The judge groups held 1 group with faces, so the eyes tier was never tested on bursts.

Chapter 3's rule is that a miss closes the question, so this is a new registered run. It is not a re-score
of R5, and **its E0 baseline on the burst set is new, not "already measured"**. It is written into
`docs/research/photo_quality_eval.md` as a new section "R5b", registered before scoring.

- Question: does a published blink measure tell closed eyes at the registered precision, and does leading
  the face tier with it pick the frame people prefer in bursts with faces?
- Arms:
  - E0: today's MediaPipe blendshape rule.
  - E1: the eye aspect ratio from the same Face Landmarker landmarks, from Soukupova and Cech, "Real-Time
    Eye Blink Detection using Facial Landmarks" (CVWW 2016).
  - E2: both, a face counted closed only when both say closed.
  - The landmarker: [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker), Apache-2.0.
- Data:
  - CEW (eyes, `scripts/datasets/fetch_cew.py`), as R5.
  - Face bursts: HUST-LEBW, "Towards Real-time Eyeblink Detection in the Wild" (arXiv 1902.07891;
    [project page](https://thorhu.github.io/Eyeblink-in-the-wild/)). What the page states: 673 samples
    (381 positive, 292 negative) cut from 20 commercial movies, each with a 13-frame and a 10-frame span,
    eye coordinates per frame in text files, and the negative clips have no closed eyes. **Its terms are
    stated and restrictive:** the data is "provided for research purposes to a researcher only", no
    redistribution of the data or a link without permission, commercial use needs the authors, and the
    download is by request (BaiduYun or Mega). So it is research-only on request, not redistributable:
    local, numbers only, no frame, path or label file in a tracked file, and **a request to the authors is
    needed first** (owner question 6). The plan's earlier "172 people" and per-frame "closed" labels are not
    on the page and are not relied on.
  - First step of the lane, once the data is in hand: read the annotation files and confirm that a
    per-frame closed state exists. If only a per-clip blink label and eye points exist, the burst line
    cannot be scored; R5b then reports "not testable on bursts", the question closes on CEW alone, and
    the deletion below runs.
  - Groups: windows of up to 6 consecutive frames holding at least one labelled closed frame and one open
    frame, faces at least 64 px. The clips are 1280x720 and 1456x600, so most faces are smaller: the lane
    first counts the faces of 64 px or more and reports the yield. Target 300 groups; with fewer than 100
    the judged line is "not testable". Seeded draw `20261205`. A fetch script
    `scripts/datasets/fetch_hust_lebw.py` (new) follows the `scripts/datasets/_common.py` pattern and the
    data register, and never writes the data into the repository.
- Truth:
  - (a) The labelled eye state per frame, for the eyes line.
  - (b) For "which frame is best", the R5 judge protocol: two hosted-model passes with shuffled order,
    dropping groups the passes disagree on. (A burst of film frames is not a plate or face sheet of the
    owner's; the existing judge refusals for those kinds stay.)
- Bars (unchanged from R5): closed-eyes precision at least 0.90 and recall at least 0.80 in both directions
  on CEW **and** on the HUST-LEBW frames; T2+E beats T2 by more than the seed spread on the judged groups.
- Decision: if an arm clears every line, lanes Q2a and Q2b (chapter 5 cards) reopen with that arm. Q2a must
  still prove the TFLite to ONNX or TensorRT conversion, or stop. If not (or if bursts are not testable),
  the question closes for good and lane L18-R5B-DEL removes the unused `eyes_open` path, which is wider than
  one reader: `faces.eyes_open` (`src/db/models/items.py`; created in `schema_0010`), the aggregate in
  `src/db/repos/video_signal_reads.py`, the penalty in `src/domain/video_highlight.py` (lines 85 and 135),
  its caller `src/services/library/video/highlights.py` and the entry in
  `src/services/library/metadata/face_regions.py`. The lane **may** do it, in its own migration (drop the
  column) with a test that the video highlight score of a fixed fixture is unchanged (the field is always
  empty, so the penalty never fires); `rg eyes_open` finds nothing afterwards.
- Cost: CPU, about 30 minutes (the landmarker runs on the CPU), plus 600 judge calls.

### 5.3 R3, the search decision (no product lane needed)

The decision in [hybrid_search_eval.md](../research/hybrid_search_eval.md): vector search with exact
filters. Text search in the AND form may be fused for exact words; the OR form is not to be used. The code
already applies it:

- `src/services/library/search.py`:
  - the words list goes through `library_search_reads.ranked_words_sql`, which calls
    `websearch_to_tsquery('op_simple', ...)`, the AND form, through the definer function `op_photos_matching`;
  - the meaning list is the frame vector space, with the library filter running inside the vector search;
  - both are fused by reciprocal rank in `fuse_ranked`, read to `SEARCH_DEPTH = 500` and paged by cursor.
- `src/services/vector_index/search.py`: the exact filter is an `item_state`/`photo_state` predicate inside
  the vector search, and `choose_path` picks the exact read or HNSW.
- `src/db/queries/library_filter/*.py`: the exact filters. Tests are in `tests/library/test_search.py`.
- No OR-form text query exists in `src/` (checked with `rg websearch_to_tsquery src`).

Lane L18-ARCH adds one "Where the decision is applied" paragraph with these paths to the R3 note, and adds a
guard test (new, `tests/library/test_search_text_form.py`) that fails if a library text query is built with
`to_tsquery` over OR-joined terms. The plate filter and the typed-plate list of 2.6 join as an exact
family, inside this decision.

### 5.4 Archive of raw research outputs (lane L18-ARCH)

Raw outputs live under `artifacts_local/research/` (git-ignored): R0 to R8, the chapter 10 RQ runs, and
others, several GB in all. They are kept for the research paper and are never bulk-deleted (standing rule).

- Tool: `scripts/research/archive_run.py` (new). It is committed and generic, with a header, `--help` and a
  test in `tests/research_scripts/test_archive_run.py`.
  - Arguments: `archive_run.py <run_dir> --class public|private --dest <root> [--dry-run]`.
  - It copies the run, writes `MANIFEST.json` (relative path, size and SHA-256 of every file, the run id,
    the source commit, the date and the class), reads the copy back and checks every hash.
  - It refuses `--class private` when `--dest` lies inside the public root **or the public root lies inside
    `--dest`, or the two are equal**, and it refuses a destination that is not a mount point. The two roots
    come from a local, git-ignored file (`artifacts_local/research/ARCHIVE_ROOTS.toml`, new), so no private
    path is ever in the tracked tree.
  - It deletes nothing. Local copies stay until the owner asks for a cleanup by name.
- Classes:
  - **public**: outputs computed only from public data (COCO, Open Images, OpenALPR counts, CEW,
    GENKI-4K, HUST-LEBW numbers).
  - **private**: anything derived from set P, the owner's photos or a hosted model's view of them. A mixed
    run is split by file, and the lane writes the split into the private plan hub, not here.
- Destinations: the owner's NAS research archive (public class, one folder per run, cleared by the owner on
  5 December) and a separate private NAS location (private class). The concrete paths live only in the
  local roots file and the private plan hub.
- Each write-up in `docs/research/` gets one line under "Reproduce": "Raw outputs: archived (manifest
  SHA-256 `<hex>`)" for the public class, or "Raw outputs: archived privately" for the private class. The
  manifest hash lets anyone holding the archive verify it. No path is named.

## 6. Lanes, in order

Proposed as **chapter 18, "Plate reading and the research close-out"**. No chapter 8 to 17 card covers
library plate text: chapter 5's scope line says "no library view is specified". The plan hub's chapters stop
at 17 and the deployment plan is separate and unnumbered; chapter 18 **follows deployment lanes 3, 4 and 12
for the model lanes only** (column "Needs"). Stage 0, G0, B1 and P1 wait for nothing. The coordinator writes
the cards in the plan hub from this section. Lanes follow the shared lane rules: own worktree under
`.claude/worktrees/`, one commit per concern, hooks on, light checks only (no stack, database-backed suite,
GPU or e2e run in a lane), and integration tests marked "pending wave run". Every lane's brief starts with
the documented pattern or library it uses (cited), and the packages it touches are read in their official
docs for the pinned version.

There is no write-then-rewrite. The gate and purge close first (G0); the schema lane goes second (B1);
the detector's name and output contract are fixed in 4.4 before any lane uses them; the pair rule (P1) is
written once and used by both the library and the workspace; the library job is written once, against the
final model names.

| Stage | Lane | What | Files (main) | Red first, then green | Needs | Model, effort |
|---|---|---|---|---|---|---|
| 0 | L18-D0 | Fetch and count the detector training set; vehicle cuts; the CC BY filter; pinned manifest, V7 file names | `scripts/datasets/fetch_openimages_plates.py` (a new `--purpose detector` mode, or a sibling script if the modes do not share a concern), `scripts/datasets/manifests/` | unit tests of the split rule (a cut and its frame in one split), the verified-label filter and the licence filter in `tests/datasets/` | none | Sonnet, medium |
| 0 | L18-R-DET | Registration (first commit), then the training run in a GPU window (the coordinator starts it), the bars, the false-positive check, the readable-height fit, the model card. Writes `docs/research/plate_detector_eval.md` | research note; `scripts/research/identity_text/` (scoring helpers reuse `score.py`) | tests of the IoU match and the floor fit in `tests/research_scripts/` | D0 | Sonnet, high |
| 0 | L18-R7P | Section 5.1 (the dated amendment first, then the run) | R7 note only; scripts exist | none new (scripts are tested) | none | Sonnet, high |
| 0 | L18-R5B | Section 5.2, after the owner's request for the data is answered; CEW arm needs nothing | `scripts/research/photo_quality/` (EAR arm), `scripts/datasets/fetch_hust_lebw.py`, R5 note | EAR unit test on synthetic landmarks; window draw test | owner question 6 for the burst set | Sonnet, high |
| 0 | L18-ARCH | Section 5.4 and the R3 paragraph and guard test of 5.3 | `scripts/research/archive_run.py`, tests, write-up lines | the private-into-public refusal tests (both nestings, equal roots, non-mount); the manifest round-trip test; the OR-form guard test | none | Sonnet, medium |
| 1 | L18-G0 | Section 2.4: the marking rule for libraries, the gate and purge for a library, the hide rules. **First code lane** | `src/services/curation/identity_text_mode.py`, `identity_text_gate.py`, `identity_text_purge.py`, `identity_text_scrub.py`, `src/services/library/photo_text.py`, `src/db/repos/identity_text_purge.py` | unit: a library with no policy row stores nothing and strips a typed claim; the purge scopes a library and no longer refuses it; a workspace is unchanged; db (pending wave run): the purge zeroes S1 to S5 | none | Opus, high (privacy) |
| 1 | L18-B1 | One migration for the chapter: `ANALYSER_KINDS` gains `identity_text_boxes`, `identity_text_read`; `READERS` gains `line_reader`; `RUN_TRIGGERS` gains `library_pass`; `txt.item_box_text.del_keys`, its GIN index, `txt.deletion_keys` and `txt.near_folds` in `src/db/sql/txt_search.sql`, `fuzzystrmatch` in `src/db/roles.py`, the chunked backfill; the `raw_retention_days` decision (kept, or dropped if question 7 says no) | `src/db/models/analysis.py`, `boxes.py`, `region_text.py`, `src/db/migrations/schema_00NN/` and `versions/00NN_identity_text_library.py` after the latest migration, `tests/db/_identity_text_library_plan.py` (plan tests of 2.9) | schema tests that the kinds, reader and trigger are accepted; the plan tests, as `op_app` | none | Sonnet, high |
| 2 | L18-P1 | Section 2.3: `resolve_reader_pair`, the pair mode of `read_region_text`, the `pair` recognizer value and its checks, the fold's use of both rows, the served words | `src/domain/text_consensus.py`, `src/services/detection/region_text_read.py`, `src/config/detection_profile.py`, `src/routers/curation/_region_profile_models.py`, `src/services/config_store/profile_field_checks.py`, `profile_dependency_checks.py`, `src/services/record/context.py`, `src/services/curation/identity_text_words.py`, `contracts/` | the four cases of the table, `reader_missing`, normaliser, two agreeing and two differing fixtures | B1 | Sonnet, high |
| 2 | L18-M1 | Sections 2.8 and 4.4 (after L18-R-DET passes): the detector model, export script, install group, publisher row, `plan_models` fix, preload rows, allow-list names, licence rows, the fitted constants | `models/identity_text_detector/`, `export/export_identity_text_detector.py`, `scripts/lib/model_groups.sh`, `model_setup.sh`, `export.sh`, `footprint.sh`, `src/config/footprint.py`, `src/services/models/idle_unload.py`, `src/services/engine_inference.py`, `src/services/training/builtin_engines.py`, `scripts/release/` (the publisher manifest), `ATTRIBUTION.md`, `INSTALLATION.md`, `docs/OCR.md` | installer tests in `tests/installer/` for the group; `plan_models` test (red first); the preload-row and allow-list tests; the guard test that an active profile keeps the detector loaded | R-DET; **deployment lanes 2, 3, 4, and 12** (or the one-row publisher) | Sonnet, high |
| 3 | L18-L1 | Section 2.2: the library job, stage, both analysers, enqueue after ingest and after every copy-text writer | `src/services/library/identity_text_pass.py` (new), `src/tasks/library_identity_text.py` (new), `src/config/job_kinds/library_identity_text.py` (new; the package's `__init__.py` registers it), `src/domain/queue_words.py`, the built-in profile constant in `src/config/` | unit: parent selection by long side, the per-vehicle and per-photo bounds, analyser identities change on detector or reader change but not otherwise, a typed reading never replaced, a rejected box never recreated, engine-down retries (no fail-open); db (pending wave run): ledger, writes, set-based pages | G0, B1, P1, M1 | Sonnet, high |
| 3 | L18-L2a | Section 2.6: reads, edit, settings, filter, typed search, two-edit fuzzy | `src/routers/curation/library_identity_text.py` (new), `identity_text_policy.py`, `_library_routes.py`, `src/services/library/photo_detail.py`, `settings.py`, `search.py`, `src/db/queries/library_filter/identity_text.py`, `src/domain/region_text.py` (the `max_edits` parameter), schemas, `contracts/` | route tests for each refusal and status; filter tests; a two-error variant found, a three-error one not; the typed plate found; the `make contracts` drift hook | G0, B1, P1, L1 | Sonnet, high |
| 3 | L18-L2b | Section 2.7 items 1 to 7 | `tests/sharing/`, `tests/db/test_identity_text_canary.py`, `tests/auth/`, `src/core/logging.py`, zip and sidecar tests, the purge route | each item is its own failing test first | L1, L2a | Opus, high (privacy lane) |
| 3 | L18-W1 | Section 3.2 profile rows | the plate example profile in `examples/region_profiles/`, `docs/CURATION.md` | profile validation test that the example names a shipped model and passes `profile_field_checks`; `pair` with the reader missing activates | P1, M1 | Sonnet, medium |
| 3 | L18-W2 | Export option `include_identity_text` | `src/services/curation/export_writers.py`, `export_manifest.py`, `src/db/repos/export_reads.py`, schemas, `contracts/` | the off-mode refusal, the option-off canary line, the class-by-name test | G0 | Sonnet, high |
| 3 | L18-RET | Section 2.11 | `src/tasks/periodic.py`, `beat_schedule.py`, the purge's `older_than` | a reading older than N days is purged and a newer one stays; no retention means no purge | G0, L1 | Sonnet, medium |
| 4 | L18-F1 | Section 2.10 | `frontend/src/lib/components/library/viewer/`, settings, filter UI, served words | `npm run check`, unit tests of the state mapping; browser tests written (pending wave run) | L2a | Sonnet, high |
| 4 | L18-DOC | Docs: `docs-site/docs/guides/plate-text.mdx` (library section, drop "not a library one"), `docs-site/docs/developer-guide/plate-text-dev.mdx`, `SECURITY.md` (plate text is personal data, owner-only, default off, copy-text limit when the detector is missing), `docs/ARCHITECTURE.md` | docs | `scripts/docs/check_docs_vs_code.py` green | all above | Haiku |
| (cond.) | L18-W3 | Reader fine-tuning on a project's person-validated readings | trainer family `line_reader` | | the weights' licence known | Sonnet, high |
| (cond.) | L18-R5B-DEL | The `eyes_open` deletion of 5.2 | the files listed there, one migration | highlight score unchanged on a fixture; `rg eyes_open` empty | R5B closes the question | Sonnet, medium |

Each lane brief carries this checklist:

- Names come from the code; a name in this plan that differs from the code wins only after the lane says so.
- A keep-list of what must not change.
- A deviation is asked first.
- Red before green.
- `make contracts` in the same commit as a wire change.
- Light checks only.
- Docs touched with the code.
- Cleanup of the worktree when merged.

The standing rules and how each is checked: database (set-based pages, an index and a plan test per
statement, SQL only in the repository layer: 2.9); API (thin handlers, contract generated: the drift
hook); Python and shell (ruff, mypy, shellcheck, the ratchets as commit gates); Docker (the image-policy
tests); no dead code (L18-RET or the column's removal, L18-R5B-DEL); bounded work (the table in 2.2).

## 7. Gate rows (chapter 18, run once on the merged branch)

| Row | What | Bar | How |
|---|---|---|---|
| G-1 | Each reader through the product on public hand boxes | the plate reader: at least 397 of 444 OpenALPR plates exact (R7 measured 401 on the ONNX CPU path; the margin allows for TensorRT numeric differences). PP-OCR alone: at least 330 of 444 (R7 measured 338) | `scripts/bench/library_eval_identity_text.py` (PT-E) |
| G-2 | Detector plus readers end to end on whole OpenALPR photos, for the shipped modes | (a) with the plate reader: detector recall at least 0.95 (IoU 0.5; **every** hand plate counts, including plates under the 32 px read floor, scored on the detector's boxes before the floor is applied, because the pass stores no box for a plate under the floor (`below_read_floor`); the share of hand plates at or above the floor is reported beside it with its own count, and the exact-read half of the bar is scored on those readable plates only) and exact read at least 0.90 times G-1's own count for the pair's chosen text; (b) PP-OCR alone (the fallback, and the default on a cloud box): the same relative bar against its own G-1 count; (c) **agreement tier:** of the plates where both readers agree, at least 0.97 exact (point value, Wilson interval reported, coverage reported). If (c) misses, the owner decides the word "confident" before it ships (it is a served word) | PT-E kit with the detector leg and the pair (L18-W1 adds the flag) |
| G-3 | Detector on the held-out Open Images test split | the bars of 4.3, as registered, including the corrected precision | L18-R-DET note |
| G-4 | Library pass on a mixed real set | 0 failed photos; every photo with a vehicle at or above the floor is `done` or `skipped` in both ledgers. Seed a **mixed** set (Open Images test photos with plates, plus COCO photos with vehicles at several scales) so close-ups are not all skipped. A changed reader set re-reads exactly the photos holding stored plate boxes: the count of reader calls equals the plates of those photos, and photos with no box make none. A changed detector re-runs pass A only | ingest into a fresh library, count calls |
| G-5 | Library search finds a plate | for at least 100 readings (so a miss rate under 5% is visible): the exact text in the search box puts the photo in the first 10; a 4-character fragment finds it through the filter; a one-error **and a two-error** variant find it; a three-error variant does not; `ABC-123` finds `ABC123` | live API test |
| G-6 | Sharing never leaks plate text | 0 planted readings in any share, link, partner or guest answer, the share zip or sidecars | `scripts/bench/_share_rows_privacy.py` plate-text row; `tests/sharing/` |
| G-7 | Canary and purge | the canary is green with the library world; the library purge leaves 0 in every table including the `txt` copy and `photo_search`, and the CLI purge exits 1 unless every count is 0 | `.venv/bin/python -m pytest tests/db/test_identity_text_canary.py -m db`; the purge route and the CLI |
| G-8 | Fail closed | with the detector not installed: the setting cannot turn on (409 `identity_text_unavailable`), the screen shows the served reason, the stage's reading pass refuses. With the plate reader not installed: the pair degrades to PP-OCR alone and the screen says so. With the ceiling `off`, nothing is stored and a typed plate finds nothing | live API and browser test |
| G-9 | VRAM and cost | Triton-reported memory of each model on first load (before and after, per card), photos per second of pass A and pass B at the deployment's footprints, and the share of pass B time in the cut and reader calls (the trigger for reopening the Rust chain, L-3), recorded under the deployment harness (no bar until the speed benchmark, owner, 19 November; on `tiny` the models join the deployment lane 10 measurement) | GPU row under the host lock |
| G-10 | No private model in any artifact | the release audit `scripts/release/audit_image_files.py` (with `image_audit_allowlist.txt`): image contents and release assets compared with the tracked tree, and the private detector's SHA-256 found nowhere. The hash is read at run time from a local git-ignored file passed to the script, never committed | the audit script |
| G-11 | Workspace walk | a project with the plate example: activate, ingest public photos, see readings with agreement in review, edit one, export with `include_identity_text`, check the JSONL, export without it, check no text | the label-and-train walk plus this row |
| G-12 | Screens | browser test plus the UX audit of the info panel, viewer overlay, settings and filter chip at desktop and 430 px | Playwright through pytest, `DISPLAY` for headed runs |
| G-13 | Chapter 3 | the R7 and R5b notes carry their Decision lines; every write-up under `docs/research/` for R0 to R8 has its archive line; the R3 paragraph and guard test are merged | review |
| G-14 (restated 12 Dec 2026, plan 15b: a library with plates off stores no reading through the pass; copy-text lines on stored plate boxes are in the text route and in `photo_search`; the purge removes plate readings and leaves those lines) | Library with the setting off | a library with no policy row stores no reading through the pass; copy lines on stored plate boxes are not in the text route or `photo_search`; the purge removes earlier stored plate lines | live API test over a fresh library |
| G-15 (restated 12 Dec 2026, plan 15b: no plate route, plate filter or plate part of the typed search returns a reading; the word search still finds the photo by its copy text) | Ceiling flip | readings stored, ceiling set to `off` and the API restarted: no route, filter or typed search returns one | live API test |
| G-16 | Roles | owner served; member, share link and other-library caller refused on every new route | `tests/auth/` |

## 8. Owner questions (eight, plain words first, each with the recommended answer)

1. *(Superseded 12 Dec 2026 by plan 15b: yes, copy text is always searchable.)* **When plate reading is off, may the ordinary text search still find a car by its plate?** Today it
   can: the text read from the whole photo already contains plates. *Recommended:* no. While plate reading
   is off, text inside a detected plate box is left out of search and of the photo's text list, and plate
   text already stored is removed. It costs one small detector pass over photos that have a vehicle, and it
   protects the "off means off" promise.
2. **Who may turn plate reading on?** *Recommended:* the library owner only. Editors, contributors and
   people with a share link can never turn it on or see plate text.
3. **Install the plate detector by default?** It is small (a 10 MB-class model, AGPL-3.0, with its
   attribution) and without it plate reading is "unavailable" and the text guard of question 1 cannot work.
   *Recommended:* yes, in the default install, on laptops, homelab and the cloud box. The plate reader stays
   opt-in.
4. **Cloud images: what do they carry?** *Recommended:* the detector (it is in the default install, so
   the build picks it up with no extra step) and not the plate reader, whose weights have no stated licence.
   On a cloud box PP-OCR reads alone, the screen says so, and a user can install the reader with one
   command.
5. **The plate reader's weights have no stated licence. Who asks the publisher, and what ships meanwhile?**
   *Recommended:* you open an issue on the fast-plate-ocr repository asking for the weights' licence and
   training data, and the date is recorded; until it is answered the reader stays an opt-in install, PP-OCR
   reads alone when it is missing, and nothing waits on the answer. The alternative is to accept the weights
   as they are and install them by default.
6. **May we ask the authors of the HUST-LEBW eye-blink set for the data?** It is research-only, given on
   request, not for redistribution, and commercial use needs the authors. *Recommended:* yes, you send the
   request; we use it for an internal evaluation with numbers only (no frame, path or label in the
   repository). If it is refused or unanswered after two weeks, the eyes-closed question closes on the
   public CEW set alone and the unused eyes-open code is removed.
7. **How long are plate readings kept?** *Recommended:* keep the "keep for N days" setting that already
   exists, and enforce it with a nightly job (default: no limit, readings live as long as the photo; the
   purge button removes them at once). The alternative is to remove the setting and say readings live as
   long as the photo.
8. **Release the detector's ONNX file the same way as the other models' ONNX files, and train on more data
   only if needed?** *Recommended:* yes to both. The detector's ONNX, model card and image attribution go on
   the repository's release page through the one publisher the deployment plan builds (its question 3, one
   answer for both), and never into a Docker image. CCPD (MIT, one country) is added to training only if
   the public Open Images recall bar is missed.

**Settled by the recommended answer (say if you disagree).** Plate reading is off by default, per library,
under the deployment ceiling. The label people see is "Plate text" (US English; code names stay
`identity_text`). Plate text is never in the library zip, sidecars, prints or shares; it can be in the
workspace dataset export only by an explicit per-export choice. Fine-tuning the reader waits for its
weights' licence. No owner check of set P transcriptions is needed (owner, 3 December: no sittings; a
50-crop look stays available). The vehicle size floor is fitted from data, not asked.

## 9. Sources consulted

- fast-plate-ocr repository and model zoo: <https://github.com/ankandrew/fast-plate-ocr>,
  <https://ankandrew.github.io/fast-plate-ocr/latest/inference/model_zoo/>. Code is MIT; no weights
  licence or training data are stated; `cct-s-v2-global-model` is the recommended default.
- open-image-models (the same author's plate detectors, YOLOv9): <https://github.com/ankandrew/open-image-models>.
  Code is MIT and the weights' licence and data are not stated, so they are not used.
- Open Images V7 licences: <https://storage.googleapis.com/openimages/web/factsfigures_v7.html>; download
  and per-image licence column: <https://storage.googleapis.com/openimages/web/download_v7.html>.
- CCPD: <https://github.com/detectRecog/CCPD> (MIT).
- Ultralytics licence: <https://www.ultralytics.com/license> (AGPL-3.0 by default; Enterprise licence for
  closed use). TensorRT export: <https://docs.ultralytics.com/integrations/tensorrt/>.
- NVIDIA TensorRT: <https://docs.nvidia.com/deeplearning/tensorrt/latest/index.html>.
- PostgreSQL 18, `pg_trgm` and `fuzzystrmatch` (`levenshtein_less_equal`); SymSpell's deletion-neighbourhood
  method (Garbe) for the two-edit key.
- MediaPipe Face Landmarker: <https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker>.
- HUST-LEBW: <https://thorhu.github.io/Eyeblink-in-the-wild/>, arXiv 1902.07891. Soukupova and Cech,
  CVWW 2016 (eye aspect ratio).
- GDPR Articles 2 and 25: <https://eur-lex.europa.eu/eli/reg/2016/679/oj>; CJEU C-212/13 *Rynes*.
- Reciprocal rank fusion: Cormack, Clarke and Buettcher, SIGIR 2009 (cited in the R3 note).
- The deployment profiles plan: [deployment_profiles_plan.md](deployment_profiles_plan.md) (sections 6.1 to
  6.3, 6.6, 8, 9.2, 10.5 and its lanes 2, 3, 4, 7, 10 and 12).

## Owner answers, 5 Dec 2026 (evening)

- **Recommended answers:** every recommended answer is accepted, except questions 4, 5 and 6, which change as follows.
- **Plate reader:** the plate reader (fast-plate-ocr) ships in the default install, and the owner accepts its weights as published. This replaces questions 4 and 5. It still reads side by side with PP-OCR, and their agreement marks a reading confident. Cloud images carry the reader too. ATTRIBUTION.md records the weights' unstated licence plainly.
- **Eye-blink set:** HUST-LEBW is used locally, for numbers only, to see what it gives. This replaces question 6. Lane L18-R5B also surveys other research labs' open eye-state models and datasets, with their licences, before choosing the measurement.

## Owner answers, 6 Dec 2026

- **Plate reading is ON by default (overrides L-6).** A library (and a workspace) with no policy row reads and
  stores plate text when the ceiling `OP_IDENTITY_TEXT_MAX_MODE` allows it; the default of the ceiling is `raw`,
  so a fresh install reads plates. The person can turn it off in Settings > Privacy; the ceiling `off` forces
  it off everywhere. Built by lane `c-p18on` (`effective_mode` is the one rule).
- **Plate text is ordinary photo data (overrides L-12 and the owner-only part of L-7).** "Licence plates are not
  secret, they are in the images; everything should be visible, searchable and viewable, as these are my photos
  and my work; we can disable it when we share with others." The people a library already serves see and search
  it through the normal library search; the hide rule and the scrub of copy-text lines on a plate box no longer
  apply to a library. Only shares exclude it unless the share's switch is on; exports carry it with the include
  option. The purge stays as the person's delete tool.
- **Left to build:** the plate text in the photo viewer's info panel, the per-share "include plate text" switch
  (a new per-share column: schema), and the library reading pass (L18-L1).
