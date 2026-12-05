# Plate reading in the Library and the Projects workspace, a shippable plate detector, and the chapter 3 close-out

Status: plan, 5 December 2026. Nothing here is built yet. Base: `int/consolidate` at `701755b54`.
This file is written for an implementation agent with no conversation memory. Every name below was
read from the code at that commit. A name marked "(new)" does not exist yet.

## 0. The user's job, and what this plan adds

OpenProcessor with Cropwright is a self-hosted photo Library (like Apple Photos) plus a Projects
workspace. In the workspace, a detector finds objects, the person labels their own classes cluster by
cluster, then trains and promotes a model. The owner's end goal for the workspace includes vehicles
(make and model). On 5 December the owner asked for plate reading in both places, the library and the project space,
so that the plates of the cars in the photos can be read. He also asked that every open item from the chapter 3 research be finished in this
chapter's work: set up, processing and complete in the code base.

| Part | What a person gets | Section |
|---|---|---|
| Library | They turn on "Plate text" for a library. Each vehicle in a photo gets its plate box and the text read from it. They can search a plate (exact, a fragment, or one or two wrong characters), see the box and text in the photo's info panel, and correct or remove a reading. Nothing reaches a share, a guest or an export. A purge erases it all | 2 |
| Workspace | The plate example profile works end to end: it runs our detector, then the plate reader. Readings show in review and can be edited. The vote is available. An export can carry the text if the person asks for it | 3 |
| Plate detector | A plate detector we trained on public data with our own trainer. It ships under the project license with its attribution and installs as one model group | 4 |
| Chapter 3 close-out | Run R7's private-set half; a second eyes-closed run (R5b) on a public face-burst set; the search decision of R3, cited where the code applies it; an archive of the raw research outputs | 5 |

Not in scope, now or later (owner, 5 and 18 November): a lookup from a plate to a vehicle record, an
owner or a person. No lane builds it and no code calls a service for it. Blurring a plate in a served
picture is also out (it would be a new engine output).

Naming rule (chapter 5, decision D10, enforced by `scripts/codegen/check_naming_leaks.py` scan B):
code identifiers, tables, routes, wire fields and model names say `identity_text`. Never write the
two-word US term for the plate as one identifier, and never use a `plate`-prefixed snake_case literal.
"Plate" appears only in prose, docs and served sentences. The new detector is the Triton model
`identity_text_detector` (new), the twin of `identity_text_reader`.

## 1. What exists today (verified)

### 1.1 Run R7 decision and the reader

- [identity_text_eval.md](../research/identity_text_eval.md) (run R7) is the decision record.
  - Plate boxes are read by `fast-plate-ocr` `cct-s-v2-global-model`: 401 of 444 public OpenALPR
    plates exact (90.3%, Wilson 87.2 to 92.7), +14.2 points over today's PP-OCR reader.
  - PP-OCR stays the reader of text over the whole image.
  - The set P half is parked, the confident tier is not shown, and the vote is not measured.
  - The 21 November amendment registers how set P is scored: boxes from a detector, truth from a
    two-model reference, a 200-crop public check, and bars 1 to 7.
- Triton model `models/identity_text_reader/config.pbtxt`:
  - `tensorrt_plan`, input `x` UINT8 `[3,64,128]`, outputs `indices` INT32 `[10]` and `scores` FP32 `[10]`.
  - Max batch 32, two GPU instances.
  - Built by `export/export_identity_text_reader.py`: a pinned ONNX from the publisher's release,
    the graph wrapped with an argmax output, an fp32 plan.
- Selection: region profile fields `text_recognizer` (`ocr` or `line_reader`), `text_line_reader_model`
  and `text_line_reader_version`.
  - Defined in `src/config/detection_profile.py` and `src/routers/curation/_region_profile_models.py`.
  - Checked in `src/services/config_store/profile_field_checks.py` and `profile_dependency_checks.py`
    (the model must be READY on activation).
  - Planned in `src/services/engine_inference.py` (`LINE_READER_MODEL`, `line_reader_spec()`).
  - Run in the Rust engine `ocr` branch (`native/frame_engine/src/branches/ocr/`).
- Install: group `identity_text` in `scripts/lib/model_groups.sh`, opt-in.
  - It is not in `MODEL_SETUP_ALL_GROUPS`.
  - The command is `./openprocessor models install --only identity_text`.
  - Why opt-in: the weights' license and training data are not stated by the publisher, and the owner
    has not cleared them (`ATTRIBUTION.md` weights table; `docs/OCR.md` "The opt-in line reader").
  - `INSTALLATION.md` does not list the group (a gap, fixed in lane L18-M1).
- Nothing preloads `identity_text_reader`: it is not in `docker-compose.yml`'s `--load-model` list, and
  `src/clients/model_residency.py` loads on first use only under `OP_LOAD_PROFILE=ingest`.

### 1.2 Workspace plate text (chapter 5 lanes PT1, PT2, PT3a, PT-E, T1, all merged)

- Storage:
  - `region_boxes`, `box_texts` (primary key `(box_key, reader)`, readers `ocr|vlm|vote`, `tier`
    `confident|partial|none`, `conf_char_min`, `n_frames`, `n_agree`) and `box_state`, all in
    `src/db/models/boxes.py`.
  - `region_text_runs` in `src/db/models/region_text.py`.
  - Trigram copy `txt.item_box_text`.
- Jobs: `region_text_reread`, `region_text_vote` and `identity_text_purge` (`src/tasks/region_text.py`).
  Routes are in `src/routers/curation/identity_text.py` and `identity_text_policy.py`.
- Search: the crops list takes `region_text`, `region_text_match` (`exact|fuzzy|fragment`) and
  `same_text_as` (`src/routers/curation/_crop_params.py`, `src/services/curation/region_text_search.py`).
- Privacy:
  - The ceiling `OP_IDENTITY_TEXT_MAX_MODE` (`src/config/identity_text.py`, modes `off|raw`).
  - The per-project row `identity_text_policies`. No row means `off`.
  - The write gate `src/services/curation/identity_text_gate.py` (`admit`, `texts_admitted`).
  - The mode hook `identity_text_mode.py`.
  - Log redaction in `src/core/logging.py` (`REDACTED_KEYS`, `redact_identity_text`).
  - The canary `tests/db/test_identity_text_canary.py`.
  - The purge CLI `./openprocessor identity-text purge`.
- Frontend:
  - Project screen "Text on objects" with Groups, Search and Privacy tabs (`frontend/src/routes/p/[project]/identity_text/`).
  - The review slot text row (`ReviewSlotPanel.svelte`, `IdentityTextReading.svelte`).
  - Region profile settings pages.
- Example profile: the plate profile in `examples/region_profiles/` (the non-wheel file).
  - It has an empty `detector_model`, so it runs the SAM 3 segmenter with a text prompt.
  - It reads with PP-OCR (no `text_recognizer`), has no vote keys and sets `text_confident_char_min: 0.0`.
- Evaluation kit (PT-E): `scripts/bench/library_eval_identity_text.py`.

### 1.3 Library side

- One engine call per photo: `ingest_engine_plan(service, library=True)` in
  `src/services/curation/ingest_gpu_decode.py`. It adds `faces`, `face_embed`, `ocr` (whole-photo PP-OCRv6
  copy text) and `signals`.
- Detections land in `items` and `detections`, then the fold writes `item_state.detector_class_name`.
  The library's primary detector comes from `OP_INGEST_PRIMARY_*` (`yolov11_small_trt_end2end`, COCO).
- Copy text:
  - Stored in `text_lines` (`item_key IS NULL`), searchable through `photo_search.doc`.
  - `photo_search` is written only by `src/db/repos/search_copy.py`, with configuration `op_simple`.
  - Shown by `GET /curation/projects/{project}/library/photos/{image_id}/text`.
  - Lines on a marked box are hidden through `src/services/library/photo_text.py` (`hide_marked`).
- Analysis versions:
  - `analysers` and `analysis_ledger` (`src/db/models/analysis.py`, `ANALYSER_KINDS` CHECK; `src/db/repos/analysers.py`).
  - Functions: `get_or_create_analyser`, `photos_needing`, `record_ledger`.
  - A changed model or config is a new analyser row, and `photos_needing` returns the photos to do again.
  - Pattern to copy: `src/services/library/meanings/build.py` (job `library_meanings_build`) and the
    stage table `STAGES` in `src/domain/queue_words.py` behind `POST /curation/projects/{project}/library/stages/{stage}/run`.
- No job re-runs an engine branch on photos already stored. A new pass needs its own job, which calls
  the engine with a plan holding only the new branches.
- The engine `region` branch runs a `RegionDetectorSpec` (`src/domain/frame_engine_detectors.py`)
  inside the request's `boxes`. The `ocr` branch can run the line reader. Read the region text path in
  `src/services/detection/region_text_read.py` and `src/services/curation/region_text_reread.py`. The
  reread job already runs on the engine pool as a registered job.
- Libraries are guarded by `refuse_library_on_workspace_route` and `LIBRARY_OPEN_ROUTES`
  (`src/routers/curation/_library_routes.py`). `/region_profiles` and `/region_stage` are open. Every
  `/identity_text*` and `/region_text*` route is refused with 409 `project_is_library`
  (`tests/library/test_workspace_guard.py`). So a library's effective mode is always `off` today, and
  `docs-site/docs/guides/plate-text.mdx` says "a workspace-project feature, not a library one".
- The region worker (`curation-detection-worker`) is in compose profile `curation`. A library-only
  install does not run it. That is why the library pass below is a library job and not the region worker.
- Settings:
  - `src/services/library/settings.py` (`LibraryValues`, `_wire`, `patch_settings`) and the wire
    models `LibrarySettings` and `LibrarySettingsPatch`.
  - The faces pattern: deployment switch `OP_FACES_ENABLED`, the library key `faces_enabled`, the
    served `faces_available`, 409 `faces_off`.
- Model status: `GET /curation/projects/{project}/models/status` returns `not_installed` for an
  optional model that is missing.
- Sharing is closed by construction:
  - One read path, `src/services/sharing/views.py`.
  - Closed wire models in `src/schemas/curation/sharing_reads.py`.
  - The details allow-list `src/domain/share_details.py`.
  - The schema walk `tests/sharing/test_share_wire.py` with its `forbidden` set.
- Exports:
  - The library zip (`src/services/library/zip_job.py`, sidecars from `src/domain/sidecar_tags.py`
    plus the native tag allow-list in `native/op_media/src/sidecar`).
  - The standalone sidecar export with the opt-in precedent `face_regions_export`.
  - Prints captions.
- Erasure: `src/services/erasure/catalogue.py` has `IDENTITY_TEXT_TABLES: tuple[Entry, ...] = ()`, an
  empty hook that `runner.erase_identity_text` consumes. Purge audit rows go to `privacy_purges`,
  counts only.
- Accounts (chapter 13): a library has one owner (`project_members`, `membership.owns`). Others reach
  it only through shares (viewer, contributor, editor, link visitor, partner).

## 2. Plate reading in the Library

### 2.1 Design (decisions, with the standard behind each)

| # | Decision | Why (standard or doc) |
|---|---|---|
| L-1 | Readings use the workspace tables (`region_boxes` on the vehicle item, `box_texts` with reader `ocr`, `box_state`). No new plate table | No duplicate of something that exists. The gate, purge (S1 to S5), canary, trigram search, vote and re-read already key on these tables |
| L-2 | A library job reads plates, not the region worker. Job kind `library_identity_text` (new), queue `library`, a `Stage` entry `identity_text` (new) in `STAGES`, analyser and ledger kind `identity_text` (new) | Library-only installs do not run the curation workers. The meanings build is the documented pattern |
| L-3 | Two steps inside one engine call per photo. The vehicle boxes stored at ingest go in as `boxes`. The `region` branch runs `identity_text_detector` inside each vehicle box. The cut of each plate box goes to the `ocr` branch's line reader | One decode per photo, on the GPU (owner direction, image path). Plates outside a vehicle are ignored, which costs less and gives fewer false boxes |
| L-4 | The reader is `identity_text_reader` when installed. Otherwise PP-OCR through `read_dominant_text` with the plate text rules. Each reading stores its reader and version through the analyser, and the info panel names the reader | The reader's weights are not cleared (owner question Q2). PP-OCR is Apache-2.0 and ships. R7 measured both: 90.3% against 76.1% exact |
| L-5 | The detector is required. Without `identity_text_detector` the feature is unavailable: the setting cannot be turned on, the job refuses, and the UI says why and gives the install command | Fail closed (project rule) |
| L-6 | Default off, per library, under the deployment ceiling `OP_IDENTITY_TEXT_MAX_MODE`. A library turns it on in Settings > Privacy. Turning it on writes the library's `identity_text_policies` row (mode `raw`) and queues the stage over existing photos (scope `missing`) | Plate text is personal data of third parties. GDPR Art. 25(2), data protection by default: "by default, only personal data which are necessary for each specific purpose ... are processed". The owner decides (Q1) |
| L-7 | Plate text is owner-only. It is never a field of a share, link, partner or guest answer. It is never in a zip, a sidecar, a print, a send-to-project or a log. It can be erased (one route, one CLI) | The share wire is closed by construction; extend the forbidden set and the canary rather than add a filter |
| L-8 | Correction is a person's claim (`box_text_set`, the existing workspace claim kind) through `src/services/record/human.py`. Removing a wrong box is the existing box reject. Drawing a missed box is `box_created` | The lock rule: automated writers never overwrite a person's text or box (`src/clients/occ_locks.py`, fold rank) |
| L-9 | Re-read when the version changes. The analyser identity is (`identity_text`, name, version, `config_sha256` over the detector, reader, input size, floor and text rules). A changed reader alone re-reads the stored boxes. A changed detector runs the region pass again but keeps person-validated boxes. Both are found with `photos_needing` | The library's analysis-version pattern (`places`, `meanings`) |
| L-10 | Bounded GPU cost (section 2.4) | Bounded work everywhere (`~/.claude/rules/api.md`) |
| L-11 | The confident tier is not shown and the vote is off, until R7's set P half decides (section 5.1) | R7 bars, never moved |

### 2.2 The library pass (lane L18-L1)

For one photo:

1. Select the parent boxes: the photo's items whose `item_state.detector_class_name` is in
   `parent_classes` of the built-in library config: `car`, `truck`, `bus`, `motorcycle` (the COCO names
   the primary detector stores; the lane checks the stored names on a real ingest before relying on
   them).
   - Only boxes whose short side is at least 96 native pixels. A plate in a smaller vehicle is under
     8 px high, which R7 counted as "too small".
   - At most 16 boxes per photo, largest first.
   - A photo with no parent box is settled `skipped` in the ledger, with no engine call.
2. One engine call with:
   - `boxes` = the parent boxes;
   - branches `region` (+ `ocr` with `line_reader` when the reader is READY);
   - `region_detector = RegionDetectorSpec(model='identity_text_detector', input_size=640, letterbox_fill=114, confidence_floor=<fitted, section 4.3>, output='fused')`.
   The lane copies the field values from the shipped `config.pbtxt` and the detector's registered
   operating point, never guesses them.
3. Write in one transaction, through `src/services/record/apply.py` (the identity-text gate sits
   inside it):
   - machine `region_boxes` on the vehicle item, with `detector` = the analyser name;
   - one `box_texts` `ocr` row per readable box (`text`, `text_raw`, `confidence`, `conf_char_min`, `tier`);
   - the folded item;
   - `search_copy.refresh` for the photo;
   - `record_ledger(..., kind='identity_text', state='done')`.
   Use `region_results` and `region_text.open_run` / `finish_run` the way
   `scripts/curation/worker/bulk_writer.py` does (it is the reference). Any helper the library job
   needs from `scripts/` moves to `src/services/` in the lane's first commit; `src` never imports
   `scripts`.
4. A typed reading (`box_text_set`) is never replaced, and a person-rejected box is never recreated.
   These are the rules `region_text_reread.py` already follows.

Job shape:

- Copy `library_meanings_build`: it pages `photos_needing(kind='identity_text', analyser=...)` in key
  order, holds no transaction across the engine call (LANE_RULES 3.10), is pausable, resumes from the
  ledger, keeps counts and codes only, and retries when the engine is down. Finishing "with nothing"
  while the engine is down would fail open.
- Opens the engine pool like `src/tasks/region_text.py` `_frame_engine`.
- The new job kind is registered in `src/config/job_kinds.py` and `src/tasks/` (new
  `src/tasks/library_identity_text.py`).

New ingest is covered without a second engine call per photo at ingest time:

- The stage runs after the commit group, on the `library` queue. The commit group enqueues the stage
  for the photos it stored when the library's mode is `raw` and the detector is installed, as the
  meanings stage is enqueued.
- The lane reads how `library_meanings_build` is triggered after ingest and copies that trigger. It
  does not add a branch to `ingest_engine_plan`: that would decode the photo for the pass at a time
  when the vehicle boxes are not yet stored.

### 2.3 Reads, search, edit, settings, privacy (lanes L18-L2a, L18-L2b)

Routes. The prefix is `/curation/projects/{project}/library`. Every route is owner-only
(`membership.owns`), with scopes `library.read` / `library.write`, and an entry in `ROUTE_ACCESS`
(`src/routers/_access.py`).

| Route (new unless marked) | What | Refusals |
|---|---|---|
| `GET /curation/projects/{project}/library/photos/{image_id}/identity_text` | The photo's readings: `box_id`, `bbox_norm` (photo coordinates), `text`, `tier`, `reader` (served label), `source` (`machine`/`person`), `vehicle_item` | 409 `identity_text_off` while the effective mode is `off` |
| `PUT /curation/projects/{project}/library/photos/{image_id}/identity_text/{box_id}` | Correct the text (claim `box_text_set`) | 409 `identity_text_off`; 422 text rules (`text_charset`, length) |
| `DELETE /curation/projects/{project}/library/photos/{image_id}/identity_text/{box_id}` | "Not a plate": rejects the box (existing reject claim) | 409 `identity_text_off` |
| `POST /curation/projects/{project}/library/photos/{image_id}/identity_text` | Draw a missed box on a vehicle (`box_created` with text) | 409 `identity_text_off`; 422 a box outside every vehicle |
| `POST /curation/projects/{project}/library/identity_text/purge` | Erase every reading of the library (the existing `identity_text_purge` job with the library world added) | 409 `identity_text_not_off` unless the mode is `off` first (mirrors `POST .../library/people/purge` and `faces_off`) |
| `GET`/`PUT /curation/projects/{project}/identity_text/policy` (exists) | Opened for libraries: add `/identity_text/policy` to `LIBRARY_OPEN_ROUTES`. Every other `/identity_text*` and `/region_text*` route stays workspace-only | 422 `identity_text_mode_above_ceiling` (exists); 409 `identity_text_unavailable` (new) when `raw` is asked and the detector is not installed |
| `POST /curation/projects/{project}/library/stages/identity_text/run` (the existing stage route, new stage) | Read the photos not yet done | 409 `identity_text_off`, `identity_text_unavailable`, queue paused |

Wire changes (one serializer; `make contracts`; commit `contracts/` in the same commit):

- `PhotoDetail` gains `identity_text: PhotoIdentityText` (new). It has `available` (bool), `count`, and
  `state` (`off` | `unavailable` | `pending` | `done` | `none_found`). It is never the text itself.
  The text is served only by the readings route, so a photo answer that is cached or shared cannot
  carry it.
- `LibrarySettings` gains:
  - `identity_text_mode`, read from the policy row and never stored in `project_settings.library`, so
    there is one source of truth;
  - `identity_text_available` (bool) and `identity_text_unavailable_reason` (`detector_not_installed` | `ceiling_off` | null);
  - `identity_text_reader` (`line_reader` | `general`).
  `tests/library/test_library_settings.py` keeps its single-reader rule. The policy row is read through
  `identity_text_policy.get_policy`.
- Library filter: a new rule field `identity_text` with operators `exact`, `fragment` and `fuzzy`. It
  lives in a new module `src/db/queries/library_filter/identity_text.py`, registered with the other
  families of `query.build()`.
  - It reuses the SQL of `src/services/curation/region_text_search.py` over `txt.item_box_text`,
    mapped item to photo.
  - `fuzzy` means at most two wrong characters. That is the workspace rule; the lane reads its exact
    definition there and does not invent one.
  - It is refused with 409 `identity_text_off` when the mode is `off`.
- Typed search: when the mode is `raw`, `search_copy._REFRESH_SQL` (and its `rebuild_sql`) adds the
  photo's best reading per box (person over vote over `ocr`) to `photo_search.doc`. Then a plate typed
  into the one search box finds the photo through the words list. Fragment and fuzzy matches go
  through the filter.
  - This follows run R3's decision (section 5.3): exact words in the text list, everything else
    vector plus exact filters.
  - The `identity_text_purge` job and the `raw` to `off` switch both refresh `photo_search` for the
    photos touched. `photo_search` is already in the canary's `STORING` list.
- Logs: add every new key that can hold a reading to `REDACTED_KEYS` in `src/core/logging.py`, and add
  the filter's query field to the `StripQueryString` keys.

Privacy closure (lane L18-L2b; each item is a test that fails first):

1. Shares. Add `identity_text` and the new wire field names to the `forbidden` set of
   `tests/sharing/test_share_wire.py`. Add a test that `sharing/views.photo_detail` and
   `photo_page`, for a library with readings in `raw`, hold no planted reading in any answer (viewer,
   link visitor, partner). Add a row to `scripts/bench/_share_rows_privacy.py` that plants a reading
   and probes every share route and the share zip.
2. Exports. `sidecar_tags` and the native sidecar allow-list never take a reading. Test it: plant a
   reading, build the zip with sidecars on, then search every entry and the XMP for the marker. The
   same applies to prints captions and send-to-project. There is no opt-in for the library zip; the
   workspace dataset export opt-in is in section 3.
3. Erasure. Append the readings to `catalogue.IDENTITY_TEXT_TABLES` (`box_texts`, plus the
   `txt.item_box_text` copy if the purge does not already reach it; the lane reads `runner.py` around
   `erase_identity_text`). Wire the library purge route to it. One photo's erase already cascades
   through `_PHOTO_CHAIN`; prove it with a test that reads 0 rows after.
4. Canary. Add a library world to `tests/db/test_identity_text_canary.py` (`tests/db/_identity_text_world.py`).
   It plants through the library job's write path, then checks `STORING` and `TEXT_COLUMNS`, logs,
   job rows, events and the zip manifest. After the purge, `tables_holding` must be empty.
5. Ceiling. With `OP_IDENTITY_TEXT_MAX_MODE=off`, the setting is `off` whatever the row says, nothing
   is read or stored, and the job settles photos `skipped`.
6. Owner-only. A member of another library and a share recipient get the one 404 `project_not_found`
   or no route at all (`tests/auth/test_route_access.py` covers every new route).

### 2.4 GPU cost bounds

| Bound | Value | Where |
|---|---|---|
| Photos read at all | only photos with at least one vehicle box of 96 px or more | step 1 of 2.2 |
| Boxes per photo | at most 16 vehicles | built-in library config |
| Engine back-pressure | the engine's admission (`OP_FRAME_ENGINE_MAX_IN_FLIGHT`, `RESOURCE_EXHAUSTED` with client backoff) | existing |
| Concurrency | the job's engine pool `open_pool(pool_size=2, max_concurrent=4)`, as `region_text_reread` | `src/tasks/library_identity_text.py` (new) |
| Queue | `library`, pausable (`PAUSABLE_QUEUES`) | existing |
| Model residency | both models load on first use only. `engine_inference.plan_models(plan)` lists them, and `model_residency.ensure_loaded` loads them in every load profile, not only `ingest`. Neither is added to the compose `--load-model` lists | `src/clients/model_residency.py` (lane L18-M1 widens on-demand loading to a named list of on-demand models) |
| VRAM (estimate, measured at the gate) | detector: YOLO26n FP16 at 640, engine about 10 MB, one context about 150 to 300 MB. Reader: fp32 64 x 128, about 50 MB per instance | gate row G-9 |

Deployment tiers. A parallel plan (`docs/design/deployment_profiles_plan.md`, being written) places
models per tier. These two models are small and load on demand, so they fit the laptop tier (4 GB). That
plan decides whether a tier installs the detector by default. This plan only requires that each model is
its own install group and that nothing preloads it.

### 2.5 Frontend (lane L18-F1)

Svelte with TypeScript, `$lib` aliases, `npm` only. Every sentence is a served word: add the library
words to `src/services/curation/identity_text_words.py`, never a string in a component. The
user-visible label is "Plate text" (owner question Q6). Text is in US English
(`scripts/codegen/check_us_spelling.py`).

- `frontend/src/lib/components/library/viewer/InfoPanel.svelte`: a "Plate text" section after "Objects
  found". It shows each reading with its tier, its reader label and a "Corrected by you" mark. It has an
  inline edit, a "Not a plate" action and a "Draw a box" action. In the `off`, `unavailable` and
  `pending` states it shows the served sentence. `unavailable` names the install command.
- `PhotoViewer.svelte`: a box layer next to `TextLayer.svelte` and `FaceBoxes.svelte`
  (`IdentityTextBoxes.svelte`, new). It is toggled with the other overlays.
- Settings > Privacy: a "Plate text" toggle. It is disabled while `identity_text_available` is false,
  and says why. On "turn on" it shows an estimate (the photos with vehicles and the expected GPU time,
  from the stage's open count). It also has a "Remove all plate text" action (purge, with the same
  confirm as the face purge, only when off).
- Search: a filter chip "Plate text" with exact, fragment and close match, in the library filter UI.
- Queues page: the new stage shows through the existing `open_counts`.
- Browser check (user rule: type checks do not prove a feature works). Open the library, turn the
  feature on, and wait for the stage. Then check that a photo shows its box and text, the edit sticks,
  search finds it, and a share link of that photo shows none of it. Take full-page screenshots at
  desktop and 430 px, then the UX audit of every changed screen.

## 3. Plate reading in the Projects workspace

### 3.1 What works today

- A person activates a region profile in settings (`/region_profiles`).
- The region worker reads each region with PP-OCR, or with the line reader when the profile says
  `text_recognizer: line_reader`.
- Readings show in review and are editable. The Text on objects screen groups and searches them.
- The privacy tab sets the mode.
- Re-read and vote jobs exist, and the purge exists.

### 3.2 What is missing, and the lane that closes it

| Gap | Fix | Lane |
|---|---|---|
| The example profile has no detector (SAM 3 prompt only, needs the gated SAM 3 and the segmenter) | Set `detector_model: identity_text_detector` and keep the segmenter as an optional second leg. The example's input size and floor come from section 4.3 | L18-W1 |
| The example reads with PP-OCR | The example says `text_recognizer: line_reader` with `text_line_reader_model: identity_text_reader`. Activation refuses it when the reader is not installed (existing check). The served refusal names the install command and the one-field switch to `ocr`. Section 4.5 covers the default if the owner keeps the reader opt-in | L18-W1 |
| The vote keys are absent | Add `text_vote_method: off` (explicit), basis `capture_window`, window 5.0 s and min frames 2 to the example. The method stays `off` until R7's set P half measures the vote | L18-W1 |
| The confident tier is disabled (`text_confident_char_min: 0.0`) | Unchanged until R7's set P half decides. If it is shown, the example gets the fitted cut | L18-R7P, then L18-W1 |
| Export carries no text | A new export option `include_identity_text` (default false). It is accepted only while the project mode is `raw`. It writes `identity_text.jsonl` next to the labels (one line per exported box: `box_id`, class **name**, `text`, `tier`, `reader`) and, in COCO format, `attributes.identity_text` on the annotation. The export manifest records that the option was used, never the text. The canary's export-line check is extended: with the option off, no reading appears | L18-W2 |
| The plate detector is not trainable from the product | It already is: the plate class trains like any class (YOLO26 trainer) and promotes to a `detector_model`. Nothing to build; the gate walk W-1 proves it | gate |
| The reader is not trainable from the product | Fine-tuning the reader on a project's person-validated readings (fast-plate-ocr training CLI, MIT) is a separate, larger lane, conditional on owner question Q5 | L18-W3 (conditional) |

Send-to-project from a library does not carry readings, as today. The workspace project reads its own,
under its own mode.

## 4. The shippable plate detector

### 4.1 Rules

- The detector run R7 used for set P is the owner's private model (a YOLO26-nano trained on a private
  photo store). It never ships, never enters an image, a release asset or a tracked file, and no export
  script fetches it. An earlier release leaked an untracked private model into an image. The release
  audit (image contents compared with the tracked tree) is a gate row (G-10).
- We train our own detector on public data with permissive terms, using our own trainer, and ship it
  under the project's license with the data attribution.

### 4.2 Data

| Set | What | Terms (official page) | Use |
|---|---|---|---|
| Open Images V7, class "Vehicle registration plate" (`/m/01jfm_`), train + validation + test boxes, images whose per-image `License` is CC BY 2.0 | Real photos from Flickr, varied countries, the closest match to library photos | "The annotations are licensed by Google LLC under CC BY 4.0 license. The images are listed as having a CC BY 2.0 license", with no warranty per image ([Open Images V7 facts and figures](https://storage.googleapis.com/openimages/web/factsfigures_v7.html)). `scripts/datasets/fetch_openimages_plates.py` already filters by the per-image `License` column and writes `ATTRIBUTION.csv` | train on train; fit the operating point on validation; bars on test (never trained on) |
| CCPD (ECCV 2018) | about 300,000 parking photos of Chinese plates | MIT ([detectRecog/CCPD](https://github.com/detectRecog/CCPD)) | supplement only if the Open Images recall bar is missed (owner question Q4); never in the test split |
| OpenALPR benchmark `endtoend` (444) | close-up car photos with plate box and text | image terms not stated; local only, numbers only (R7's rule) | end-to-end check only (gate row G-2), never trained on |
| Not used | UFPR-ALPR, RodoSol-ALPR (non-commercial, on request), UC3M-LP (terms conflict between the archive's custom terms and third-party claims), Roboflow mirrors (per-upload terms, often unclear provenance) | | |

Counts. Open Images publishes no per-class table. A secondary source gives 7,852 train / 512
validation / 1,570 test boxes for this class in Open Images V4, and later versions raised validation and
test density. Lane L18-D0 counts the real V7 numbers from the box CSVs, after the CC BY 2.0 filter and
after dropping `IsGroupOf=1` boxes. It writes them into the registration of section 4.3 before any
training.

Train only on images where the class is human-verified present (image-level label, `Confidence` 1).
Open Images boxes are not exhaustive for every class on train images, so an unverified image would teach
the model that plates are background.

Inputs match inference. Each training image yields the whole frame, plus one cut per Open Images `Car`,
`Truck`, `Bus` or `Motorcycle` box that contains a plate box (the box grown by 10%). Library and
workspace inference run inside vehicle boxes, so the model must see that scale. The cuts are written as
their own images with their own YOLO labels. A cut and its frame always stay in the same split.

### 4.3 Training recipe and bars (lane L18-R-DET, a registered research run)

The registration is written first, in `docs/research/identity_text_detector_eval.md` (new), and
committed before any training. The bars below are fixed there.

- Trainer: `docker/trainer` (Ultralytics YOLO26, `VALID_FAMILIES = {'yolo26'}`). Ultralytics is
  AGPL-3.0 ([Ultralytics license](https://www.ultralytics.com/license)), which matches this project's
  AGPL-3.0-or-later.
- Route: import the fetched set as a workspace project through the existing dataset import (`openimages`
  and `yolo` importers in `src/services/curation/dataset_import/`), then export, train and promote. This
  is the product path, so it is also the walk. The fallback, if the import of about 20,000 images is too
  slow for one GPU window, is to run the trainer image directly on the YOLO folder with the same
  `job.json` (`docker/trainer/job_spec.py`). Use one or the other, never both.
- Model: YOLO26n, imgsz 640, from `yolo26n.pt` (AGPL-3.0, Ultralytics). Train 100 epochs, early stop at
  patience 20, the trainer's default augmentation preset, seed `20261205`. Expect about 2 to 3 hours on
  one A6000 in the background. A run past twice that stops and reports.
- Operating point: the highest confidence floor on the validation split where recall is at least 0.90.
  Score on the test split at IoU 0.5.
- Bars (on the Open Images test split, boxes at least 16 px high in the image the model sees; those are
  the plates a reader can read):
  1. Recall at least 0.90 and precision at least 0.90 at the fitted floor, each with a Wilson 95%
     interval. Reported for whole frames and for vehicle cuts separately. The bar applies to the cuts,
     the input of inference.
  2. On the OpenALPR 444 photos (whole frames, detector boxes against the hand boxes, IoU 0.5): recall
     at least 0.95. These are close-ups, so a lower number means a broken model, not a hard set.
  3. A miss on bar 1: add CCPD (only with the owner's yes, Q4) and run once more. A second miss ships
     nothing; the feature stays unavailable and the owner decides.
- Report mAP50 and mAP50-95 as information, not as bars. Report the private set's numbers never.

### 4.4 Export, ship and install (lane L18-M1)

Follow the existing pattern of `yolo26_small_trt` and `yolov11_small_trt_end2end`:

- `models/identity_text_detector/config.pbtxt` and `labels.txt` (new). One class, named by name in
  `labels.txt`. The fused output `[300,6]` the profile check requires (`profile_dependency_checks.py`).
  UINT8 input, FP16 plan.
- `export/export_identity_text_detector.py` (new). It downloads our released ONNX (NMS-free YOLO26 head,
  `onnx_head.nms_free_head_problem` passes), pinned by SHA-256, and builds the plan with
  `export/yolo_trt_build.py`. TensorRT practice ([Ultralytics TensorRT
  integration](https://docs.ultralytics.com/integrations/tensorrt/), [NVIDIA TensorRT
  documentation](https://docs.nvidia.com/deeplearning/tensorrt/latest/index.html)): build FP16 on the
  deployment GPU with the same TensorRT version (engines are not portable), no INT8 (the project's INT8 is
  opt-in and needs its own calibration and measurement).
- Weights host: a release asset of this repository (owner question Q3). The asset holds the ONNX, a
  `MODEL_CARD.md` and the `ATTRIBUTION.csv` of the training images. It never goes into a Docker image.
- Install group `identity_text_detector` (new) in `scripts/lib/model_groups.sh` and
  `scripts/lib/model_setup.sh`. It is opt-in like `identity_text` unless the deployment profiles plan puts
  it in a tier. Command: `./openprocessor models install --only identity_text_detector`.
  - Add its `EXPORT_TIMES` entry in `scripts/lib/export.sh`.
  - Add `Shipped(...)` in `src/services/training/builtin_engines.py`.
  - Bump `MODEL_VERSION` in `export/sync_model_seed.py` if the seed changes.
- `INSTALLATION.md`: list both groups `identity_text` and `identity_text_detector` with one line each.
- `ATTRIBUTION.md`:
  - a weights-table row (our detector, AGPL-3.0, trained on Open Images V7 CC BY 2.0 images with
    CC BY 4.0 annotations, base `yolo26n.pt` AGPL-3.0, redistributable: yes, with attribution);
  - a dataset paragraph for the training subset;
  - the CCPD paragraph only if CCPD is used.
- Model card (in the release asset and in `docs/research/identity_text_detector_eval.md`): data and
  counts, licenses, recipe, the bars and their results, the operating point, the known limits (country
  mix of Open Images, small plates, night photos), and the intended use. The intended use is reading
  plates in your own photos. It is not for surveillance and not for a lookup of owners.
- On-demand loading: `src/clients/model_residency.py` loads `identity_text_detector` and
  `identity_text_reader` on first use in every load profile. Add a test that `plan_models` lists both
  for the library plan.

### 4.5 If the reader stays opt-in

The detector ships clean. The reader does not until its terms are cleared (Q2). The library falls back
to PP-OCR and says so (L-4). For the workspace example profile there are two choices: the example ships
with `text_recognizer: line_reader` and is refused with a clear message until installed (recommended,
because the accurate reader is the one R7 chose), or it ships with `ocr`. Owner question Q2 settles both.

## 5. Chapter 3 open items

### 5.1 R7, the private-set half (lane L18-R7P, a GPU window)

The protocol is already registered: the 21 November amendment in
[identity_text_eval.md](../research/identity_text_eval.md). Nothing in it is re-registered or moved.
Steps, all under `artifacts_local/research/R7/` (git-ignored), counts printed only:

1. `scripts/research/identity_text/setp_inputs.py select`: the 1,000 reader photos and 120 vote bursts.
2. `scripts/research/identity_text/detect_setp_plates.py` in the trainer image. It uses the
   **registered** detector of the amendment, the private weights pinned by SHA-256, which never leave
   the private store. This is research use only; nothing here ships.
   - A sensitivity row with our public detector (section 4) is registered as an addendum before
     anything is scored. It is reported and never used for a decision.
3. `setp_inputs.py sheets`: the contact sheets with the 200 public-check crops mixed in blind.
4. Two independent transcription passes by a hosted model (Haiku, allowed for the test sets by the
   owner, 17 November), started by the coordinator. Then `setp_inputs.py reference`. The owner may look
   at 50 random agreed crops if he wants; it is not a gate (owner, 3 December: no sittings, e2e evidence
   stands in).
5. Run the product's readers on the same crops, then `scripts/research/identity_text/evaluate.py setp`.
   Bars 1 to 7 as registered.
6. Throughput rule 5, only if the reader clears rules 1 and 2. It runs on a quiet card under the host
   lock, 3 repetitions at batch 32.

Decisions this run makes, written into the R7 note's Decision line:

- Reader: confirmed or not on set P. If it misses, the product's default stays PP-OCR everywhere and the
  line reader stays a choice.
- Confident tier: shown only if bar 3 holds. That needs at least 1,227 agreed boxes at 30% coverage. If
  part reader yields fewer, the tier is "not shown" whatever the reader does, and that is the expected
  outcome on 1,000 photos. It is recorded plainly, and lane L18-W1 leaves `text_confident_char_min`
  at 0.0.
- Vote: measured only with at least 30 groups of 3. It goes on by default (library and example
  profile) only if its gain is at least 2 points with the interval above 0. Otherwise it stays off.

GPU: about 15 minutes of detector and reader time, plus about 5 minutes of quiet card for rule 5.

### 5.2 R5b, eyes closed on a face-burst set (lane L18-R5B)

Why R5 missed ([photo_quality_eval.md](../research/photo_quality_eval.md)):

- The closed-eyes precision on CEW was 0.880 to 0.919 (under 0.90 in 3 of 10 half-directions).
- The judge groups held 1 group with faces, so the eyes tier was never tested on bursts.

Chapter 3's rule is that a miss closes the question, so this is a new registered run. It is not a
re-score of R5. It is written into `docs/research/photo_quality_eval.md` as a new section "R5b",
registered before scoring.

- Question: does a published blink measure tell closed eyes at the registered precision, and does
  leading the face tier with it pick the frame people prefer in bursts with faces?
- Arms:
  - E0: today's MediaPipe blendshape rule (the baseline, already measured).
  - E1: the eye aspect ratio from the same Face Landmarker landmarks, from Soukupová and Čech, "Real-Time
    Eye Blink Detection using Facial Landmarks" (CVWW 2016).
  - E2: both, a face counted closed only when both say closed.
  - The landmarker: [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker),
    Apache-2.0.
- Data:
  - CEW (eyes, `scripts/datasets/fetch_cew.py`), as R5.
  - Face bursts: HUST-LEBW, "Towards Real-time Eyeblink Detection in the Wild" (arXiv 1902.07891;
    [project page](https://thorhu.github.io/Eyeblink-in-the-wild/)). It has 673 clips from 172 people,
    each a 10- or 13-frame open, closed, open sequence, in varied poses and lighting.
  - Its terms are not stated (the clips come from films), so it is local only, numbers only, and no
    frame or path enters a tracked file. That is R7's rule for OpenALPR (owner question Q10).
  - Groups: windows of up to 6 consecutive frames holding at least one labelled closed frame and one
    open frame, faces at least 64 px. Seeded draw `20261205`, 300 groups.
  - A fetch script `scripts/datasets/fetch_hust_lebw.py` (new) follows the `scripts/datasets/_common.py`
    pattern and the data register.
- Truth:
  - (a) The labelled eye state per frame, for the eyes line.
  - (b) For "which frame is best", the R5 judge protocol: two hosted-model passes with shuffled order,
    dropping groups the passes disagree on.
- Bars (unchanged from R5):
  - closed-eyes precision at least 0.90 and recall at least 0.80 in both directions on CEW **and** on
    the HUST-LEBW frames;
  - T2+E beats T2 by more than the seed spread on the judged groups.
- Decision: if an arm clears every line, lanes Q2a and Q2b (chapter 5 cards) reopen with that arm. Q2a
  must still prove the TFLite to ONNX or TensorRT conversion, or stop. If not, the question closes for
  good, `eyes_open` stays empty, and lane L18-R5B deletes any code path that still reads it (no dead
  code; the lane checks with `rg eyes_open`).
- Cost: CPU, about 30 minutes (the landmarker runs on the CPU), plus 600 judge calls.

### 5.3 R3, the search decision (no product lane needed)

The decision in [hybrid_search_eval.md](../research/hybrid_search_eval.md): vector search with exact
filters. Text search in the AND form may be fused for exact words; the OR form is not to be used. The
code already applies it:

- `src/services/library/search.py`:
  - the words list goes through `library_search_reads.ranked_words_sql`, which calls
    `websearch_to_tsquery('op_simple', ...)`, the AND form, through the definer function
    `op_photos_matching`;
  - the meaning list is the frame vector space, with the library filter running inside the vector
    search;
  - both are fused by reciprocal rank in `fuse_ranked`, read to `SEARCH_DEPTH = 500` and paged by
    cursor.
- `src/services/vector_index/search.py`: the exact filter is an `item_state`/`photo_state` predicate
  inside the vector search, and `choose_path` picks the exact read or HNSW.
- `src/db/queries/library_filter/*.py`: the exact filters. Tests are in `tests/library/test_search.py`.
- No OR-form text query exists in `src/` (checked with `rg websearch_to_tsquery src`).

Lane L18-ARCH adds one "Where the decision is applied" paragraph with these paths to the R3 note, and
adds a guard test (new, `tests/library/test_search_text_form.py`) that fails if a library text query is
built with `to_tsquery` over OR-joined terms. The plate filter of section 2.3 joins as an exact filter
family, and plate words join the words list, both inside this decision.

### 5.4 Archive of raw research outputs (lane L18-ARCH)

Raw outputs live under `artifacts_local/research/` (git-ignored): R0 to R8, the chapter 10 RQ runs, and
others, several GB in all. They are kept for the research paper and are never bulk-deleted (standing
rule).

- Tool: `scripts/research/archive_run.py` (new). It is committed and generic, with a header, `--help`
  and a test in `tests/research_scripts/test_archive_run.py`.
  - Arguments: `archive_run.py <run_dir> --class public|private --dest <root> [--dry-run]`.
  - It copies the run, writes `MANIFEST.json` (relative path, size and SHA-256 of every file, the run
    id, the source commit, the date and the class), reads the copy back and checks every hash.
  - It refuses `--class private` when `--dest` lies inside the public root. The two roots come from a
    local, git-ignored file (`artifacts_local/research/ARCHIVE_ROOTS.toml`, new), so no private path is
    ever in the tracked tree.
  - It deletes nothing. Local copies stay until the owner asks for a cleanup by name.
- Classes:
  - **public**: outputs computed only from public data (COCO, Open Images, OpenALPR counts, CEW,
    GENKI-4K, HUST-LEBW numbers).
  - **private**: anything derived from set P, the owner's photos or a hosted model's view of them. A
    mixed run is split by file, and the lane writes the split into the private plan hub, not here.
- Destinations: the owner's NAS research archive (public class, one folder per run, cleared by the
  owner on 5 December) and a separate private NAS location (private class). The concrete paths live
  only in the local roots file and the private plan hub.
- Each write-up in `docs/research/` gets one line under "Reproduce": "Raw outputs: archived (manifest
  SHA-256 `<hex>`)" for the public class, or "Raw outputs: archived privately" for the private class.
  The manifest hash lets anyone holding the archive verify it. No path is named.

## 6. Lanes, in order

Proposed as **chapter 18, "Plate reading and the research close-out"**. No chapter 8 to 17 card covers
library plate text: chapter 5's scope line says "no library view is specified". The coordinator writes
the cards in the plan hub from this section. Stage 0 needs nothing from code in flight and can run
beside the current chapter. Lanes follow the shared lane rules: own worktree under `.claude/worktrees/`,
one commit per concern, hooks on, light checks only (no stack, database-backed suite, GPU or e2e run in
a lane), and integration tests marked "pending wave run".

There is no write-then-rewrite. The schema lane goes first, the detector's name and output contract are
fixed in section 4.4 before any lane uses them, and the library job is written once, against the final
model names.

| Stage | Lane | What | Files (main) | Red first, then green | Model, effort |
|---|---|---|---|---|---|
| 0 | L18-D0 | Fetch and count the detector training set; vehicle cuts; the CC BY filter; pinned manifest | `scripts/datasets/fetch_openimages_plates.py` (a new `--purpose detector` mode, or a sibling script if the modes do not share a concern), `scripts/datasets/manifests/` | unit tests of the split rule (a cut and its frame in one split), the verified-label filter and the license filter in `tests/datasets/` | Sonnet, medium |
| 0 | L18-R-DET | Registration (first commit), then the training run in a GPU window (the coordinator starts it), the bars, the model card. Writes `docs/research/identity_text_detector_eval.md` | research note; `scripts/research/identity_text/` (scoring helpers reuse `score.py`) | tests of the IoU match and the floor fit in `tests/research_scripts/` | Sonnet, high |
| 0 | L18-R7P | Section 5.1 | R7 note only; scripts exist | none new (scripts are tested) | Sonnet, high |
| 0 | L18-R5B | Section 5.2 | `scripts/research/photo_quality/` (EAR arm), `scripts/datasets/fetch_hust_lebw.py`, R5 note | EAR unit test on synthetic landmarks; window draw test | Sonnet, high |
| 0 | L18-ARCH | Section 5.4 and the R3 paragraph and guard test of 5.3 | `scripts/research/archive_run.py`, tests, write-up lines | the private-into-public refusal test; the manifest round-trip test; the OR-form guard test | Sonnet, medium |
| 1 | L18-B1 | One migration for the chapter: `identity_text` in `ANALYSER_KINDS` (the new `src/db/migrations/schema_00NN/` package plus `versions/00NN_identity_text_library.py` after `0052_ui_preferences`), any index the library reads need. A plan file `tests/db/_identity_text_library_plan.py` | `src/db/models/analysis.py`, migration | schema test that the kind is accepted; plan tests (below) | Sonnet, high |
| 1 | L18-M1 | Section 4.4 (after L18-R-DET passes) | `models/identity_text_detector/`, `export/export_identity_text_detector.py`, `scripts/lib/model_groups.sh`, `scripts/lib/model_setup.sh`, `scripts/lib/export.sh`, `src/services/training/builtin_engines.py`, `src/clients/model_residency.py`, `ATTRIBUTION.md`, `INSTALLATION.md`, `docs/OCR.md` | installer tests in `tests/installer/` for the group; `plan_models` test; residency test that an on-demand model loads in profile `full` | Sonnet, high |
| 2 | L18-L1 | Section 2.2 and 2.4: the library job, stage, analyser, enqueue after ingest | `src/services/library/identity_text_pass.py` (new), `src/tasks/library_identity_text.py` (new), `src/config/job_kinds.py`, `src/domain/queue_words.py` | unit: parent selection, analyser identity changes on reader/detector change, typed reading never replaced, engine-down retries (no fail-open); db (pending wave run): ledger and writes | Sonnet, high |
| 2 | L18-L2a | Section 2.3 reads, edit, settings, filter, typed search | routers under `src/routers/curation/` (a new `library_identity_text.py`), `src/services/library/photo_detail.py`, `settings.py`, `src/db/queries/library_filter/identity_text.py`, `src/db/repos/search_copy.py`, schemas, `contracts/` | route tests for each refusal; filter tests; search finds a planted reading; `make contracts` drift hook | Sonnet, high |
| 2 | L18-L2b | Section 2.3 privacy closure, items 1 to 6 | `tests/sharing/`, `tests/db/test_identity_text_canary.py`, `src/services/erasure/catalogue.py`, `src/core/logging.py`, zip and sidecar tests, the purge route | each item is its own failing test first | Opus, high (privacy lane, the deeper read the roadmap asks for) |
| 2 | L18-W1 | Section 3.2 profile rows | the plate example profile in `examples/region_profiles/`, `docs/CURATION.md` | profile validation test that the example names a shipped model and passes `profile_field_checks` | Sonnet, medium |
| 2 | L18-W2 | Export option `include_identity_text` | `src/services/curation/export*.py`, `src/db/repos/export_reads.py`, schemas, `contracts/` | the off-mode refusal, the option-off canary line, the class-by-name test | Sonnet, high |
| 3 | L18-F1 | Section 2.5 | `frontend/src/lib/components/library/viewer/`, settings, filter UI, served words | `npm run check`, unit tests of the state mapping; browser tests written (pending wave run) | Sonnet, high |
| 3 | L18-DOC | Docs: `docs-site/docs/guides/plate-text.mdx` (library section, drop "not a library one"), `docs-site/docs/developer-guide/plate-text-dev.mdx`, `SECURITY.md` (plate text is personal data, owner-only, default off), `docs/ARCHITECTURE.md` | docs | `scripts/docs/check_docs_vs_code.py` green | Haiku |
| (cond.) | L18-W3 | Reader fine-tuning on a project's person-validated readings (Q5) | trainer family `line_reader` | | Sonnet, high |

Plan tests. Every new SQL statement gets an `EXPLAIN` test as `op_app` through `tests/db/_app_plan.py`
(row-level security on, no JIT), sized like `tests/db/_plan_seed.py`. The statements:

- `photos_needing` for kind `identity_text` (uses `ix_analysis_ledger_open`);
- the parent-box read per photo;
- the readings read per photo;
- the library filter (exact, fragment and fuzzy over `txt.item_box_text`, trigram index);
- the `photo_search` refresh with readings;
- the purge chunks for a library world.

Templates: `tests/db/test_region_text_plans.py`, `tests/db/test_identity_text_purge_plans.py`,
`tests/db/test_library_index_plans.py`.

Each lane brief carries this checklist:

- Names come from the code; a name in this plan that differs from the code wins only after the lane says
  so.
- A keep-list of what must not change.
- A deviation is asked first.
- Red before green.
- `make contracts` in the same commit as a wire change.
- Light checks only.
- Docs touched with the code.
- Cleanup of the worktree when merged.

## 7. Gate rows (chapter 18, run once on the merged branch)

| Row | What | Bar | How |
|---|---|---|---|
| G-1 | Reader through the product on public hand boxes | at least 397 of 444 OpenALPR plates exact (R7 measured 401 on the ONNX CPU path; the margin allows for TensorRT numeric differences) | `scripts/bench/library_eval_identity_text.py` (PT-E) |
| G-2 | Detector plus reader end to end on whole OpenALPR photos | detector recall at least 0.95 (IoU 0.5) and exact read at least 0.85 of all 444 | PT-E kit with the detector leg (L18-W1 adds the flag) |
| G-3 | Detector on the held-out Open Images test split | the bars of section 4.3, as registered | L18-R-DET note |
| G-4 | Library pass on real photos | 0 failed photos; every photo with a vehicle at least 96 px is `done` or `skipped` in the ledger; a changed reader version re-reads exactly the photos holding readings | ingest 200 public Open Images test photos with plates into a fresh library |
| G-5 | Library search finds a plate | for 20 readings: the exact text in the search box puts the photo in the first 10; a 4-character fragment and a one-error variant find it through the filter | live API test |
| G-6 | Sharing never leaks plate text | 0 planted readings in any share, link, partner or guest answer, the share zip or sidecars | `scripts/bench/_share_rows_privacy.py` plate-text row; `tests/sharing/` |
| G-7 | Canary and purge | the canary is green with the library world; the library purge leaves 0 in every table, and the CLI purge exits 1 unless every count is 0 | `.venv/bin/python -m pytest tests/db/test_identity_text_canary.py -m db`; the purge route and the CLI |
| G-8 | Fail closed | with the detector not installed: the setting cannot turn on (409 `identity_text_unavailable`), the UI shows the served reason, and the stage refuses. With the ceiling `off`, nothing is stored | live API and browser test |
| G-9 | VRAM and cost | measured peak VRAM of both models on first load, and photos per second of the pass at batch 32 on one A6000, recorded (no bar until the speed benchmark, owner, 19 November) | GPU row under the host lock |
| G-10 | No private model in any artifact | the release audit: image contents and release assets compared with the tracked tree; the private detector's SHA-256 is found nowhere | release audit script |
| G-11 | Workspace walk | a project with the plate example: activate, ingest public photos, see readings in review, edit one, export with `include_identity_text`, check the JSONL, export without it, check no text | the label-and-train walk plus this row |
| G-12 | Screens | browser test plus the UX audit of the info panel, viewer overlay, settings and filter chip at desktop and 430 px | Playwright through pytest, `DISPLAY` for headed runs |
| G-13 | Chapter 3 | the R7 and R5b notes carry their Decision lines; every write-up under `docs/research/` for R0 to R8 has its archive line; the R3 paragraph and guard test are merged | review |

## 8. Owner questions (each with the recommended answer)

1. **Plate text in a library: on or off by default?** Recommended: **off**, turned on per library in
   Settings > Privacy, under the deployment ceiling. Plates identify other people's vehicles.
   Data protection by default (GDPR Art. 25(2)) is the standard, and the feature costs GPU time per
   photo.
2. **The plate reader's weights have no stated license. What ships?** Recommended: ask the publisher on
   the fast-plate-ocr repository to state the weights' license and training data. Until then, keep the
   reader as the opt-in group `identity_text`. The library falls back to PP-OCR (shipped, Apache-2.0,
   76% exact on R7's set) and says so, and the workspace example asks for the reader and explains the
   install. The alternative is to accept the weights as they are and install them by default.
   ([fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr): code MIT; the model zoo page states
   no weights license or data.)
3. **Where do our trained detector weights live?** Recommended: a release asset of this repository with
   its SHA-256, model card and image attribution file, fetched by the export script. Never inside a
   Docker image (the image-leak lesson).
4. **CCPD as extra training data?** Recommended: only if the Open Images recall bar is missed. CCPD is
   MIT but is one country and one camera style; Open Images matches library photos.
5. **Fine-tune the reader on a project's own corrected readings (lane L18-W3)?** Recommended: later,
   after Q2 is settled. Fine-tuning the uncleared weights inherits their terms.
6. **The label people see.** Recommended: "Plate text" in the app (served words, US English). Code
   names stay `identity_text`.
7. **`raw_retention_days` on the policy row is stored but nothing enforces it.** Recommended: remove the
   column in L18-B1 (no dead code). Readings live as long as the photo; the purge removes them at once.
   The alternative is to enforce it with a nightly job.
8. **Plate text in the library zip or sidecars as an opt-in?** Recommended: no, never. It is only in the
   workspace dataset export, by an explicit per-export choice.
9. **An owner check of set P transcriptions?** Recommended: not needed. The registered two-model
   reference with its 200-crop public check is the truth (owner, 3 December: no sittings). A 50-crop
   look stays available if he wants it.
10. **HUST-LEBW (terms not stated, clips from films) for run R5b, local only and numbers only?**
    Recommended: yes, the same rule as OpenALPR in R7. No frame or path in the tracked tree.

## 9. Sources consulted

- fast-plate-ocr repository and model zoo: <https://github.com/ankandrew/fast-plate-ocr>,
  <https://ankandrew.github.io/fast-plate-ocr/latest/inference/model_zoo/>. Code is MIT; no weights
  license or training data are stated; `cct-s-v2-global-model` is the recommended default.
- open-image-models (the same author's plate detectors, YOLOv9): <https://github.com/ankandrew/open-image-models>.
  Code is MIT and the weights' license and data are not stated, so they are not used.
- Open Images V7 licenses: <https://storage.googleapis.com/openimages/web/factsfigures_v7.html>; download
  and per-image license column: <https://storage.googleapis.com/openimages/web/download_v7.html>.
- CCPD: <https://github.com/detectRecog/CCPD> (MIT).
- Ultralytics license: <https://www.ultralytics.com/license> (AGPL-3.0). TensorRT export:
  <https://docs.ultralytics.com/integrations/tensorrt/>.
- NVIDIA TensorRT: <https://docs.nvidia.com/deeplearning/tensorrt/latest/index.html>.
- MediaPipe Face Landmarker: <https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker>.
- HUST-LEBW: <https://thorhu.github.io/Eyeblink-in-the-wild/>, arXiv 1902.07891. Soukupová and Čech,
  CVWW 2016 (eye aspect ratio).
- GDPR Article 25: <https://eur-lex.europa.eu/eli/reg/2016/679/oj>.
- Reciprocal rank fusion: Cormack, Clarke and Büttcher, SIGIR 2009 (cited in the R3 note).
