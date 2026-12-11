# Selectable processing: run only the stages a library or project needs, and measure each one

Status: **open, plan only; nothing built.** Written 2026-12-10 on `int/v080` at `15dbd8457` after the owner's
request of 10 Dec. A fresh implementation agent with no memory of the planning conversation can execute it from
this file alone. Paths are relative to the repository root. Find code by symbol, because line numbers drift. Marks:
**[E]** read in the code or measured, **[P]** this plan's design, **[U]** unknown until a lane checks it.

This plan supersedes the curation part (section 3.5) and the metrics part (section 8) of
[`../processing_plans_plan.md`](../processing_plans_plan.md). That file still describes the Triton BLS route,
which is gone. Lane P5 deletes it. Its pure module, `src/domain/processing_plan.py`, stays and is extended here.

## 0. The app's job, and what this plan adds

A user loads photos. An existing detector finds the objects (cars, people, products), and the user labels them in
their own classes, cluster by cluster, then trains a model. The photo library side stores, finds and organizes the
same photos (search by meaning, people, text in photos, duplicates). Each stage of the pipeline serves one of these
jobs. Not every user needs every stage:

- A person who only labels detections in their own classes does not need faces, text reading or clusters.
- A person who labels by cluster needs object vectors and clustering. They do not need faces.
- A photo-library user who wants what Immich does needs whole-photo vectors, faces, text and duplicates. They
  do not need object detection.

Owner request (10 Dec, cleaned up):

1. Make the pipeline dynamic, so OpenProcessor runs only the tasks a user needs.
2. Let users pick the stages in the API and the frontend at import or ingest time.
3. Measure the full pipeline's speed, and its speed with each feature off.
4. Add a cell matched to Immich (Immich's backend processing run on our engine), so the comparison is apples to
   apples. Add the coordinator's follow-up: an Immich job and model table, a stage-matched cell and a
   model-matched cell, the latest stable Immich as the headline, v4.0.0-rc.1 as an optional informational
   cell, and a version check in the runbook.

The design, in one paragraph. Every project gets one **processing choice**, of either kind (`library` or
`workspace`). It is a named preset or a custom set of stages, stored once per project. A request can only narrow
it, never widen it. One pure module decides the following:

- what each kind allows;
- what each stage needs;
- what each missing stage breaks for the user;
- which engine branches follow from the choice.

An impossible combination is refused with a reason code. A stage that is off writes a `skipped` ledger row with
the reason `stage_off`, so nothing is silent. Turning a stage on later is the existing reprocess path, offered as a
served next step. The frame engine already runs only the branches a plan names. This plan adds a per-plan count and
a seconds metric, a `region` stage clock and a script that turns stage seconds into milliseconds per photo. With
those, every cell of the measurement reads its cost from the engine.

## 1. Audit: what a photo goes through today, and what a user can switch off

### 1.1 Stages by surface [E]

Surfaces:

- **Library folder ingest:** a registered source or a bulk run (`POST .../ingest/sources`, `POST .../ingest/bulk`)
  into a project of kind `library`.
- **Library upload:** `POST .../ingest/upload` through the Rust front (`engine/crates/op_ingest/src/upload/`). It
  then goes to `POST /internal/ingest/v1/uploaded`, `UploadedRequest` in `src/schemas/curation/internal_ingest.py`.
- **Phone upload:** `src/services/phone/upload_finish.py`, through `ingest_uploaded`, with `source='phone'`.
- **Core library:** the inference API's stored routes, `POST /ingest` and `POST /ingest/batch` (the Rust receiver
  `engine/crates/op_ingest/src/upload/core.rs`), and `POST /ingest/directory` (`src/routers/ingest/directory.py`).
- **Workspace ingest:** the same curation routes into a project of kind `workspace`.
- **Dataset import:** `POST .../datasets/imports`, with `DatasetImportOptions` in
  `src/services/curation/dataset_import/options.py`.
- **Bulk clients:** `scripts/curation/bulk_ingest.py` (bulk run) and `scripts/curation/ingest_upload.py` (upload).

All curation surfaces (library, upload, phone, workspace, import) build their recipe with `curation_recipe` in
`src/services/curation/ingest_recipe.py`. That recipe has `plan=None`, so every branch defaults on. The engine
plan comes from `ingest_engine_plan` in `src/services/curation/ingest_gpu_decode.py`. The core routes build theirs
with `core_recipe(CoreFlags(...))`.

| Stage | Library (folder, upload, phone) | Workspace ingest | Dataset import | Core library routes | Off via API today | Off via UI today |
|---|---|---|---|---|---|---|
| Decode, orientation, grid thumbnail `grid_360`, thumbhash | always | always | always | always | no (needed to store a photo) | no |
| Metadata (ExifTool, `capture_parser` ledger) | always | always | always | always | no | no |
| Large preview `preview_1600` | made on first view, not at ingest | same | same | same | n/a | n/a |
| Detection (main and later detectors) | always on | always on | import boxes; detector only with `processing='propose'` | `enable_detection` on `/ingest` and `/ingest/batch` | core only; `/ingest/directory` refuses `false` with 422 `core_directory_parameter_unsupported` | no. The policy's "Detect filter" filters outputs; it does not stop the stage |
| Region stage (region profile, worker cascade) | seeded when an active region profile covers items (`seed_region_stage`) | same | `parents`, `region_negatives` options | n/a | only by having no active region profile, or pausing the region stage | Activity tab "Pause"; no ingest switch |
| Object vectors (`embed_crops`) | on unless the ingest policy's `embedding.mode` is `lazy` or `none` | same | same policy | tied to `enable_detection` (rule `paired_branches`) | per project: `PUT .../ingest/policy` `embedding.mode` | yes: settings "Ingest policy", "Which detections get a vector" |
| Whole-photo vector (`embed_frame`, search by meaning) | always on | always on | always on | `enable_clip` | core only. Policy `none` stops it being **stored** but the engine still **computes** it (finding F3) | policy `none` ("No vectors now") |
| Faces (detect) and face vectors | `faces_on` = `OP_FACES_ENABLED` and library `faces_enabled` | not allowed (no face store) | follows the library switch | `enable_faces` | `PATCH .../library/settings` `faces_enabled` | yes: Library settings, "Find faces and group them into people" |
| Whole-photo text (OCR) | always on, unless staged | not run (workspace engine plan has no `ocr`) | follows library | `enable_ocr` | core only. **No per-library switch** (finding F1) | no |
| Plate reading (`library_identity_text` job, engine `region` branch) | runs after a run when the plate detector is installed and mode is not `off` | workspace: only for a profile that marks identity text | follows library | n/a | `PUT .../identity_text/policy` `mode` | yes: "Plate text" in Privacy |
| Near-duplicates (pending marks, periodic run over frame vectors) | always queued (`enqueue_pending`) | always queued | always queued | `detect_near_duplicates` | core only | no ingest switch; runs on demand from "Duplicates" |
| Signals (sharpness, exposure, colours) | always on | not run | follows library | not run | no | no |
| Clustering (placement at ingest, scheduled refresh) | placement always; refresh unless `clustering.automatic=false` | same | same | n/a | policy `clustering.automatic` stops the refresh only (finding F4) | "Cluster automatically" checkbox |
| VLM labeling (assist loop, region verify) | off unless `vlm_policy.scope` is not `off` | same | same | n/a | `PUT .../vlm/policy` | yes (VLM settings) |
| Open vocabulary detection | per project open-vocabulary config, run on request | same | same | n/a | yes (config) | yes |
| Things in photos (meanings build over frame vectors) | always built | n/a | n/a | n/a | no | read-only status |
| Staged ingest (`OP_STAGED_INGEST`) | defers faces and OCR to the `faces` and `ocr` reprocess scopes | n/a | n/a | n/a | deployment-wide only | no |

### 1.2 What each stage's absence breaks [E]

| Stage off | What stops working | Where the dependency lives today |
|---|---|---|
| Detection | object items; region stage; object vectors; clusters; review queues by cluster; assist loop; plate reading (it searches vehicles); export and training of machine boxes (imported labels still export) | `REQUIRES` in `src/domain/processing_plan.py` (`embed_crops`, `region` need `detect`); `identity_text_pass` needs vehicles |
| Object vectors | clusters and cluster review; assist loop mini-clusters; uniqueness scores; diverse orders | `place_created` (no vector, no placement); clustering pool |
| Whole-photo vector | search by meaning (`GET {L}/search` meaning part, `/search/text`); near-duplicates; things in photos; memory themes that read meanings | `REQUIRES['near_duplicates'] = ('embed_frame',)`; meanings build |
| Faces | People, face search, the `face_grouping` work list, face exclusions | `faces_on`, `require_faces_on` (409 `faces_off`) |
| OCR | search by text in the photo, screenshot and document detection that reads text, `text_read` automation triggers | `text_reader` ledger; `src/domain/automations.py` |
| Near-duplicates | duplicate stacks, culling's stack pass, phone stack marks | `src/services/near_duplicates/` |
| Signals | colour search, culling's blurry pass, `hide_low_quality` | `src/services/library/colours.py` (says no job re-runs the branch), `culling.py` |
| Clustering | automatic placement and refresh; explicit cluster runs still work | `cluster_refresh.py` |

### 1.3 Findings: gaps and defects found in the audit [E]

- **F1. No per-library text-reading switch.** Immich has `machineLearning.ocr.enabled`. The comparison runbook
  lists this as a product gap.
- **F2. Detection cannot be switched off for any curation project.** `curation_recipe` has `plan=None`, so
  `recipe.runs('detect', default=True)` is always true. `ingest_engine_plan` also requires `detector_spec` even when
  `detect` would not run.
- **F3. Policy `embedding.mode='none'` computes the whole-photo vector and throws it away.**
  `ingest_engine_plan` adds `embed_frame` whenever `recipe.runs('embed_frame', default=True)`
  (`src/services/curation/ingest_gpu_decode.py:540`, with no look at `service.policy.embedding.mode`). The vector is
  then dropped twice: `_whole_frame_vector` (`ingest_index.py:267`, its docstring says the GPU decode computes it and
  it "is dropped here") and `frame_mode_none` (`ingest_index.py:786`, read in `write_vectors`,
  `ingest_vectors.py:165`). That wastes GPU time on every photo. **Confirmed in review, 10 Dec.**
- **F4. `clustering.automatic=false` does not stop ingest placement.** The `ClusteringPolicy` docstring and the UI
  help text ("new items are not placed in clusters") say it does. The only reader is `cluster_refresh.py`.
  `place_created` (`src/services/curation/ingest_vectors.py:172`, called at `ingest_index.py:791`) places every new
  item with a vector and never reads the policy; the one reader of `clustering.automatic` is
  `cluster_refresh.py:197`. The "idle centroid retrain" the docstring names was not found (`rg centroid src/tasks
  src/services/labeling` finds only `region_fp_centroids`, a different job). **Confirmed in review, 10 Dec.**
- **F5. Two switches for one thing.** `embedding.mode` `lazy`/`none` and the core `enable_clip`/`enable_detection`
  flags both say whether vectors are made. A third, unified choice must replace them, not add to them.
- **F6. No per-run choice on any curation surface.** `BulkIngestRequest`, `IngestSourceRequest`, `UploadedRequest`
  (curation dialect) and `DatasetImportOptions` carry no stage fields. `/ingest/directory` refuses switched-off
  flags instead of honoring them.
- **F7. Dead wire models.** `ProcessingPlan`, `BranchCondition`, `BranchOutcome` and `PlanReport` in
  `src/schemas/processing_plan.py` have no user outside that file.
- **F8. A stage turned on later has no way to fill photos stored while it was off.** The reprocess `faces`/`ocr`
  scopes select only `pending` rows that staged ingest left (`analysis_pending`). A photo stored with text off has a
  `skipped`/`text_disabled` row, which nothing selects. Signals have no reprocess scope at all.
- **F9. The stale allowlist comment.** `ALLOWED['curation_ingest']` says "no curation store exists for faces, text
  or duplicate groups". Libraries are curation projects and do store them. Libraries need their own route key.
- **F10. Measurement holes.** The engine's `op_frame_engine_stage_seconds_total{stage}` counters cover 25 stages,
  with no per-plan count. The `region` branch has no stage clock. No script toggles stages per run and reports
  milliseconds per photo per stage. The comparison harness sends no stage choice.
- **F11. The library has no reprocess UI.** `ReprocessControl.svelte` is mounted only on workspace and dataset
  screens.

## 2. Documented patterns read first

| Topic | Source read | What it decides here |
|---|---|---|
| Immich defaults at v3.4.2 | `server/src/dtos/config.dto.ts` (`export const defaults`), `server/src/utils/misc.ts` (each check is `machineLearning.enabled && <feature>.enabled`), `server/src/services/job.service.ts` (`AssetGenerateThumbnails` queues SmartSearch, AssetDetectFaces and Ocr), all at tag `v3.4.2`; release page `github.com/immich-app/immich/releases/tag/v3.4.2` (18 Nov 2026, Latest) | the "Like Immich" preset and the job and model table in section 4. **Verified 10 Dec** by reading those three files and `gh api repos/immich-app/immich/releases/latest` (`v3.4.2`, published 2026-11-18) |
| Prometheus naming and cardinality | prometheus.io "Metric and label naming" (`_total` counters, base units in seconds) and "Instrumentation" (bounded labels) | the per-plan series in section 5.2: label `plan` is bounded by the closed branch vocabulary |
| Alembic data migrations | Alembic "Operation Reference" (`op.add_column`, `op.execute`) | migrations 0071 (column) and 0072 (data move), section 3.6 |
| PostgreSQL JSONB | PostgreSQL 18 manual, "JSON Functions and Operators" (`jsonb_set`, `-` operator) | the in-SQL rewrite of stored policies in 0072 |
| Repo patterns reused | revisioned policy columns (`src/services/curation/policy_doc_store.py`); served next steps (`suggested_reprocess: ReprocessRequest`); served words (`src/domain/people_words.py`); the reprocess scopes (`src/services/curation/reprocess_models.py`) | sections 3.5 to 3.9 |

No library replaces this logic. It is a closed vocabulary with a small dependency table, written as pure Python
next to the existing `processing_plan.py`. That file already holds the same kind of rule.

## 3. Design

### 3.1 Vocabulary [P]

New pure module `src/domain/processing_choice.py`. It holds no I/O and no pydantic, and imports only
`src.domain.processing_plan`.

```python
ProcessingStage = Literal[
    'detect', 'region', 'embed_crops', 'embed_frame', 'faces', 'ocr',
    'near_duplicates', 'signals', 'clustering', 'previews',
]
PresetName = Literal['detect_and_label', 'detect_cluster_label', 'full', 'like_immich', 'custom']
ChoiceKind = Literal['workspace', 'library']
```

`ChoiceKind` is declared here, and a test pins it equal to `src.config.projects.ProjectKind`. The reason:
`processing_plan.py` is read by the frame-engine image, which carries no `src.config`, and this module must stay
importable next to it.

- Stage names are the existing `Branch` names wherever one exists (`detect`, `region`, `embed_crops`,
  `embed_frame`, `faces`, `ocr`, `near_duplicates`, `signals`). `faces` covers the `faces` and `face_embed`
  branches together, because a face without a vector serves no screen. `clustering` is the old
  `clustering.automatic`, meaning placement at ingest plus the scheduled refresh. `previews` renders
  `preview_1600` at ingest instead of on first view.
- **Always run, never switchable:** decode with orientation, the `grid_360` thumbnail with thumbhash, and
  metadata (ExifTool). A photo cannot be stored or shown without them. Immich also always runs its equivalents.
- **Linked switches, shown but stored elsewhere:**
  - `identity_text` is the identity-text policy (`PUT .../identity_text/policy`). It is a privacy setting with
    retention and purge, so it keeps its own route.
  - `vlm` is `vlm_policy.scope`.
  - The processing view shows both with their state and the settings section that changes them. The processing
    route never writes them.
- **Video:** this plan covers photos. Video analysis (`video-engine`) keeps its own settings. The view serves one
  sentence saying so. A follow-up card extends the choice to video.

### 3.2 Presets [P]

| Preset | Label (US English, served) | Library stages | Workspace stages |
|---|---|---|---|
| `detect_and_label` | Detect and label | detect, region | detect, region |
| `detect_cluster_label` | Detect, cluster and label | detect, region, embed_crops, clustering | detect, region, embed_crops, clustering |
| `full` | Everything | detect, region, embed_crops, embed_frame, faces, ocr, near_duplicates, signals, clustering | detect, region, embed_crops, embed_frame, near_duplicates, clustering |
| `like_immich` | Like Immich | embed_frame, faces, ocr, near_duplicates, previews | refused: `preset_not_supported` (no face or text store) |
| `custom` | Custom | any allowed set | any allowed set |

- **Defaults.** A project with no stored choice reads as `full`, which is today's behavior for both kinds.
  Existing projects therefore change nothing until a person picks a preset, with one stated exception: the built-in
  `core` library (slug `core`, a library) runs `core_recipe` today with no `signals` and no `region` branch, so its
  `full` default adds the `signals` branch for it. That is an intended change (colors and culling serve it like any
  library), recorded in the CHANGELOG entry and pinned by a test in P3. A new project starts as `full` too.
  The installer and project create gain no new question.
- **`full` excludes `previews`.** Previews are a delivery choice, not an analysis, and today they render on first
  view.
- **`region` in a preset** means "seed the region stage when an active region profile covers the items". With no
  active profile it is a no-op. The stage row says "No region profile is active" (served).
- **Writing a stage set.** A write that sends a stage set equal to a preset's set stores that preset's name.
  Any other set stores `custom`.

### 3.3 Dependencies and fail-closed resolution [P]

```python
STAGE_REQUIRES: Mapping[ProcessingStage, tuple[ProcessingStage, ...]] = {
    'region': ('detect',),
    'embed_crops': ('detect',),
    'clustering': ('embed_crops',),
    'near_duplicates': ('embed_frame',),
}
KIND_ALLOWED: Mapping[ChoiceKind, frozenset[ProcessingStage]] = {
    'library': frozenset(get_args(ProcessingStage)),
    'workspace': frozenset({'detect', 'region', 'embed_crops', 'embed_frame', 'near_duplicates', 'clustering'}),
}
ChoiceErrorReason = Literal[
    'missing_dependency', 'stage_not_supported', 'faces_disabled', 'preset_not_supported',
    'stage_not_in_choice',  # added by lane P5 with `narrow`
]
```

Functions, each raising `ChoiceError(reason, stage)` (a `ValueError`, the shape of `PlanError`):

- `resolve_choice(kind, *, preset=None, stages=None, faces_enabled: bool) -> ProcessingChoice`. Exactly one of
  `preset` and `stages` is given. A stage the kind does not allow is refused with `stage_not_supported`. A stage
  whose need is off is refused with `missing_dependency`, naming the missing stage. A stage set that names `faces`
  while the deployment switch (`OP_FACES_ENABLED`) is off is refused with `faces_disabled`; a preset means its
  stages this server can run (`preset_stages`), so it leaves `faces` out (section 9). `like_immich` on a workspace is refused with
  `preset_not_supported`. Nothing is added or dropped to make a set valid. The person fixes it, and the preview
  route shows why.
- `stored_choice(kind, stored: Mapping | None, *, library_faces: bool | None, faces_enabled: bool) -> ProcessingChoice` reads the
  stored column (`None` gives `full`). For a library, `faces` is the `faces_enabled` library setting (section
  3.5). A stored set that breaks `STAGE_REQUIRES` or `KIND_ALLOWED` (a hand edit, a restored backup) is refused with
  `ChoiceError`, never repaired, and ingest of that project answers 409 `processing_invalid`: fail closed. The
  deployment switch is not stored in the choice, so `OP_FACES_ENABLED=false` later does not make a stored choice
  invalid; the read leaves `faces` out while the switch is off (`faces` is on only when both switches are, the rule
  of `faces_on`), so no plan built from it runs a face branch.
- `narrow(choice, override: Mapping[ProcessingStage, bool]) -> ProcessingChoice` (**added by lane P5**, with the
  `stage_not_in_choice` reason: nothing before P5 calls it, and the unused-code ratchet would flag it). A `False`
  drops the stage and every stage that needs it, and the answer reports the drop. A `True` for a stage the choice has
  off is refused with `stage_not_in_choice`. A request never widens a project's choice.
- `engine_branches(choice) -> tuple[Branch, ...]` maps stages to the plan branches: `faces` gives
  `faces, face_embed`. `clustering`, `previews` and `near_duplicates` are not engine branches at ingest, so they gate
  Python steps (section 3.8). `region` is an engine branch only for the plate pass (`src/domain/processing_plan.py`
  has it in `Branch`, `ALLOWED['curation_ingest']` lists it); at ingest it only gates `seed_region_stage`, so
  `engine_branches` leaves it out. The result may be **empty** (every stage off, or only `previews`): that is a valid
  bare store. `resolve()` refuses an empty plan (`empty_plan`), so the recipe builder uses
  `ResolvedPlan(route, ())` for it, as `core_recipe` does today, and a test pins it.
- `effects(choice) -> tuple[FeatureEffect, ...]` maps every user feature to whether it works, with the stages it
  needs (section 3.4).

`src/domain/processing_plan.py` changes:

- Add `RouteKey` `'library_ingest'`, with `ALLOWED['library_ingest']` = `detect, embed_frame, embed_crops, faces,
  face_embed, ocr, region, signals`.
- Keep `'curation_ingest'` for workspaces and fix its comment (finding F9).
- The core library is a library, so after P3 its recipe is built through `library_ingest` like every library, and
  `ingest_core` has no ingest caller left. P3 checks with `rg "ingest_core" src scripts tests`: the `core_products`
  docstring in `engine_inference.py` names it and `tests/test_processing_plan.py` pins it. If no caller passes it,
  P3 deletes the route key, its `DEFAULT` entry, the `paired_branches` rule (a detection with no crop vector is valid
  since `detect_and_label`) and `core_recipe`/`CoreFlags`; if one does, it stays for that caller only. Not before P3,
  because `core_recipe` is its reader until then. P1 therefore does not touch `ingest_core`.

### 3.4 Feature effects shown to the user [P]

`FEATURE_NEEDS` lives in `processing_choice.py`. The words live in a new `src/domain/processing_words.py`, beside
`people_words.py`, in US English. The view serves both, and the frontend only renders them.

| Feature key | Label | Needs | Sentence when off (served) |
|---|---|---|---|
| `search_by_meaning` | Search by meaning | embed_frame | "Search by meaning finds no new photos: whole-photo vectors are off." |
| `things` | Things in photos | embed_frame | "Things in photos are not found in new photos: whole-photo vectors are off." |
| `near_duplicate_stacks` | Duplicate stacks | near_duplicates | "New photos are not grouped into duplicate stacks." |
| `people` | People | faces | "Faces are not found in new photos, so People does not grow." |
| `text_search` | Text in photos | ocr | "Text in new photos is not read, so it cannot be searched." |
| `colours_culling` | Colors, sharpness, culling | signals | "Colors and sharpness are not measured for new photos." |
| `objects` | Objects and labels | detect | "Objects are not detected in new photos." |
| `clusters` | Clusters | embed_crops, clustering | "New objects are not placed in clusters." |
| `assist_loop` | AI labeling by cluster | embed_crops, clustering | "AI labeling by cluster has no clusters to work on." |
| `plates` | Plate reading | detect (and the linked `identity_text` switch) | "Plate reading finds nothing in new photos: object detection is off." |

Photos stored before a stage was turned off keep their data. Effects talk about **new** photos. A screen whose
feature is affected shows the served sentence as a banner (section 3.10). An operation that cannot run at all is
still refused by its own route, as today. For example, the people routes answer 409 `faces_off`.

### 3.5 Where the choice lives [P]

- **Per project.** The choice is a new column `processing` (JSONB, nullable) of `project_settings`, stored as
  `{"preset": "<name>", "stages": {"<stage>": bool, ...}}`. It is read and written through `policy_doc_store`,
  under the settings row's one revision. Store module: new `src/services/curation/processing_store.py`.
  - The model is `src/db/models/config.py`.
  - The repository is `src/db/repos/settings.py`: add `'processing'` to `SETTINGS_COLUMNS` and to `SettingsRow`.
- **Library faces stay one switch.** For a library, the `faces` stage **is** `library.faces_enabled`. `faces_on`
  stays the one reader, and the purge and the people-route guard are unchanged. A processing write that changes
  `faces` writes both columns (`processing` and `library`) in one `settings_repo.put_settings(changes=...)` call,
  under one `expected_revision`, so the two can never disagree. It reuses what `PATCH .../library/settings` does in
  `src/services/library/settings.py` (`patch_settings`): read the row `for_update=True`, build the new library value
  with `settings.patched(...)`, and refuse turning faces **on** with 409 `in_use` while a faces purge runs
  (`erasure_purges.faces_purge_running`). Skipping that guard would let two switches disagree about a purge. The stored `processing.stages` of a library never
  holds `faces`. `stored_choice` takes it from `LibraryValues.faces_enabled`.
- **Per request (narrowing only).** The field `stages: StageOverride | None` goes on these request models:
  - `BulkIngestRequest` (`src/routers/curation/_ingest_bulk_models.py`), stored with the run so a resume keeps it;
  - `IngestSourceRequest` and its patch (`src/routers/curation/_ingest_sources_models.py`), stored with the source;
  - `UploadedRequest` (`internal_ingest.py`), filled by the Rust receiver from a multipart text field `stages`
    (JSON) on the curation dialect;
  - `DatasetImportOptions`, where `stages` joins `key_fields()` because it changes what an import writes.
- **Core library routes.** `CoreOptions.enable_*` and `detect_near_duplicates` become `bool | None`. The Rust
  receiver sends `null` for a field the form did not carry. Each one maps to an override:
  - `enable_detection=false` gives `detect: false`;
  - `enable_clip=false` gives `embed_frame: false`;
  - `enable_faces=false` gives `faces: false`;
  - `enable_ocr=false` gives `ocr: false`;
  - `detect_near_duplicates=false` gives `near_duplicates: false`.

  An explicit `true` for a stage the core library's choice has off is refused with 422 `stage_not_in_choice`.
  `core_recipe` keeps `defer_heavy_ops`. `/ingest/directory` stops refusing switched-off `enable_*` and
  `detect_near_duplicates` and passes them as the run's override. It still refuses `recursive=false`,
  `max_images`, `skip_duplicates=false` and `defer_heavy_ops=true`.
- **Phone upload** uses the library's choice. It has no override, because the phone app has no picker.
- **Config store.** The revisioned config-store documents (`src/services/config_store/`: prompt packs, region
  profiles) are for shared, named, cloneable documents with revision history. A choice is per-project state like
  the ingest and VLM policies, so it uses the policy-column pattern instead.

### 3.6 Retire the duplicate switches (no shims) [P]

- `EmbeddingPolicy.mode` becomes `Literal['all', 'selected']`. With `embed_crops` off, items are stored `deferred`,
  exactly as `lazy` and `none` did. With `embed_frame` off, no frame vector is computed or stored (finding F3).
  `selected` keeps its criteria.
- `ClusteringPolicy` and `IngestPolicyBody.clustering` are deleted. The `clustering` stage replaces them and is now
  also honored by `place_created` (finding F4).
- Migration `0072_processing_from_policy` (in `src/db/migrations/versions/`) rewrites stored rows in SQL:
  - `mode='lazy'` becomes `processing.stages.embed_crops=false` and `mode='all'`;
  - `mode='none'` becomes `embed_crops=false`, `embed_frame=false` (and `near_duplicates=false`, its dependent) and
    `mode='all'`;
  - `clustering.automatic=false` becomes `processing.stages.clustering=false`;
  - the `clustering` key is removed;
  - the preset of a rewritten row is `custom`, unless the set equals a preset's;
  - stored ledger rows of photos (not videos: `src/services/library/video/analyse_ports.py` keeps its own
    `faces_disabled`) move from `text_reader` `skipped`/`text_disabled` and `face_detector` `skipped`/`faces_disabled`
    to reason `stage_off`, so the backfill selector of section 3.9 finds photos stored before this change. Lane P3
    checks every reader of the old reasons with `rg "text_disabled|faces_disabled" src frontend/src` first;
  - the downgrade reverses it (`text_reader` back to `text_disabled`, `face_detector` back to `faces_disabled`; the
    new `detector` and `signals` `stage_off` rows are deleted).

  The ledger move touches one row per stored photo, so it runs in key-range batches as the owner role (as
  `schema_0068/apply.py` does for its rebuild) and is idempotent. A `faces_disabled` row written because the
  deployment switch `OP_FACES_ENABLED` was off becomes `stage_off` too; the faces backfill selector must then refuse
  while `faces_on` is false (section 3.9) instead of offering a run that answers 409 `faces_off`.

  No `RETIRED_FIELDS` entry is added, because the migration covers every row. A project cloned from a backup taken
  before the migration passes through the migration chain on restore, so it is covered too.
- Every reader of the retired values moves to the choice:
  - `ingest_gpu_decode.py` (`ingest_engine_plan`, `_embed_class_ids`);
  - `ingest_index.py` (lines with `embedding.mode == 'none'`);
  - `engine_detect.py`;
  - `ingest_policy.py` (`embedding_states`, the `lazy`/`none` branch);
  - `cluster_refresh.py`;
  - `scripts/codegen/frame_engine_plan_build_cases.py`;
  - `scripts/bench/run_baseline.py`, `baseline_suite.py` and `suite_ingest.py` (`set_embedding_mode`, the
    `--embedding-mode` argument; `--policy lazy` becomes `--stages`);
  - `src/tasks/jobs_a_support.py` (the ingest worker builds its service with `with_library_settings(None)`),
    `src/routers/curation/ingest.py` (`ingest/config` reads the policy) and `src/services/projects/clone_settings.py`
    (a cloned project copies `processing` with the policy);
  - the tests listed in card P3.

### 3.7 API and wire models [P]

New wire module `src/schemas/curation/processing.py`. All models use `extra='forbid'`.

- `ProcessingStages` has one `bool` field per stage.
- `StageOverride` (one `bool | None = None` field per stage) is **added by lane P5**, with its first user.
- `ProcessingUpdate` holds `preset: PresetName | None`, `stages: ProcessingStages | None` and `expected_revision:
  int`. Exactly one of `preset` and `stages` is set.
- `ProcessingView` holds:
  - `kind`;
  - `preset`;
  - `stages: ProcessingStages`;
  - `revision`;
  - `stage_rows: list[StageRow{stage, label, description, on, available, unavailable_reason, needs, needed_by}]`;
  - `presets: list[PresetOption{name, label, description, stages, available, unavailable_reason}]`;
  - `effects: list[FeatureEffect{feature, label, available, sentence, needs}]`;
  - `linked: list[LinkedSwitch{key: 'identity_text'|'vlm'|'video', on, sentence, section}]`;
  - `always: list[AlwaysPart{key: 'decode'|'thumbnails'|'metadata', label}]`;
  - `backfill: list[BackfillStep]`, filled only on a write (**added by lane P5**, with the reprocess selectors it
    points at, so P1 ships no always-empty field);
  - `staged: bool`, which says faces and text wait for the follow-up when `OP_STAGED_INGEST` is on.
- `BackfillStep` (P5) holds `stage`, `sentence`, `suggested_reprocess: ReprocessRequest | None` and `action:
  Literal['near_duplicates_run', 'cluster_run'] | None`.

Routes. These are project scoped and admin-gated like `PUT .../ingest/policy`. The router is the new
`src/routers/curation/processing.py`, mounted in `src/routers/curation/__init__.py`.

| Method and path | Body | Answer | Errors |
|---|---|---|---|
| `GET /curation/projects/{project}/processing` | none | `ProcessingView` | none |
| `PUT /curation/projects/{project}/processing` | `ProcessingUpdate` | `ProcessingView` (from P5: with `backfill` for each stage turned on) | 422 `processing_invalid` `{reason, stage, sentence}`; 409 `revision_conflict` |
| `POST /curation/projects/{project}/processing/preview` | `ProcessingUpdate` without the revision (`READ_ONLY_POST`) | `ProcessingView` of the proposed choice, nothing written | 422 as above, so the picker shows the reason live |

An override error on an ingest route answers 422 `processing_invalid` with the same body. Run `make contracts` and
commit `contracts/` in the same commit as the route. Delete the dead `ProcessingPlan`, `BranchCondition`,
`BranchOutcome` and `PlanReport` (finding F7) after checking with `rg` that they are still unused.

### 3.8 Ingest execution [P]

- `curation_recipe(encoder, choice: ProcessingChoice)` always returns a `ResolvedPlan`. It uses route key
  `library_ingest` for a library and `curation_ingest` for a workspace, built from `engine_branches(choice)`.
  `IngestRecipe.runs(branch)` loses its `default` parameter, because a recipe always has a plan.
  - The callers build the choice once per request. Every path that builds a `CurationIngestService` passes through
    `with_library_settings` (`ingest_library_settings.py`), which is the one place that reads the stored choice and
    makes the recipe: `ingest_service_factory.py` (request path), `src/tasks/jobs_a_support.py` (the ingest worker),
    `dataset_import/job.py`, the bulk runner and the sources (`bulk_ingest/runner.py`), `uploaded_ingest.py`, phone
    (via `ingest_uploaded`) and `core_ingest_adapter.py` (`recipe_of`). The default recipe in
    `CurationIngestService.__init__` (`recipe or curation_recipe()`, `src/services/curation/ingest.py`) goes: a
    service is always given its recipe. In P5 each caller then calls `narrow` with the request's override.
- `ingest_engine_plan`:
  - adds a branch only when the plan runs it;
  - requires `detector_spec` and `require_engine_stage`'s one-grey fill only when `detect` runs (finding F2);
  - drops `embed_frame` when it is off (finding F3).
- `ingest_derived_spec(image_id, previews=..., crops=...)` asks for `(GRID_RENDITION, 'preview_1600')` when
  `previews` is on, and for the plain crops only when `detect` runs (it passes `crops=True` unconditionally today).
- Python steps gated by the choice:
  - `seed_region_stage` runs only when `region` is on;
  - `place_created` runs only when `clustering` is on (`ingest_index.py:791`). The re-embed pass's own placement,
    `place_vectors` (`ingest_index.py`), follows the same switch;
  - `cluster_refresh` reads the choice;
  - `enqueue_pending` and `enqueue_keys` (`src/services/near_duplicates/pending.py`; called from `ingest_index.py`,
    `image_item_write.py`, `item_embed_inline.py`, `reprocess_embed.py`, `dataset_import/{context,chunk,job}.py`,
    `photo_refresh.py`, `projects/combine/record_copy.py`) skip the `image` level of a project with `near_duplicates`
    off. The gate goes inside `pending.py`, once, not at each caller. The periodic tick is
    `src/services/periodic/near_dup_ticks.py` (`src/tasks/near_dup.py` only registers the jobs). The lane decides
    from `rules.LEVELS` whether the item level follows the stage too, and records it;
  - the meanings build (`src/services/library/meanings/build.py`) skips photos with no frame vector and reports
    "off" in its status;
  - `library_identity_text` (`identity_text_job.py`) does nothing while `detect` is off, the same way it already
    does nothing while the plate detector is missing. It must also pick only photos whose `detector` ledger row is
    `done`: a photo stored while `detect` was off has no vehicle item, and the pass would settle it `done`/`no_vehicle`,
    a "nothing found" it never looked for (`identity_text_pass.py`);
  - `workflow_steps.py` leaves out the `cluster` step while `clustering` is off, and the `near_dups` step while
    `near_duplicates` is off, instead of showing them as never done.
- **Ledger.** A stage left out by the effective plan writes `skipped` with reason `stage_off`. This covers:
  - `face_detector`: today `skipped` with reason `faces_disabled`, which is renamed;
  - `text_reader`: today reason `text_disabled`, which is renamed;
  - `detector`: new row when `detect` is off;
  - `signals`: new kind, only for a library.

  Staged ingest is unchanged. It still writes `pending`/`staged`, but only for stages the choice has on (`defers_faces`
  and `defers_text` already check `runs`).
- **Lock rule and class identity are untouched.** Turning a stage off never deletes or rewrites stored data, and no
  switch changes who may overwrite a human- or import-validated class or box (`src/domain/fold_locks.py`). Today
  `embedding_states` (`ingest_policy.py`) says "a labeled one always embeds" even under `lazy` and `none`, while
  `ingest_gpu_decode.py` leaves `embed_crops` out of the engine plan for them. The plan must not guess which holds:
  P3 reads both paths, keeps the behavior `lazy` has today for `embed_crops` off, states it in the commit body, and
  pins it with a test on an import-labeled item (red first if it differs). Classes are still matched by name.

### 3.9 Turning a stage on later: the reprocess path [P]

`PUT .../processing` answers with one `BackfillStep` per stage turned on. Each step is a served
`suggested_reprocess` over the photos that lack the stage's data, or an `action` for the stages a run fills:

| Stage turned on | Backfill |
|---|---|
| detect | `POST .../reprocess` scope `detect`, `targets.filter.all_images` |
| region | scope `region` (existing `region_mode`) |
| embed_crops | scope `embed`, `embed.only_missing=true`, `parts=['crop']` |
| embed_frame | scope `embed`, `parts=['frame']` |
| faces | scope `faces`, new selector `analysis_skipped=['faces']` |
| ocr | scope `ocr`, `analysis_skipped=['ocr']` |
| signals | new scope `signals` (the engine's `signals` branch on stored photos, writing `photo_signals` and colors) with `analysis_skipped=['signals']` |
| near_duplicates | `action='near_duplicates_run'` (`POST .../near_duplicates/runs`) |
| clustering | `action='cluster_run'` (the existing cluster run route) |
| previews | none: previews render on first view |

New in `src/services/curation/reprocess_models.py` and `src/domain/staged_analysis.py`:

- the `ReprocessFilter.analysis_skipped: list[AnalysisScope]` selector, which selects `skipped` ledger rows with
  reason `stage_off`;
- `AnalysisScope` gains `'signals'`, with `LEDGER_KIND['signals'] = 'signals'`;
- `ReprocessScope` gains `'signals'`;
- the vocabulary labels go in `reprocess_vocabulary.py` (`SCOPE_LABELS`, `FILTER_FIELD_LABELS`;
  `tests/curation/test_reprocess_vocabulary.py` fails on an unlabeled scope or field);
- the SQL stays in the repository layer: `src/db/repos/pending_analysis.py` (`PENDING_AMONG` hard-codes
  `state = 'pending'`; the photo-lock re-check in `reprocess_analysis.py` reads it) gains the `skipped`/`stage_off`
  form, and `photos_in_ledger_states` (`rerun_reads.py`) already takes a state list. The new reads use
  `ix_analysis_ledger_open` (partial `state <> 'done'`, so `skipped` rows are in it); their plan test extends
  `tests/db/test_staged_analysis_plans.py`, run as the app role;
- the `faces` backfill is refused while `faces_on` is false, and the `analysis_skipped` selector never selects a
  photo whose ledger row is `skipped` for any other reason.

A scope run for a stage the choice has off is allowed. It is an explicit ask by a person, the same as `lazy` plus
`embed` today.

### 3.10 Frontend (Cropwright) [P]

The backend serves every decision. The frontend renders `ProcessingView` and computes no dependency itself.

- **Settings page** `frontend/src/routes/p/[project]/settings/processing/+page.svelte`, titled "Processing". It
  goes in the settings nav (`settings/+layout.svelte`, `frontend/src/lib/projectPaths.ts`) for both kinds.
  - Preset cards come first, with the label, the description and the stages listed in plain words.
  - Below them is a "Custom" disclosure with one switch per stage row, including its `needs` and `needed_by`
    sentence.
  - Each toggle calls the preview route and renders `effects` as warnings: a Lucide `TriangleAlert`, never an
    emoji. A refused set shows the served `sentence` and disables Save.
  - Save asks for confirmation, listing the effects. From lane P5 it then shows the `backfill` steps as buttons that
    run the served reprocess or action (the `backfill` field does not exist before P5).
  - Linked switches (plate text, AI labeling, video) are rows linking to their sections. "Always runs" lists
    decode, thumbnails and metadata.
- **Library settings** (`frontend/src/lib/components/library/calendar/LibrarySettings.svelte`) gets a "Processing"
  row that links to the page. The faces switch in `components/library/settings/PeopleSettings.svelte` stays. It writes the same field.
- **Ingest dialogs** get a compact override, "Skip for this run", that lists only the stages the project's choice
  has on. It appears in:
  - Upload: `components/ingest/IngestRunPanel.svelte`, `lib/ingest/ingestRunController.svelte.ts`, which sends the
    multipart field `stages`;
  - Server folder: `components/ingest/BulkIngestPanel.svelte`, `api_bulkIngest.ts`, `types_bulkIngest.ts`;
  - Sources: `components/ingest/SourceForm.svelte`, `lib/ingest/sourcesController.svelte.ts`, `api_ingestSources.ts`,
    `types_ingestSources.ts`;
  - Import dataset: `components/datasets/ImportOptions.svelte`, `lib/datasets/importWizardController.svelte.ts`,
    `types_import.ts`.

  The component is named `SkipStages.svelte` (not `StageOverride`, which is the generated wire type's name).

  `IngestPipelineRail.svelte` shows the effective stages.
- **Banners on affected screens.** The new `StageOffBanner.svelte` reads the served `effects` and appears on:
  - the library search page (`routes/p/[project]/library/search/+page.svelte`) for `search_by_meaning` and
    `text_search`;
  - `DuplicatesControl.svelte` for `near_duplicate_stacks`;
  - `lib/workspace/views/ClusterScope.svelte` for `clusters`.

  People keeps `components/library/people/FacesOffState.svelte`.
- **Ingest policy form** (`IngestPolicyForm.svelte`, `ingestPolicyController.svelte.ts`, `types_detector.ts`): the
  `lazy` and `none` options and the "Cluster automatically" checkbox go away. A line links to "Processing" for
  vectors and clustering.
- Wire types come from `contracts/ts/curationWire.ts` (`$contracts`). Where a hand-written type in
  `src/lib/types_*.ts` duplicates a generated one, it is replaced. The picker uses existing tokens, with no new
  colors.

## 4. Immich parity: the "Like Immich" preset is Immich's backend processing on our engine

Immich v3.4.2 is the latest stable release (GitHub, checked 10 Dec 2026). v4.0.0-rc.1 (7 Dec) is a pre-release.
After metadata extraction and thumbnails, Immich queues SmartSearch, face detection and OCR for every asset.
Duplicate detection runs on the CLIP vectors. Each job checks `machineLearning.enabled && <feature>.enabled` at run
time, and all are on by default. Immich runs no object detector and no crop embeddings. Source: `config.dto.ts`,
`misc.ts`, `job.service.ts` at `v3.4.2`. Verified in the 10 Dec review: every default in the table below (CLIP
`ViT-B-32__openai`; `buffalo_l` with `minScore` 0.7, `maxDistance` 0.5, `minFaces` 3; OCR `PP-OCRv5_mobile` with 0.5,
0.8, 736; duplicate detection `maxDistance` 0.01 and enabled only while smart search is; thumbnail WebP 250 q80,
preview JPEG 1440 q80, fullsize off; `transcode` required) and that `AssetGenerateThumbnails` queues `SmartSearch`,
`AssetDetectFaces` and `Ocr` (only for an upload, or with `notify`). Immich's CLIP list
(`machine-learning/immich_ml/models/constants.py` at `v3.4.2`) has **no MobileCLIP model**.

| Immich job (default) | Immich default model and settings | Our stage | Our model and settings | Same family? |
|---|---|---|---|---|
| Thumbnails (always) | thumbnail WebP 250 px q80; preview JPEG 1440 px q80; thumbhash; fullsize off; CPU (libvips) | decode, `grid_360`, `previews` | `grid_360` JPEG q80, `preview_1600` JPEG q85 (with `previews`), thumbhash; GPU decode and nvJPEG | same work, different sizes and formats; recorded, not matched |
| Metadata (always) | ExifTool | metadata | ExifTool (`capture_parser`) | same tool |
| Smart search (on) | CLIP `ViT-B-32__openai`, 512-d | embed_frame | PE-Core-L14-336 (`OP_CORE_ENCODER=pe`, default) or MobileCLIP2-S2 (`mobileclip`) | different. Closest: MobileCLIP2-S2, also a CLIP-style dual encoder at 512-d and in a similar cost class. ViT-B/32 itself is not loadable by our engine |
| Face detection and recognition (on) | `buffalo_l` = SCRFD-10GF with keypoints (`det_10g`) + ArcFace IResNet-50 (`w600k_r50`), FP32 ONNX; `minScore` 0.7, `maxDistance` 0.5, `minFaces` 3 | faces | `scrfd_10g_bnkps_uint8` + `arcface_w600k_r50_uint8` (same weights, uint8 builds); `FACE_CONFIDENCE` 0.5; our people grouping | **same weights family.** Precision differs (uint8 against FP32). The score floor can be matched on the Immich side. Grouping differs by design |
| OCR (on) | `PP-OCRv5_mobile`; `minDetectionScore` 0.5, `minRecognitionScore` 0.8, `maxResolution` 736 | ocr | PP-OCRv6 medium det + rec (uint8), `ocr_spec()` in `src/services/engine_inference.py` | same vendor and family, different version and size; not matched |
| Duplicate detection (on; needs CLIP) | CLIP vectors, `maxDistance` 0.01 | near_duplicates | frame vectors, the active near-dup profile | same idea; thresholds and algorithm differ |
| Video transcoding (on when needed) | `ffmpeg.transcode=required`, H.264 | none (photo sets) | none | out of scope: the sets hold photos only |
| Object detection, crop embeddings | none | detect, embed_crops | YOLO + crop vectors | off in "Like Immich" |
| Quality signals | none | signals | `signals` branch | off in "Like Immich" |

So `like_immich` = `embed_frame, faces, ocr, near_duplicates, previews`. People grouping still runs after ingest
while faces are on, as Immich's facial-recognition clustering job does.

## 5. Measurement

### 5.1 Metrics that exist [E]

The frame engine publishes on `OP_FRAME_ENGINE_METRICS_PORT`, published as 4613 in `docker-compose.yml` and as 4713
in the comparison stack. Its metrics are registered in `engine/crates/frame_engine/src/metrics.rs`, the stage clock
in `engine/crates/frame_engine/src/photo/clock.rs`, and the contract in `scripts/codegen/frame_engine_contract.py`
(`STAGES`, `METRICS`), which generates `contracts/json/frame_engine_v1.json`.

- **Stage series.** `op_frame_engine_stage_seconds_total{stage}` and `op_frame_engine_stage_observations_total
  {stage}` are counters, not histograms. They cover 25 stages: queue, budget, decode, letterbox, detect,
  embed_frame, embed_crops, embed_pe, crop_copy, crop_jpeg, blur, face_letterbox, face_detect, face_align,
  face_embed, face_blur, ocr_prep, ocr_detect, ocr_boxes, ocr_crops, ocr_rec, ocr_decode, derivative_render,
  derivative_jpeg and signals. Stage seconds sum concurrent work. `OP_FRAME_ENGINE_STAGE_SYNC` puts card time in
  its stage, for attribution runs only.
- **Images.** `op_frame_engine_images_total{status,decode_route}`.
- **Per model.**
  - Counters: `op_frame_engine_model_compute_seconds_total{model}`, `model_queue_seconds_total`,
    `model_exec_count_total`.
  - Histograms: `model_batch_rows` and `model_queue_wait_seconds`.
- **Python side.** `op_pipeline_stage_seconds{stage}` (`src/utils/stage_timing.py`), `op_job_duration_seconds
  {kind,outcome}` and the bulk run's `stage_s`, which is sampled from the engine stage series.
- **Missing.**
  - There is no per-plan series.
  - There is no `region` stage.
  - There is no stage-to-branch map, so milliseconds per branch must be inferred.

### 5.2 Metrics to add [P] (card P2)

- New stage `region`, the engine's `region` branch, used by the plate pass. Today `run_region`
  (`engine/crates/frame_engine/src/photo/region.rs`) times its work under `letterbox` and `detect`, which it shares
  with the detect branch, so a plate run inflates the detect cost. The new stage goes in `clock.rs` `ALL` and
  `SYNCED` where it is a kernel stage, in the contract `STAGES`, and is used by `run_region`. Because
  `tests/parity_metrics.rs` compares the registered series with
  `engine/crates/frame_engine/tests/golden/metrics_families.json`, the two plan counters are added to its
  `native_only` map with a reason (the Python engine had no such series), and the operator page
  `docs-site/docs/operations/ingest-stage-timing.mdx` lists the new stage and series.
- New counters `op_frame_engine_plan_photos_total{plan}` and `op_frame_engine_plan_seconds_total{plan}`, where the
  seconds are wall seconds from a photo's arrival to its answer. `plan` is the canonical `+`-joined list of branches
  in contract order, for example `detect+embed_frame+embed_crops+faces+face_embed+ocr+signals`. The closed
  vocabulary bounds it (2^9 = 512 subsets of the nine `Branch` names at most; the ingest plans of one deployment are
  a handful), and `plan` is built from the engine's own branch list, never from a request string.
- `STAGE_BRANCH`, a map in `scripts/codegen/frame_engine_contract.py` emitted into `frame_engine_v1.json`, from each
  stage to its branch or to `always`:
  - `queue`, `budget` and `decode` map to `always`;
  - `derivative_*` maps to `derivatives`;
  - `letterbox`, `detect`, `blur`, `crop_copy` and `crop_jpeg` map to `detect`;
  - the `face_*` stages split between `faces` and `face_embed`;
  - `ocr_*` maps to `ocr`, `signals` to `signals` and `region` to `region`;
  - `embed_pe` [E] is the deadline label of the model call for both the frame and the crop embeddings
    (`photo/rounds.rs`: `call: ("embed_frame", EMBED_PE, ...)`), while the clock seconds go to `embed_frame` and
    `embed_crops` (the `LateCall.stage` field). So it maps to `always`, and a test pins that it records no
    observation (if it does, the lane splits it by branch and renames the contract stage with no alias).

  Rust mirrors the map in `clock.rs` as a const, and a test pins the two equal.

### 5.3 Per-stage cost table: the pipeline with every stage on, and with each one off [P]

New script `scripts/bench/stage_cost.py`. It has a header, `--help` and a test `tests/bench/test_stage_cost.py`
against a recorded metrics fixture. For each cell it does the following:

1. It creates a fresh library through the API and sets its choice (`PUT .../processing`). It ingests a manifest
   with `POST .../ingest/bulk`.
2. It scrapes the engine metrics before and after.
3. It writes one JSON row per cell and one Markdown table. The table has milliseconds per photo per stage
   (`Δstage_seconds / Δimages_total{status="ok"}`), per branch through `STAGE_BRANCH`, and per plan
   (`Δplan_seconds / Δplan_photos`).
4. It also writes end-to-end photos/s, T1 (searchable) and T2 (fully processed), defined as in the comparison
   harness.

Two passes run per cell. The attribution pass has `OP_FRAME_ENGINE_STAGE_SYNC=1` and supplies the stage
milliseconds. The throughput pass runs without it and supplies photos/s.

The cells use the 500-photo public slice of S1 (COCO) as a manifest:

- `full`;
- `full` with one stage off, for each of: detect (with embed_crops, region and clustering), embed_crops,
  embed_frame (with near_duplicates), faces, ocr, signals;
- `full+previews`;
- `detect_and_label`, `detect_cluster_label` and `like_immich`.

Each cell runs once. `full` and `like_immich` run 3 times. Each cell is one exclusive hold of GPU 0 through the
host lock wrapper and stays under 10 minutes.

### 5.4 Immich comparison cells [P] (card P2 writes them, the measurement wave runs them)

The harness is `artifacts_local/reports/immich_compare_2026-12/` (untracked: `RUNBOOK.md`, `tools/op_cmp.py`,
`tools/immich_cmp.py`, `tools/cmpkit.py`, `tools/summarize.py`, `tools/quality.py`). The owner's rule is that the
code stays in our repo. Card P2 therefore promotes the reusable tools to `scripts/bench/immich_compare/`, after
checking them with `scripts/codegen/check_naming_leaks.py` and stripping private paths, GPU UUIDs and account
locations into arguments.

The private runbook and the results (`runs/`) stay in `artifacts_local`.

Today's harness sends no stage choice, and its OP rows run the full pipeline against Immich's three ML jobs.

| Cell | Our side | Immich side | Runs |
|---|---|---|---|
| `stage-matched` | fresh library; `PUT .../processing {"preset": "like_immich"}`; default encoder (`OP_CORE_ENCODER`, record it) | v3.4.2 defaults (reuse today's default rows only if image digests and host match; else rerun) | S1 ×3, S2 ×1, S6 ×1, S4 ×1 (faces) |
| `model-matched` | as `stage-matched`, plus `PUT .../library/encoder {"encoder": "mobileclip"}` before ingest: our side runs MobileCLIP2-S2, the cost class closest to Immich's ViT-B-32 (owner answer 10 Dec: no third encoder) | CLIP stays `ViT-B-32__openai`: Immich v3.4.2 ships no MobileCLIP, so the CLIP pair is recorded "not matched: MobileCLIP2-S2 against ViT-B-32, same cost class". `facialRecognition.minScore=0.5` (our `FACE_CONFIDENCE`). OCR stays `PP-OCRv5_mobile` and is recorded as unmatched | S1 ×3 |
| `immich-rc` (optional, informational) | none (reuse `stage-matched`) | v4.0.0-rc.1 defaults | S1 ×1, labeled "pre-release, not a headline" |

What cannot be matched is recorded in the report next to each number:

- the face precision (uint8 against FP32);
- the OCR version;
- the thumbnail sizes and formats;
- people grouping and duplicate algorithms.

**Version check, a new RUNBOOK step before every Immich group.** Run `gh api repos/immich-app/immich/releases/latest
--jq .tag_name` (GitHub's "latest" never returns a pre-release) and `gh release list --repo immich-app/immich
--limit 5`. Read the running server's version from `GET /api/server/version`. Write `immich_latest_stable` and
`immich_running` into every row. `immich_cmp.py` replaces its hard-coded `'version': 'v3.4.2'` with the read
value. A headline cell whose running version is not the latest stable is refused with exit 3. The `immich-rc`
cell is exempt and labeled.

`op_cmp.py` changes:

- new arguments `--preset` and `--encoder`;
- after creating the project it writes them, and it records the served `ProcessingView.stages` in the row;
- T2 stays as defined, because `skipped` ledger rows are not pending.

The headline compares `stage-matched` (and `model-matched`) against the latest stable Immich, on the same photos,
GPU 0 and cpuset as the runbook.

## 6. Lanes

Each lane is one agent in its own worktree under `.claude/worktrees/<lane>`, on branch `lane/<lane>`, based on
`int/v080`. It commits one concern per commit, with hooks on. It runs light checks only: unit and contract tests,
lint, type checks, hooks on touched files, and a red-then-green proof. It never runs DB, compose, e2e, GPU or full
suites. It never pushes or merges. It shares the main checkout's `.venv` and `node_modules`. Tests marked "pending
wave" are written by the lane and run by the coordinator.

Every lane brief starts with this: find the documented pattern or library for the packages you touch, read the
pinned version's docs, and cite the pages in the commit body.

**Order.**

- Wave A starts now: P1 and P2.
- Wave B starts after P1 merges: P3 and P4, in parallel.
- Wave C starts after P3 and P4 merge: P5.
- The coordinator then runs one test wave on the merged tree, followed by the measurement window (section 5).

**Corner-cut checklist** (in every brief):

1. Names come from the code (stage, branch, route, model and setting names as written here or found with `rg`).
2. No shims, no aliases, no retired field left readable. Superseded code is deleted in the same change.
3. `make contracts` regenerated and `contracts/` committed with the route or wire change.
4. `.venv/bin/python scripts/docs/check_docs_vs_code.py` passes for every touched doc.
5. User-visible text is in US English. Identifiers and wire names are unchanged.
6. Fail closed: an impossible combination is a 422 with a reason. Nothing is silently added, dropped or guessed.
7. Dependency warnings are served by the backend and shown by the UI. No feature breaks silently.
8. Every new test is seen red before the fix, and the red output is quoted in the commit body.

### P1 `v8-proc-domain`: the choice model, store and settings routes (Sonnet, high; Opus review of the fail-closed rules). After: none. Starts now.

- **Files:**
  - new `src/domain/processing_choice.py`, `src/domain/processing_words.py`, `src/schemas/curation/processing.py`,
    `src/services/curation/processing_store.py`, `src/routers/curation/processing.py`;
  - `src/routers/curation/__init__.py` (mount);
  - `src/domain/processing_plan.py` (`library_ingest` key and the comment fix only; `ingest_core` is P3's, section
    3.3);
  - `src/schemas/processing_plan.py` (delete the dead models and the file, after `rg` shows no other user),
    `scripts/codegen/vulture_whitelist.py` (remove the `PlanReport`, `ProcessingPlan` and `to_request` entries that
    name `docs/design/processing_plans_plan.md`), `tests/test_processing_plan.py` (drop the imports and the
    `ProcessingPlan`/`PlanReport` tests around lines 220-250; add `library_ingest` to `ROUTES`),
    `docs-site/docs/developer-guide/inference-path.mdx` (line 23 names the schema file);
  - `src/db/models/config.py` (`ProjectSettings.processing`), `src/db/repos/settings.py` (`SETTINGS_COLUMNS`,
    `SettingsRow` and the row builder in `get_settings`), `src/services/projects/clone_settings.py` (copy
    `processing`), new migration `src/db/migrations/versions/0071_project_processing.py` (down revision
    `0070_model_suppression_settings`, the repo's one head; written as `op.execute` SQL like `0017e`), and
    `tests/db/_schema_head.py` (`HEAD` becomes `0071_project_processing`; it is the one place the tests pin the head);
  - `contracts/openapi/curation.json`, `contracts/ts/*` (regenerated);
  - `scripts/codegen/baselines/*` only if a ratchet entry shrinks.
- **Not in P1 (moved to the lane that first uses it):** `narrow` and `StageOverride` (P5), `backfill` and
  `BackfillStep` (P5), the `ingest_core` clean-up (P3). Without this, P1 would ship unused code or an always-empty
  field that P5 rewrites.
- **Tests:**
  - offline: new `tests/test_processing_choice.py` (presets per kind; every `STAGE_REQUIRES` edge refused; the
    `faces_disabled` refusal; `engine_branches`; `effects`; library faces read from the
    settings);
  - extend `tests/test_processing_plan.py` (`library_ingest`); an empty `engine_branches` result gives a bare-store
    plan; a stored set that breaks `STAGE_REQUIRES` is refused;
  - new `tests/curation/test_processing_routes.py` (GET default `full`; PUT preset and stages; PUT faces writes
    `library.faces_enabled` under one revision; 409 `in_use` while a faces purge runs; 409 on a stale revision; 422 bodies; preview writes nothing),
    following `tests/curation/test_ingest_policy_routes.py`;
  - extend `tests/curation/cross_project_leak/_route_bodies.py` with the three routes;
  - contract: `make contracts-check`;
  - DB tier, pending wave: new `tests/db/test_processing_migration.py` (column up and down; one head in
    `tests/db/test_migrations.py`; `tests/db/test_installed_catchup.py` and the schema checks read `HEAD`).
- **Done when:**
  - the offline tests are green;
  - ruff and mypy pass on the touched files;
  - contracts are committed;
  - the routes are in `contracts/openapi/curation.json`;
  - the DB test is listed as pending.

### P2 `v8-proc-measure`: engine plan metrics, the stage cost script, the Immich cells (Sonnet, high). After: none. Starts now.

- **Files:**
  - `engine/crates/frame_engine/src/photo/clock.rs` (`REGION`, `ALL`, `STAGE_BRANCH`, test);
  - `engine/crates/frame_engine/src/metrics.rs` (two plan counters);
  - `engine/crates/frame_engine/src/photo/mod.rs` (where `StageClock::new` is built and the request's plan and
    arrival time are known: the plan counters are published there);
  - `engine/crates/frame_engine/src/photo/region.rs` (`run_region` times under `REGION` instead of `letterbox` and
    `detect`);
  - `engine/crates/frame_engine/src/photo/tests.rs`;
  - `engine/crates/frame_engine/tests/golden/metrics_families.json` (`native_only` gains the two series; the test
    `tests/parity_metrics.rs` fails without it);
  - `docs-site/docs/operations/ingest-stage-timing.mdx` (the new stage and series);
  - `scripts/codegen/frame_engine_contract.py` (`STAGES`, `METRICS`, `STAGE_BRANCH`) and its test;
  - `contracts/json/frame_engine_v1.json` (regenerated);
  - `src/domain/frame_engine_wire.py` only if it mirrors the stage list (`rg derivative_jpeg` finds only output names
    there, so expect no change);
  - new `scripts/bench/stage_cost.py` and `tests/bench/test_stage_cost.py`;
  - new `scripts/bench/immich_compare/{__init__,op_cmp,immich_cmp,cmpkit,summarize,quality}.py` (promoted and
    scrubbed) and `tests/bench/test_immich_compare.py` (argument parsing, version-check refusal, row fields, against
    `dryrun_op_stub.py` logic moved into the test; `tests/bench/` exists and has a `conftest.py`);
  - `scripts/codegen/check_naming_leaks.py` run on the promoted tools (a private product or vendor name fails the
    gate);
  - the private `artifacts_local/reports/immich_compare_2026-12/RUNBOOK.md` (untracked, never committed): the
    version-check step, the three cells and the new tool paths.
- **Tests:**
  - Rust (`cargo test -p frame_engine`, light):
    - a plan without `faces` records zero observations on every `face_*` stage;
    - the plan counters count once per photo with the canonical key;
    - `STAGE_BRANCH` covers `ALL`.
  - Python offline: the contract generator test; `test_stage_cost.py` (milliseconds math from a metrics fixture);
    `test_immich_compare.py`.
  - pending wave: the cells of sections 5.3 and 5.4 on GPU 0.
- **Done when:**
  - cargo fmt, clippy and deny hooks pass on `^engine/`;
  - the offline tests are green;
  - the naming-leak scan is green on the promoted tools;
  - the runbook steps are written;
  - the GPU cells are listed pending.

### P3 `v8-proc-ingest`: the choice drives ingest; retire the duplicate switches (Sonnet, high; Opus review: lock rule, ledger, migration). After: P1.

- **Files:**
  - `src/services/curation/ingest_recipe.py` (`curation_recipe(encoder, choice)`; `core_recipe` and `CoreFlags` go
    with `ingest_core`, section 3.3, and `IngestRecipe.runs` loses `default`), `ingest.py` (the `recipe or
    curation_recipe()` default), `ingest_gpu_decode.py`, `ingest_index.py`, `ingest_vectors.py` (`place_created`),
    `engine_detect.py`, `ingest_library.py` (ledger `stage_off`, `signals` row; lines 275 and 326 write the old
    reasons), `ingest_library_settings.py`, `ingest_service_factory.py`, `ingest_policy.py`, `ingest_policy_store.py`,
    `ingest_policy_preview.py`, `ingest_region_seed.py`;
  - `src/tasks/jobs_a_support.py`, `src/routers/curation/ingest.py`, `src/services/projects/clone_settings.py`,
    `src/services/curation/{image_item_write,item_embed_inline,reprocess_embed}.py` and
    `src/domain/photo_refresh.py` only where they read the retired values or call the near-duplicate enqueue
    (`rg "enqueue_pending|embedding\.mode|clustering\.automatic" src`);
  - `src/routers/curation/ingest_policy.py`, `_ingest_policy_models.py`, `_ingest_config_models.py` if it embeds
    the policy;
  - `src/services/curation/dataset_import/job.py`, `src/services/core_ingest_adapter.py`;
  - `src/services/near_duplicates/pending.py`, `src/services/periodic/near_dup_ticks.py`,
    `src/services/periodic/cluster_refresh.py`,
    `src/services/library/meanings/build.py`, `src/services/library/identity_text_job.py`,
    `src/services/curation/workflow_steps.py`;
  - new migration `src/db/migrations/versions/0072_processing_from_policy.py`;
  - `scripts/codegen/frame_engine_plan_build_cases.py` (line 180 builds `curation_recipe()`),
    `scripts/bench/gpu_prep_parity.py` (line 102, same), `scripts/bench/run_baseline.py`,
    `scripts/bench/baseline_suite.py`, `scripts/bench/suite_ingest.py`;
  - `src/domain/processing_plan.py` (the `ingest_core` clean-up of section 3.3) and `tests/db/_schema_head.py`
    (`HEAD` becomes `0072_processing_from_policy`);
  - frontend policy form only: `frontend/src/lib/components/detector/IngestPolicyForm.svelte`,
    `frontend/src/lib/detector/ingestPolicyController.svelte.ts`, `frontend/src/lib/types_detector.ts`,
    `frontend/src/routes/p/[project]/settings/ingest-policy/ingestPolicyPage.test.ts`;
  - the tests below;
  - docs: `docs-site/docs/architecture/frame-engine-and-ingest.mdx`, `docs/CURATION.md` ("Ingest policy" section),
    `docs-site/docs/guides/ingest-policy.mdx`, `docs-site/docs/cropwright/user-guide/ingest-policy.md`;
  - `contracts/` (regenerated: `contracts/json/frame_engine_plan_build_cases.json` and the ingest policy schema).
- **Tests:**
  - offline, new or extended:
    - `tests/curation/test_ingest_recipe_choice.py` (each preset gives the exact engine plan; `detect` off needs no
      detector spec; `embed_frame` off leaves the branch out of the plan, the F3 red-first proof);
    - `tests/curation/test_ingest_placement_choice.py` (`clustering` off places nothing, the F4 red-first proof);
    - the ledger `stage_off` rows for faces, text, detector and signals;
    - the `core` library's default adds `signals` and nothing else (section 3.2); an empty choice stores a photo
      with no engine analysis; a labeled item under `embed_crops` off behaves as `lazy` does today (section 3.8);
    - workflow steps without `cluster`/`near_dups`;
    - near-dup enqueue skipped;
    - the identity-text job idle while `detect` is off.
  - update for the retired values: `tests/curation/test_embedding_selection.py`, `test_ingest_selected_mode.py`,
    `test_detection_only_mode.py`, `test_ingest_policy_routes.py`, `test_engine_plans_strict_parse.py`,
    `test_ingest_gpu_decode.py`, `test_ingest_detector_list.py`, `test_ingest_recipe.py`, `ingest_fakes.py`,
    `tests/library/test_library_ingest.py` (lines 610 and 666 pin the old ledger reasons),
    `tests/library/test_staged_ingest.py` (lines 146 and 148), `test_per_library_encoder.py`,
    `test_library_face_switch.py`, `tests/test_core_ingest_adapter.py`, `tests/test_library_encoder_plan.py`,
    `tests/test_processing_plan.py` (the `ingest_core` cases),
    `cross_project_leak/test_keymap_and_ingest_policy_isolation.py`, `tests/live/test_live_generic_detector.py`
    (live, pending wave);
  - frontend: `npm run check` and the policy form tests;
  - DB tier, pending wave: `tests/db/test_processing_from_policy_migration.py` (`lazy`, `none` and
    `automatic=false` rows rewritten and reversed);
  - e2e, pending wave: a `like_immich` library ingest of 20 COCO photos stores no item, no crop vector and no signals
    row, and stores frame vectors, faces, text and a `preview_1600`.
- **Done when:**
  - `rg "'lazy'|'none'\)|clustering\.automatic" src scripts` finds no reader of the retired values;
  - the offline tests are green;
  - contracts are committed;
  - the docs check passes.

### P4 `v8-proc-frontend`: the Processing page, effects and banners (Sonnet, medium; Sonnet review with screenshots). After: P1.

- **Files:**
  - new `frontend/src/lib/api_processing.ts`, `frontend/src/lib/processing/processingController.svelte.ts` (+
    `.test.ts`);
  - new `frontend/src/lib/components/processing/{ProcessingPicker,PresetCard,StageRow,ProcessingEffects,StageOffBanner,SkipStages}.svelte`
    (+ tests). `SkipStages` is built here for P5 to mount (named apart from the generated wire type `StageOverride`);
  - new `frontend/src/routes/p/[project]/settings/processing/+page.svelte` (+ page test);
  - `frontend/src/routes/p/[project]/settings/+layout.svelte`, `frontend/src/lib/projectPaths.ts` (+ tests);
  - `frontend/src/lib/components/library/calendar/LibrarySettings.svelte` (link row);
  - `contracts/ts/curationWire.ts` is P1's output: P4 starts from the merged P1 and imports from `$contracts`;
  - `frontend/src/routes/p/[project]/library/search/+page.svelte`,
    `frontend/src/lib/components/workspace/DuplicatesControl.svelte`,
    `frontend/src/lib/workspace/views/ClusterScope.svelte` (banner mounts) and their tests;
  - docs: new `docs-site/docs/guides/processing.mdx`, `docs-site/sidebars.ts`,
    `docs-site/docs/guides/library-settings.mdx`, `docs-site/docs/cropwright/user-guide/settings.md`.
- **Tests:**
  - unit (vitest):
    - the controller renders served effects and makes no client-side dependency logic (a test feeds a served view
      whose effects disagree with naive logic and asserts the served one is shown);
    - preview on toggle;
    - Save disabled on a 422;
    - (the backfill buttons are P5's: the `backfill` field is added there);
  - `npm run check`, `npm run build`;
  - e2e, pending wave (Playwright via pytest, `DISPLAY=:11` when headed): pick "Like Immich" on a library, see the
    effects, save (the backfill steps are checked in P5's e2e). Full-page screenshots at desktop width and at 430 px.
- **Done when:**
  - the unit tests, check and build are green;
  - the screens have been opened in a browser against the wave stack, during the wave.

### P5 `v8-proc-override`: per-run overrides, core flags, backfill scopes, clients (Sonnet, high; Opus review: Rust receiver and fail-closed paths). After: P3, P4.

- **Files:**
  - domain and wire (moved here from P1): `narrow` and the `stage_not_in_choice` reason in
    `src/domain/processing_choice.py`, `StageOverride`, `BackfillStep` and `ProcessingView.backfill` in
    `src/schemas/curation/processing.py`, the builder in new `src/services/curation/processing_backfill.py`, the
    `backfill` answer of `PUT .../processing` in `src/routers/curation/processing.py` (so `processing_store.py` is not
    edited again);
  - backend:
    - `src/routers/curation/_ingest_bulk_models.py`, `src/routers/curation/ingest_bulk.py`,
      `src/services/curation/bulk_ingest/runner.py` (store the override with the run);
    - `src/routers/curation/_ingest_sources_models.py`, `src/routers/curation/ingest_sources.py`;
    - `src/schemas/curation/internal_ingest.py` (`UploadedRequest.stages`; `CoreOptions` flags as `bool | None`),
      `src/services/curation/uploaded_ingest.py`;
    - `src/services/curation/dataset_import/options.py`, `src/routers/curation/datasets.py`;
    - `src/routers/ingest/directory.py` (honor the flags) and `tests/routers/test_ingest_directory.py` (line 54
      asserts today's 422 `core_directory_parameter_unsupported`);
  - reprocess: `src/services/curation/reprocess_models.py` (`analysis_skipped`, scope `signals`),
    `src/domain/staged_analysis.py`, `src/services/curation/reprocess.py`, `reprocess_targets.py`,
    `reprocess_analysis.py`, `reprocess_vocabulary.py`, `src/db/repos/pending_analysis.py` and
    `tests/db/test_staged_analysis_plans.py` (the `stage_off` read and its plan test), the signals scope runner (new
    `src/services/curation/reprocess_signals.py`);
  - Rust, following the field `run_id` through the receiver (`rg run_id engine/crates/op_ingest engine/crates/op_api`):
    `engine/crates/op_ingest/src/upload/core.rs` (`text_fields` of `Dialect::Curation` gains `stages`; the six core
    flags of `CoreOptions` become `Option<bool>`, `flag(...)` returns `None` for an absent field), `intake.rs` (the
    fields struct, the match at `"source"`/`run_id` and the `SinkEnd` build), `sink.rs` (`SinkEnd`),
    `engine/crates/op_api/src/upload/{wire.rs,sink.rs}` (the `uploaded` call body), their tests, and
    `engine/crates/op_api/tests/front/core_ingest.rs`;
  - clients: `scripts/curation/bulk_ingest.py` and `scripts/curation/ingest_upload.py` (repeatable `--skip STAGE`);
  - frontend: the Processing page's backfill buttons (`processingController.svelte.ts`,
    `components/processing/` and `routes/p/[project]/settings/processing/+page.svelte`, P4's files, edited after P4
    merged), `frontend/src/lib/components/ingest/IngestRunPanel.svelte`,
    `frontend/src/lib/ingest/ingestRunController.svelte.ts`, `frontend/src/lib/components/ingest/BulkIngestPanel.svelte`,
    `frontend/src/lib/api_bulkIngest.ts`, `frontend/src/lib/types_bulkIngest.ts`,
    `frontend/src/lib/components/ingest/SourceForm.svelte`, `frontend/src/lib/ingest/sourcesController.svelte.ts`,
    `frontend/src/lib/api_ingestSources.ts`, `frontend/src/lib/types_ingestSources.ts`,
    `frontend/src/lib/components/datasets/ImportOptions.svelte`,
    `frontend/src/lib/datasets/importWizardController.svelte.ts`, `frontend/src/lib/types_import.ts`,
    `frontend/src/lib/components/ingest/IngestPipelineRail.svelte`, and their tests;
  - docs and housekeeping:
    - `docs-site/docs/guides/ingest-sources.mdx`, `docs-site/docs/guides/ingest-large-folder.mdx`,
      `docs/design/curation_api_contract.md`, `CHANGELOG.md` (one entry for the whole feature);
    - delete `docs/design/processing_plans_plan.md` and its row in `docs/design/README.md`;
    - mark this plan done in `docs/design/v080_rust/00_plan.md`;
  - `contracts/` (regenerated).
- **Tests:**
  - offline: `narrow` drops dependents and reports them; the backfill steps follow section 3.9; override narrows; an explicit `true` against an off stage gives 422 `stage_not_in_choice` (bulk,
    sources, upload, import, core); `/ingest/directory` honors `enable_ocr=false`; a resume keeps the override;
    `analysis_skipped` selects only `stage_off` rows; the `signals` scope plan has the single branch `signals`;
  - Rust: `cargo test -p op_ingest -p op_api` (light; an absent core flag serializes as `null`, an explicit `false`
    as `false`, and the curation `stages` field passes through unchanged);
  - frontend: unit tests for each dialog's override, `npm run check`, `npm run build`;
  - DB tier, pending wave: a backfill of `ocr` after turning it on fills only the skipped photos;
  - e2e, pending wave: a bulk run with `--skip faces` on a `full` library stores no faces and writes `stage_off`
    rows.
- **Done when:**
  - all offline tests are green;
  - contracts are committed;
  - the docs check passes on every touched doc;
  - the old plan file is deleted.

## 7. The test wave and the measurement window (coordinator)

1. Merge P1 and P2 (`--no-ff`), then P3 and P4, then P5. After each merge, run the offline guard tests ("guards
   after every merge").
2. Run one test wave on the merged tree:
   - the offline suite (`.venv/bin/python -m pytest tests/ -q --no-cov -m 'not live and not families and not db
     and not native and not differential'`);
   - the DB tier;
   - `tests/native/` for P2;
   - frontend check, build and vitest;
   - `.venv/bin/pre-commit run --all-files` and pre-push;
   - the live harness rows pending from P3 and P5;
   - the Playwright e2e of P4 and P5.

   A red goes back to one lane as code work.
3. Run the measurement window: GPU 0, exclusive holds through the host lock wrapper, each under 10 minutes,
   coordinated with peer sessions.
   - Run section 5.3's table first (S1 slice of 500 photos).
   - Then run section 5.4's cells by the runbook's protocol (fresh state, the gate, grouped order), with the
     version check before each Immich group.
   - Write the results to `runs/` in the harness. Write the public per-stage table into
     `docs-site/docs/reference/performance.mdx`, using COCO numbers only.

## 8. Verification: the plan is done when

- A library set to "Like Immich" ingests a photo with the engine plan `embed_frame+faces+face_embed+ocr` plus the
  `preview_1600` rendition and no detector call. Its ledger shows `detector` and `signals` as `skipped`/`stage_off`.
  The Processing page lists the effects "Objects", "Clusters" and "Colors, sharpness, culling" as off.
- Choosing `clustering` without `embed_crops` is refused with 422 `processing_invalid` `missing_dependency`, in the
  preview and on save.
- With `embedding.mode` `none` gone, `embed_frame` off removes the branch from the engine plan (finding F3 fixed).
  `clustering` off places nothing at ingest (finding F4 fixed).
- Turning OCR back on offers one backfill button. It reads only the photos stored while OCR was off.
- The per-stage cost table and the stage-matched and model-matched Immich rows exist, each with versions and
  digests recorded and every unmatched part named.
- `rg "ProcessingPlan|PlanReport|'lazy'|clustering\.automatic" src frontend/src scripts` finds nothing.
- `git worktree list` shows no lane worktree left behind.

## 9. Owner decisions

Answered by the owner on 10 Dec:

1. **No third encoder.** Our engine cannot load Immich's default CLIP (`ViT-B-32__openai`), and we do not add it
   (no converter, embedding space or setup for it), and we do not serve the FP32 face pair. We keep our CLIP models.
   The model-matched cell uses our MobileCLIP2-S2 (the cost class closest to ViT-B-32). Every remaining difference
   (CLIP model, face precision uint8 against FP32, OCR version, thumbnail sizes, grouping and duplicate algorithms)
   is named next to each number, and the quality probes (T3, T4, T5, T7) show what the differences cost.

Answered here from the standards, not asked:

- The defaults keep today's behavior (`full`).
- The faces switch stays one stored field.
- Plate reading and VLM stay on their own privacy and policy routes.
- `lazy`, `none` and `clustering.automatic` are retired with a migration and no shim.
- `previews` is a new stage, so "Like Immich" does the same work Immich does at ingest.
- The harness code moves into the repo, and its private runbook and results stay local.
- Video is out of this plan's scope, and the UI says so.
- **Faces off for the server (`OP_FACES_ENABLED=false`): a preset means every stage this server can run**
  (review lane `v8-proc-review`, 11 Dec). `full` and `like_immich` stay available and leave `faces` out
  (`preset_stages`); a library with no stored choice reads as `full`; the faces row is served unavailable with
  "Face recognition is off for this server." A stage set that names `faces` is still refused with `faces_disabled`:
  nothing a person wrote is trimmed. Why: presets are already relative to the kind ("Everything" is "every stage
  this project can run"), the routes' default plans already leave the face branches out while the switch is off
  (`processing_plan.resolve`), and refusing "Everything" would leave a person who only wants to label objects with
  no working default and a refusal about a stage they never asked for. Fail closed still holds: a choice read on
  such a server never holds `faces`, so no ingest plan runs a face branch. A processing write on such a server
  leaves the library's `faces_enabled` alone: it is the library's own wish for the day the server turns faces on,
  and a write never moves it as a side effect.

## 10. Review 10 Dec (lane `v8-plan10-review`)

An independent check of every name, file list and claim against the tree at `84ac6ffbdf`. Counts: 13 blocking
findings, 8 minor. Everything below is already fixed in the sections above.

**Verified as written.** F3 and F4 are both real (file and line in section 1.3). The next free migration is
`0071` (`0070_model_suppression_settings` is the one head; no other worktree carries a `0071`). The engine's 25
stages in `clock.rs` `ALL`, the contract `STAGES`/`METRICS`, `ProjectKind`, the reprocess scope names, the
`analysis_ledger` kinds (`signals` exists), `READ_ONLY_POST` and the policy-column pattern exist as named.
`library_ingest` is a new route key (`ALLOWED` has four today). Immich v3.4.2 facts: all verified (section 4).

**Blocking, fixed**

1. The periodic near-duplicate tick is `src/services/periodic/near_dup_ticks.py`, not `src/tasks/near_dup.py`; the
   enqueue has nine callers, so the gate goes once inside `pending.py` (section 3.8, P3).
2. P1 missed `tests/db/_schema_head.py` (the one pin of the migration head; P1 sets 0071, P3 sets 0072),
   `scripts/codegen/vulture_whitelist.py`, the dead-model tests in `tests/test_processing_plan.py`,
   `docs-site/docs/developer-guide/inference-path.mdx` and `src/services/projects/clone_settings.py`.
3. P3 missed three paths that build the ingest service or recipe: `src/tasks/jobs_a_support.py`,
   `CurationIngestService.__init__` (`recipe or curation_recipe()`), `scripts/bench/gpu_prep_parity.py`; and the tests
   that pin the old ledger reasons or the recipe (`tests/library/test_library_ingest.py`, `test_staged_ingest.py`,
   `tests/curation/test_ingest_recipe.py`, `ingest_fakes.py`, and four more).
4. The `core` library's recipe ran route `ingest_core` (no `signals`, no `region`); a stored `full` default would
   have been refused as `branch_not_supported`. Resolved: core is built through `library_ingest`, `ingest_core` and
   `core_recipe` go in P3, the behavior change (core gains `signals`) is stated and pinned.
5. Write-then-rewrite: P1 wrote `backfill`, `BackfillStep`, `StageOverride`, `narrow` and `stage_not_in_choice`,
   whose first users and selectors arrive in P5, and P5 would have edited P1's `processing_store.py` again. All moved
   to P5 (new `processing_backfill.py`); P1 ships no unused code.
6. The faces write bypassed the `409 in_use` guard of `PATCH .../library/settings` (`faces_purge_running`). The
   processing write now reuses `patched` and the guard.
7. The backfill selector reads the ledger through `src/db/repos/pending_analysis.py` (`PENDING_AMONG` hard-codes
   `pending`; the photo-lock re-check reads it): the repository, its plan test (`tests/db/test_staged_analysis_plans.py`)
   and the faces-off refusal were missing from P5.
8. P5's Rust list missed the real path of a curation form field (`intake.rs`, `sink.rs`, `op_api/src/upload/{wire,sink}.rs`:
   follow `run_id`), and `tests/routers/test_ingest_directory.py` pins today's refusal.
9. P2 missed `engine/crates/frame_engine/tests/golden/metrics_families.json` (`tests/parity_metrics.rs` fails on an
   unlisted series) and the operator page `ingest-stage-timing.mdx`; the region call site is `photo/region.rs`
   (`run_region`), not `branches/`; `embed_pe` is a call deadline label, not a branch cost (the [U] is settled).
10. Frontend paths were wrong for `IngestRunPanel`, `BulkIngestPanel`, `SourceForm` (all under `components/ingest/`),
    `PeopleSettings` (`components/library/settings/`) and `FacesOffState` (`components/library/people/`).
11. The plan said a labeled item is "embedded later by the reprocess" under `embed_crops` off, but
    `embedding_states` embeds a labeled item even under `lazy`/`none`. P3 must read both paths and pin the result.
12. Empty branch sets (every stage off, or only `previews`) hit `resolve()`'s `empty_plan`; a bare store is valid
    (`core_recipe` already does it). Pinned by a test.
13. The identity-text pass would settle a photo stored with `detect` off as `done`/`no_vehicle`, a "nothing found"
    it never looked for; it now picks only photos whose `detector` ledger row is `done`.

**Minor, fixed:** the `StageOverride` component name clashed with the generated type (now `SkipStages`); a stored set
that breaks the dependency table now fails closed instead of being read; the ledger rewrite is batched and
reversible, and a `faces_disabled` row caused by the deployment switch must not offer a backfill; `crops=True` of
`ingest_derived_spec` is gated by `detect`; the plan-label bound is 2^9, not 2^8; `place_vectors` follows the
clustering switch; the Immich model-matched cell resolved (the [U] is closed: v3.4.2 ships no MobileCLIP, so the CLIP
pair stays "not matched"); section 9's question is answered by the owner (no third encoder).

**Lane overlap check.** P1 and P2 touch disjoint files (P1: Python, `contracts/openapi`, `contracts/ts`; P2: Rust,
`contracts/json/frame_engine_v1.json`, `scripts/bench`). P3 and P4 touch disjoint files (P3: backend, the ingest-policy
form, `contracts/`; P4: the Processing page, banners, the settings layout). P5 edits P4's page files after P4 merged
and P3's files not at all.

**Tests that would pass on wrong code (watch in review):** the F3 and F4 proofs must assert on the engine plan's branch
list and on the written membership rows, not on the policy object; a `test_stage_cost.py` fixture must hold a
`region` stage and a plan counter or it cannot fail on the new series.
