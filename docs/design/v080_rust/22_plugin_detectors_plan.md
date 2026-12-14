# Plan 22: your own YOLO detector as a pipeline stage (plug-in detectors, YOLO family only)

Status: **plan only; nothing here is built.** Written 14 Dec 2026 on `int/v080` at `7df2d2306e` for the last round
of 0.8.0 (master plan: [21_release_finish_plan.md](21_release_finish_plan.md)). An independent review (lane PD0) reads
it before any lane starts. Paths are relative to the repository root; find code by symbol, line numbers drift.
Marks: **[E]** read in the code at `7df2d2306e`, **[P]** this plan's design, **[U]** unknown until a lane reads it.

## 1. The user's job, and what this plan adds

An existing detector finds the objects; the user labels them in their own classes, cluster by cluster, and trains a
model. Often the detector the user needs already exists: a YOLO model they trained elsewhere, a public YOLOv8 or
YOLO11 checkpoint, or a licence-plate detector they want to run on dashcam video. This plan lets a person add such a
model once and then pick it as the detector of a photo pipeline or a video analysis, with its classes identified by
**name**, on the engine and kernels that already exist. No new kernels, no new model server.

Owner decision (14 Dec 2026): plug-in detectors are in 0.8.0, **YOLO family only** (YOLOv5, YOLOv8, YOLO11, YOLO26
and their P6 forms), running on the existing native YOLO executor (`yolors`) and the dynamic serving of repository
models.

## 2. What exists today [E]

Almost the whole chain exists. The gaps are the last mile.

| Step | Exists | Where (names from the code) |
|---|---|---|
| Upload a `.pt` or `.onnx` | yes, admin only | `POST /models/upload` (`src/routers/models_export.py` `upload_model`; access group `admin` in `src/routers/_access.py`); form fields `file`, `triton_name`, `max_batch` (1 to 128, default 32), `auto_load`; checks: 500 MB cap, `MIN_PT_BYTES`, `SOURCE_SUFFIXES`, name rule `check_triton_name`, a `gpu_export` consumer must run (`require_export_consumer`), `name_is_taken` 409 |
| Re-export stored weights | yes | `POST /models/{model_name}/export`, `GET /models/export/{task_id}`, `GET /models/exports` |
| Convert and verify | yes | Celery job `model_export` on queue `gpu_export` (`export/export_tasks.py` `export_model`, `export/export_worker.py` `build_model`, `check_source`); converter `export/weights/yolo.py` (`load_pt`, `load_onnx`, `load_yolov5`, `convert`, `verify`) with structure check against the architecture and a NumPy forward against PyTorch or ONNX Runtime at 1e-4 relative; a failed check writes `verification.passed=false` |
| Validate the result | partly | `src/services/models/native_export.py` `read_converted`: `verification.passed`, `task == 'detect'`, square `[3,S,S]` input, non-empty `class_names`; `export/weights/yolo_spec.py` `class_names` requires ids `0..n-1` |
| Place in the repository | yes | `native_export.install`: `config.pbtxt` from `src/domain/fused_detector_config.py` `render_fused_config` (input `images` UINT8 `[3,S,S]`, output `output0` FP32 `[300,6]`), `labels.txt`, manifest `model.json` written last, rollback on failure; a `models` row with `origin='uploaded'`, `project_id` NULL (`src/services/models/model_export_jobs.py` `start_export`) |
| Serve | yes, native executor | the frame engine serves any repository model from its own config (`engine/crates/frame_engine/src/repository/config.rs` `tensor_model`, lane `v8-tensor-dyn`); the family comes from the manifest's `architecture` (`engine/crates/frame_engine/src/models/families.rs` `Family::of_architecture`), the head from `yolors` `Template::builtin` (`engine/crates/yolors/src/arch/spec.rs`); `model.json` with `passed:false` is refused at load |
| Load, unload, delete, status | yes, admin | `src/routers/models_lifecycle.py` |
| Pick a detector for photos | yes, by name | the bound project's ingest profile: `IngestDetectorSpec.model` (`src/schemas/curation/ingest_profile.py`), `project_ingest_profiles` (`src/services/curation/ingest_detector.py`), activation checks the model is ready and fused (`src/services/config_store/ingest_profile_validation.py`); engine plan `DetectorSpec.model`, `more_detectors` (`src/domain/frame_engine_wire.py`, `engine/crates/frame_engine/src/wire/plan/detectors.rs`) |
| Pick a detector for video | yes, by name, but only from three sources | `VideoChoice.detector` (`src/domain/video_choice.py`); the offered list is `candidate_detectors()` in `src/services/curation/video_processing_facts.py`: the video default, `TritonModelConfig.YOLO_MODEL` and the ingest-profile detectors, capped at `MAX_VIDEO_DETECTORS = 8`; refusals `model_missing`, `detector_not_detect`, `unknown_class`; the engine reads `input_size` and `class_names` from the manifest (`engine/crates/frame_engine/src/video/models.rs` `object_detector`) |
| List detectors for screens | yes | `GET /curation/projects/{project}/config/vocabulary` builds `detectors` (`src/routers/curation/config_vocabulary.py` `_build_detectors`: repository index, promoted, shared) and `model_choices` (`src/services/curation/model_choices.py`) |
| Class identity | yes, by name | `labels.txt` (line index is the id) read by `src/utils/class_names.py` `get_class_names`; `model.json` `class_names`; `models.labels` |
| Screens | detector pickers exist; **no upload screen** | pickers: `frontend/src/lib/components/detector/{IngestDetectorList,IngestProfilePicker,ActiveIngestProfileCard}.svelte`, `frontend/src/lib/components/processing/DetectorPicker.svelte`; model client `frontend/src/lib/api_models.ts` (status, sharing, class mapping, unload; no upload) |

## 3. The gaps this plan closes

1. **One truth for which families run.** Python's `FAMILIES` (`src/domain/model_families.py`) lists `yolov9`,
   `yolov10` and `yolo12`, which have no `yolors` template: `Template::builtin` answers `UnknownArchitecture`. An
   upload of such a model converts and then fails to load. [E]
2. **The video offered list is too narrow.** An uploaded detector reaches video only after someone puts it in an
   ingest profile or the environment default. [E]
3. **No screen adds a detector.** The routes exist; the frontend has no upload, progress or delete. [E]
4. **Class names are checked for "non-empty, ids 0..n-1" only.** Duplicate names, empty strings or names that fold to
   the same text after `normalize_class_name` would make two classes one by name. [E]
5. **Executor on a TensorRT install.** The TensorRT sources cover the pinned defaults only (`export/trt/sources/yolo.py`,
   `DETECT_HEADS`); what a `tensorrt` install does with an uploaded detector is not tested. [U]
6. **Stale texts.** `engine/crates/yolors/src/lib.rs` says YOLO11 one-to-many heads are refused (they are built);
   plan 13's card VC10 still describes plate reading on video as unbuilt (`plates` is a `VideoStage` today). [E]

## 4. Design [P]

### 4.1 How a person adds a detector

1. An admin opens **Settings, Models, Add a detector** (new screen, lane PD3), picks a `.pt` or `.onnx` file, types
   a name (the server's rule `check_triton_name`, shown as the server words it), and keeps the batch size default.
2. The screen calls `POST /models/upload`, then follows `GET /models/export/{task_id}` until the job ends. Each stage
   (`validating`, `exporting`, `loading`) and each refusal is shown in the words the server sends.
3. A finished model appears in the model list with its family, task, input size and class names (from the manifest),
   with Load, Unload and Delete.
4. From then on it is offered wherever a box detector is chosen: the ingest profile editor (photos) and the video
   processing choice (videos). No other step.

### 4.2 How it is validated (fail closed)

At upload (before queueing), unchanged: size, suffix, structure, name. In the worker, unchanged: restricted load, the
numeric verification. Added:

- **Family served** (lane PD1): the converted manifest's architecture must have a `yolors` template. Families with no
  template are refused with the reason `family_not_served`, naming the family and the served list. The served list
  is one list, tested against the template files (4.5).
- **Class names** (lane PD1): non-empty, unique after `normalize_class_name`, no empty or whitespace-only name, at most
  the length the class registry accepts [U: the lane reads the registry's limit]. Refusal `class_names_invalid` with
  the offending names.
- **Task**: box detection only (`task == 'detect'`), as today. Pose, segmentation, oriented boxes and classification
  are refused with a plain reason (4.6).

### 4.3 How it is served

Unchanged: the dynamic repository serving and the native YOLO executor. Lane PD1 adds a test that pins the executor
rule for a non-shipped detector on a `tensorrt` install: the model runs on the native executor (there is no
TensorRT engine for it), it is never refused for lack of an engine, and the model status says which executor serves
it. If the code refuses it today, PD1 fixes the routing [U].

### 4.4 How it is selected as a stage

The stage stays `detect`; the **model** is the choice, as today.

- **One detector catalogue** (lane PD2): a new service `src/services/models/detector_catalogue.py` returns the box
  detectors a bound project may name: shipped detectors that are installed, uploaded detectors (deployment-wide),
  the project's own promoted models and the promoted models shared to it (`model_shares`), each ready, with a
  served manifest of task `detect`, with its class names and input size. A promoted model of another project that is
  not shared is never listed (fail closed). The vocabulary route (`_build_detectors`) and the video facts
  (`candidate_detectors`) both read it, so the screens and the server agree. The list is bounded
  (`MAX_OFFERED_DETECTORS = 64`, refusal of the listing never silently truncated: the cut is reported in the answer as
  `more_not_listed`) [P].
- **Video**: `candidate_detectors()` returns the catalogue, the default first. `MAX_VIDEO_DETECTORS = 8` keeps its
  meaning: a video *names* at most eight detectors; the offered list is longer.
- **Photos**: the ingest profile editor already offers what `config/vocabulary` lists; the activation check already
  requires a ready fused detector. [U: the lane checks that a library project can hold an ingest profile; if a library
  cannot, it stops and reports, because adding that is a new setting and goes to the owner.]
- **Classes**: a video's `classes` filter and a project's class registry match by name, never by index (4.5).

### 4.5 Class identity by name

- The served answer carries class ids; every reader maps an id to a name through that model's own `labels.txt`
  (`get_class_names`), never through another model's labels and never by index across models. Tests: two detectors
  whose `labels.txt` hold the same names in different orders give the same stored class names for the same boxes; a
  detector with a `plate` class at id 0 and another at id 3 both feed the `plate` class.
- **One family list**: `src/domain/model_families.py` keeps only families that have a `yolors` template, or marks the
  others as not servable if a reader needs them [U: the lane lists every reader of `FAMILIES` first; the default is
  removal]. Guard test `tests/domain/test_families_have_templates.py` reads `engine/crates/yolors/src/arch/templates/`
  and the `Template::builtin` arms and fails when a servable family has no template (red today for `yolov9`,
  `yolov10`, `yolo12`).

### 4.6 Limits (said plainly, in the docs and in the refusal words)

| Not supported in 0.8.0 | Why | What it would take |
|---|---|---|
| YOLOv6, YOLOv7, YOLOv9, YOLOv10, YOLO12, RT-DETR | their blocks (`RepNCSPELAN4`, `ADown`, `SPPELAN`, `SCDown`, `PSA`, `C2fCIB`, `A2C2f`, `v10Detect`) are not in `yolors` (`arch/live.rs` `UnknownModule`) | new `yolors` blocks and kernels: a later plan |
| Segmentation, oriented boxes, classification as a detector | the served contract is `output0 [300,6]`; `read_converted` requires `task == 'detect'`; the frame engine's YOLO builder refuses other tasks (`YoloError::Task`) | a served contract per task: later |
| Pose models uploaded by a person | pose runs on the native executor only and keeps its own stage (`pose`); uploads stay box detectors | later |
| Non-square input | the served config and the video engine take `[3,S,S]` only | later |
| An ONNX file with custom widths or depths | `load_onnx` accepts only an architecture whose tensors match exactly | upload the `.pt` instead (the `.pt` carries its own yaml) [U: the lane confirms a custom-scale `.pt` converts] |
| The original YOLOv5 as ONNX | a raw one-to-many head; only the `.pt` converts | upload the `.pt` |
| TensorRT engines for uploaded detectors | the TensorRT sources cover the pinned defaults | later; uploads run on the native executor |
| Training other families | the trainer accepts `yolo26` only (`docker/trainer/job_spec.py` `VALID_FAMILIES`) | issue #514 (owner question in plan 21) |

### 4.7 Plates in video, the owner's example

A person who has a YOLO licence-plate detector uploads it, then picks it as the video detector: plates are found as
tracked boxes of class `plate` on the video, and the existing stills and plate reading pass (`plates` stage, plan 15
PV4b) read them. The `plates` stage keeps its own pinned detector and reader pair (`PLATE_DETECTOR_MODEL`,
`PLATE_READER_MODEL` in `src/config/plate_text.py`), because the pair's floor (`PLATE_DETECTOR_FLOOR`) was measured
as a pair. Making that pair's detector a setting is owner question PD-Q1 (section 7).

### 4.8 Migrations, contracts, wire

- **Migrations: none.** The `models` table already has `origin='uploaded'`, `family`, `task`, `labels`.
- **Contracts:** the detector list gains `more_not_listed` and the two refusal reasons; `make contracts` in the same
  commit as each wire change; frontend types from `contracts/`.
- **Retired names:** none.

## 5. Lanes

Every lane: its own worktree `.claude/worktrees/<lane>` on branch `lane/<lane>` from `int/v080`; the main checkout's
`.venv` and `node_modules` (never installs); its own `CARGO_TARGET_DIR`; one commit per concern, hooks on, never
`--no-verify`; light checks only (unit and contract tests, lint, type checks, hooks on touched files). No database,
compose, GPU or full suite in a lane: those rows are listed as **pending wave run**. Each lane's first step: read this
plan's sections it names, check every name with `rg`, and stop on a mismatch.

**Corner-cut checklist** (answer each line in the hand-back): tests written after code that never went red; features
dropped silently; field names guessed; spec choices swapped without asking; option lists hardcoded in the frontend;
tests bent around a bug; the same fix in two lanes; `pkill` used; docs claimed as read but not read.

### PD0 `v8-pd-review`: independent review of this plan (Opus, effort high; before PD1 and PD2)

- **Reads:** this plan, the code it names, `docs/design/v080_rust/13_video_stage_choice_plan.md` (questions 3 and 9,
  card VC10), `docs/design/v080_rust/10_selectable_pipeline_plan.md`.
- **Output:** findings BLOCKING / SHOULD-FIX / NIT in the lane's report; the coordinator applies them to this file
  before PD1 starts. No code.

### PD1 `v8-pd-families`: one family list, class-name and family refusals, executor rule (Sonnet, effort high)

- **Files it owns:** `src/domain/model_families.py`; `export/weights/yolo_spec.py` (`family_of`, `class_names`);
  `export/export_worker.py` (`check_source`); `src/services/models/native_export.py` (`read_converted`);
  `engine/crates/yolors/src/lib.rs` (header text only); the executor-routing module of the frame engine that decides
  native or TensorRT for a model [U: found from `OP_FRAME_ENGINE_EXECUTOR_FAMILIES` in
  `engine/crates/frame_engine/src/models/config.rs`]; tests: new `tests/domain/test_families_have_templates.py`,
  `tests/domain/test_model_families.py`, the export worker and converter tests beside the touched modules, one Rust
  test beside the routing module.
- **Names (from the code):** `FamilySpec`, `FAMILIES`, `PROBE_ARCHITECTURES`, `head_kind_of`, `export_kwargs`,
  `is_original_yolov5`, `family_of`, `class_names`, `read_converted`, `normalize_class_name`, `Template::builtin`,
  `SpecError::UnknownArchitecture`.
- **Read first and cite in the report:** the Ultralytics export docs for the pinned version (`nms`, `end2end` and the
  ONNX metadata keys: https://docs.ultralytics.com/modes/export/), `engine/crates/yolors/README.md`.
- **Red first:** the families guard (red for `yolov9`, `yolov10`, `yolo12`); a converted manifest with duplicate
  folded names is refused `class_names_invalid`; an architecture with no template is refused `family_not_served`
  before the model is placed (nothing is written to the repository); a non-shipped detector on a `tensorrt` executor
  setting routes to the native executor (Rust unit test).
- **Light checks:** the touched pytest files, ruff, mypy; `cargo test -p frame_engine <the routing test>`, clippy on
  the touched crates through `scripts/dev/native_cargo.sh`; hooks on touched files.
- **Standards:** fail closed (refuse, never guess); no dead code (removed families leave no reader; `vulture` and the
  unused-code ratchets stay green); class identity by name.
- **Done when:** the four red tests are green; every reader of `FAMILIES` was listed in the report with what it needs;
  the yolors header says what is built.
- **Pending wave run:** a public YOLOv8n, YOLO11n and YOLOv5u `.pt` uploaded on the test stack, converted, loaded and
  answering `/detect`; a YOLOv10 upload refused with `family_not_served`.

### PD2 `v8-pd-catalogue`: one detector catalogue for photos and video (Sonnet, effort high)

- **Files it owns:** new `src/services/models/detector_catalogue.py`; `src/routers/curation/config_vocabulary.py`
  (`_build_detectors` reads the catalogue); `src/services/curation/video_processing_facts.py` (`candidate_detectors`,
  `gather`); the wire model of the detector list [U: found from `_build_detectors`' return type in
  `src/schemas/curation/`]; `contracts/` (regenerated); tests beside each module.
- **Names:** `candidate_detectors`, `gather`, `MAX_VIDEO_DETECTORS`, `VideoFacts`, `_build_detectors`,
  `_detects_classes`, `discover_promoted_models`, `ModelShare`, `head_of`, `get_class_names`, `checked_model_name`.
- **Read first and cite:** FastAPI dependencies page (https://fastapi.tiangolo.com/tutorial/dependencies/) for the
  route side; the repo rules in `CLAUDE.md` ("Fail closed", "Class identity is the name").
- **Red first:** an uploaded ready detector is offered for video and listed in the vocabulary (red today); a promoted
  model of another project, not shared, is not listed; a shared one is; a model of task pose is not listed as a box
  detector; 65 ready detectors list 64 with `more_not_listed: true`; the default stays first.
- **Light checks:** touched pytest files, ruff, mypy, `make contracts-check`, hooks on touched files.
- **Standards:** thin route over the service; SQL only in `src/db/repos` (the catalogue calls repos, never SQL);
  bounded list; one source for two readers (no duplicate list).
- **Done when:** the tests are green; the vocabulary and the video facts return the same set for the same project.
- **Pending wave run:** a video analysed with an uploaded detector on a public clip, classes filtered by name.

### PD3 `v8-pd-ui`: Add a detector (Sonnet, effort medium; after PD1 and PD2 merge)

- **Files it owns:** a new models settings page [U: the lane places it beside the admin settings entries in
  `frontend/src/lib/settings/hubNav.ts` (`ADMIN_ITEMS`, `hubCurrent`) and a route under `frontend/src/routes/admin/`];
  `frontend/src/lib/api_models.ts` (upload, export status, delete, load calls); its components and tests; e2e stubbed
  tests under `frontend/e2e/stubbed/`. It does not touch `hubNav.ts` lines that lane `v8-share-screens` adds (plan 23,
  card F12): if both need `hubNav.ts`, PD3 merges after F12 and adds its row then.
- **Names:** routes `POST /models/upload`, `GET /models/export/{task_id}`, `GET /models/exports`,
  `GET /models/`, `POST /models/{model_name}/load`, `POST /models/{model_name}/unload`, `DELETE /models/{model_name}`;
  types from `contracts/` (no hand-written wire types).
- **Read first and cite:** Svelte 5 runes docs (https://svelte.dev/docs/svelte/what-are-runes), SvelteKit form and
  file upload docs, the repo's `docs/design/engineering_standards.md` frontend rules (served words, Lucide icons, no
  emoji, `$lib` aliases).
- **Red first (vitest and stubbed e2e):** the form sends the file and name; a 409 name-taken shows the server's
  sentence; the progress follows the stages; a failed job shows its reason; the new model appears in the list with its
  class names; delete asks to confirm; no option list or refusal sentence is written in the frontend.
- **Light checks:** `npm run check`, `npm run lint`, vitest on touched files, the stubbed e2e files it adds (stubbed
  runs need no stack), hooks on touched files.
- **Done when:** tests green; screenshots at desktop and 430 px viewed by the lane (stubbed), reported.
- **Pending wave run:** the live browser row on the test stack (upload a public YOLO11n, pick it for a video).

### PD4 `v8-pd-docs`: docs (Sonnet, effort medium; after PD1 to PD3 merge)

- **Files it owns:** a new user guide page `docs-site/docs/guides/your-own-detector.mdx` and its sidebar entry; the
  developer page that describes model serving [U: found by `rg -l tensor_model docs-site/docs`]; `export/README.md`
  (the family list and limits); plan 13 card VC10 text (marked done, pointing here); README's model section if it lists
  families.
- **Checks:** `scripts/docs/check_docs_vs_code.py` on each page; naming-leak scan; every sentence names code that
  exists.
- **Done when:** the limits table of 4.6 is in the user guide in plain words.

## 6. Tests owed to the round (coordinator)

| Row | What | Where |
|---|---|---|
| PD-W1 | upload public YOLOv8n, YOLO11n, YOLOv5u (`.pt`) and one YOLO26n (`.onnx` with metadata); each converts, verifies, loads, answers `/detect` with boxes and named classes | test stack, GPU per the round's GPU plan |
| PD-W2 | a YOLOv10 upload refused `family_not_served`; a duplicate-name checkpoint refused `class_names_invalid` | same |
| PD-W3 | a video analysed with an uploaded detector; tracks carry the uploaded model's class names; a `classes` filter by name | public clip |
| PD-W4 | a project ingest profile naming an uploaded detector; ingest proposes its classes by name | public photos |
| PD-W5 | the pending `v8-tensor-dyn` row: a promoted YOLO26 served on a card | test stack |
| PD-W6 | browser row: Add a detector, desktop and 430 px | live stack |

## 7. Owner question of this plan

**PD-Q1. Let a person replace the plate stage's detector?** Options: (a) no: the `plates` stage keeps its pinned
detector and reader pair; a person's own plate detector runs as an ordinary detector (4.7); (b) a deployment setting
naming an installed detector with a `plate` class, validated at start. *Recommended: (a) for 0.8.0*, because the
pair's floor was measured on the pinned pair; (b) needs its own measured floor per detector.
