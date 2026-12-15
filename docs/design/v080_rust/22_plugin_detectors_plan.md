# Plan 22: your own YOLO detector as a pipeline stage (plug-in detectors, YOLO family only)

Status: **plan only; nothing here is built.** Written 14 Dec 2026 on `int/v080` at `7df2d2306e` for the last round
of 0.8.0 (master plan: [21_release_finish_plan.md](21_release_finish_plan.md)). Revised the same day after an
independent review (executor rule kept fail-closed, a generated family list, the vocabulary leak named, file sets
completed), and again from the owner's answer to plan 21's OQ12 (a detector a person brings is used in the library
**and** in projects; the privacy stage stays fixed), and a third time by a second review against the code at
`978724f467` (the served list is a constant on each side pinned to one committed file, not a file read at run time;
live tests in the round; the export worker's tier named). Lane PD0 reviews the revised text before PD1 starts. Paths are relative to the repository root; find code by symbol, line numbers drift.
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
   `DETECT_HEADS`), so an uploaded detector has no engine. The executor is chosen per **family** and every `yolo*`
   architecture is the one family `Yolo` (`engine/crates/frame_engine/src/models/families.rs`), whose measured verdict
   is TensorRT. By design (`engine/crates/frame_engine/src/models/executor.rs`, module doc): `tensorrt` refuses the load,
   naming the cause, when there is no current engine ("never a quiet switch"); `auto` runs the `rust` executor instead,
   loudly (log, load reason, gauge `op_frame_engine_model_executor{model, executor, reason}`). Neither behaviour is
   pinned by a test for an uploaded detector, and no screen shows the refusal. [E]
7. **The detector list leaks across projects.** `_build_detectors` (`src/routers/curation/config_vocabulary.py`) lists
   every model of the repository index with no filter, so another project's promoted, unshared model and non-detector
   models appear in a project's vocabulary [E: no filter in the loop over `get_repository_index()`; the lane confirms
   with a test]. This is fail-open today.
6. **Stale texts.** `engine/crates/yolors/src/lib.rs` says YOLO11 one-to-many heads are refused (they are built);
   plan 13's card VC10 still describes plate reading on video as unbuilt (`plates` is a `VideoStage` today). [E]

## 4. Design [P]

### 4.1 How a person adds a detector

0. The install runs the export worker (`model-export-worker`, compose profiles `export` and `training`); without it
   `POST /models/upload` answers 503 and the screen shows that sentence and which installer tier turns the worker on.
   Today only the `trainer` tier starts it: the installer maps `trainer` to the compose profile `training` and no
   tier to `export` (`setup-openprocessor.sh`, the profiles loop; `TIER_LIST` has no export tier) [E]. So a
   library-only install (`core,cropwright,render`) cannot add a detector today, which the owner's OQ12 asks for. The
   fix is an owner item of plan 21 (recommended: every install with the `core` tier also gets the profile `export`);
   on his yes, lane LD1 of plan 24 makes the change (its item 4) and the screen needs no tier sentence.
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

- **Family served** (lane PD1): the converted manifest's architecture must be in the served list
  (`SERVED_ARCHITECTURES` in `src/domain/model_families.py`, pinned to the committed
  `contracts/json/yolo_architectures.json`, which the `yolors` list is pinned to as well, 4.5). Families not in it
  are refused with the reason `family_not_served`, naming the family and the served list, before anything is placed
  in the repository.
- **Class names** (lane PD1): non-empty, unique after `normalize_class_name`, no empty or whitespace-only name, at most
  the length the class registry accepts (no length limit was found in `src/domain/class_registry.py` or
  `src/schemas/curation/classes.py` [E]; the lane confirms with `rg` and adds no length rule if there is none).
  Refusal `class_names_invalid` with the offending names.
- **Task**: box detection only (`task == 'detect'`), as today. Pose, segmentation, oriented boxes and classification
  are refused with a plain reason (4.6).

### 4.3 How it is served

Unchanged: the dynamic repository serving and the executor rule of `executor.rs`, which stays fail-closed. Lane PD1
pins it for an uploaded detector with two tests: (a) under `auto` (the default) the upload loads on the `rust`
executor, loudly (log, load reason, `op_frame_engine_model_executor{model, executor, reason}`); (b) under an explicit
`tensorrt` for the `yolo` family the load is refused with the served cause. The Add-a-detector screen (PD3) shows that
cause. A per-model executor override (so an upload could run `rust` while the shipped detectors run `tensorrt`) is a
new setting and out of this plan (4.6).

### 4.4 How it is selected as a stage

The stage stays `detect`; the **model** is the choice, as today.

- **One detector catalogue** (lane PD2): a new service `src/services/models/detector_catalogue.py` returns the box
  detectors a bound project may name: shipped detectors that are installed, uploaded detectors (deployment-wide),
  the project's own promoted models and the promoted models shared to it (`model_shares`), each ready, with a
  served manifest of task `detect`, with its class names and input size. A promoted model of another project that is
  not shared is never listed (fail closed). The vocabulary route (`_build_detectors`) and the video facts
  (`candidate_detectors`) both read it, so the screens and the server agree. This also closes the leak of gap 7: the
  vocabulary stops listing other projects' unshared models and non-detectors (a behaviour change for
  `include_other_projects`, which then means "shared to this project", said in the lane's CHANGELOG sentence). The
  list is bounded: a listing longer than `MAX_OFFERED_DETECTORS = 64` is cut and says so with `more_not_listed` [P].
- **Video**: `candidate_detectors()` returns the catalogue, the default first. `MAX_VIDEO_DETECTORS = 8` keeps its
  meaning: a video *names* at most eight detectors; the offered list is longer.
- **Photos, in a project and in the library** (owner, 14 Dec 2026, OQ12: "users can bring any compatible detector,
  upload it, it converts, and they detect with it in the library and in projects"): the ingest profile editor already
  offers what `config/vocabulary` lists; the activation check already requires a ready fused detector. A library holds
  an ingest profile like any project [E, `430cd60681`]: the settings pages `/settings/ingest-policy` and
  `/settings/ingest-profiles` are open to a library (`frontend/src/lib/projects/projectPanels.ts` `pageRedirect`
  refuses only `/settings/scores` for a library; `sectionsFor` in `frontend/src/lib/settings/settingsNav.ts`), and the
  library's ingest paths (direct upload finish, folder sources, reprocess) build their service through
  `src/services/curation/ingest_service_factory.py`, which reads `refreshed_ingest_profiles()`. The results show in
  the library by class **name**: the photo info panel's objects (`PhotoDetail.objects`, `ObjectCount.class_name`,
  `src/services/library/photo_detail.py`), "Show objects" into the library's own workspace
  (`frontend/src/lib/components/library/viewer/ShowObjectsLink.svelte`), the search class filter
  (`LibraryFilterSpec.class_name`, `src/domain/library_filter.py`; names from the class registry through
  `class_family_names`), and video moments (`object_names` in `src/services/library/video/moments.py`). No new setting
  is needed; PD2 proves the library case with tests and PD-W7 proves it live.
- **Classes**: a video's `classes` filter and a project's class registry match by name, never by index (4.5).

### 4.5 Class identity by name

- The served answer carries class ids; every reader maps an id to a name through that model's own `labels.txt`
  (`get_class_names`), never through another model's labels and never by index across models. Tests: two detectors
  whose `labels.txt` hold the same names in different orders give the same stored class names for the same boxes; a
  detector with a `plate` class at id 0 and another at id 3 both feed the `plate` class.
- **One family list, pinned on both sides**: `Template::builtin` (`engine/crates/yolors/src/arch/spec.rs`) is a
  `match` on names (`yolo26`, `yolo11`, `yolov8`, `yolov8-p6`, `yolov5u`, `yolov5u-p6`, `yolov5`, `yolov5-p6`,
  `yolov5-v5` [E]), which a test cannot list. PD1 adds `pub const ARCHITECTURES: &[&str]` beside it and a `yolors`
  test (`engine/crates/yolors/tests/served_architectures.rs`) that (a) every listed name builds a detect template,
  (b) a name not listed answers `SpecError::UnknownArchitecture`, and (c) the list equals the committed
  `contracts/json/yolo_architectures.json` (architecture, family name, task list), failing on a difference, like
  `tests/codegen/test_precision_accuracy_contract.py` does for its file. Python never reads Rust source and **never
  reads the JSON at run time** (the `contracts/` folder is not in the API or export images [E]): the Python side
  holds the same list as `SERVED_ARCHITECTURES` in `src/domain/model_families.py`, and the offline guard
  `tests/domain/test_families_served.py` fails when it differs from the JSON, and when a `FamilySpec` with
  `pt_supported=True` used by the upload path is not in it (red today for `yolov9`, `yolov10`, `yolo12`). The names
  differ between the sides and the file maps them: Python `yolov5_original` is Rust `yolov5` and `yolov5-v5`; the
  P6 forms (`yolov5u-p6`, `yolov8-p6`, `yolov5-p6`) have no `FamilySpec`.

### 4.6 Limits (said plainly, in the docs and in the refusal words)

| Not supported in 0.8.0 | Why | What it would take |
|---|---|---|
| YOLOv6, YOLOv7, YOLOv9, YOLOv10, YOLO12, RT-DETR | their blocks (`RepNCSPELAN4`, `ADown`, `SPPELAN`, `SCDown`, `PSA`, `C2fCIB`, `A2C2f`, `v10Detect`) are not in `yolors` (`arch/live.rs` `UnknownModule`) | new `yolors` blocks and kernels: a later plan |
| Segmentation, oriented boxes, classification as a detector | the served contract is `output0 [300,6]`; `read_converted` requires `task == 'detect'`; the frame engine's YOLO builder refuses other tasks (`YoloError::Task`) | a served contract per task: later |
| Pose models uploaded by a person | pose runs on the native executor only and keeps its own stage (`pose`); uploads stay box detectors | later |
| Non-square input | the served config and the video engine take `[3,S,S]` only | later |
| An ONNX file with custom widths or depths | `load_onnx` accepts only an architecture whose tensors match exactly | upload the `.pt` instead (the `.pt` carries its own yaml) [U: the lane confirms a custom-scale `.pt` converts] |
| The original YOLOv5 as ONNX | a raw one-to-many head; only the `.pt` converts | upload the `.pt` |
| TensorRT engines for uploaded detectors | the TensorRT sources cover the pinned defaults | later; under `auto` uploads run on the native executor |
| An uploaded detector under an explicit `tensorrt` setting for the `yolo` family | the executor is chosen per family and `tensorrt` refuses a model without an engine (fail closed) | a per-model executor override: later |
| Training other families | the trainer accepts `yolo26` only (`docker/trainer/job_spec.py` `VALID_FAMILIES`) | issue #514 (owner question in plan 21) |

### 4.7 Plates in video, the owner's example

A person who has a YOLO licence-plate detector uploads it, then picks it as the video detector (in a project or in
the library's "Analyse with"): plates are found as
tracked boxes of class `plate` on the video, and the existing stills and plate reading pass (`plates` stage, plan 15
PV4b) read them. The `plates` stage keeps its own pinned detector and reader pair (`PLATE_DETECTOR_MODEL`,
`PLATE_READER_MODEL` in `src/config/plate_text.py`), because the pair's floor (`PLATE_DETECTOR_FLOOR`, `src/config/library_plates.py`) was measured
as a pair. The owner decided (14 Dec 2026, OQ12) that the privacy stage stays fixed (PD-Q1, section 7).

### 4.8 Migrations, contracts, wire

- **Migrations: none.** The `models` table already has `origin='uploaded'`, `family`, `task`, `labels`.
- **Contracts:** the detector list gains `more_not_listed` and the two refusal reasons; `make contracts` in the same
  commit as each wire change; frontend types from `contracts/`.
- **Retired names:** none.

## 5. Lanes

Every lane: its own worktree `.claude/worktrees/<lane>` on branch `lane/<lane>` from `int/v080`; the main checkout's
`.venv` and `node_modules` (never installs); its own `CARGO_TARGET_DIR`; one commit per concern, hooks on, never
`--no-verify`; light checks only (unit and contract tests, lint, type checks), ending with `scripts/dev/lane_check.sh`
green; the brief points at `docs/development/code_standards.md` (both added by lane `v8-standards`; plan 23 section 2). No database,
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

### PD1 `v8-pd-families`: one served family list, class-name and family refusals, the executor rule pinned (Sonnet, effort high; wave 1, after PD0; 4 h, small Rust test in the third build slot)

- **Files it owns:** new `engine/crates/yolors/tests/served_architectures.rs` and the committed
  `contracts/json/yolo_architectures.json`; `engine/crates/yolors/src/arch/spec.rs` (the `ARCHITECTURES` constant
  only, 4.5); `engine/crates/yolors/src/lib.rs` (header text only); `src/domain/model_families.py`
  (`SERVED_ARCHITECTURES` and the families); `export/weights/yolo_spec.py` (`family_of`, `class_names`); `export/export_worker.py`
  (`check_source`); `src/services/models/native_export.py` (`read_converted`); the wire refusal reasons and
  `contracts/` (regenerated); one Rust test beside `engine/crates/frame_engine/src/models/executor.rs` (test only, no
  change to the rule); tests: new `tests/domain/test_families_served.py`, `tests/domain/test_model_families.py`, the
  export worker and converter tests beside the touched modules (`tests/export/test_yolo_converter.py`,
  `tests/export/test_native_export_job.py`, `tests/models/`), and two live cases added to
  `tests/live/test_live_models_promote.py` (it already uploads a tiny checkpoint through the worker [E]): a tiny
  checkpoint with two class names that fold to one is refused `class_names_invalid` and nothing is placed in the
  repository. **Readers of `FAMILIES` and `PROBE_ARCHITECTURES` it
  must check before removing a family** (owned only if a removal needs them changed): `src/routers/curation/probe.py`,
  `src/services/curation/probe_job.py`, `src/services/curation/probe_models.py`, `src/clients/model_adapters.py`,
  `scripts/curation/run_probe.py`, `src/services/training/yolo_labels.py`, `export/fused_onnx.py`,
  `export/video_models.py`, `tests/test_no_model_name_literals.py`. Default: the upload path checks the served file;
  a family is removed from `FAMILIES` only when no reader other than the upload path needs it.
- **Names (from the code):** `FamilySpec`, `FAMILIES`, `PROBE_ARCHITECTURES`, `head_kind_of`, `export_kwargs`,
  `is_original_yolov5`, `family_of`, `class_names`, `read_converted`, `normalize_class_name`, `Template::builtin`,
  `SpecError::UnknownArchitecture`, `Family::of_architecture`, `VERDICTS`, `op_frame_engine_model_executor`.
- **Read first and cite:** the Ultralytics export docs for the pinned version (https://docs.ultralytics.com/modes/export/),
  `engine/crates/yolors/README.md`, the module doc of `executor.rs`.
- **Red first:** `test_families_served.py` (red for `yolov9`, `yolov10`, `yolo12` in the upload path); the Rust golden
  test fails when a planted architecture is added to the JSON; a converted manifest with duplicate folded names is
  refused `class_names_invalid`; an architecture not served is refused `family_not_served` before anything is written
  to the repository; the executor tests: `auto` with no engine loads the upload on `rust` and reports the reason;
  `yolo=tensorrt` with no engine refuses the load naming the cause (both are expected to pass on today's rule: the lane
  proves each by a planted mutation of the rule, seen failing, then reverted, and quotes it).
- **Light checks:** the touched pytest files, ruff, mypy, `make contracts-check`; `cargo test -p yolors --test
  served_architectures`, `cargo test -p frame_engine <the executor test>`, clippy on the touched crates through
  `scripts/dev/native_cargo.sh`; hooks on touched files.
- **Standards:** fail closed (refuse, never guess; the executor rule unchanged); no dead code; class identity by name;
  one generated list, no Rust source parsed from Python.
- **Done when:** the tests are green; every reader of `FAMILIES` is listed in the report with what it needs.
- **Pending wave run:** its Python tests in `py-offline` and `py-export` by their markers, the two Rust tests in
  `rust-host`, the live cases in `py-live` (round R); PD-W1 and PD-W2 as short C2 rows.

### PD2 `v8-pd-catalogue`: one detector catalogue for photos and video, and the leak closed (Sonnet, effort high; wave 1, after PD0; 4 h)

- **Files it owns:** new `src/services/models/detector_catalogue.py`; `src/routers/curation/config_vocabulary.py`
  (`_build_detectors` reads the catalogue); `src/services/curation/video_processing_facts.py` (`candidate_detectors`,
  `gather`); the wire models of the two lists (`DetectorEntry` and `ConfigVocabularyResponse` in
  `src/routers/curation/config_vocabulary.py` itself; `DetectorOption` and the video facts in
  `src/schemas/curation/processing.py` [E]), each gaining `more_not_listed`; `contracts/` (regenerated); tests beside
  each module; new `tests/live/test_live_detector_catalogue.py` with its line in `tests/live/_classes.py`. No
  frontend file: the hand-written `ConfigVocabulary` type (`frontend/src/lib/types_profiles.ts`) is pinned only on
  its `reprocess` block, so a new served field breaks no pin; PD3 adds the field to the type and shows it.
- **Names:** `candidate_detectors`, `gather`, `MAX_VIDEO_DETECTORS`, `VideoFacts`, `_build_detectors`,
  `include_other_projects`, `_detects_classes`, `discover_promoted_models`, `discover_foreign_shared_models`,
  `ModelShare`, `head_of`, `get_class_names`, `checked_model_name`.
- **Read first and cite:** FastAPI dependencies page (https://fastapi.tiangolo.com/tutorial/dependencies/); the repo
  rules "Fail closed" and "Class identity is the name" in `CLAUDE.md`.
- **Red first:** **security:** another project's unshared promoted model is not in this project's vocabulary or video
  facts (red today: the vocabulary lists every repository model); a shared one is; a non-detector (pose, OCR, encoder)
  is not listed as a box detector; an uploaded ready detector is offered for video (red today); 65 ready detectors list
  64 with `more_not_listed: true`; the default stays first; **library (OQ12):** for a bound project of kind
  `library` the catalogue, the vocabulary and the video facts offer the same uploaded detector as for a workspace, and
  an ingest profile naming it activates in a library; **class identity (4.5):** two detectors whose `labels.txt`
  hold the same names in different orders give the same class names for the same box ids mapped through their own
  labels, and a `plate` class at id 0 in one and id 3 in another both map to `plate`.
- **Light checks:** touched pytest files, ruff, mypy, `make contracts-check`, hooks on touched files.
- **Standards:** thin route over the service; SQL only in `src/db/repos`; bounded list; one source for two readers.
- **Done when:** the tests are green; the vocabulary and the video facts return the same set for the same project.
- **Pending wave run:** its offline tests in `py-offline`; `tests/live/test_live_detector_catalogue.py` in `py-live`
  (round R): a tiny uploaded detector is offered by `config/vocabulary` and by the video facts for a workspace and
  for a library, an ingest profile naming it activates in both, and a second project's unshared promoted model is
  not offered; PD-W3, PD-W4 and PD-W7 as short C2 rows.

### PD3 `v8-pd-ui`: Add a detector (Sonnet, effort medium; wave 2, after PD1, PD2 and F12 merge; 4 to 5 h)

- **Files it owns:** a new admin models page: a row in `ADMIN_ITEMS` and a `hubCurrent` branch of
  `frontend/src/lib/settings/hubNav.ts` and a route under `frontend/src/routes/admin/` (F12 merged its rows before);
  `frontend/src/lib/api_models.ts` (upload, export status, load, unload, delete calls); after a model is ready the
  page links to the place it is used ("use it in a project or in your library": the ingest-policy settings of the
  bound project, and the video "Analyse with" choice), served words only;
  `frontend/src/lib/types_models.ts` (the upload and export types `ExportTaskResponse`, `ExportTaskStatus`,
  `ModelListResponse`, `ModelLoadResponse`, `ModelDeleteResponse`, hand-written and **pinned** to
  `contracts/openapi/core.json` by new cases in the existing `frontend/src/lib/contract/modelsContract.test.ts`, which
  pins the sharing types to `curation.json` today [E]); `more_not_listed` in `ConfigVocabulary`
  (`frontend/src/lib/types_profiles.ts`) and in the video facts type, shown as the server's sentence by the two
  pickers (`frontend/src/lib/components/detector/IngestDetectorList.svelte`,
  `frontend/src/lib/components/processing/DetectorPicker.svelte`); its components and tests; stubbed e2e tests under
  `frontend/e2e/stubbed/` and their visual references under `frontend/e2e/stubbed/visual/__snapshots__/`.
- **Names:** routes `POST /models/upload`, `GET /models/export/{task_id}`, `GET /models/exports`, `GET /models/`,
  `POST /models/{model_name}/load`, `POST /models/{model_name}/unload`, `DELETE /models/{model_name}`.
- **Read first and cite:** Svelte 5 runes docs (https://svelte.dev/docs/svelte/what-are-runes), the SvelteKit routing
  docs, `docs/design/engineering_standards.md` (served words, Lucide icons, no emoji, `$lib` aliases).
- **Red first (vitest and stubbed e2e):** the form sends the file and name; a 409 name-taken shows the server's sentence;
  a 503 without the export worker shows the server's sentence and the tier that turns it on; the progress follows the
  stages; a failed job shows its reason; a load refused under `tensorrt` shows the served cause; the new model appears
  with its class names; delete asks to confirm; the contract test fails when a pinned field is renamed.
- **Light checks:** `npm run check`, `npm run lint`, vitest on touched files, the stubbed e2e files it adds, hooks on
  touched files.
- **Done when:** tests green; stubbed screenshots at desktop and 430 px viewed by the lane and reported.
- **Export worker on a library-only install:** resolved in 4.1 step 0: only the `trainer` tier starts the worker
  today, and the change is the owner's item, made by lane LD1 on his yes. PD3 does not stop on it: the page shows
  the server's 503 sentence either way; if LD1's item 4 did not merge, the sentence names the `trainer` tier.
- **Pending wave run:** its vitest in `fe-unit` and its stubbed e2e in `fe-e2e` (round R); PD-W6 in C6.

### PD4 `v8-pd-docs`: docs (Sonnet, effort medium; wave 3, after PD3, F19a, F19b and A1-1 merge, because they edit `core.mdx` before it; 2 to 3 h)

- **Files it owns:** new `docs-site/docs/guides/your-own-detector.mdx` and its entry in `docs-site/sidebars.ts`;
  `docs-site/docs/getting-started/model-export.mdx`; `docs-site/docs/developer-guide/inference-path.mdx`;
  `docs-site/docs/api-reference/core.mdx` (the upload section only); `export/README.md` (family list and limits);
  plan 13 card VC10's text (marked done, pointing here). `README.md` is lane Q8's: PD4 hands its sentence over.
- **Checks:** `scripts/docs/check_docs_vs_code.py --only` each page; the naming-leak scan.
- **Done when:** the limits table of 4.6 and the executor rule of 4.3 are in the user guide in plain words, and the
  guide walks both uses: a project's ingest profile and the library's (Settings, Ingest policy), plus video.

## 6. Tests owed to the round (coordinator)

The automated proof is in round R: PD1's and PD2's live tests in tier `py-live` (upload, convert, refuse, offer in a
workspace and in a library, activate an ingest profile, the cross-project leak closed). The rows below are short
checks on real public checkpoints after R (minutes each, one card, a handful of photos or one short clip; owner, 14
Dec 2026: short proofs, no long runs); PD-W6 and the browser part of PD-W7 are C6 browser rows.

| Row | What | Where |
|---|---|---|
| PD-W1 | upload public YOLOv8n, YOLO11n, YOLOv5u (`.pt`) and one YOLO26n (`.onnx` with metadata); each converts, verifies, loads, answers `/detect` with boxes and named classes | test stack, GPU per the round's GPU plan |
| PD-W2 | a YOLOv10 upload refused `family_not_served`; a duplicate-name checkpoint refused `class_names_invalid` | same |
| PD-W3 | a video analysed with an uploaded detector; tracks carry the uploaded model's class names; a `classes` filter by name | public clip |
| PD-W4 | a project ingest profile naming an uploaded detector; ingest proposes its classes by name | public photos |
| PD-W7 | the library end to end (OQ12): upload a public YOLOv8n, activate a library ingest profile naming it, ingest public COCO photos into the library; the info panel lists its classes, the search class filter finds the photos by a class name, "Show objects" opens them, a library video analysed with it carries its class names; browser rows at desktop and 430 px | test stack, live |
| PD-W5 | the pending `v8-tensor-dyn` row: a promoted YOLO26 served on a card; an upload under `auto` serves on `rust`, under `yolo=tensorrt` its load is refused with the cause | test stack |
| PD-W6 | browser row: Add a detector, desktop and 430 px | live stack |

## 7. Owner question of this plan

**PD-Q1. Let a person replace the plate stage's detector?** **Answered 14 Dec 2026 (plan 21, OQ12): (a).** Options: (a) no: the `plates` stage keeps its pinned
detector and reader pair; a person's own plate detector runs as an ordinary detector (4.7); (b) a deployment setting
naming an installed detector with a `plate` class, validated at start. *Recommended: (a) for 0.8.0*, because the
pair's floor was measured on the pinned pair; (b) needs its own measured floor per detector.
