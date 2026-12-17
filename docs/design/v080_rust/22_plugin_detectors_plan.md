# Plan 22: your own YOLO detector as a pipeline stage (plug-in detectors, YOLO family only)

Status: **built and merged on `int/v080` (PD lanes: catalogue, video detector book, administrator page, guide). Open: none.** Written 14 Dec 2026 on `int/v080` at `7df2d2306e` for the last round
of 0.8.0 (master plan: [21_release_finish_plan.md](21_release_finish_plan.md)). Revised after two reviews and the
owner's answer to plan 21's OQ12 (a detector a person brings is used in the library **and** in projects; the privacy
stage stays fixed), then by lane PD0's independent review against the code at `9256ce8b25` (section 8 lists what it
changed: the families that really slip through, the video detector book, the served refusal codes, the ONNX external
data hole, the label-file rule, the catalogue's allowed set, card PD5), then on 15 Dec 2026 from the owner's answer
to PD-Q2 (a person adds a detector on **every** install, the smallest home installs included: gap 9, section 4.1,
PD1, row PD-W8). PD1, PD2 and PD5 start from this text. The repo layout lane (plan 26) merges before wave 1 and
replaces `pytorch_models/` with the model cache folder: where this plan names that folder, plan 26's path wins. Paths
are relative to the repository root; find code by symbol, line numbers drift.
Marks: **[E]** read in the code at `9256ce8b25`, **[P]** this plan's design, **[U]** unknown until a lane reads it.

## 1. The user's job, and what this plan adds

An existing detector finds the objects; the user labels them in their own classes, cluster by cluster, and trains a
model. Often the detector the user needs already exists: a YOLO model they trained elsewhere, a public YOLOv8 or
YOLO11 checkpoint, or a licence-plate detector they want to run on dashcam video. This plan lets a person add such a
model once and then pick it as the detector of a photo pipeline (a project's or the library's ingest profile) or a
video analysis, with its classes identified by **name**, on the engine and kernels that already exist. No new
kernels, no new model server.

Owner decision (14 Dec 2026): plug-in detectors are in 0.8.0, **YOLO family only** (YOLOv5, YOLOv8, YOLO11, YOLO26
and their P6 forms), running on the existing native YOLO executor (`yolors`) and the dynamic serving of repository
models.

## 2. What exists today [E]

Almost the whole chain exists. The gaps are the last mile.

| Step | Exists | Where (names from the code) |
|---|---|---|
| Upload a `.pt` or `.onnx` | yes, admin only | `POST /models/upload` (`src/routers/models_export.py` `upload_model`; access group `admin` in `src/routers/_access.py`); form fields `file`, `triton_name`, `max_batch` (1 to 128, default 32), `auto_load`; checks: suffix (`SOURCE_SUFFIXES`), 500 MB cap (`MAX_FILE_SIZE_BYTES`, checked **after** `await file.read()` holds the whole body in memory), `MIN_PT_BYTES`, `check_triton_name`, a `gpu_export` consumer must run (`require_export_consumer`, 503), 409 `feature_off` reason `footprint_off` on the home footprints `tiny` and `small` (`HOME_FOOTPRINTS`, `export_off_words`), `name_is_taken` 409 |
| Say whether upload is on | yes, served, unread | `GET /curation/system/capabilities` feature `model_upload` (`src/services/system_capabilities.py` `_model_upload`: off on a home footprint with the start command, else on); no frontend reads it |
| Re-export stored weights | yes | `POST /models/{model_name}/export`, `GET /models/export/{task_id}`, `GET /models/exports` |
| Convert and verify | yes | Celery job `model_export` on queue `gpu_export` (`export/export_tasks.py` `export_model`, `export/export_worker.py` `build_model`, `check_source`, `convert_source`); converter subprocess (`src/services/models/convert_run.py`, refusal lines marked `FAILED:`), `export/weights/yolo.py` (`load_pt`, `load_onnx`, `load_yolov5`, `convert`, `verify`); `.pt` through Ultralytics' `torch_safe_load(safe_only=True)` or, for an original YOLOv5, `yolov5_pt.load_checkpoint` (`torch.load(weights_only=True)` under `safe_globals`); `.onnx` through `yolo_onnx.load_onnx` (`load_external_data=False`), then `weight_tensors` (`numpy_helper.to_array`) and an ONNX Runtime reference run of the uploaded graph (`_ort_reference`, `onnx.load` with external data on); every module must have a reader in `yolo_spec._READERS`; a failed check writes `verification.passed=false` |
| Name the family | yes | `.pt`: `yolo_spec.family_of` from the yaml file name (regex `_FAMILY`, so any `yolo<N>`/`yolov<N>` name), P6 only for `P6_FAMILIES`; original YOLOv5: `yolov5`, `yolov5-v5`, `yolov5-p6` (`yolov5_pt`); `.onnx`: only the candidates of `yolo.py` `_FAMILIES` (`yolo26`, `yolo11`, `yolov8`, `yolov5u`, `yolov8-p6`, `yolov5u-p6`) |
| Validate the result | partly | `src/services/models/native_export.py` `read_converted`: `verification.passed`, `task == 'detect'`, square `[3,S,S]` input, non-empty `class_names`; `export/weights/yolo_spec.py` `class_names` and `yolo_onnx.class_names` require ids `0..n-1`; every refusal is code `model_refused` (`REFUSED`) |
| Place in the repository | yes | `native_export.install`: `config.pbtxt` from `src/domain/fused_detector_config.py` `render_fused_config` (input `images` UINT8 `[3,S,S]`, output `output0` FP32 `[300,6]`), `labels.txt` (`render_labels_file`), manifest `model.json` written last, rollback on failure; a `models` row with `origin='uploaded'`, `project_id` NULL, `family='yolo'`, labels set after the build (`model_export_jobs.start_export`, `model_uploads.add_model_version`, `export_tasks._set_labels`) |
| Report the job | yes, partly | `ExportTaskStatus` (`src/schemas/models.py`, built by `model_export_jobs.task_status`): `status`, `current_step`, `error` (the job's `error_message`), `class_names`, `triton_loaded`; the job's `error_code` is **not** served, and when the auto-load is refused the engine's message is only logged (`export_tasks._load`) |
| Serve | yes, native executor | the frame engine serves any repository model from its own config (`engine/crates/frame_engine/src/repository/config.rs` `tensor_model`); the family comes from the manifest's `architecture` (`engine/crates/frame_engine/src/models/families.rs` `Family::of_architecture`: every `yolo*` name is `Family::Yolo`), the network from `yolors` `Template::builtin` (`engine/crates/yolors/src/arch/spec.rs`, a `match` on nine names, anything else `SpecError::UnknownArchitecture`); `model.json` with `passed:false` is refused at load |
| Executor | yes, fail closed | `engine/crates/frame_engine/src/models/executor.rs` `resolve` (module doc, `VERDICTS`: `Yolo` is `TensorRt`); `models/trt/mod.rs` `find_engine` answers `EngineState::Missing` when the folder has no engine; `executor/sessions.rs` `place` calls both; the table of `resolve` is pinned by `every_row_of_the_table_of_section_4_4` and `a_fallback_carries_the_engines_refusal` (both for `Family::Yolo`) |
| Load, unload, delete, status | yes, admin | `src/routers/models_lifecycle.py`; `GET /models/` (`ModelListResponse`), `ModelLoadResponse.message` carries the engine's answer |
| Pick a detector for photos | yes, by name | the bound project's ingest profile: `IngestDetectorSpec.model` (`src/schemas/curation/ingest_profile.py`), `project_ingest_profiles` (`src/services/curation/ingest_detector.py`), activation checks the model is ready and serves the fused tensor (`src/services/config_store/ingest_profile_validation.py`); engine plan `DetectorSpec.model`, `more_detectors` (`src/domain/frame_engine_wire.py`, `engine/crates/frame_engine/src/wire/plan/detectors.rs`) |
| Classes of a photo detector | yes, by name | `model_class_name` (`src/config/ingest_profiles.py`, the model's own `labels.txt` through `get_class_names`), `registry_class_for` and `ensure_detector_classes` (`src/services/curation/detector_class_map.py`: the registry class of that **name**, created under the `detector` group when missing) |
| Pick a detector for video | yes, by name, but only from three sources | `VideoChoice.detector` (one model per video, `src/domain/video_choice.py`); the offered list is `candidate_detectors()` in `src/services/curation/video_processing_facts.py`: the video default, `TritonModelConfig.YOLO_MODEL` and the ingest-profile detectors, cut at the Python `MAX_VIDEO_DETECTORS = 8`; refusals `model_missing`, `detector_not_detect`, `unknown_class`; wire `DetectorOption` in `src/schemas/curation/processing.py` |
| Run a video detector | yes, with two defects | the frame engine's video service loads a named detector through `LoadModel` (`video/wiring.rs` `RepositoryDetectors`) and reads its facts once into `DetectorBook` (`engine/crates/frame_engine/src/video/analysers.rs`, Rust `MAX_VIDEO_DETECTORS = 8`): the book **never forgets** an entry, so (a) the ninth distinct detector named since the engine started is refused `too_many_detectors` until a restart, and (b) a new version of a model with other labels or input size keeps the first version's facts |
| List detectors for screens | yes, leaky | `GET /curation/projects/{project}/config/vocabulary` builds `detectors` in the router (`src/routers/curation/config_vocabulary.py` `_build_detectors`: every model of `get_repository_index()` with no filter, then the project's promotions, then, with `include_other_projects`, the promotions shared to it through `discover_foreign_shared_models` in `src/routers/curation/_models_class_mapping.py`) |
| Class identity | yes, by name | `labels.txt` (line index is the id; `_read_labels_file` strips each line and drops empty ones) read by `src/utils/class_names.py` `get_class_names`; `model.json` `class_names`; `models.labels`; `normalize_class_name` is the one name-equality rule |
| Screens | detector pickers exist; **no upload screen** | pickers: `frontend/src/lib/components/detector/{IngestDetectorList,IngestProfilePicker,ActiveIngestProfileCard}.svelte`, `frontend/src/lib/components/processing/DetectorPicker.svelte`; model client `frontend/src/lib/api_models.ts` (status, sharing, class mapping, unload; no upload) |

## 3. The gaps this plan closes

1. **Families the engine cannot serve get placed.** `family_of` names a family from any `yolo<N>` yaml file name and
   the converter accepts any network whose modules it can read. YOLOv3 (`yolov3.yaml`: `Conv`, `Bottleneck`,
   `Concat`, `nn.Upsample`, `Detect`) and YOLOv6 (`yolov6.yaml`: `Conv`, `nn.ConvTranspose2d`, `SPPF`, `Concat`,
   `Detect`) use only readable modules, so their checkpoints convert, verify, are placed and then fail to load
   (`UnknownArchitecture`). YOLOv9, YOLOv10 and YOLO12 are refused by the converter, but with a module message
   (`module class ...RepNCSPELAN4 is not supported`), not a plain one. Python's `FAMILIES`
   (`src/domain/model_families.py`) lists `yolov9`, `yolov10` and `yolo12` with `pt_supported=True`, but nothing
   reads `pt_supported` or `head_kind`: dead data that suggests support. [E]
2. **The video offered list is too narrow, and the engine's book breaks a wider one.** An uploaded detector reaches
   video only through an ingest profile or the environment default; and once more than eight detectors were ever
   used, or a model got a new version, the engine's `DetectorBook` refuses or serves stale labels. [E]
3. **No screen adds a detector**, and no screen reads the served `model_upload` capability. [E]
4. **Class names are checked for "non-empty, ids 0..n-1" only.** Two names that fold to one slug merge two classes;
   a name that folds to `''` maps to no registry class; a name with a line break, an empty name or edge whitespace
   shifts or breaks the `labels.txt` line-to-id mapping against `model.json`. [E]
5. **Executor on a TensorRT install.** No TensorRT engine is built for an upload (`export/trt/sources/yolo.py`,
   `DETECT_HEADS` cover the pinned defaults). Under `auto` the upload runs on `rust`, loudly; under `tensorrt` for the
   `yolo` family its load is refused with the cause. The rule is pinned for a bare `resolve` call, but not for the
   folder an upload leaves (`find_engine` answering `Missing`), and the refusal never reaches the person: the
   auto-load's message is only logged and no refusal code is served. [E]
6. **The detector list leaks across projects.** `_build_detectors` lists every repository model: another project's
   promoted unshared model and non-detectors (encoders, OCR, faces) appear in a project's vocabulary. Fail-open.
   `include_other_projects` already means "shared to this project" and is not the cause. [E]
7. **Untrusted file handling.** The upload route reads up to the request ceiling into memory before the 500 MB check;
   an uploaded ONNX whose initializers name external data makes `numpy_helper.to_array` read files relative to the
   converter's working folder, and `_ort_reference` loads external data next to the upload in `pytorch_models/`. [E]
8. **Stale texts.** `engine/crates/yolors/src/lib.rs` says YOLO11 one-to-many heads are refused (they are built);
   plan 13's card VC10 still describes plate reading on video as unbuilt (`plates` is a `VideoStage` today). [E]
9. **The smallest installs cannot add a detector.** The export worker starts only with the `trainer` tier
   (`setup-openprocessor.sh` maps `trainer` to the profile `training`; no tier maps to `export`), and on the home
   footprints `tiny` and `small` the upload route answers 409 `feature_off` (`_require_worker` in
   `src/routers/models_export.py`) while the capability `model_upload` says off for the footprint whether or not a
   worker runs (`_model_upload` in `src/services/system_capabilities.py`). [E] The owner decided on 15 Dec 2026
   that any compatible YOLO model can be added on every install.

## 4. Design [P]

### 4.1 How a person adds a detector

0. The install runs the export worker (`model-export-worker`, compose profiles `export` and `training`) on
   **every** install and every footprint (owner, 15 Dec 2026, PD-Q2): lane LD1 of plan 24 makes the installer
   change (its item 4: every install with the `core` tier gets the profile `export`, the home footprints `tiny`
   and `small` included), and lane PD1 removes the footprint refusal from the code: the route no longer answers
   409 `footprint_off`, and the capability `model_upload` is on for every footprint. A stopped worker answers 503
   with the server's sentence naming the start command, the same on every footprint; the screen shows it. The
   screen still reads the capability and shows its sentence if a later rule turns it off.
1. An admin opens **Settings, Models, Add a detector** (new page, lane PD3), picks a `.pt` or `.onnx` file, types a
   name (the server's rule `check_triton_name`, shown as the server words it), and keeps the batch size default.
2. The page calls `POST /models/upload`, then follows `GET /models/export/{task_id}` until the job ends. Each stage
   (`validating`, `exporting`, `loading`) and each refusal is shown in the words the server sends, with its served
   code (`error_code`, 4.2).
3. A finished model appears in the model list (`GET /models/`) with its class names, with Load, Unload and Delete. A
   refused auto-load (for example `tensorrt` with no engine) shows the served `load_message`.
4. From then on it is offered wherever a box detector is chosen: the ingest profile editor of a project or of the
   library (photos) and the video processing choice (videos). No other step.

### 4.2 How it is validated (fail closed)

Unchanged: suffix, structure (`check_pt_structure`), name, the restricted loads, the numeric verification. Added
(lane PD1):

- **Size before memory**: the route refuses from `file.size` (FastAPI `UploadFile.size`) before reading the body, so
  a file over the cap never lands in the API's memory; the existing `UploadTooLargeError` answer is kept.
- **No external data**: `yolo_onnx.load_onnx` refuses an ONNX any of whose initializers
  `onnx.external_data_helper.uses_external_data`, before any tensor is read (`model_refused`, naming the tensor);
  `_ort_reference` then loads with `load_external_data=False` like every other ONNX reader of the converters.
- **Family served**: the architecture must be in `SERVED_ARCHITECTURES` (`src/domain/model_families.py`, 4.5).
  Checked twice: early in the worker for a `.pt` (`check_source`, after the restricted load, by `family_of` of the
  loaded model, so YOLOv9/v10/12 get the plain refusal instead of a module message), and as the backstop in
  `read_converted` for every source before anything is placed. Refusal code `family_not_served`, words naming the
  family and the served list.
- **Class names**: in `read_converted`, refused when a name is empty, has leading or trailing whitespace, holds a
  character for which `str.isprintable()` is false (line breaks included: `labels.txt` is one name per line), folds
  to `''` under `normalize_class_name` (a name with no letter or digit a-z, 0-9; the docs say a non-Latin label must be
  renamed before upload), or folds to the same slug as another name. No length rule: the class registry has none
  [E: `rg` of `src/domain/class_registry.py`, `src/schemas/curation/classes.py`, `src/services/classes/registry.py`].
  Refusal code `class_names_invalid`, words listing the offending names.
- **Served codes**: `ExportTaskStatus` gains `error_code` (the job row's `error_code`) and `load_message` (the
  engine's answer when the auto-load was refused, kept in the job result by `export_tasks._load`); `make contracts`.
- **Task**: box detection only (`task == 'detect'`), as today. Pose, segmentation, oriented boxes and classification
  are refused with a plain reason (4.6).

### 4.3 How it is served

Unchanged: the dynamic repository serving and the executor rule of `executor.rs`, which stays fail-closed. Lane PD1
pins it for the folder an upload leaves with one Rust test beside `find_engine` (`models/trt/`): a version folder
written like `native_export.install` writes it (a `model.json` with `source.sha256` and `file.sha256`, no `trt/`
folder) gives `EngineState::Missing`; fed to `resolve` under `auto` it is `rust` with reason `engine_missing`, under
`tensorrt` an `ExecutorRefusal` naming the model, `yolo` and the cause. The bare `resolve` table is already pinned
(section 2) and is not tested twice. The served `load_message` (4.2) and `ModelLoadResponse.message` carry the
refusal to the page. A per-model executor override is a new setting and out of this plan (4.6).

### 4.4 How it is selected as a stage

The stage stays `detect`; the **model** is the choice, as today.

- **One detector catalogue** (lane PD2): a new service `src/services/models/detector_catalogue.py`,
  `detector_catalogue(include_shared: bool)`, returns the box detectors the bound project may name. Allowed set, fail
  closed: (a) deployment models: names of `models` rows with `project_id` NULL (`uploaded`, `builtin`) plus the
  names the deployment's settings use (`video_object_model()`, `TritonModelConfig.YOLO_MODEL`, the bound project's
  ingest-profile detectors) [U: the lane checks with `rg` whether shipped detectors also carry a `builtin` row;
  either way the settings names cover them]; (b) the bound project's live promotions (`discover_promoted_models`);
  (c) with `include_shared`, other projects' promotions shared to it (`model_registry.shared_with`, the call inside
  `discover_foreign_shared_models`). Each candidate must be in the repository index and have a served manifest of
  task `detect` (`head_of`, as `gather` does today); a repository model in none of (a) to (c) is never listed. Each
  entry carries name, source (`shipped`, `uploaded`, `promoted`, `shared`), owner project, ready, class names
  (`get_class_names`) and input size. The new query of (a) is one function in `src/db/repos/model_uploads.py` with
  its plan in `tests/db/test_models_site_plans.py`. The list is bounded: past `MAX_OFFERED_DETECTORS = 64` it is cut,
  the default first, and says so with `more_not_listed`.
- **Vocabulary** (`config/vocabulary`): `_build_detectors` becomes a thin mapping of the catalogue
  (`include_shared=include_other_projects`, unchanged meaning) onto `DetectorEntry`, still decorated by
  `listing_fields` in the router; the repository-index loop goes. This closes gap 6.
- **Video**: `candidate_detectors()` returns the catalogue's names (`include_shared=True`), the video default first.
  The Python `MAX_VIDEO_DETECTORS` and its cut are deleted (the catalogue bounds the offer); the module docstring and
  `tests/curation/test_video_processing_facts.py` follow. The engine keeps its own bound of eight detectors **held**
  at a time, made correct by lane PD5 (4.4.1).
- **Photos, in a project and in the library** (owner, 14 Dec 2026, OQ12): the ingest profile editor offers what
  `config/vocabulary` lists; activation requires a ready fused detector. A library holds an ingest profile like any
  project [E]: `/settings/ingest-policy` (which owns `/settings/ingest-profiles`) is in `sectionsFor`
  (`frontend/src/lib/settings/settingsNav.ts`) for a library and not in `WORKSPACE_ONLY_PAGES`
  (`frontend/src/lib/projects/projectPanels.ts`); the library's ingest paths build their service through
  `src/services/curation/ingest_service_factory.py`, which reads `refreshed_ingest_profiles()`; the detector's labels
  become registry classes by name through `ensure_detector_classes`. The results show in the library by class
  **name**: the photo info panel's objects (`PhotoDetail.objects`, `ObjectCount.class_name`,
  `src/services/library/photo_detail.py`), "Show objects" (`frontend/src/lib/components/library/viewer/ShowObjectsLink.svelte`),
  the search class filter (`LibraryFilterSpec.class_name`, `src/domain/library_filter.py`; resolved through
  `LibraryScope.class_family_names` in `src/db/queries/library_filter/objects.py`), and video moments (`object_names`
  in `src/services/library/video/moments.py`). No new setting; PD2 proves the library case with tests and PD-W7 live.
- **Classes**: a video's `classes` filter and a project's class registry match by name, never by index (4.5).

#### 4.4.1 The engine's video detector book (lane PD5)

`DetectorBook` (`engine/crates/frame_engine/src/video/analysers.rs`) keeps the eight-detector bound but counts the
detectors it **holds**, not every name it ever saw: when the book is full and a new name arrives, an entry whose model
is no longer ready (`Detectors::is_ready`, after the frame engine's idle unload) is dropped first; only when all eight
are ready is the new name refused `too_many_detectors` (the job's re-openable `video_tasks_rejected`, plan 13). An
entry remembers the version folder it was read from (`latest_version`); when the newest version differs, the facts
are read again, so a re-upload with other labels or input size is never served with the old ones. The default
detector is never dropped.

### 4.5 Class identity by name, and one family list

- The served answer carries class ids; every reader maps an id to a name through that model's own `labels.txt`
  (`get_class_names`, `model_class_name`), never through another model's labels and never by index across models.
  Tests (PD2): two detectors whose `labels.txt` hold the same names in different orders give the same registry class
  for the same boxes; a detector with a `plate` class at id 0 and another at id 3 both feed the `plate` class.
- **One family list, in the established contract pattern** (the one `retired_env` uses: Python constant, rendered
  JSON, Rust reading the JSON at compile time):
  - **Source**: `SERVED_ARCHITECTURES` in `src/domain/model_families.py` (stdlib only, as the module must stay):
    `yolo26`, `yolo11`, `yolov8`, `yolov8-p6`, `yolov5u`, `yolov5u-p6`, `yolov5`, `yolov5-p6`, `yolov5-v5`, the
    manifest `architecture` names, which the converters already write identically on both sides (no name map).
  - **Rendered**: new `scripts/codegen/yolo_architectures_contract.py` (modelled on
    `scripts/codegen/retired_env_contract.py`: `render()`, `--check`) writes `contracts/json/yolo_architectures.json`;
    registered in `scripts/codegen/generate_contracts.py`; its `--check` hook in `.pre-commit-config.yaml` beside the
    `retired_env` one, `files:` on the source, the JSON and the script. Python never reads the JSON at run time (the
    `contracts/` folder is not in the API or export images).
  - **Rust**: `Template::builtin`'s detect arms become a lookup in one `const TEMPLATES: [(&str, &str); 9]` table
    (name, template text) in `engine/crates/yolors/src/arch/spec.rs`, and `pub const ARCHITECTURES` is derived from
    it, so the list **is** the match (the classification arm stays as it is). New
    `engine/crates/yolors/tests/served_architectures.rs` reads the JSON with `include_str!` and asserts: the JSON
    equals `ARCHITECTURES`; every listed name builds a `Task::Detect` template; a planted name answers
    `SpecError::UnknownArchitecture`.
  - **Dead data removed**: `FamilySpec` loses `pt_supported` and `head_kind` (no reader [E]) and the `yolov9`,
    `yolov10`, `yolo12` entries, once the readers below are checked; `PROBE_ARCHITECTURES` and `probe_decoder` keep
    their behaviour (`tests/test_no_model_name_literals.py` pins them).

### 4.6 Limits (said plainly, in the docs and in the refusal words)

| Not supported in 0.8.0 | Why | What it would take |
|---|---|---|
| YOLOv3, YOLOv6 | their modules convert, but `yolors` has no template; refused `family_not_served` (gap 1) | a `yolors` template each: a later plan |
| YOLOv7, YOLOv9, YOLOv10, YOLO12, RT-DETR | their blocks (`RepNCSPELAN4`, `ADown`, `SPPELAN`, `SCDown`, `PSA`, `C2fCIB`, `A2C2f`, `v10Detect`) are neither in the converter (`yolo_spec._READERS`) nor in `yolors` (`arch/live.rs` `UnknownModule`); YOLOv7 is no Ultralytics checkpoint | new blocks and kernels: a later plan |
| Segmentation, oriented boxes, classification as a detector | the served contract is `output0 [300,6]`; `read_converted` requires `task == 'detect'`; the frame engine's YOLO builder refuses other tasks (`YoloError::Task`) | a served contract per task: later |
| Pose models uploaded by a person | pose runs on the native executor only and keeps its own stage (`pose`); uploads stay box detectors | later |
| Non-square input | the served config and the video engine take `[3,S,S]` only | later |
| Class names with no letter or digit a-z, 0-9 (for example only non-Latin script) | class identity is the registry slug (`normalize_class_name`); such a name maps to no class | rename the classes before upload |
| An ONNX file with custom widths or depths | `load_onnx` accepts only an architecture whose tensors match exactly | upload the `.pt` instead (the `.pt` carries its own yaml) [U: the lane confirms a custom-scale `.pt` converts] |
| An ONNX file with external data | refused (4.2) | export with the weights inside the file |
| The original YOLOv5 as ONNX | a raw one-to-many head; only the `.pt` converts | upload the `.pt` |
| TensorRT engines for uploaded detectors | the TensorRT sources cover the pinned defaults | later; under `auto` uploads run on the native executor |
| An uploaded detector under an explicit `tensorrt` setting for the `yolo` family | the executor is chosen per family and `tensorrt` refuses a model without an engine (fail closed) | a per-model executor override: later |
| Training other families | the trainer accepts `yolo26` only (`docker/trainer/job_spec.py` `VALID_FAMILIES`) | issue #514 (owner question in plan 21) |

### 4.7 Plates in video, the owner's example

A person who has a YOLO licence-plate detector uploads it, then picks it as the video detector (in a project or in
the library's "Analyse with"): plates are found as tracked boxes of class `plate` on the video. The `plates` stage
(plan 15 PV4b) keeps its own pinned detector and reader pair (`PLATE_DETECTOR_MODEL`, `PLATE_READER_MODEL` in
`src/config/plate_text.py`), because the pair's floor (`PLATE_DETECTOR_FLOOR`, `src/config/library_plates.py`) was
measured as a pair. The owner decided (14 Dec 2026, OQ12) that the privacy stage stays fixed (PD-Q1, section 7).

### 4.8 Migrations, contracts, wire

- **Migrations: none.** The `models` table already has `origin='uploaded'`, `project_id`, `family`, `task`, `labels`.
- **Contracts:** `ExportTaskStatus` gains `error_code` and `load_message` (PD1); the detector lists gain
  `more_not_listed` and `DetectorEntry.source` the values of 4.4 (PD2); `contracts/json/yolo_architectures.json` is
  new (PD1); `make contracts` in the same commit as each wire change; frontend types pinned to `contracts/` (PD3).
- **Retired names:** none. Upgrade-note sentences (to Q9): the vocabulary no longer lists repository models outside
  the allowed set; the video offer is the catalogue.

## 5. Lanes

Every lane: its own worktree `.claude/worktrees/<lane>` on branch `lane/<lane>` from `int/v080`; the main checkout's
`.venv` and `node_modules` (never installs); its own `CARGO_TARGET_DIR`, Rust builds `-p <crate>` through
`scripts/dev/native_cargo.sh`; one commit per concern, hooks on, never `--no-verify`; red test first, quoted in the
hand-back; light checks only (unit and contract tests, lint, type checks), ending with `scripts/dev/lane_check.sh`
green (its last line quoted); the brief points at `docs/development/code_standards.md`. No database, compose, GPU or
full suite in a lane: those rows are listed as **pending wave run** with their tier. Each lane's first step: read
this plan's sections it names, check every name with `rg`, and stop on a mismatch. Lanes do not edit `CHANGELOG.md`;
the hand-back carries the CHANGELOG and upgrade-note sentences.

**Corner-cut checklist** (answer each line in the hand-back): tests written after code that never went red; features
dropped silently; field names guessed; spec choices swapped without asking; option lists hardcoded in the frontend;
tests bent around a bug; the same fix in two lanes; `pkill` used; docs claimed as read but not read.

### PD0 `v8-pd-review`: independent review of this plan (Opus, effort high) — done

Findings and changes in section 8.

### PD1 `v8-pd-families`: served family list, upload hardening, refusal codes, the executor rule pinned, uploads on every footprint (Sonnet, effort high; wave 1; 5 to 6 h; Python first, then a small Rust part in the third build slot)

- **Uploads on every footprint (gap 9, owner 15 Dec 2026):** in `src/routers/models_export.py` `_require_worker`
  loses its `HOME_FOOTPRINTS` branch (a stopped worker is 503 on every footprint) and the 409 text of `_REFUSED`
  loses "a home footprint runs no export worker"; in `src/services/system_capabilities.py` `_model_upload` answers
  on for every footprint, and `export_off_words` and `_ENABLE_EXPORT_COMMAND` go with their last reader (the start
  command stays in `require_export_consumer`'s sentence). Tests changed with them:
  `tests/services/test_system_capabilities.py` (`test_model_upload_is_off_on_home_footprints_and_names_the_command`
  becomes "on for every footprint") and the `footprint_off` case of `tests/routers/test_capabilities_route.py`
  when it is the upload's. Red first: an upload on footprint `small` with a worker listening is accepted and the
  capability says on (red today: the capability says off). `make contracts` if the capability's reason list
  changes. E8 of plan 25 edits another rule of `system_capabilities.py` in wave 2, after this lane.

- **Files it owns:** `src/domain/model_families.py` (`SERVED_ARCHITECTURES`, the dead fields and entries of 4.5);
  new `scripts/codegen/yolo_architectures_contract.py` and `contracts/json/yolo_architectures.json`; one line in
  `scripts/codegen/generate_contracts.py`; one hook in `.pre-commit-config.yaml`; `export/export_worker.py`
  (`check_source`: the early family check); `src/services/models/model_export.py` (`validate_pytorch_model` hands
  back the loaded model's family, if `check_source` needs it there); `src/services/models/native_export.py`
  (`read_converted`: family backstop and class names, the two new codes); `export/weights/yolo_onnx.py`
  (`load_onnx`: external data refused) and `export/weights/yolo.py` (`_ort_reference`: `load_external_data=False`);
  `export/export_tasks.py` (`_load` keeps the message in the result); `src/schemas/models.py` (`ExportTaskStatus`
  `error_code`, `load_message`) and `src/services/models/model_export_jobs.py` (`task_status`);
  `src/routers/models_export.py` (`upload_model`: `file.size` before `read`); `contracts/` (regenerated);
  `engine/crates/yolors/src/arch/spec.rs` (`TEMPLATES`, `ARCHITECTURES`; behaviour of `builtin` unchanged);
  `engine/crates/yolors/src/lib.rs` (header text only); new `engine/crates/yolors/tests/served_architectures.rs`; a
  test module beside `find_engine` in `engine/crates/frame_engine/src/models/trt/` (test only). Tests: new
  `tests/domain/test_families_served.py`, `tests/domain/test_model_families.py`, `tests/codegen/` (the generator,
  as `test_precision_accuracy_contract.py` does), `tests/export/test_yolo_converter.py`,
  `tests/export/test_native_export_job.py`, `tests/models/`, and two live cases in
  `tests/live/test_live_models_promote.py` (it already uploads a tiny checkpoint through the worker [E]).
- **Readers to check before removing a family or field** (owned only if a removal needs them changed):
  `src/routers/curation/probe.py`, `src/services/curation/probe_job.py`, `src/services/curation/probe_models.py`,
  `src/clients/model_adapters.py`, `scripts/curation/run_probe.py`, `src/services/training/yolo_labels.py`,
  `export/fused_onnx.py`, `export/video_models.py`, `export/weights/yolo.py` (`_FAMILIES` from
  `PROBE_ARCHITECTURES`), `docker/trainer/trainer.py`, `docker/trainer/trainer_fit.py`,
  `tests/test_no_model_name_literals.py`.
- **Names (from the code):** `FamilySpec`, `FAMILIES`, `PROBE_ARCHITECTURES`, `probe_decoder`, `head_kind_of`,
  `export_kwargs`, `is_original_yolov5`, `family_of`, `P6_FAMILIES`, `check_source`, `validate_pytorch_model`,
  `read_converted`, `REFUSED`, `JobFailedError`, `render_labels_file`, `normalize_class_name`, `load_onnx`,
  `weight_tensors`, `_ort_reference`, `_load`, `task_status`, `ExportTaskStatus`, `MAX_FILE_SIZE_BYTES`,
  `UploadTooLargeError`, `Template::builtin`, `SpecError::UnknownArchitecture`, `find_engine`, `EngineState`,
  `resolve`, `ExecutorRefusal`, `Reason::EngineMissing`, `op_frame_engine_model_executor`.
- **Read first and cite:** Ultralytics export (https://docs.ultralytics.com/modes/export/: `nms`, `batch`, `imgsz`);
  PyTorch 2.15 serialization notes (https://docs.pytorch.org/docs/2.15/notes/serialization.html: `weights_only`,
  `safe_globals`); ONNX `external_data_helper` (https://onnx.ai/onnx/api/external_data_helper.html:
  `uses_external_data`); FastAPI `UploadFile` (https://fastapi.tiangolo.com/reference/uploadfile/: `size`);
  `scripts/codegen/retired_env_contract.py` and `engine/crates/op_config/src/retired.rs` (the pattern);
  `engine/crates/yolors/README.md`; the module doc of `executor.rs`.
- **Red first:** a converted manifest of architecture `yolov6` is refused `family_not_served` and nothing is written
  to the repository (red today: it is placed); a `.pt` whose yaml names `yolov10` is refused `family_not_served` in
  `check_source` (red today: a module message, code `model_refused`); duplicate folded names, a name with `\n`, an
  empty name, a name with edge whitespace and a name folding to `''` are each refused `class_names_invalid`; an ONNX
  with one external-data initializer is refused before any read (red today: read from the working folder);
  `ExportTaskStatus` serves `error_code` and, for a refused auto-load, `load_message`; an upload whose `file.size` is
  over the cap is refused without `read` being called; `test_families_served.py`: the generator's output equals the
  committed JSON and a stale JSON fails `--check`; `FamilySpec` has no `pt_supported`; the Rust test fails when a name
  is planted in the JSON; the `find_engine` folder test (4.3) passes on today's rule and is proven by a planted
  mutation of the rule, seen failing, then reverted, and quoted.
- **Light checks:** the touched pytest files, ruff, mypy, `make contracts-check`; `cargo test -p yolors --test
  served_architectures`, `cargo test -p frame_engine <the find_engine test>`, clippy on both crates; hooks on touched
  files; `scripts/dev/lane_check.sh`.
- **Standards:** fail closed (refuse, never guess; the executor rule unchanged); untrusted input bounded before it is
  read; no dead code; class identity by name; one generated list, no Rust source parsed from Python.
- **Done when:** the tests are green; every reader of `FAMILIES` is listed in the report with what it needs; the
  CHANGELOG and upgrade-note sentences are in the hand-back.
- **Pending wave run:** its Python tests in `py-offline` and `py-export` by their markers, the two Rust tests in
  `rust-host`, the live cases in `py-live` (round R): a tiny checkpoint whose two class names fold to one is refused
  `class_names_invalid` with nothing placed; a refused auto-load serves `load_message`. PD-W1, PD-W2 and PD-W8 as
  short C2 rows.

### PD2 `v8-pd-catalogue`: one detector catalogue for photos and video, and the leak closed (Sonnet, effort high; wave 1; 4 to 5 h)

- **Files it owns:** new `src/services/models/detector_catalogue.py`; one query function in
  `src/db/repos/model_uploads.py` (the names of deployment model rows) with its plan case in
  `tests/db/test_models_site_plans.py`; `src/routers/curation/config_vocabulary.py` (`_build_detectors` maps the
  catalogue; `DetectorEntry` `source` values, `ConfigVocabularyResponse` `more_not_listed`);
  `src/services/curation/video_processing_facts.py` (`candidate_detectors` from the catalogue, `gather`, the Python
  `MAX_VIDEO_DETECTORS` and the docstring removed); `src/schemas/curation/processing.py` (`more_not_listed` beside the
  video `detectors`); `contracts/` (regenerated); tests beside each module, including
  `tests/curation/test_video_processing_facts.py` (its `MAX_VIDEO_DETECTORS == 8` assertion is replaced by the
  catalogue bound); new `tests/live/test_live_detector_catalogue.py` with its line in `tests/live/_classes.py`. No
  frontend file: the hand-written `ConfigVocabulary` type (`frontend/src/lib/types_profiles.ts`) is pinned only on its
  `reprocess` block (`frontend/src/lib/contract/reprocessVocabularyContract.test.ts`), so a new served field breaks
  no pin; PD3 adds the field to the type and shows it.
- **Names:** `candidate_detectors`, `gather`, `MAX_VIDEO_DETECTORS`, `VideoFacts`, `DetectorOption`,
  `_build_detectors`, `DetectorEntry`, `include_other_projects`, `listing_fields`, `discover_promoted_models`,
  `discover_foreign_shared_models`, `model_registry.shared_with`, `get_repository_index`, `head_of`,
  `ModelHeadError`, `get_class_names`, `checked_model_name`, `video_object_model`, `TritonModelConfig.YOLO_MODEL`,
  `project_ingest_profiles`, `ensure_detector_classes`, `registry_class_for`.
- **Read first and cite:** FastAPI dependencies page (https://fastapi.tiangolo.com/tutorial/dependencies/); the repo
  rules "Fail closed" and "Class identity is the name" in `CLAUDE.md`; `docs/development/code_standards.md` (SQL only
  in repos, a plan test per statement).
- **Red first:** **security:** another project's unshared promoted model is not in this project's vocabulary or video
  facts (red today: the vocabulary lists every repository model); a repository model in no allowed set (an encoder,
  an OCR model, a face model, an unknown folder) is not listed; a shared one is, in the vocabulary only with
  `include_other_projects=true` and always in the video facts; an uploaded ready detector is offered for video (red
  today); 65 ready detectors list 64 with `more_not_listed: true`; the default stays first; **library (OQ12):** for a
  bound project of kind `library` the catalogue, the vocabulary and the video facts offer the same uploaded detector
  as for a workspace, and an ingest profile naming it activates in a library; **class identity (4.5):** two detectors
  whose `labels.txt` hold the same names in different orders map the same box classes to the same registry class
  through `registry_class_for`, and a `plate` class at id 0 in one and id 3 in another both map to `plate`.
- **Light checks:** touched pytest files, ruff, mypy, `make contracts-check`, hooks on touched files,
  `scripts/dev/lane_check.sh`.
- **Standards:** thin route over the service; SQL only in `src/db/repos` with a plan test; bounded list; one source
  for two readers; fail closed.
- **Done when:** the tests are green; the vocabulary with `include_other_projects=true` and the video facts return the
  same set for the same project.
- **Pending wave run:** its offline tests in `py-offline`; the plan case in `py-db`;
  `tests/live/test_live_detector_catalogue.py` in `py-live` (round R): a tiny uploaded detector is offered by
  `config/vocabulary` and by the video facts for a workspace and for a library, an ingest profile naming it activates
  in both, and a second project's unshared promoted model is not offered; PD-W4 and PD-W7 as short C2 rows.

### PD5 `v8-pd-video-book`: the engine's video detector book holds, not remembers (Sonnet, effort high; wave 2, one Rust build slot; 3 to 4 h)

- **Files it owns:** `engine/crates/frame_engine/src/video/analysers.rs` (`DetectorBook`, 4.4.1); the video service
  tests (`engine/crates/frame_engine/src/video/service/tests.rs`, `.../service/tests/call.rs`) where the
  `too_many_detectors` cases live. No Python file, no wire change (`too_many_detectors` keeps its words).
- **Names:** `DetectorBook`, `Known`, `known`, `too_many`, `MAX_VIDEO_DETECTORS` (Rust), `Detectors::is_ready`,
  `Detectors::facts`, `RepositoryDetectors`, `latest_version`, `object_detector`, `TaskRefusal::Precondition`.
- **Read first and cite:** plan 13 section "Models (finding 3)" and its refusal table (`too_many_detectors`,
  `model_not_loaded`, `video_tasks_rejected`); the module doc of `video/mod.rs`.
- **Red first:** with eight detectors held and the oldest no longer ready, a ninth is accepted (red today:
  `too_many_detectors` until restart); with eight held and all ready, a ninth is refused `too_many_detectors`; a model
  whose newest version folder changed (other labels, other input size) is served with the new facts (red today: the
  first version's); the default detector is never dropped.
- **Light checks:** `cargo test -p frame_engine <the video book tests>`, clippy on `frame_engine`, hooks on touched
  files, `scripts/dev/lane_check.sh`.
- **Standards:** bounded; fail closed (a full book of ready detectors refuses, never evicts one in use); class identity
  by name (labels of the version served).
- **Done when:** the tests are green and the hand-back quotes the two red lines.
- **Pending wave run:** its tests in `rust-host`; PD-W3 as a short C2 row.

### PD3 `v8-pd-ui`: Add a detector (Sonnet, effort medium; wave 2, after PD1, PD2 and F12 merge; 4 to 5 h)

- **Files it owns:** a new admin models page: a row in `ADMIN_ITEMS` and a `hubCurrent` branch of
  `frontend/src/lib/settings/hubNav.ts` and a route under `frontend/src/routes/admin/` (F12 merged its rows before);
  `frontend/src/lib/api_models.ts` (upload, export status, model list, load, unload, delete calls); after a model is
  ready the page links to the place it is used ("use it in a project or in your library": the ingest-policy settings
  of the bound project, and the video "Analyse with" choice), served words only;
  `frontend/src/lib/types_models.ts` (new hand-written types `ExportTaskResponse`, `ExportTaskStatus` with
  `error_code` and `load_message`, `ModelListResponse`, `ModelLoadResponse`, `ModelDeleteResponse`, **pinned** to
  `contracts/openapi/core.json` by new cases in `frontend/src/lib/contract/modelsContract.test.ts`, which pins the
  sharing types to `curation.json` today [E]); the `model_upload` capability read through the existing
  `frontend/src/lib/stores/capabilities.svelte.ts` (the page shows its sentence when off); `more_not_listed` in
  `ConfigVocabulary` (`frontend/src/lib/types_profiles.ts`) and in the video facts type, shown as the server's
  sentence by the two pickers (`frontend/src/lib/components/detector/IngestDetectorList.svelte`,
  `frontend/src/lib/components/processing/DetectorPicker.svelte`); its components and tests; stubbed e2e tests under
  `frontend/e2e/stubbed/` and their visual references under `frontend/e2e/stubbed/visual/__snapshots__/`.
- **Names:** routes `POST /models/upload`, `GET /models/export/{task_id}`, `GET /models/exports`, `GET /models/`,
  `POST /models/{model_name}/load`, `POST /models/{model_name}/unload`, `DELETE /models/{model_name}`,
  `GET /curation/system/capabilities` (feature `model_upload`).
- **Read first and cite:** Svelte 5 runes (https://svelte.dev/docs/svelte/what-are-runes), SvelteKit routing
  (https://svelte.dev/docs/kit/routing), `docs/development/code_standards.md`, `docs/design/engineering_standards.md`
  (served words, Lucide icons, no emoji, `$lib` aliases).
- **Red first (vitest and stubbed e2e):** the form sends the file and name; a 409 name-taken shows the server's
  sentence; a served `model_upload` that is off shows the capability's sentence and no form (no rule turns it off
  after PD1; the page still honours the served value); a 503 without the export worker shows the server's
  sentence; the progress follows the stages; a failed job shows its `error` and branches on `error_code`
  (`family_not_served`, `class_names_invalid`) only for layout, never for words; a completed job with
  `triton_loaded: false` shows `load_message`; the new model appears with its class names; delete asks to confirm;
  the contract test fails when a pinned field is renamed.
- **Light checks:** `npm run check`, `npm run lint`, vitest on touched files, the stubbed e2e files it adds, hooks on
  touched files, `scripts/dev/lane_check.sh`.
- **Done when:** tests green; stubbed screenshots at desktop and 430 px viewed by the lane and reported.
- **Pending wave run:** its vitest in `fe-unit` and its stubbed e2e in `fe-e2e` (round R); PD-W6 in C6.

### PD4 `v8-pd-docs`: docs (Sonnet, effort medium; wave 3, after PD3, PD5, F19a, F19b and A1-1 merge, because they edit `core.mdx` before it; 2 to 3 h)

- **Files it owns:** new `docs-site/docs/guides/your-own-detector.mdx` and its entry in `docs-site/sidebars.ts`;
  `docs-site/docs/getting-started/model-export.mdx`; `docs-site/docs/developer-guide/inference-path.mdx`;
  `docs-site/docs/api-reference/core.mdx` (the upload section only: `error_code`, `load_message`, the size refusal);
  `export/README.md` (family list and limits); plan 13 card VC10's text (marked done, pointing here). `README.md` is
  lane Q8's: PD4 hands its sentence over.
- **Checks:** `scripts/docs/check_docs_vs_code.py --only` each page; the naming-leak scan;
  `scripts/dev/lane_check.sh`.
- **Done when:** the limits table of 4.6 and the executor rule of 4.3 are in the user guide in plain words, and the
  guide walks both uses: a project's ingest profile and the library's (Settings, Ingest policy), plus video.

## 6. Tests owed to the round (coordinator)

The automated proof is in round R: PD1's and PD2's live tests in tier `py-live` (upload, convert, refuse, offer in a
workspace and in a library, activate an ingest profile, the cross-project leak closed). The rows below are short
checks on real public checkpoints after R (minutes each, one card, a handful of photos or one short clip; owner, 14
Dec 2026: short proofs, no long runs). PD-W1 to PD-W5, PD-W7 and PD-W8 are C2 rows; PD-W6, the browser part of
PD-W7 and the `tiny` part of PD-W8 are C6 rows.

| Row | What | Where |
|---|---|---|
| PD-W1 | upload public YOLOv8n, YOLO11n, YOLOv5nu (`.pt`) and one YOLO26n (`.onnx` with metadata); each converts, verifies, loads, answers `/detect` with boxes and named classes | test stack, GPU per the round's GPU plan |
| PD-W2 | a public YOLOv10n upload and a YOLOv6n `.pt` (built untrained from Ultralytics' `yolov6n.yaml`: no public weights) each refused `family_not_served`; a duplicate-name checkpoint refused `class_names_invalid`; nothing placed | same |
| PD-W3 | a video analysed with an uploaded detector; tracks carry its class names; a `classes` filter by name; re-upload it with renamed classes and analyse again: the new names (PD5) | public clip |
| PD-W4 | a project ingest profile naming an uploaded detector; ingest proposes its classes by name | public photos |
| PD-W5 | the pending `v8-tensor-dyn` row: a promoted YOLO26 served on a card; an upload under `auto` serves on `rust`, under `yolo=tensorrt` its load is refused and the export status shows `load_message` | test stack |
| PD-W6 | browser row: Add a detector, desktop and 430 px | live stack |
| PD-W7 | the library end to end (OQ12): upload a public YOLOv8n, activate a library ingest profile naming it, ingest public COCO photos into the library; the info panel lists its classes, the search class filter finds the photos by a class name, "Show objects" opens them, a library video analysed with it carries its class names; browser rows at desktop and 430 px | test stack, live |
| PD-W8 | the smallest installs (PD-Q2): on the round's fresh install (`--footprint small`, library tiers only) and on the `tiny` layout row of plan 07 (E1-t), `docker compose ps` shows `model-export-worker` up after the installer alone; a public YOLOv8n uploads, converts and answers `/detect`; the idle memory of the worker is noted beside the footprint bars | C2 on the round install; C6 on the `tiny` row |

## 7. Owner questions of this plan

**PD-Q1. Let a person replace the plate stage's detector?** **Answered 14 Dec 2026 (plan 21, OQ12): (a).** Options:
(a) no: the `plates` stage keeps its pinned detector and reader pair; a person's own plate detector runs as an
ordinary detector (4.7); (b) a deployment setting naming an installed detector with a `plate` class, validated at
start. *Recommended: (a) for 0.8.0*, because the pair's floor was measured on the pinned pair; (b) needs its own
measured floor per detector.

**PD-Q2. Uploads on the home footprints `tiny` and `small`?** **Answered 15 Dec 2026: (b).** The owner wants any
compatible YOLO model usable in the library and in projects on every install, the smallest home installs included:
conversion and export are allowed on `tiny` and `small`. The worker runs there too (plan 24 LD1 item 4) and the
footprint refusal leaves the code (PD1). The cost is known and accepted: the export image carries PyTorch (a
larger download) and one idle Celery worker; row PD-W8 notes its idle memory so the footprint bars stay honest.
(The earlier recommendation was (a), keep the refusal.)

## 8. What PD0's review changed (14 Dec 2026, at `9256ce8b25`)

BLOCKING, fixed in this text:

- B1 Gap 1 was wrong: YOLOv9/v10/12 never convert (module refusal); YOLOv3 and YOLOv6 **do** convert and are placed,
  then fail to load. The family check now runs early in `check_source` and as the backstop in `read_converted`; the
  limits table and PD-W2 name the real cases.
- B2 The video engine's `DetectorBook` remembers every detector forever: a wider offer would refuse the ninth until a
  restart, and a re-upload would be served with stale labels (class identity). New card PD5, 4.4.1, PD-W3 extended.
- B3 `MAX_VIDEO_DETECTORS` "keeps its meaning: a video names at most eight" was wrong: a video names one detector;
  the Python constant cut the offer, the Rust one bounds the book. Python's goes with the catalogue; Rust's stays,
  made correct by PD5.
- B4 The two refusal codes had no wire field (`ExportTaskStatus` serves only `error`), and the refused auto-load's
  message was only logged, so the page could not show the `tensorrt` refusal. PD1 adds `error_code` and
  `load_message`.

SHOULD-FIX, fixed:

- S1 An ONNX with external data reads files from the converter's working folder (`numpy_helper.to_array`) and next to
  the upload (`_ort_reference`): refused in PD1.
- S2 The route holds the whole body in memory before the 500 MB check: `file.size` first (PD1).
- S3 Class-name rule extended to what breaks `labels.txt` (line breaks, empty, edge whitespace) and to names folding
  to `''`.
- S4 `contracts/` is generated, never hand-written: the family list follows the `retired_env` contract pattern
  (generator, `--check` hook, Rust `include_str!`); `Template::builtin` becomes a table so the Rust list is the match.
- S5 `pt_supported` and `head_kind` have no reader: removed with the three unserved entries, not guarded.
- S6 The catalogue's allowed set is named (deployment rows plus settings names, own promotions, shared promotions),
  with its one new query and plan test; `include_other_projects` already meant "shared to this project" and keeps its
  meaning; the catalogue reaches `shared_with` without importing a router module.
- S7 The executor test was a duplicate of the pinned `resolve` table: it now pins `find_engine` on the folder an
  upload leaves.
- S8 The home-footprint refusal and the unread `model_upload` capability were missing: PD3 reads the capability;
  PD-Q2.
- S9 Docs cited per card checked to exist (Ultralytics export, PyTorch 2.15 serialization, ONNX
  `external_data_helper`, FastAPI `UploadFile`).

NIT, fixed: section 3 numbering; the library settings claim restated against `WORKSPACE_ONLY_PAGES`; PD-W5 names
the served `load_message`; PD1's file list names the generator, hook and wire files; `ast.literal_eval` of the ONNX
`names` metadata is bounded by the file cap (left as is).
