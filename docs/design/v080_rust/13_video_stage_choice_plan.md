# Plan 13: choose the tasks per video and per file, pose and SAM 3 as tasks, every output into labeling

Status: **open. Built: everything except VC10, merged. Open: VC10 (plug-in detectors), planned in plan 22.** Written 11 Dec 2026 on `int/v080` at `f530699708` (lane
`v8-video-choice-plan`) as the follow-up card that [plan 10](10_selectable_pipeline_plan.md) section 3.1 names
("a follow-up card extends the choice to video"). Revised the same day (lane `v8-plan13-fix`, from `033fc0e2a5`)
after an independent review (26 findings, 3 blocking), and again (lane `v8-plan13-fix2`, from `ef6bb677e5`) after an
independent card check of VC3, VC6 and VC7 (4 blocking, 13 major); section 11 maps each finding of both to its
resolution. Plan 10 is
built and merged (P1 to P5: `processing_choice.py`, migrations 0073 and 0074, the Processing page). A fresh
implementation agent with no memory of the planning conversation can run the lanes of section 6 from this file
alone. Paths are relative to the repository root; Rust paths are under `engine/crates/` unless rooted. Find code by
symbol, because line numbers drift. Marks: **[E]** read in the code, **[P]** this plan's design, **[U]** unknown
until a lane checks it (each [U] says what to do with either answer).

## 0. The user's job, and the owner's asks

A user loads photos and videos. An existing detector finds the objects; the user labels them in their own classes,
cluster by cluster, exports the labeled set and trains a model, which is promoted and served
([VISION_AND_GOALS.md](../../VISION_AND_GOALS.md), "The user's job"). The photo library side stores and finds the same
media. Every task the engine runs either feeds that loop (boxes, masks, key points, tracks to label) or the library
(search by meaning, people, text). A task a user does not need costs card time and memory for nothing.

Owner asks of 11 Dec 2026, binding:

1. Video can select which models, detectors and tasks run, per video: for example object detection, OCR or pose;
   one or more per video.
2. At the same time, different videos run different task sets: video A OCR only, video B object detection only,
   video C SAM 3 segmentation with a text prompt, video D faces and object detection together. The engine batches and
   schedules them concurrently. A shared model call is shared only among videos that chose that model; a video never
   runs, or waits on, a model it did not choose. The failure isolation of one video is unchanged.
3. The same per-file task choice for image files: an ingest run or a re-analysis can name its task set, and files in
   one batch may differ.
4. Purpose: the outputs feed labeling and then training (regions and boxes, clusters, human labels in the user's own
   classes, export, train, promote). Every task's output (boxes, SAM 3 masks, OCR text, face boxes, pose key points,
   video tracks) lands in the shapes labeling, export and training already read (`region_boxes`, the claim log, class
   identity by name). Video outputs become labeling items (stills with their boxes and tracks), with crop vectors so
   they reach cluster review.
5. Pose is a task, kept off by default. SAM 3 (the segmenter, `op_segment` over `sam3rs`) is in the task vocabulary.
6. Outputs are never deleted by turning a stage off (plan 10's rule, restated by the owner on 11 Dec).

The design in one paragraph. Plan 10's choice machinery becomes one parameterised core (a stage family: stages,
presets, dependencies, stored form, narrowing, effects) with two families, photos and videos; the photo family gains
two stages, `pose` (a new engine branch running a YOLO pose model) and `open_vocab` (the SAM 3 text-prompt pass, which
replaces the open-vocabulary set's `run_on_ingest` flag). A library's videos get their own choice
(`project_settings.video_processing`) with its own presets; a video may carry its own choice
(`library_videos.requested_choice`), set on upload or on "Analyze again with"; what a finished analysis ran is stored
with it (`analysed_choice`, `analysed_stages`, `sample_every_s`). A re-analysis runs the requested stages **plus every
stage already stored**, and deletes nothing before its first new window is written, so nothing stored is lost; anything it would still replace or drop is served first and needs
the person's confirmation, and automatic re-runs skip such videos. The engine's `Analyse` request states the video's
tasks (object detector by name or none, faces or not, still interval); the video service builds each video's analyzer
from its own request, submits calls only for that video's models, keeps loading its default detectors at start (the
default analysis is unchanged) and loads any other named detector through a new `LoadModel` call outside any video's
slot. Image files may carry their own stage set per file, narrowing the project's choice. Every new output lands as an
item with a class opinion by name and a crop vector (pose: key points on the detection row; SAM 3: `mask_polygon`, as
it already does for photos), and a video's kept stills with their boxes can be sent to a labeling project, where they
become photos and items placed in clusters.

## 1. Audit: what runs today

### 1.1 The video path [E]

- **Request.** `AnalyseRequest` (`engine/video_engine/proto/video_engine_v1.proto`) has `classes` (9), `want_faces`
  (10), `sample_every_s` (7), `max_stills` (8), `solo` (12). `build_request` (`src/services/library/video/analyse_job.py`)
  sets `want_faces` from `faces_on(values)`, `sample_every_s=SAMPLE_EVERY_S` (2.0) and `max_stills=MAX_FRAMES_PER_VIDEO`
  (900) from `src/domain/video_analysis.py`, and **never sets `classes`**. The C++ engine accepts any finite positive
  `sample_every_s` (`engine/video_engine/src/server/request_check.cpp`).
- **Engine, per frame.** The video service (`frame_engine/src/video/`) runs inside the frame engine process and
  borrows its card and model repository (`wiring.rs` `Resources`). It holds one `AnalyserConfig` for every request
  (`video/analysers.rs` `EngineAnalysers`, built once by `video/wiring.rs` `analyser_config`). The object detector is
  `OP_VIDEO_OBJECT_MODEL` (default `yolo26_small_trt`), the face detector `OP_VIDEO_FACE_MODEL` (default
  `scrfd_10g_bnkps_uint8`), both read only by Rust (`video/settings.rs`; no Python module reads them).
  `DecodeHalf::ticket` (`video/analyser.rs`) runs the object detector on every `interval + 1`-th frame **always** and
  the face detector only when `want_faces`. The tracker steps on every detector frame. `classes` only filters the boxes
  sent (`WindowBuilder::wanted`, `video/sampling.rs`): the detector still runs for every class.
- **Stills.** `StillSchedule` (`video/sampling.rs`) takes a still "on the first inferred frame at or after each
  `sample_every_s` mark": only frames a detector ran on qualify, so a video with no detector would get no still.
- **Engine, models.** `wiring.rs` `load_models` loads both detectors at service start through the repository; `facts`
  reports the service `ready` only while both are loaded. The face detector is also in the frame engine's default
  preload (`docker-compose.yml` `OP_FRAME_ENGINE_PRELOAD`); the video object model is not.
- **Python model loading.** `ensure_loaded` (`src/clients/model_residency.py`) does nothing unless
  `loads_on_demand(model)`: `OP_MODEL_ON_DEMAND=true`, or a model of the inactive embedding family
  (`inactive_encoder_models`, which "load on demand whatever `OP_MODEL_ON_DEMAND` says"). `EngineControl` talks to
  `OP_FRAME_ENGINE_URL` only, the photo engine's KServe port, not to a video replica's address.
- **Batching.** The video card submits through the photo engine's model calls (`video/card.rs`: "a video frame meets
  the same resident models a photo does"), one owner key per video, round robin in each model's queue (lane A1,
  `gpu_sched`). A batch is per model. So a video that submits no face call never waits in the face queue: the property
  the owner asks for already holds per model; what is missing is per-video gating of which models are called.
- **Python, per still.** `analyse_stills.still_plan(values)` runs `embed_frame`, `ocr`, `signals`, and `faces` +
  `face_embed` when faces are on, on every still through the photo engine. **It ignores the library's processing
  choice**: a library with `ocr` off for photos still reads text in every video still (finding VF1). The poster call
  (`analyse_stills.poster`) runs `embed_frame` + `signals`.
- **Stored.** `video_frames` (per sampled frame: quality, motion, faces count, `has_text`, `still_key`), `faces` (face
  rows with vectors), `text_lines.video_frame_key`, the `video_frame` vector space, `video_object_tracks` (class by
  name, span, best box), `video_face_tracks`. The per-still object boxes the engine sends (`Still.objects`) are
  **dropped** by the job (`analyse_window.EngineStill` keeps faces only): only ended tracks are stored (finding VF2).
  A still is kept on disk only for a face or as the poster candidate or fallback (`analyse_window._keep`).
- **Spans tied to 2 s.** `video_analysis.MIN_SPAN_S = SAMPLE_EVERY_S` feeds `shown_span` (callers `moments.py`,
  `list_moments.py`, `objects.py`); `moments.GAP_S = SAMPLE_EVERY_S * 1.5` joins matching frames into runs.
  `video_track_time` already derives its gap from the measured spacing.
- **Re-analysis.** `POST /curation/projects/{project}/library/videos/analyse` takes a `LibrarySelection`
  (`reanalyse.start`) and calls `reset_to_pending`, whose `reset_for_analysis` (`src/db/repos/video_frames.py`) drops
  **every** frame with its faces, text lines and vectors, and every object track (only frames holding a
  person-confirmed face survive); the dispatcher (`dispatch.py`) then queues the videos with only `image_id` and
  `priority`. No frontend caller exists (finding VF3). Other callers: `scripts/release/acceptance_phases_library.sh`,
  `scripts/bench/_video_eval_names.py`, `scripts/bench/live_checks/rows_video.py`, the tests
  `tests/bench/test_library_eval_video_engine.py`, `tests/release/test_acceptance_layout_phases.py`,
  `tests/schemas/test_library_video_analysis_wire.py`, `tests/library/test_video_ids_name_a_selection.py`, and the
  layering exception in `pyproject.toml` ("LibrarySelection: the body of POST {L}/videos/analyse").
- **Refusals.** The job's `Refused(code)` outcome is written by `ports.refuse` as a `failed` ledger row with the code;
  the nightly `recheck.py` re-opens rows by its own rules. `pick_replica` raises `VideoEngineUnavailableError` (the
  usual backoff) when no engine is ready.
- **Ledger.** `finish_video` (`analyse_ports.py`) writes `video_analysis` done and `face_detector` done or
  `skipped`/`faces_disabled` (plan 10's migration 0074 left video rows alone on purpose; no reader reads a video
  row's reason today: `rg "faces_disabled" src` finds only the photo choice's refusal reason and `processing_plan`).
- **Two engines share the proto.** The C++ DeepStream engine (`engine/video_engine/`, compose `video-engine-0`) and
  the Rust service serve the same contract; DeepStream is deleted only at plan 00's phase 7 video gate. Proto3 ignores
  unknown fields ([protobuf.dev, "Unknown Fields"]), so a field the C++ engine does not know is silently dropped
  (finding VF4: any new request field must be paired with a capability the client checks). Clients of the proto:
  `src/clients/video_engine.py`, `tests/clients/_video_engine_fake.py`, `tests/library/_video_analyse_fakes.py`,
  `scripts/research/bench3/clients/video.py`, `engine/crates/frame_engine/tests/video_rig/drive.rs`,
  `tests/video_gate_device.rs`, `tests/video_analyse_device.rs`, the C++ engine and its tests.
- **Labeling.** Videos never reach a labeling project: the combine reads take `Photo.media_kind == 'photo'` only
  (`src/db/repos/combine_reads.py`), and a workspace never registers a video (`uploaded_ingest.py` registers videos
  in libraries only) (finding VF5).

### 1.2 The photo path after plan 10 [E]

- `ProcessingStage` = detect, region, embed_crops, embed_frame, faces, ocr, near_duplicates, signals, clustering,
  previews (`src/domain/processing_choice.py`). Per run, `StageOverride` narrows it (`narrow`); there is no per-file
  set: every photo of an ingest carries one plan (`ingest_engine_plan`: "the one plan every photo of an ingest
  carries"), built once per request by `project_recipe` (`ingest_library_settings.py`) (finding VF6).
- Plan 10's machinery: `processing_choice.py` (stages, presets, `STAGE_REQUIRES`, `KIND_ALLOWED`, `resolve_choice`,
  `stored_form`, `stored_choice`, `_stored_on`, `narrow`, `effects`), `processing_words.py`, `processing_store.py`
  (`read`, `preview`, `write`, `clone_choice`), `processing_view.py` (`_stage_row`, `_preset_option`, `_linked`,
  `build_view`), `processing_backfill.py` (`backfill_steps`), wire in `src/schemas/curation/processing.py`
  (`StageRow`, `PresetOption`, `FeatureEffect`, `BackfillStep`, `ProcessingView`), routes in
  `src/routers/curation/processing.py`, and the Svelte rows in `frontend/src/lib/components/processing/`
  (`StageRow`, `PresetCard`, `ProcessingEffects`, `BackfillSteps`, `ProcessingPicker`, `StagesCard`).
- Re-analysis of stored photos is `POST .../reprocess` with `scopes` (a list: detect, open_vocab, region, vlm, embed,
  faces, ocr, signals) over a target filter: a per-selection task set already exists for photos.
- SAM 3 for photos is the open-vocabulary pass (`open_vocab_run.py`): an active set's targets (prompt, class name,
  `mask`) run through the segmenter's `POST /segment/prompts`; hits become items with the target's class opinion and,
  with `mask`, `detections.mask_polygon`. At ingest it runs only when the set's `run_on_ingest` is on
  (`open_vocab_ingest.py`), a second switch beside the processing choice (finding VF7, the shape of plan 10's F5). Its
  ledger status vocabulary is `pending`, `done`, `skipped_gate`, `failed` (`src/domain/open_vocab_status.py`); a
  photo never run has no ledger row.
- Pose: nothing in the product. `yolors` has the YOLO26 and YOLO11 pose heads (`yolors/src/heads/pose.rs`), the
  converter writes pose manifests (`export/weights/yolo_spec.py`), and both match the reference forward in FP32 on 64
  photos (`02_sources.md`: YOLO11 s pose and YOLO26 s pose, key points 5.6e-4 and 5.8e-4 px; the bar column says "key
  points: none", so no key-point bar exists yet, and no FP16 or TensorRT figure). The frame engine refuses any YOLO
  task but detect (`models/yolo.rs` `with_shapes`: `if task != Task::Detect { return Err(YoloError::Task(task)) }`).
  YOLO models load through `models/families.rs` `yolo()`, placed on the Rust executor or a TensorRT engine
  (`place_yolo`, `models/trt/`, `models/trt/needed.rs`, `export/trt/build_engines.py`). Owner on 6 Dec: "pose not
  needed now"; on 11 Dec: pose is a selectable task.
- Item vectors: the engine cuts and embeds crops of the detect boxes in the same decode (`embed_crops`, `crops:
  inline`); the ingest commit places each new item in the serving cluster partition (`src/services/clustering/assign.py`
  `place_new`). `reembed_items` (`src/services/curation/reprocess_embed.py`) is the one function that embeds given
  boxes of a stored photo (the `embed` scope, a drawn box, the box refresh); it writes no cluster membership.

### 1.3 Where each output goes today, and what labeling, export and training read [E]

| Output | Stored in | Labeling item? | Export (`export_writers.py`, YOLO detect lines) | Training (`TrainStartRequest.model_family: 'yolo26'`) |
|---|---|---|---|---|
| Detector boxes (main and later detectors) | `items`, `detections`, `class_opinions` by name | yes | box lines | yes (detect) |
| Region stage boxes (region profile, segmenter cascade) | `region_boxes` per item, claim log | yes | yes | yes |
| SAM 3 open-vocabulary hits | items with the target's class opinion, `detections.mask_polygon` | yes | **box only, mask dropped** | detect only |
| Plate text | `box_texts` on vehicle boxes | read on its box | the plate-text artifact | no |
| Faces | `faces`, people | no (people, not classes) | no | no |
| Whole-photo text | `text_lines` | no | no | no |
| Pose key points | nothing | no | no | no |
| Video object tracks | `video_object_tracks` | **no** (VF5) | no | no |
| Video per-still boxes | **dropped** (VF2) | no | no | no |

## 2. Documented patterns read first

| Topic | Source read | What it decides |
|---|---|---|
| Adding proto3 fields and methods | protobuf.dev "Language Guide (proto 3)": "Updating A Message Type", "Unknown Fields", "Default Field Values"; grpc.io "Core concepts" (a server that does not implement a method answers `UNIMPLEMENTED`) | new fields and the `LoadModel` method only add numbers and names; a server that does not know a field drops it, so the client checks a served capability (`tasks_version`) before sending a request or calling a method that depends on it (section 4.9) |
| gRPC status codes | grpc.github.io "Status codes and their use in gRPC": `FAILED_PRECONDITION` (system not in the state the call needs) against `INVALID_ARGUMENT` | a request naming a model that is not loaded is `FAILED_PRECONDITION` (fixable by loading), a malformed task set `INVALID_ARGUMENT` |
| Pose labels | Ultralytics 8.4 docs "Pose Estimation Datasets Overview" (`kpt_shape`, `<class> <box> <px1> <py1> <v1> ...`, normalized) | the stored key point layout `[x, y, v] * K`, normalized to the displayed photo (section 4.6) |
| Segment labels | Ultralytics 8.4 docs "Instance Segmentation Datasets Overview" (polygon lines) | `mask_polygon` stays the stored mask shape; an export writer for it is an owner question (section 9) |
| SAM 3 on video | `sam3rs` 0.4.0 README in the cargo registry ("Video tracking": clicks on frame 0 only, no new objects mid-video, 29 frames/s for one object at 720p on an RTX 5090; "Text prompt on every new 2560x1600 frame": 26 frames/s) | SAM 3 runs on kept stills through the segmenter, never per frame (section 4.7) |
| The segmenter | `op_segment` and `op_segmenter` crates (`POST /segment/prompts`, one image encoded once for many prompts), `src/services/detection/segmenter_http.py` | the video follow-up reuses `segment_prompts_once` and the open-vocabulary writer |
| Pydantic generic models | Pydantic 2 docs "Models: Generic models" (`BaseModel` with `Generic[T]`, parametrised names in the JSON schema) | one `StageRow`/`PresetOption`/`BackfillStep` wire shape serves both stage families (section 4.3) |
| Alembic, PostgreSQL arrays, JSONB, triggers | Alembic "Operation Reference" (`op.execute`, `op.get_bind`); PostgreSQL 18 manual "Arrays" (`@>`), "JSON Functions and Operators", "ALTER TABLE" (`DISABLE TRIGGER`, `ADD CONSTRAINT ... NOT VALID`, `VALIDATE CONSTRAINT`) | migrations 0077 to 0079 (section 4.13) |
| Repo precedents | `0071_retire_detector_output` (config bodies walked in Python, `body_sha256` recomputed with `src.db.repos.config_base.body_sha256`, trigger `config_revisions_immutable` disabled for the statement); `0074_processing_from_policy` and `schema_0074/apply.py` (ledger rows moved in key ranges as the owner role, idempotent); `schema_0051/changes.py` `swap_check` (closed lists); the `versions/00NN_name.py` + `schema_00NN/{__init__,changes,apply}.py` layout; `inactive_encoder_models` (models outside the preload that load on first use whatever the on-demand switch says); `ingest_detector_items.py` ("every detector keeps all of its own boxes"); `reembed_items`; `assign.place_new`; `suppression.head_of` (a model's manifest task); `get_class_names` (`src/utils/class_names.py`) | sections 4.1 to 4.13 |

No library replaces the choice logic: it is a closed vocabulary with a small dependency table, pure Python, as plan
10 found. It is **not** copied: plan 10's modules are generalised into one core with a family parameter (section 4.1),
and every new video piece is an instance of it, a new row in the existing words, store, view, backfill, wire and
Svelte rows, or a genuinely new fact (detector, classes, interval).

## 3. The task vocabulary, and where each task runs [P]

"Engine, per frame" runs in the video service on decoded frames. "Still plan" runs on each sampled still through the
photo engine (`analyse_stills`), inline in the analysis job. "Follow-up" is a job queued after the analysis finishes,
because it is too slow to run inline without holding an engine slot (the engine's event queue is 8 events,
`settings.rs` `EVENT_QUEUE`; a slow reader holds the card's slot for up to `IDLE`, 600 s).

| Task | Photo stage (plan 10 + this plan) | Video stage (this plan) | Where it runs for video | Models | Default |
|---|---|---|---|---|---|
| Object detection | `detect` (profile detector) | `detect`, with `detector` (a model name) and `classes` (names) | engine, per frame (`interval`) | `OP_VIDEO_OBJECT_MODEL` (loaded at service start) or a named detector (loaded by `LoadModel`) | on |
| Tracking | (none) | part of `detect` and `faces`, not a switch | engine, per detector frame | `gpu_track` | follows them |
| Faces | `faces` | `faces` | engine per frame (boxes, face tracks) + still plan (`faces`, `face_embed`) | the deployment's face pair, one per install (one vector space for people) | the library's switch |
| Whole-frame vectors | `embed_frame` | `embed_frame` | still plan, and the poster | the library's encoder | on |
| Text in frames | `ocr` | `ocr` | still plan | PP-OCRv6 (`ocr_spec()`) | on |
| Pose | `pose` (new) | `pose` (new) | still plan (new `pose` branch) | `OP_POSE_MODEL` (new), loads on first use | **off** |
| SAM 3 text prompts | `open_vocab` (new stage; was `run_on_ingest`) | `open_vocab` (new) | follow-up on kept stills | the segmenter, the active open-vocabulary set | **off** |
| Plate reading | linked switch (plate-text policy) | `plates`, designed here, built only on the owner's yes (section 4.8) | follow-up, per vehicle track | plate detector and reader | off |
| Quality signals | `signals` | always (the poster pick reads them) | still plan, poster | engine `signals` | always |
| Still interval | n/a | `sample_every_s` in {1, 2, 5, 10} s | engine | none | 2 s (RV2) |
| Previews | `previews` | none: storyboard, hover preview and HLS are follow-ups that read the file, always queued | follow-ups | none | always |
| Captions, transcript | n/a | linked: captions always; transcript is `video_transcript` in library settings | follow-ups | none | as today |

Not switchable, with reasons: **tracking** (a face track is how a video's faces become people, `video_face_tracks`;
an object track is how a video is found by class, `ix_video_object_tracks_class`; a detector without the tracker
costs the same card time); **signals** (the poster pick, `frame_quality`, reads them, and they cost one small kernel
per still); **the face models** (one face vector space per install: changing the face model per video would split
people); **per-frame pose and per-frame SAM 3** (sections 4.6 and 4.7).

## 4. Design [P]

### 4.1 One choice core, two families; the video family

**Shared core (finding 14).** New pure module `src/domain/stage_choice.py` (no I/O, no pydantic) holds what plan 10
wrote for photos, with the vocabulary as a parameter:

```python
@dataclass(frozen=True)
class StageFamily[S: str, P: str]:
    stages: tuple[S, ...]
    presets: Mapping[P, frozenset[S]]       # 'custom' is not in it
    requires: Mapping[S, tuple[S, ...]]
    feature_needs: Mapping[str, tuple[S, ...]]
    faces_stage: S | None                   # the stage under the faces ceiling, never stored
    built: frozenset[S]                     # what this server's code runs

class ChoiceError(ValueError): ...          # moved here from processing_choice; every import updated, no re-export
def resolve(family, *, preset | stages, faces_allowed: bool, allowed: frozenset) -> tuple[P, frozenset[S]]
def stored_form(family, preset, stages) -> dict
def stored_stages(family, stored, *, faces_allowed: bool) -> tuple[P, frozenset[S]]   # was _stored_on + stored_choice
def narrow(family, stages, override) -> Narrowed
def effects(family, stages) -> tuple[FeatureEffect, ...]
def needed_by(family, stage) -> tuple[S, ...]
```

`processing_choice.py` keeps only the photo family instance (`PHOTO`), `ChoiceKind`, `KIND_ALLOWED`,
`_STAGE_BRANCHES`, `engine_branches`, `ingest_plan` and thin photo wrappers whose names and answers stay as they are
(the photo tests are the guard of the extraction: they pass unchanged before and after). New
`src/domain/video_choice.py` holds the video family instance and only what photos do not have:

```python
VideoStage = Literal['detect', 'faces', 'embed_frame', 'ocr', 'pose', 'open_vocab']
VideoPresetName = Literal['full', 'find_in_videos', 'label_objects', 'custom']
SAMPLE_INTERVALS_S: Final = (1.0, 2.0, 5.0, 10.0)
DEFAULT_SAMPLE_EVERY_S: Final = 2.0
VIDEO: Final[StageFamily[VideoStage, VideoPresetName]]   # requires: {} today; plates would need detect
VideoChoiceErrorReason = Literal[   # added to ChoiceErrorReason of the core
    'model_missing', 'unknown_class', 'detector_not_detect', 'bad_interval',
]

@dataclass(frozen=True)
class VideoChoice:
    preset: VideoPresetName
    stages: frozenset[VideoStage]
    detector: str | None        # None: the deployment's default (OP_VIDEO_OBJECT_MODEL); ignored when detect is off
    classes: tuple[str, ...]    # normalized names; empty: every class of the detector
    sample_every_s: float
    keep_stills: bool           # keep boxed stills for labeling (4.10); on for label_objects, needed by pose and open_vocab

@dataclass(frozen=True)
class VideoFacts:               # gathered by the service layer, passed in; the domain reads nothing
    default_detector: str
    detectors: Mapping[str, tuple[str, ...]]   # installed detect models -> class names
    pose_installed: bool
    segmenter_configured: bool
```

| Preset | Label (served) | Stages | Served from |
|---|---|---|---|
| `full` | Everything | detect, faces, embed_frame, ocr | VC1; today's analysis, unchanged; the default |
| `find_in_videos` | Find in videos | faces, embed_frame, ocr | VC1; search, people and text, no object detector |
| `label_objects` | Objects for labeling | detect | **VC7** (its purpose, stills kept with their boxes, exists only then; until then the preset is absent from `VIDEO.presets`, not served unavailable) |
| `custom` | Custom | any allowed set | VC1; pose and SAM 3 are only in custom sets |

- **Defaults.** A library with no stored video choice reads as `full` with `detector=None`, `classes=()` and 2 s:
  exactly what runs today (VF1 is not "fixed" silently: the video choice is its own, and the Processing page says
  which photo stages videos do not follow, section 4.14). A preset means its stages this server can run, less `faces`
  while faces are off, as plan 10 section 9 decided for photos.
- **Faces stay one switch.** As for photos, the video `faces` stage is on only while the library's `faces_enabled`
  and the deployment switch are both on; the stored video document never holds `faces`. A stage set naming `faces`
  while either is off is refused with `faces_disabled`. This is a privacy ceiling: no per-video choice, not even an
  explicit re-analysis, turns faces on past it.
- **Default detector (finding 4).** Python reads `OP_VIDEO_OBJECT_MODEL` once in `src/config/video_engine.py`
  (`video_object_model()`, added by VC3, default `yolo26_small_trt`, the same literal as `video/settings.rs`; a test reads the Rust
  default from that file and pins the two equal). Every service that runs the job or the routes already loads `.env`
  through `env_file`. The job always sends the resolved model name to a `tasks_version` 2 engine (section 4.9), so
  the engine's own default never decides what a Python request runs.
- **Detector and classes (finding 24).** `detector` names an installed model whose manifest task is detect: the facts
  service reads the task with `src.services.models.suppression.head_of` (`ModelHeadError` `not_a_box_detector` becomes
  `detector_not_detect`), installation with `resolve_load_dir(model_repo_dir(), name)`
  (`src/services/models/model_repository.py`, `src/config/model_repo.py`) and class names with
  `src.utils.class_names.get_class_names`. Candidates served: the default, `TritonModelConfig.YOLO_MODEL`, and the
  project's detection profile detectors [U: the lane reads them through the existing detection profile reader, found
  by `rg "DetectionProfile" src/config src/services/curation`]; at most `MAX_VIDEO_DETECTORS = 8`. `classes` are class
  **names**, normalized with `normalize_class_name`; a name the detector does not have is refused with
  `unknown_class`. `classes` narrows what is stored (the engine still runs the detector on every class: the tracker
  needs the boxes); it is not a speed setting, and the served description says so.
- **Empty set.** Allowed: the video is still decoded once for its stills, so it gets a poster, a storyboard and
  captions, and nothing else (the bare store of plan 10). The effects list says what does not work.
- **Built and installed.** A stage outside `VIDEO.built` is refused with `stage_not_built` and not served as
  available. A stage whose model is not installed (`pose` without `OP_POSE_MODEL`'s files, `open_vocab` with no
  segmenter configured, a named `detector` that is not installed) is refused with `model_missing` on a write and served
  unavailable with the reason. A stored choice that later loses its model is not repaired: the job refuses the video
  with code `model_missing` (section 4.11) and the Processing page shows the row as unavailable.
- **`open_vocab`** needs an active open-vocabulary set; with none it is a no-op and the row says "No prompt set is
  active" (served), as `region` does for photos.

Video-only functions (each raising the core's `ChoiceError(reason, stage)`): `resolve_video_choice(*, preset |
stages, detector, classes, sample_every_s, faces_allowed, facts)`, `stored_video_choice(stored, *, faces_allowed,
facts)`, `stored_video_form`, `narrow_video(choice, override)` (ingest-time, section 4.4), `engine_tasks(choice) ->
EngineTasks(object_model: str | None, classes, faces: bool, sample_every_s)`, `still_branches(choice) ->
tuple[Branch, ...]` (the photo-engine branches each still runs: `embed_frame`, `ocr`, `faces` + `face_embed`, from
VC7 `pose`, and always `signals`), and `reanalysis_plan` (section 4.5).

Words: the video stage labels, descriptions, preset texts and effects are a video section of
`src/domain/processing_words.py` (one words module for the Processing page; refusal sentences are shared), and the
existing words test iterates both families.

Video effects (served, about new analyses):

| Feature | Needs | Sentence when off |
|---|---|---|
| `video_objects` | detect | "Objects are not found in newly analyzed videos, so they cannot be searched by class or sent for labeling." |
| `video_people` | faces | "Faces are not found in newly analyzed videos, so People does not grow from them." |
| `video_meaning` | embed_frame | "Newly analyzed videos cannot be found by meaning." |
| `video_text` | ocr | "Text in newly analyzed videos is not read, so it cannot be searched." |
| `video_poses` | pose | "Poses are not found in newly analyzed videos." |
| `video_prompts` | open_vocab | "Your prompt set is not run on newly analyzed videos." |

### 4.2 Where the choice lives, and reproducibility

- **Library default for videos:** new column `project_settings.video_processing` (JSONB, nullable; `NULL` is the
  `full` default), stored as `{"preset", "stages": {stage: bool} (every stage but faces), "detector": str | null,
  "classes": [str], "sample_every_s": float, "keep_stills": bool}`, under the settings row's one revision. Read and
  written by the existing `processing_store.py`, generalised over the column and family (it reads the row
  `for_update=True` and writes with `settings_repo.put_settings(changes=...)` under `expected_revision`);
  `clone_settings.py` copies it. A stored document that breaks the rules is refused with `ChoiceError`
  (`stored_malformed` or the rule), never repaired: the analysis of that library's videos refuses them with code
  `video_choice_invalid` and the page shows the refusal. A library only: a workspace never holds videos (VF5), so the
  routes answer the library guard's refusal (`require_library`).
- **The video's own choice:** new column `library_videos.requested_choice` (JSONB, nullable). `NULL`: the video follows
  the library default. Set by `POST {L}/videos/analyse` with a `choice` (section 4.3), by a per-file choice on upload or
  in a manifest (section 4.4), cleared by `choice: {"library_default": true}`. It stays with the video: the nightly
  re-check (`recheck.requeue_outdated`) and any later re-analysis use it.
- **What the stored windows were made with:** new columns `library_videos.analysed_choice` (JSONB: the resolved choice
  plus the model names that run: object detector, face pair, encoder, OCR spec, pose model),
  `library_videos.analysed_stages` (`text[]`) and `library_videos.sample_every_s` (`real`; `NULL` reads as 2.0,
  analyzed before choices were recorded). They are written **in the transaction of a run's first window** (with the
  reset below), so they always describe the frames that are stored, and a later job of the same run reads them;
  `finish_video` sets `analysed_at` as today.
- **The reset moves into the first window (card check VC6-1).** `reset_to_pending` (the analyze route, the library
  backfill, the nightly `requeue_outdated`) no longer drops anything: it sets the `video_analysis` ledger row
  `pending` and the new flag `library_videos.reanalyse_from_zero` (`boolean NOT NULL DEFAULT false`), in one
  transaction, and the video keeps every stored output and stays searchable. The job, for a flagged video, starts at
  0 s with a fresh `State`, does every check it can refuse on (effective choice valid, models installed, a capable
  ready replica, section 4.11) **before** anything is deleted, and only in the transaction that stores the run's
  first window runs today's `reset_for_analysis` statements (frames but those holding a person-confirmed face, their
  faces, text lines and vectors, object tracks, still boxes; `analysed_at`, `analysed_to_s`, `poster_t_s` cleared),
  writes `analysed_choice`, `analysed_stages`, `sample_every_s`, clears the flag, moves the `face_detector` row to
  `pending` and forgets `face_grouping` (the two ledger writes `reset_to_pending` does today), and stores the window.
  A refusal, an engine outage or a failed job before that commit leaves the video exactly as it was. The still files
  of the dropped frames are deleted after the commit through the window's existing `to_delete` list (card check
  VC7-11). During the run the outputs past the analyzed point are absent until the run reaches them, as today from
  the request on. Readers that took `analysed_at IS NULL` as "being analyzed" are checked by the lane (`rg
  "analysed_at IS NULL|analysed_at is None" src`); `outdated_videos` and the backfill selector add `NOT
  reanalyse_from_zero`, so a flagged video is not opened twice.
- **Resolved once per run, persisted (card check VC6-3).** The job resolves the effective choice (through
  `reanalysis_plan`, 4.5) only when the run starts from zero (`reanalyse_from_zero` or `analysed_to_s` null or 0);
  otherwise it reads `analysed_choice` from the row, written with the first window. A new job for a half-analyzed
  video (the previous one failed or was lost: a new job has an empty checkpoint) therefore keeps the run's task set
  even if the library default changed in between; the job checkpoint (`State.wire`) is not the source.
- **Per-video spacing (finding 5, card check VC6-4).** `shown_span(start_s, end_s, step_s)` and `gap_s(step_s) = 1.5 *
  step_s` (replacing `moments.GAP_S`); `spans_of_frames(frames, why, step_s)`. The reads that feed them select
  `coalesce(library_videos.sample_every_s, 2.0)` in their own statement (a join on `uq_library_videos_photo`, no query
  per row) and carry it in their row types: `src/db/repos/video_moment_reads.py` (`frames_by_key`, `frames_matching`,
  `frames_matching_sql`, `frames_with_words`), `video_object_reads.py` (`best_tracks`, `best_tracks_sql`,
  `tracks_of_video`, `spans_of_classes`, the `ObjectTrack` row), `video_people_reads.py` (`person_tracks_in`, the
  `PersonTrack` row) and `video_highlight_reads.py` [U: the lane checks whether its rows reach `shown_span`; if not,
  it is left alone]. Consumers: `moments.py`, `list_moments.py`, `objects.py`. `video_highlight_cuts.MIN_SPAN_S` (3 s,
  highlight length) is a different constant and stays.
- **Dispatcher.** Unchanged: it queues `image_id` and `priority` from `pending` rows. Every way a video's task set can
  be unrunnable ends in a **refusal** (`Refused(code)`: ledger `failed` with the code, shown on the video and in the
  Processing view's `waiting`), so it leaves the dispatcher's walk and takes none of its budget (card check VC6-2):
  `video_choice_invalid`, `model_missing`, `video_engine_lacks_tasks` (no ready replica runs the set, for example
  `find_in_videos` with only the C++ engine), `video_tasks_rejected` (the engine answered `INVALID_ARGUMENT` to the task
  statement, or `FAILED_PRECONDITION` `too_many_detectors`, or `model_not_loaded` after the one reload). A plain
  engine outage keeps today's backoff. Way out: the nightly check gains `reopen_choice_refusals` (called from
  `src/services/library/health_report.py` beside `requeue_refusable` and `requeue_outdated`): keyset pages over a new
  partial index `ix_analysis_ledger_reopen` (`(project_id, kind, photo_key)` where `state IN ('failed', 'skipped')`
  and `reason` in the reopenable codes and `would_drop_outputs`, section 4.5), one statement per page,
  `REOPEN_PER_NIGHT = 1000`; it resolves each distinct effective choice of the page once (the library document once; a
  video's `requested_choice` in the page's own select) against the facts and the replicas' `Status`, and sets
  `pending` the rows whose cause is gone. A person's "Analyze again" re-opens at once. The Processing `PUT` and
  preview serve, per stage row, an `engine_note` when no answering replica runs the set ("No video engine here can run
  this; videos will wait"), read from the replicas' `tasks_version` with the client's bounded `Status` call.
  Query-plan tests as the app role.

### 4.3 Routes, wire models and contract

The wire models are added to the existing `src/schemas/curation/processing.py` (all `extra='forbid'`), and
`StageRow`, `PresetOption` and `BackfillStep` become Pydantic generic models over the stage type
(`StageRow[ProcessingStage]` for photos, `StageRow[VideoStage]` for videos; same fields):

- `VideoStages` (one `bool` per `VideoStage`), `VideoChoiceBody {preset | stages, detector, classes,
  sample_every_s, keep_stills}` (exactly one of `preset` and `stages`), `VideoChoiceUpdate` (`VideoChoiceBody` +
  `expected_revision`), `VideoChoiceView {preset, stages, detector, classes, sample_every_s, keep_stills, revision,
  stage_rows, presets, effects, detectors: list[DetectorOption{model, label, classes, default}], intervals:
  list[float], not_followed: list[str], waiting: list[VideoWaiting{reason, sentence, videos}], backfill}`; a stage
  row carries `engine_note` (4.2).
- The video family's backfill step is its own shape, `VideoBackfillStep` (`action: 'videos_reanalyse'`, `request:
  VideoBackfillRequest {missing_stage}`), never a field of the photo `BackfillStep`; VC1 defines it and the empty
  `VideoChoiceView.backfill`, and VC6 serves it (card check VC6-5).
- `VideoAnalyseRequest` in `src/schemas/curation/library_video.py`: `{selection: LibrarySelection | None,
  missing_stage: VideoStage | None, choice: VideoChoiceBody | LibraryDefault | None, confirm_losses: bool = False}`,
  exactly one of `selection` and `missing_stage`; `LibraryDefault = {library_default: Literal[True]}`; `choice` `None`
  keeps each video's own stored choice. `missing_stage` selects the library's analyzed videos whose `analysed_stages`
  lack the stage and whose `requested_choice` is `NULL` (the backfill, 4.5); it takes no `choice` and no
  `confirm_losses` (an automatic path never confirms).
- The answer `VideoAnalyseStarted` extends `JobRefWire` (its fields unchanged, so callers reading the job keep working)
  with `videos: int` (opened) and `skipped: list[ReanalysisLoss{kind, stage, sentence, videos}]` (videos left alone
  because a re-run would drop or replace stored outputs; for `missing_stage` they are also recorded in the ledger,
  4.5). The preview answer `VideoAnalysePreview {videos, losses}` has the same loss rows.

| Method and path | Body | Answer | Errors |
|---|---|---|---|
| `GET /curation/projects/{project}/processing/video` | none | `VideoChoiceView` | library guard |
| `PUT /curation/projects/{project}/processing/video` | `VideoChoiceUpdate` | `VideoChoiceView` with `backfill` for stages turned on | 422 `processing_invalid` `{reason, stage, sentence}`; 409 `revision_conflict` |
| `POST /curation/projects/{project}/processing/video/preview` | `VideoChoiceBody` (`READ_ONLY_POST`) | `VideoChoiceView` of the proposal, nothing written | 422 as above |
| `POST /curation/projects/{project}/library/videos/analyse` | **`VideoAnalyseRequest`** (was a bare `LibrarySelection`) | `VideoAnalyseStarted` | as today, plus 422 `processing_invalid`; 409 `reanalysis_drops_outputs` with the served losses when a selection's re-run would lose outputs and `confirm_losses` is false |
| `POST /curation/projects/{project}/library/videos/analyse/preview` | `VideoAnalyseRequest` (`READ_ONLY_POST`) | `VideoAnalysePreview`, nothing written | 422 as above |

- The three `processing/video` routes go in the existing `src/routers/curation/processing.py` (thin handlers over
  `processing_store` and `processing_view`); the two `videos/analyse` routes stay in
  `src/routers/curation/library_video_analysis.py`.
- The `analyse` route checks the choice (4.11) and the losses **before** it flags anything, then stores `choice` as
  each chosen video's `requested_choice` in the same transaction as `reset_to_pending` (which now only flags, 4.2). An
  explicit re-analysis may name **any** set the library can run (a person's explicit ask, as plan 10 section 3.9
  allows a reprocess scope the choice has off), within the two privacy ceilings: `faces` (section 4.1) and, when
  built, `plates` (the plate-text policy). It never drops a stored output unasked (4.5).
- Callers of the changed body and answer move in the same commit, no shim accepting the old body (finding 18):
  `scripts/release/acceptance_phases_library.sh` (`{"selection": {"image_ids": [...]}}`),
  `scripts/bench/_video_eval_names.py`, `scripts/bench/live_checks/rows_video.py`, the tests listed in 1.1, the
  `pyproject.toml` layering line (which then names `src.schemas.curation.library_video`, `VideoAnalyseRequest`), and
  `docs/CURATION.md` (its sentence on `POST .../videos/analyse` gains the choice, the losses confirmation and that the
  stored outputs stay until the new run's first window).
- `ProcessingView.linked` (`processing_view.py` `_linked`): the `video` row serves `on` (whether any video stage is
  on) and the sentence from the video choice, and links to the new video section; `LINKED_VIDEO` in
  `processing_words.py` is replaced, not kept.
- `VideoDetail` (`src/schemas/curation/library_video.py`) gains `analysed_with: AnalysedWith | None` (stage labels,
  detector, interval, kept stills, and `differs_from_library: bool`; "Analyzed before choices were recorded" when
  `analysed_choice` is `NULL`).
- `make contracts`; commit `contracts/` with each route or wire change.

### 4.4 Per-file task sets for images and videos at ingest

- **Rule: narrowing.** A file's set narrows the run's set, which narrows the project's choice (`narrow`). An ingest is
  an automatic path: the project choice is the ceiling that says what this project may spend card time and storage
  on, and what its effects page promises. A widening is an explicit re-analysis afterwards (photos: `POST
  .../reprocess` with `scopes`; videos: `POST {L}/videos/analyse` with `choice`). Owner question 2.
- **Upload (finding 23).** Only `POST /curation/projects/{project}/ingest/upload` takes per-file sets: it is
  `Dialect::Curation` in `engine/crates/op_ingest/src/upload/core.rs`, the route the frontend uses for libraries and
  workspaces (`frontend/src/lib/api_ingest.ts`). Its `text_fields()` gains `stages_by_file` after `stages` (the order
  FastAPI validates the Python form in; the Python upload route's `Form` parameters follow the same order). The core
  dialects (`CoreSingle`, `CoreBatch`: `POST /ingest`, `POST /ingest/batch`) keep their `enable_*` switches and refuse
  the field as unknown, as today. The direct-to-bucket upload (`/uploads/direct`) keeps the run-level set.
  `stages_by_file` is a JSON object from the file part's 0-based send index to `{"stages": StageOverride}` (VC2a) and
  later `{"stages", "video": VideoChoiceBody}` (VC2b); unknown keys, an index with no file, or a value that is not an
  object answer 422 before any byte is stored. It follows the existing `stages` part through `op_ingest/src/upload/`
  (`core.rs`, `form.rs`, `intake.rs`, `sink.rs`) and `op_api/src/upload/{wire,sink}.rs` (plan 10 review item 8;
  follow `run_id`). `UploadedPhoto` (`src/schemas/curation/internal_ingest.py`) gains `stages: StageOverride | None`
  (VC2a) and `video: VideoChoiceBody | None` (VC2b).
- **Bulk manifest.** A JSON Lines manifest line may carry `"stages"` (VC2a) and `"video"` (VC2b) beside its path
  (`src/services/curation/bulk_ingest/source.py` `_manifest_entry`); the bulk sender (`bulk_ingest/sender.py`) forms
  batches of one stage set each, so a batch body never mixes sets and the resume key keeps its set.
- **Grouping.** `uploaded_ingest.py` groups a request's photos by effective set (the canonical sorted override) and
  runs one recipe per group (`project_recipe(stages)`); at most `MAX_STAGE_SETS_PER_REQUEST = 8` distinct sets per
  request, else 422 `too_many_stage_sets`. Results are reassembled by position. The engine already takes a plan per
  photo call and batches per model, so photos with different sets share a model batch only for the models both use.
- **Videos at ingest (VC2b).** A file's `video` choice is resolved against the library's video choice with
  `narrow_video` and stored as the registered video's `requested_choice` by `register_landed_videos`
  (`src/services/library/video/uploads.py`); its analysis runs later as today.
- **Sources** (`IngestSourceRequest`) keep their one run-level override; no per-file set for a watched folder.

### 4.5 Changing a choice: stored data, backfill, re-analysis that never drops outputs

Plan 10's rule carries over and is now enforced for videos too: turning a stage off never deletes or rewrites stored
data; turning one on offers a served next step.

**Re-analysis keeps every stored stage (finding 2).** A video's frames are the spine of all its outputs (faces, text
lines, vectors and still boxes hang off `video_frames`; a new pass samples new frames), so a stage-scoped reset would
leave two frame sets per video. Instead, every re-analysis, explicit or automatic, runs the **union** of the asked set
and the stages already stored. The pure function (VC1, `video_choice.py`):

```python
@dataclass(frozen=True)
class ReanalysisLoss:
    kind: Literal['stage_not_runnable', 'faces_off', 'detector_replaced', 'classes_narrowed']
    stage: VideoStage

def reanalysis_plan(asked: VideoChoice, stored_stages: frozenset[VideoStage] | None,
                    stored_choice: Mapping | None, *, faces_allowed: bool, facts: VideoFacts,
                    ) -> tuple[VideoChoice, tuple[ReanalysisLoss, ...]]
```

- `run.stages = asked.stages | (stored_stages & runnable)`, where `runnable` is what the library can run now (built,
  installed, under the faces ceiling). `run.detector` is the asked one when `asked` names `detect` with a detector,
  else the stored one (`analysed_choice.detector`; the default for a video analyzed before choices were recorded);
  `run.classes` likewise; `run.sample_every_s` is the asked interval (outputs are made again at it; not a loss).
- Losses: a stored stage that is not runnable now (`stage_not_runnable`: its model gone or not built; `faces_off`: the
  faces ceiling is now off), a different detector for stored `detect` (`detector_replaced`: the old detector's tracks
  are replaced by the new one's), and `classes` narrower than the stored ones (`classes_narrowed`).
- **Explicit** (`POST {L}/videos/analyse`): `.../analyse/preview` serves the losses with sentences and counts; the
  route answers 409 `reanalysis_drops_outputs` with the same list unless `confirm_losses` is true. Faces dropped
  under `faces_off` follow the existing reset (frames with a person-confirmed face stay, as `_DROPPABLE` does today).
- **Automatic** (the library-default backfill below, `recheck.requeue_outdated`, `reopen_choice_refusals`): a video
  whose plan has a loss is not flagged; it gets a ledger row kind `video_reanalysis`, `skipped`, reason
  `would_drop_outputs` (ledger kinds have no check), which the outdated read and the backfill selector exclude by an
  anti-join, so a skipped video costs no scan the next night (card check VC6-8), and which `reopen_choice_refusals`
  deletes when the plan has no loss any more (faces back on, model installed). The count is served (the analyze
  answer's `skipped`, the Processing view's `waiting`: "N videos were not analyzed again because that would remove
  stored results"); nothing automatic ever confirms. This changes `requeue_outdated` for one case: an outdated video
  whose stored faces are now past the ceiling stays outdated instead of losing its faces (purging faces is
  `./openprocessor faces purge`, a separate explicit action). The night's budget (`OUTDATED_PER_NIGHT`) counts
  skipped videos too.
- The job applies the same union at resolve time (it reads `analysed_stages` and `analysed_choice`, which stay until
  the run's first window), so a video's `requested_choice` stays the person's ask and the run never drops what is
  stored; the losses were checked before the flag was set, and the job re-checks them and refuses
  (`would_drop_outputs`, ledger `failed`, re-openable) if they changed since (a model removed in between).
- Removing a stage's stored output on purpose is not a re-analysis and is not built here.

**Backfill.**

- **Photos:** `pose` backfill is a new reprocess scope `pose` with the `analysis_skipped=['pose']` selector (ledger
  kind `pose`, reason `stage_off`, written at ingest while the stage is off). `open_vocab` backfill (finding 21): new
  photos with the stage off get an `open_vocab` ledger row `skipped`/`stage_off` (with `STAGE_OFF_REASON` from
  `src/domain/staged_analysis.py`); photos stored before have no row. The reprocess filter's `open_vocab_status` gains
  the wire selector value `not_run` (a selector, not a stored status: `OpenVocabStatus` is unchanged): no
  `open_vocab` ledger row (`NOT EXISTS` on the ledger primary key `(photo_key, kind)`) or a `skipped`/`stage_off` one.
  The lane reads `reprocess_targets.py` for how `open_vocab_status` builds its clause; a query-plan test as the app
  role.
- **Videos:** a stage turned on in the library default serves one `BackfillStep{stage, sentence, videos, action:
  'videos_reanalyse', request: {missing_stage: stage}}` (4.3): the route opens the library's analyzed videos whose
  `analysed_stages` lack the stage and whose `requested_choice` is `NULL` (a video with its own choice is left alone),
  through `reanalysis_plan` (so the run is the new default plus what each video stores, and a video with a loss is
  skipped and recorded). Opening only flags (4.2): nothing is dropped until each video's first new window, so turning
  a stage on never empties the library's search, people or text. The whole video is
  analyzed again, because every video stage needs a decode pass and the kept stills are only a few (`_keep`). Owner
  question 12.
- The selector (`src/db/repos/video_dispatch_reads.py`, new `videos_missing_stage`) reads the library's videos in
  keyset pages by `photo_key` with `analysed_at IS NOT NULL AND NOT reanalyse_from_zero AND requested_choice IS NULL
  AND NOT (analysed_stages @> ARRAY[:stage])` and the anti-join on `video_reanalysis` `skipped` rows, on the
  `uq_library_videos_photo` index (a video never analyzed has `analysed_stages` `NULL` and is excluded on purpose: its
  first analysis runs the default anyway), at most `MAX_VIDEOS` (1,000) per request, the bound `reanalyse.start`
  already has; a query-plan test runs it as the app role.

### 4.6 Pose, for photos and video

- **Model and loading (finding 3, photo side).** New setting `OP_POSE_MODEL`, read once as
  `TritonModelConfig.POSE_MODEL` in `src/config/settings.py`, default `yolo26_small_pose` (lane VC4b confirms the name
  against `export/model_sources.py`'s naming and adds the `Source` for Ultralytics' `yolo26s-pose.pt`, asset `v8.4.0`,
  and a `Recipe`), in a new install group `pose` (`scripts/lib/model_groups.sh`), not preloaded (`OP_MODEL_PRELOAD`
  unchanged). It loads on first use whatever `OP_MODEL_ON_DEMAND` says: `loads_on_demand` in
  `src/clients/model_residency.py` returns true for `opt_in_models()` = `{POSE_MODEL}`, beside
  `inactive_encoder_models()` (the same documented rule: a model outside the preload that a choice may name). The photo
  path's `load_unloaded(plan_models(plan))` in `engine_inference.py` then loads it before the call, and
  `call_reloading` covers an idle unload. Video stills go through the same photo engine, so the same path covers them.
- **Engine branch `pose`.** Added to `EngineBranch`, `BRANCH_OUTPUTS` and `BUILT_BRANCHES`
  (`src/domain/frame_engine_wire.py`, the one definition the contract is generated from), to `Branch` and
  `ALLOWED['library_ingest']` and `ALLOWED['curation_ingest']` (`src/domain/processing_plan.py`), to the contract
  generator (`scripts/codegen/frame_engine_contract.py` `STAGES`, `STAGE_BRANCH`: a clock stage `pose` mapped to branch
  `pose`; it reads the Python lists) and to the Rust plan parser (`wire/plan.rs` `PoseSpec {model, input_size, fill,
  suppression}`, reusing `SuppressionSpec`). The YOLO family serves `Task::Pose` (`models/yolo.rs` `with_shapes`
  accepts a pose manifest; detect stays the default; segment is still refused; the detect branch still refuses a
  pose model's answer), `models/rows.rs` decodes rows of `[x1, y1, x2, y2, score, class, kpts...]` (the `yolors`
  head's `RowsExtra`); the branch (`branches/pose.rs`, new) letterboxes the oriented photo like `detect` and answers
  `pose_boxes` `[n, 4]` and `pose_keypoints` `[n, K * 3]` normalized to the displayed photo (`x`, `y` in 0 to 1,
  visibility 0 to 1), `pose_scores` `[n]` and `pose_classes` `[n]`; `K` is the manifest's `kpt_shape[0]`. YOLO26 pose
  is one-to-one (no NMS); YOLO11 pose uses the K10 NMS tail, both already in `yolors`.
- **Crops and vectors in the same decode (finding 13, photos).** When a plan runs `pose` with `embed_crops` (or
  `crops: inline`), the engine's crop list is the detect boxes followed by the pose boxes (the pose boxes alone when
  the plan runs no `detect`; `v8-pose-crops` made the plan rules and the photo phases accept that, and `embed_classes`
  and `if_detected`, which name the detector, still need `detect`): `crop_jpegs` and
  `crop_embeddings` hold the detect rows first, then the pose rows, in answer order. So a pose item gets its crop and
  its crop vector in the photo's one decode, and the ingest commit places it in the serving partition (`place_new`),
  like a detector's item. [U: the lane reads the photo phase's rounds (`frame_engine/src/photo/rounds.rs`,
  `calls.rs`, `phases.rs`) first; if pose rows cannot feed the crop round without a new round, stop and report: the
  fallback is that the ingest stores pose items `deferred` and embeds them with `reembed_items` in a follow-up, which
  needs a design pass.]
- **Serving placement (finding 15).** The Rust executor is the reference. TensorRT placement for a pose model
  (`families.rs` `place_yolo`, `models/trt/needed.rs` and its golden `engines_needed_cases.json` through
  `scripts/codegen/frame_engine_trt_goldens.py`, `export/trt/build_engines.py`) is in VC4b: rows of `6 + 3K`
  channels. If the TensorRT path needs more than a rows channel count, the pose model is placed on the Rust executor,
  that is recorded in the commit, and no TensorRT pose engine is built in this plan.
- **Parity bar.** `02_sources.md` has FP32 figures and no key-point bar. VC4b proposes the bar row in `02_sources.md`
  section E: key points 1e-3 px and visibility 1e-4 against the `yolors` reference in FP32 (the box bar's tolerance,
  above the measured 5.6e-4 and 5.8e-4 px), citing those measurements; FP16 and TensorRT have **no bar yet**: the wave
  measures them on GPU 2 and records the figures, as the YOLO26 FP16 row is recorded today.
- **Photo storage.** Pose rows are items like a detector's (the rule of `ingest_detector_items.py`: "every detector
  keeps all of its own boxes"; a pose box with no partner is a new item of its own, and the item's detections say
  which model found each box). Each is written through `index_items` with the pose model as its detector (an analyzer
  of the existing kind `detector`, its config the `PoseSpec`; no closed list changes, finding 9) and a class opinion
  by name (`person`, from the pose model's manifest class names), never a raw index. The key points go in a new
  column `detections.keypoints` (`real[]`, `CHECK (keypoints IS NULL OR cardinality(keypoints) % 3 = 0)`), beside
  `mask_polygon`. A machine pose never overwrites a human- or
  import-validated class or box (the fold lock rule is untouched). A pose box that pairs at overlap (IoU) with an
  existing item, by the record's claim matcher (`src/domain/claim_match.py`), joins that item through the fold
  instead of making a second person item (decided after the VC5 review): an item a person or an import validated
  keeps its class and box and gains the key points; only a pose box with no partner is a new item.
  `tests/db/test_import_record.py` pins it.
- **Key points on the wire (finding 10).** The path `mask_polygon` takes: `src/db/models/items.py`
  (`Detection.keypoints`), `src/db/repos/item_records.py` (`DetectionRecord.keypoints`, read beside `mask_polygon`),
  `src/services/curation/ingest_objects.py` (the write from the item's fields), `src/services/curation/wire_record.py`
  (the serializer: `keypoints` as a list of `[x, y, v]` triples; `src/services/curation/wire.py` is the one
  serializer module, so the lane checks which of the two maps the item fields and writes there),
  `src/routers/curation/_item_models.py` (`keypoints: list[list[float]] | None = None`), `make contracts`
  (`contracts/json/item_wire.json`, `contracts/openapi/curation.json`, `contracts/ts/curationWire.ts`), and a
  contract test that a pose item's wire carries its triples. `src/db/migrations/schema_0010/results.py` is a released
  migration's DDL and is not edited: the column comes from 0078.
- **Choice.** Photo stage `pose` (both kinds; needs nothing), off in every preset. Effect `poses`: "Poses are not
  found in new photos." Ledger kind `pose` (`done`, or `skipped`/`stage_off`). Reprocess scope `pose`.
- **Video.** `pose` runs in the still plan only (from VC7, which stores its rows): each sampled still's pose rows are
  stored as still boxes (section 4.10, source `pose`). Per-frame pose is not built: it would be a third detector per
  frame with no reader for per-frame key points (labeling reads stills), and plan 06's budget has no room for it at 16
  videos. Owner question 4.
- **Use.** Labeling: the item view draws the skeleton (COCO's 17-point edges, a constant in the frontend's drawing
  module, read-only); the boxes are labeled like any item and clustered by their crop vectors. Library: an item filter
  `has_pose` [U: the lane checks the item filter specs in `src/services/curation/review_filter_specs.py` and adds the
  spec the way `mask_polygon`-based filters are added, if any; else a plain `keypoints IS NOT NULL` spec]. No pose
  search. Export and training of key points: owner question 5 (the stored layout is the Ultralytics label layout, so
  the writer is a format step).

### 4.7 SAM 3, for photos and video

- **Photos.** The open-vocabulary pass becomes the photo stage `open_vocab` (both kinds; needs nothing; off in every
  preset). It runs at ingest when the stage is on and a set is active: `open_vocab_ingest.py` reads the stage instead
  of the set's `run_on_ingest`, which is deleted from the set body and every reader and writer: its schema
  (`src/routers/curation/_open_vocab_schema.py`, `_open_vocab_models.py`), router (`open_vocab.py`),
  `src/services/detection/open_vocab_set.py`, the sweep (`src/services/periodic/open_vocab_sweep.py`), the example
  (`examples/open_vocab/street_objects.json`), the frontend (`frontend/src/routes/p/[project]/settings/open-vocab/+page.svelte`,
  `frontend/src/lib/types_openVocab.ts`, `frontend/src/lib/openVocab/fixtures.ts`,
  `frontend/src/lib/contract/openVocabContract.test.ts`, `frontend/e2e/stubbed/test_open_vocab.py`), the guide
  (`docs-site/docs/guides/open-vocabulary.mdx`), `contracts/`, and the tests that name it (`rg -l run_on_ingest tests`).
  `CHANGELOG.md` past sections and `docs/releases/` stay as written.
- **Migration 0078 (finding 8).** A project whose active set has `run_on_ingest: true` gets
  `processing.stages.open_vocab = true`; every stored `processing` document gains `pose: false` and `open_vocab` (the
  shape check `stored_stages` requires every key); one `UPDATE` over `project_settings` (one row per project), as
  0074 did. The `run_on_ingest` key leaves every `config_revisions.body` of kind `open_vocab_set` by the 0071 method:
  `ALTER TABLE config_revisions DISABLE TRIGGER config_revisions_immutable`, select the bodies that hold the key, walk
  each in Python, write it back with `body_sha256` recomputed by `src.db.repos.config_base.body_sha256`, `ENABLE
  TRIGGER`. Active set revisions therefore get a new hash; the lane runs `rg "body_sha256" src` first and states in the
  module docstring that no stored copy of a hash elsewhere is compared with it (0071 found none) or rewrites it too.
  Output, labeling and the lock rule are as today.
- **Video.** SAM 3 runs on kept stills, in a follow-up job `library_video_open_vocab` (queue `open_vocab`, the
  `open-vocab-worker`), never per frame and never inline:
  - inline would stall the engine slot: a segmenter call is tens to hundreds of milliseconds per still and prompt
    set (`sam3rs` text prompt 6.9 ms after a 30.9 ms encode on an RTX 5090 in BF16; an A6000 is slower [U: measured in
    the wave]), against a still every 2 s for up to 16 videos;
  - per-frame SAM 3 tracking (`sam3rs` `Sam3::track`) takes clicks on frame 0 only, adds no object mid-video and runs at
    29 frames/s for one object on an RTX 5090: one video would take the segmenter's card, and a text prompt cannot seed
    it.
  - With `open_vocab` in the video's choice, `_keep` keeps every sampled still (bounded by `MAX_FRAMES_PER_VIDEO`, 900);
    the follow-up runs the active set on each through `segment_prompts_once` and writes still boxes (section 4.10,
    source `open_vocab`, the target's class name, `mask_polygon` when the target asks for masks). A segmenter outage
    leaves the stills unprocessed and the job retried (it raises before writing, the rule of `open_vocab_run.py`); the
    video's analysis is already done and stays done.

### 4.8 Plate reading on video (designed; built on the owner's yes)

A plate is read per vehicle **track**, not per still: the follow-up `library_video_plates` takes each ended vehicle
track's best still (`best_t_s`, `best_box`), and sends the still to the photo engine with the `region` branch and the
track's best box as `boxes` (the engine refuses `region` without `boxes`: `region_detector_needs_boxes`). The text is
stored per track under the plate-text policy (its mode, raw retention and purge). It needs the `detect` stage and a
vehicle class in the detector, and the policy not `off`. Not built in this plan's first lanes because: the storage
must join the plate-text purge and retention (privacy surfaces get the deepest review), and lane `v8-plate-names`
renames that whole vocabulary now (migrations 0075 and 0076). Owner question 9.

### 4.9 Engine: the video service runs each video's own tasks

**Proto** (`engine/video_engine/proto/video_engine_v1.proto`), additive only:

```proto
service VideoEngine {
  // Analyse, Status, Cancel unchanged.
  // Loads a detect model into this engine's repository for later Analyse calls. Runs outside any
  // video's slot; an engine that does not implement it answers UNIMPLEMENTED (the C++ engine).
  rpc LoadModel(LoadModelRequest) returns (LoadModelReply);
}
message AnalyseRequest {
  // ... fields 1 to 12 unchanged; `classes` (9) applies to the object detector named below
  // Whether this video runs an object detector (and object tracks).
  bool run_objects = 13;
  // The object detector by model name; required when run_objects, empty otherwise.
  string object_model = 14;
  // 2: this request states its tasks (run_objects, object_model, want_faces). The engine refuses any other value.
  uint32 tasks_version = 15;
}
message EngineStatus {
  // ... fields 1 to 10 unchanged
  // The highest tasks_version this engine runs; 0 for an engine that runs a fixed task set.
  uint32 tasks_version = 11;
}
message LoadModelRequest { string name = 1; }
message LoadModelReply { bool loaded = 1; }  // false: it was already loaded
```

- **Fail closed on two engines (VF4).** The Rust service answers `tasks_version = 2` in `Status` and refuses a request
  whose `tasks_version` is not 2 (`INVALID_ARGUMENT`, "the request does not state its tasks"), `run_objects` with an
  empty `object_model` (`INVALID_ARGUMENT` `object_model_missing`) and an `object_model` without `run_objects`
  (`INVALID_ARGUMENT` `object_model_without_objects`). There is no "version 0 means the old fixed set" path in Rust:
  every Rust client changes in VC3 (`src/clients/video_engine.py` and its callers, `tests/clients/_video_engine_fake.py`,
  `tests/library/_video_analyse_fakes.py`, `scripts/research/bench3/clients/video.py` with
  `tests/research_scripts/test_bench3_clients.py`, `tests/video_rig/drive.rs`, `tests/video_gate_device.rs`,
  `tests/video_analyse_device.rs`). The C++ engine is not edited: it answers 0 and has no `LoadModel`. The Python
  client sends a stated request (fields 13 to 15 set) only to a replica answering `tasks_version` 2; to a replica
  answering 0 it sends only the **fixed set** (detect on with the default detector, `classes` empty; faces and any
  interval, which fields 7 and 10 already carry), with fields 13 to 15 unset. `pick_replica(statuses, stated)` filters
  by that, so a choice the C++ engine cannot run never reaches it.
- **Models (finding 3).** The video service **keeps** loading its two default models at start (`wiring.rs`
  `load_models` stays) and `ready` stays tied to them, so the default request is served exactly as today. Any other
  object detector is loaded through `LoadModel`: the service checks the manifest is a detect model
  (`INVALID_ARGUMENT` `object_model_not_detect`), refuses a name past the bounded facts map (`MAX_VIDEO_DETECTORS =
  8`, `FAILED_PRECONDITION` `too_many_detectors`), and calls the same `repository.load` that `load_models` calls, under
  the client's deadline (`LOAD_TIMEOUT_S`, 120 s). The call is per replica, so no mapping from a video replica to a
  KServe control address is needed. No load happens inside a request (a load captures graphs for seconds and would
  hold the slot). The Python job (VC6) calls `load_model` on the picked replica when `Status.models` does not show the
  resolved object model ready, and once more on `model_not_loaded` (an idle unload between the two calls; the frame
  engine's idle-unload tick may unload a non-default detector); a second `model_not_loaded` is the refusal
  `video_tasks_rejected` (4.2).
- **Where the refusals live (card check VC3-1).** `Analysers::create` runs inside the per-video `analyse()`, after
  admission, the source open and the decoder; its error becomes `StopCause::Fault` and `Status::internal`. So the task
  checks do not go there: a new `Analysers::check_tasks(&request) -> Result<(), TaskRefusal>` (reading the bounded
  facts map and the repository's readiness, no I/O beyond them) is called by the handler (`service.rs`
  `VideoService::analyse`) right after `check_request` and the readiness check, **before** `admission.acquire`: the
  task statement (`INVALID_ARGUMENT`), a model that is not a detect manifest (`INVALID_ARGUMENT`
  `object_model_not_detect`; `models::object_detector` gains the manifest `task` check, reading
  `yolors::manifest::Manifest.task` and treating `None` as detect, as `models/yolo.rs` does), and a model that is not
  loaded (`FAILED_PRECONDITION` `model_not_loaded: <name>`). A refused request takes no slot, opens no file and touches
  no other video. Pose and every still-plan model go through the photo engine (section 4.6), not this path.
- **Per-request analyzer.** `AnalyserConfig` splits into the shared part (tracker, face model, intervals, DCF tables)
  and the per-video part, built in `EngineAnalysers::create` from the request: `objects: Option<ObjectModel>` and its
  `labels`. Detector facts (`models::object_detector`: input size, class names) are read once per model name into the
  bounded map held by `EngineAnalysers`. `Analysers::labels()` and `max_shadow_tracking_age()` become functions of the
  request (the trait implementations in `video/service/tests.rs` and `video/service/tests/stages.rs` follow; the
  `WindowBuilder::new` call in `service.rs` passes the video's labels), and `counted_shadow_age` counts only the
  detectors the video runs. The face tracker class id (`face_class`, one past the labels) follows the video's labels.
- **Calls only for chosen models.** `DecodeHalf::ticket` sets `Ran.objects` (`video/stage.rs`) only when the video has
  an object model and `Ran.faces` only when `want_faces`; the submit path (`object_canvas`, the object call at `model:
  &self.config.objects.name`) reads the video's own config. A video with neither detector submits no model call at all.
  `ticket_cap` and `ring_target` keep using the detector frame interval (`OP_VIDEO_OBJECT_INTERVAL`, a deployment
  setting), not `sample_every_s`: nothing per request changes them.
- **No tracker for a video with nothing to track (card check VC3-2).** The default tracker is NvDCF, so `config.dcf`
  is `Some` and `DecodeHalf.visual` is true for every video today, and `ticket()` converts every frame (`ran.any() ||
  self.visual`). For a video that runs neither detector, `visual` is false (no correlation filter is built for it, the
  track half steps nothing), and a frame is converted only when a still is due.
- **Stills with no detector.** `StillSchedule` (`video/sampling.rs`) takes a still at each mark from **any** shown frame
  when the video runs no detector (with a detector, the rule stays "first inferred frame at or after the mark", so the
  default request's stills are bit-identical to today's). The decode side then converts a frame only when a detector
  runs, the visual tracker needs it, or a still is due.
- **`Status.models`** lists the default object model, the face model and every model loaded through `LoadModel`, each
  with its ready state from the repository (`engine_built`).
- **Batching and scheduling of mixed sets.** Unchanged mechanism, now exercised: each video submits only its models'
  calls, each model's queue round-robins its owners (`Card::next_owner`, A1), and a batch is one model's rows. Video A
  (OCR only) submits no engine call; B (objects) and D (faces + objects) share the object detector's batches; D alone
  uses the face detector's; C's SAM 3 runs on the segmenter's card in its follow-up. Admission by bytes, the look-ahead
  (`ticket_cap`, `ring_target`, now from the video's own interval) and the slots are per video as today. The shared
  batch is `gpu_sched` behavior; it is proved on the GPU row (section 7 row 2), not offline.
- **Failure isolation unchanged.** A refused request (`model_not_loaded`, `object_model_not_detect`, a bad task
  statement) fails before admission and touches no other video; a fault inside one video's run ends that call only
  (plan 06b section 5). A `LoadModel` that fails answers its caller only.
- **Metrics.** None: `video/metrics.rs` has no Prometheus series for the video (they are plan 05's P7.5), so the task
  set gets no label in this plan (card check VC3-6); the run log line names the task set.

### 4.10 Video outputs into labeling

- **Kept stills only when asked (card check VC7-7).** The video choice carries `keep_stills` (served as "Keep stills
  for labeling"; preset `label_objects` sets it, `full` and `find_in_videos` do not; `pose` and `open_vocab` need it,
  so a set naming either has it on, served). With `keep_stills` off nothing below is stored and `_keep` keeps exactly what it keeps today, so the default
  analysis is unchanged (section 8, GPU row 1). With it on, `_keep` also keeps every still that has a still box (and
  every still when the choice has `open_vocab`, 4.7), up to `MAX_FRAMES_PER_VIDEO` (900). Size: one kept still is one
  `video_keys.still_file` JPEG [U: the lane reads the still encode size in `video/stills.rs` and states the bytes
  per still in the card's commit; at a few hundred KB a 10-minute video at 2 s keeps about 300 stills, tens of MB].
  Owner question 7.
- **A boxed still is never deleted as a superseded pick (card check VC7-6).** `Pick` gains `boxed: bool` beside
  `face`; `Carry.deletable` keeps a pick that is `face or boxed`; `_keep` passes `boxed=bool(boxes)`. `Pick.wire` writes
  `boxed`, `Pick.load` reads it with `False` when absent (an older checkpoint holds no boxed still, so `False` is its
  true value, not a compatibility default). Red test: a boxed poster candidate replaced by a better still keeps its
  file.
- **Per-still boxes are stored (VF2), only with `keep_stills`.** New table
  `video_still_boxes`: `still_box_key bigint identity` (PK), `project_id` (project column, RLS and grants like every
  project table: follow `video_object_tracks` in `src/db/migrations/schema_0037/tables.py`), `photo_key` (the video),
  `video_frame_key` (FK `video_frames`, `ON DELETE CASCADE`), `source` (`CHECK` in `object`, `pose`, `open_vocab`),
  `ordinal smallint` (the box's place in the still's answer), `track_no int NULL`, `class_name text` (by name; the
  registry's spelling through `ensure_detector_classes`, as `_class_names` does for tracks), `analyser_id` (FK
  `analysers`), `box real[4]`, `score real`, `keypoints real[] NULL`, `mask_polygon real[] NULL`; unique
  `(video_frame_key, source, ordinal)`, index `(photo_key, video_frame_key)`. **Idempotent (card check VC7-5):**
  `store_window` deletes the window's frames' still boxes of the sources it writes, then inserts, in the window's one
  transaction, so a frame kept through a reset (a person-confirmed face) or a replayed window never holds two sets;
  the SAM 3 follow-up does the same for `open_vocab` per frame. Analyzer per source (card check VC7-8): `object` uses
  the analyzer row the job already resolves for its object tracks (`analyse_ports.py`, the `get_or_create_analyser`
  call for `video_object_tracks`; the lane names it in the commit), `pose` the pose model's `detector` analyzer
  (VC5's), `open_vocab` the set revision's `open_vocab` analyzer (`open_vocab_run.open_vocab_origin`). `track_no` uses
  the same `base` offset as `assemble_window` gives the tracks (`TrackWrite(base + t.track_no ...)`), and the engine's
  `0` (no track) is stored `NULL`, so `track_no` joins `video_object_tracks`. Objects come from `Still.objects`, read
  where `EngineStill` is built (`analyse_job.py` `_Window.add`, with the class-name spelling of `ports.class_names`);
  pose rows from VC5's pose answer reader, not a second one.
- **Registries a project table joins (finding 11).** `src/services/erasure/catalogue.py` (beside
  `video_object_tracks`), `src/db/table_use.py` (writer: the video analysis job and the SAM 3 follow-up; readers: the
  send and the still-box reads), `src/db/phone_marks.py` (the reason text, as for `video_object_tracks`),
  `src/domain/photo_refresh.py` `_NA` (videos are refused by the changed-file path rule, so an edited video file never
  reaches the refresh), the cross-project leak rows `tests/curation/cross_project_leak/_pg_rows.py`, and
  `docs-site/docs/developer-guide/data-model.mdx`.
- **Still bytes are hashed when kept (card check VC7-3).** The job holds each still's JPEG (`EngineStill.jpeg`) when it
  writes the file, so `video_frames.still_sha256` (new, `text NULL`) is written with `still_key`; it is what the
  landing check needs below.
- **Send to a labeling project (VF5, finding 12; card checks VC7-1 to VC7-4, VC7-9).** `POST {L}/send_to_project`
  accepts videos in the selection, and the send stays **one job**: `run_send_job`
  (`src/services/projects/combine/job.py`) creates and activates the target as today (a new target too, and a
  videos-only selection), copies the photos, then runs a still phase (`src/services/library/video/send_stills.py`,
  new) over the selected videos. The answer (`SendToProjectResponse`) gains `n_video_stills` and `n_still_boxes` with
  defaults of 0 (dry run; `count_send` counts them per class name), so the frontend's hand-built responses still type
  check until VC9b shows them. The still phase, per keyset page of 32 stills on `(photo_key, video_frame_key)`:
  1. **Privacy first.** The page's videos pass through the same `SendSelection.keep`
     (`src/services/projects/combine/selection.py`) the photo pages pass: trashed videos, videos under a hide or block
     rule (failing closed while a person rule is unchecked) and the locked folder are left out and counted, as
     `resolve_photos_to_send` does for photos.
  2. **Read** (`src/db/repos/video_still_reads.py`, new): the kept stills of the page's videos with at least one still
     box, their `still_key`, `still_sha256`, time, and their boxes, one statement.
  3. **Land and ingest.** The JPEGs are landed into the target's landing folder by `PhotoPathClient.land_copy`
     (`src/clients/photo_path.py`, `CopyItem(key, sha256)`; the front refuses a byte mismatch), extended so the front
     accepts a library's derived still key beside source files and kept originals [U: the lane finds the front's key
     class check in `engine/crates/op_local_file` and the photo-path service, and adds the still key class there;
     if that needs more than a key class, stop and report: the fallback is landing the bytes through the upload
     receiver, which needs a design pass]. `uploaded_ingest.ingest_uploaded` (with `service_factory`, the worker
     pattern) then creates each photo the documented way (the frame engine decodes it), with the run tag of the send's
     combine run and a `stages` override that turns `detect` and `region` off (the still's boxes are its items; the
     target's detector would add a second item per object), the target's other stages as it chooses. A repeat of the
     same bytes is the ingest's own duplicate.
  4. **Provenance**, one idempotent statement before the items (`index_items` opens its own commit group, so the two
     cannot share a transaction): `photo_provenance` with `kind = 'combine'`, `combine_job_id` = the send's run,
     `origin_project_slug` = the library, `origin_image_id` = the video's id and the new `origin_t_s` = the still's
     time (`ON CONFLICT DO NOTHING` on `uq_photo_provenance_source`; the first time of a repeated still is kept). Using
     kind `combine` (not a new kind) means every erasure statement that walks copies (`src/db/repos/erasure.py`
     `_FIND_COPIES`, `_DROP_COLLIDING_ORIGINS`, `_CLEAR_ORIGINS`; `erasure_kept.py`; `photo_provenance.combined_origins`;
     `path_repair.py`; the wire reader in `item_records.py`) finds and treats a still copy exactly as a photo copy: an
     erased library video's still photos made by the send are deleted unless kept by a person's work, as for photos
     (ER-b). `origin_t_s` is shown in the item's provenance on the wire.
  5. **Items**, by the precedent of the open-vocabulary pass on a stored photo (`open_vocab_run.py`): the still boxes
     become `DetectedItem`s with a new origin `VideoStillOrigin` (`src/services/curation/ingest_objects.py`, beside
     `OpenVocabOrigin` and `ImportOrigin`: the library analyzer of the box, whose rows are deployment-wide, and the pair
     `(model name, version)`), class opinions by name through `ensure_class_by_name` in the target registry (machine
     opinions, never validated: every later human decision wins; the lock rule is untouched), `keypoints`,
     `mask_polygon` and `track_no` in their fields; `engine_detect.frame_for_items` computes their crops and crop
     vectors in one engine call; `index_items(service, ctx, items, video_still=origin, replaces=Replaces(video_still=
     <video id, still time>))` writes them, so a re-send replaces the earlier still items of that origin and a
     person's claims survive (`src/services/curation/ingest_rerun.py` `Replaces` gains the field). The changes:
     `origin_analyser` and `_refuse_unknown_origins` (`ingest_index.py`) accept the `video_still` origin; `detection_row`
     (`ingest_objects.py`) writes `mask_polygon` for it (today only for `open_vocab`), `keypoints` and `track_no`;
     `index_items` gains the `video_still` parameter. The items are placed in the serving cluster partition by the
     same commit path that places ingested items (`ingest_vectors.py`, `place_new`) [U: the lane confirms
     `index_items` reaches it for a stored photo, as the open-vocabulary pass does; if not, it calls `place_new` after
     the commit], so they appear in cluster review.
- **Orphaned still files (card check VC7-11).** The first window's reset (4.2) returns the dropped frames' `still_key`s
  to the window's `to_delete` list, deleted after the commit; the erasure of a video deletes its still files with its
  frames through the catalog entry.
- **Faces, text, tracks.** Face boxes and text are not labeling items (people and search, as for photos); tracks
  travel only as the still boxes' `track_no`.

| Output | Lands in (after this plan) | Labeling | Clusters | Export today | Training today |
|---|---|---|---|---|---|
| Photo pose | items + `detections.keypoints`, class `person` by name | yes, skeleton shown | yes (crop vector in the same decode) | box lines (key points: owner question 5) | detect (pose: owner question 5) |
| Photo SAM 3 | items + `mask_polygon` (unchanged) | yes | as today | box lines (masks: owner question 5) | detect |
| Video objects | `video_object_tracks` (+ `video_still_boxes` with `keep_stills`) | after send: items per still | after send (`frame_for_items` + `index_items`) | box lines | detect |
| Video pose | `video_still_boxes` (`keypoints`) | after send | after send | as photo pose | as photo pose |
| Video SAM 3 | `video_still_boxes` (`mask_polygon`) | after send | after send | as photo SAM 3 | as photo SAM 3 |
| Video faces, text | `faces`, `text_lines` (unchanged) | no | no | no | no |

### 4.11 Refusal rules (fail closed)

| Where | Condition | Answer |
|---|---|---|
| `PUT`/preview video choice | stage not built / model not installed / faces past a switch / unknown class / detector not of task detect / interval not in the list / stored document malformed | 422 `processing_invalid` with `reason`, `stage`, served `sentence` |
| `POST {L}/videos/analyse` | as above for `choice` | 422 `processing_invalid` |
| `POST {L}/videos/analyse` | the re-analysis would replace or drop stored outputs and `confirm_losses` is false | 409 `reanalysis_drops_outputs` with the served losses |
| Automatic re-analysis (backfill, nightly) | the same losses | the video is not flagged: ledger `video_reanalysis` `skipped` `would_drop_outputs`, counted and served; nothing confirmed |
| Any re-analysis | a check the job could refuse on | done before the flag is set and again at job start; nothing is deleted before the run's first window commits |
| Upload, manifest, bulk | a file's set turns on a stage the run's set has off | 422 `processing_invalid` `stage_not_in_choice` |
| Upload | more than 8 distinct sets | 422 `too_many_stage_sets` |
| Ingest of a project | stored photo choice names `pose` and the pose model is not installed | 409 `processing_invalid` `model_missing` |
| Analysis job | stored video choice invalid | refused, ledger `failed` `video_choice_invalid`; re-opened by the nightly pass or "Analyze again" |
| Analysis job | a chosen model missing from the repository | refused, ledger `failed` `model_missing`; as above |
| Analysis job | no ready replica runs the task set (for example a no-detector set with only the C++ engine) | refused, ledger `failed` `video_engine_lacks_tasks`; re-opened when a capable replica answers; never a dispatcher loop |
| Analysis job | the engine rejects the task statement, `too_many_detectors`, or `model_not_loaded` after one reload | refused, ledger `failed` `video_tasks_rejected`; re-openable |
| Analysis job | the losses changed since the request (a model removed) | refused, ledger `failed` `would_drop_outputs`; re-openable |
| Video engine handler, before admission | `tasks_version != 2` / `object_model` and `run_objects` disagree / not a detect model | `INVALID_ARGUMENT` |
| Video engine handler, before admission | model not loaded | `FAILED_PRECONDITION` `model_not_loaded` (the job loads it and tries again once) |
| `LoadModel` | not a detect model / more than 8 detectors | `INVALID_ARGUMENT` / `FAILED_PRECONDITION` `too_many_detectors` |
| Frame engine | `pose` branch with no `PoseSpec`, or a non-pose model in it | plan fault `missing_field` / `bad_field` (contract-generated cases) |

Nothing is added, dropped or guessed to make a set valid.

### 4.12 Ledger

- Video `face_detector` rows: `skipped` with reason `stage_off` whenever the video's choice has `faces` off (either
  switch or the video's own choice), replacing `faces_disabled` for videos too (finding 19). Migration 0077 moves the
  stored video rows `face_detector`/`skipped`/`faces_disabled` to `stage_off` in key ranges as the owner role (the
  0074 `_ledger_batches` method, rows of `photos.media_kind = 'video'` only), and VC1 changes the one writer
  (`analyse_ports.py` `finish_video`, `None if faces else 'faces_disabled'`) in the same commit, so no row of the old
  reason is written after the migration and no reader needs two spellings. No reader reads the video reason today
  (section 1.1), so nothing else moves.
- A `pose` ledger kind for photos (4.6) and `open_vocab` `skipped`/`stage_off` rows (4.5). No new per-stage ledger rows
  for videos: `analysed_stages` records what ran.
- Video refusal codes on the `video_analysis` row (`failed`): `video_choice_invalid`, `model_missing`,
  `video_engine_lacks_tasks`, `video_tasks_rejected`, `would_drop_outputs`; the automatic-skip row kind
  `video_reanalysis` (`skipped`, `would_drop_outputs`). All re-openable by `reopen_choice_refusals` (4.2) over
  `ix_analysis_ledger_reopen`.

### 4.13 Migrations

Each follows the repo layout `src/db/migrations/versions/00NN_name.py` + `src/db/migrations/schema_00NN/{__init__,
changes,apply}.py`, frozen literal lists (never a live constant whose value may change), upgrade and downgrade,
idempotent on rerun, `tests/db/_schema_head.py` `HEAD` moved, one Alembic head (`tests/db/test_migrations.py`). New
revisions are not added to `src/db/migrations/released_revisions.txt` (it lists released revisions only; the release
adds them). Numbers chain after lane `v8-plate-names`' `0075_plate_model_names` and `0076_plate_text_names`; if
`int/v080` gains another revision first, the coordinator renumbers.

- **0077_video_processing** (lane VC1; down revision `0076_plate_text_names`): adds `project_settings.video_processing
  jsonb`, `library_videos.requested_choice jsonb`, `library_videos.analysed_choice jsonb`,
  `library_videos.analysed_stages text[]`, `library_videos.sample_every_s real`, `library_videos.reanalyse_from_zero
  boolean NOT NULL DEFAULT false`, and the partial index `ix_analysis_ledger_reopen` on `analysis_ledger (project_id,
  kind, photo_key)` where `state IN ('failed', 'skipped')` and `reason` is one of the frozen list
  (`video_choice_invalid`, `model_missing`, `video_engine_lacks_tasks`, `video_tasks_rejected`, `would_drop_outputs`).
  Data: every analyzed video
  (`analysed_at IS NOT NULL`; a never-analysed video keeps `NULL`, which every selector excludes on purpose) gets
  `analysed_stages` from what its version ran: `{detect, embed_frame, ocr}` plus `faces` where its `face_detector`
  ledger row is `done`; `analysed_choice` and `sample_every_s` stay `NULL` (unknown models; read as 2.0 s; the detail
  says "Analyzed before choices were recorded"). The video `face_detector` reason move of 4.12. Downgrade drops the
  columns and the index and moves the video rows back to `faces_disabled`.
- **0078_pose_and_prompt_stages** (lane VC5): `detections.keypoints real[]` with its check; the stored `processing`
  documents gain `pose` and `open_vocab` (4.7); `run_on_ingest` leaves the set bodies by the 0071 method (4.7). No
  closed list changes (the pose analyzer is kind `detector`; ledger kinds have no check). Batched by key range as the
  owner role where it touches one row per photo (it does not: settings are one row per project, set bodies are few),
  idempotent, reversible: the downgrade restores `run_on_ingest` from `processing.stages.open_vocab` on the active
  set's revision body only (others `false`), recomputes `body_sha256` the same way, drops the two keys and the column,
  and says so in its docstring.
- **0079_video_still_boxes** (lane VC7): the table of 4.10 with RLS, grants, its unique key and index,
  `video_frames.still_sha256 text NULL`, `detections.track_no int NULL`, `photo_provenance.origin_t_s real NULL`. No
  closed list changes: still copies are provenance kind `combine` (4.10). Downgrade drops them (still copies then read
  as plain combine copies, which they are).

### 4.14 Frontend (Cropwright)

The backend serves every decision; the frontend renders. The video section reuses plan 10's components (finding 14).

- **Processing page, video section** (`frontend/src/routes/p/[project]/settings/processing/+page.svelte`, library
  only): preset cards (`PresetCard.svelte`), one switch per stage row (`StageRow.svelte`), effects as warnings
  (`ProcessingEffects.svelte`, Lucide `TriangleAlert`), the backfill button (`BackfillSteps.svelte`), all fed from
  `VideoChoiceView`; new components only for what photos lack: `DetectorPicker.svelte` (served `detectors`, class
  chips from the served class names) and `IntervalPicker.svelte` (served `intervals`); the "Keep stills for
  labeling" switch (served `keep_stills`, locked on with the served reason when pose or SAM 3 is chosen) and each
  row's served `engine_note`; the served `not_followed` line
  ("Videos read text although new photos do not") and the `waiting` line. [U: the lane reads the props of
  `StageRow`, `PresetCard`, `ProcessingPicker` and `StagesCard`; a component that hard-codes a photo stage name is
  generalised in the same commit, never copied.]
- **Per video:** "Analyze again with..." in the video pane (`components/library/video/VideoPane.svelte`) and in the
  library bulk bar (`LibraryBulkBar.svelte`) for a selection: a dialog (`components/library/video/AnalyseWithDialog.svelte`)
  with "Library default" or a custom set (the same rows, the preview route for live effects), then the analyze
  preview's served losses with a confirm step when any, calling `POST {L}/videos/analyse`; an "Analyzed with" line in
  the video details from `VideoDetail.analysed_with`. API wrapper in `frontend/src/lib/api_libraryVideo.ts`.
- **Photos:** the `pose` and `open_vocab` rows appear on the page from the served view with no new code beyond
  their icons; the skeleton overlay in the item viewer [U: the lane finds the item box overlay component with `rg
  "mask_polygon" frontend/src`]; per-file sets have no UI (API and manifest only): owner question 13.
- **Send to project:** the dialog shows the served still and box counts for videos.
- Wire types from `contracts/ts/curationWire.ts` (`$contracts`). Opened in a browser before reporting done (desktop
  and 430 px, full-page screenshots viewed).

### 4.15 Docs

`docs-site/docs/guides/processing.mdx` (video section, pose, SAM 3 stage), `guides/library-videos.mdx` ("Analyze
again with", what each video task needs, the losses confirmation), `guides/reprocess.mdx` (`pose` scope, the
`not_run` selector), `guides/ingest-large-folder.mdx` (per-line `stages` and `video`), `guides/open-vocabulary.mdx`
(the stage replaces `run_on_ingest`), `architecture/frame-engine-and-ingest.mdx` (the `pose` branch),
`developer-guide/data-model.mdx` (new columns and table), `docs/design/curation_api_contract.md` (routes),
`env.template` (`OP_POSE_MODEL`; the `OP_VIDEO_OBJECT_MODEL` line says the API and workers read it too). Each touched
doc passes `.venv/bin/python scripts/docs/check_docs_vs_code.py`. **`CHANGELOG.md`:** lanes put their `[Unreleased]`
bullet text in the commit body under "Changelog:"; the coordinator writes the bullets at merge (every lane would
otherwise write the same file in one wave).

## 5. Standards this plan applies, and how each is checked

| Rule | Applied | Check |
|---|---|---|
| Database: integer keys in, UUIDs out; SQL only in repositories; no query per row; cursor paging; an index and a query-plan test per query | new reads in `src/db/repos/` (`video_still_reads.py`, the backfill selector, the re-open pass, the `not_run` selector, the spacing joins), keyset pages, one statement per chunk | `tests/db/` plan tests as the app role (`tests/db/_app_plan.py`), wave DB tier |
| Migrations | repo layout, frozen lists, 0071 trigger method, 0074 key ranges, `swap_check` | offline statement tests red first; wave up/down |
| API: thin handlers, no blocking, long work to jobs, bounds everywhere, contract from code | routes call store and service functions; SAM 3, still sends and plates are jobs; bounds 8 sets, 8 detectors, 1,000 videos, 900 stills, 1,000 re-opens a night, 32 stills a page | route tests, `make contracts-check` |
| Fail closed | section 4.11 | refusal tests per row |
| No shims, no dead code, no duplicates | one choice core for both families; `LibrarySelection` body replaced, `run_on_ingest` deleted, `LINKED_VIDEO` replaced; `BUILT` grows only when a stage's runner and storage merge; `ChoiceError` moved with every import | unused-code ratchet, `rg` checks in section 8 |
| Outputs never lost by a choice | `reanalysis_plan` union, losses confirmed or skipped | red-first test of 4.5 |
| Class identity by name | detector classes, still boxes, pose `person`, SAM 3 targets, send copies: all by name | tests on a renamed registry index |
| Rust | fmt, clippy `-D warnings`, `cargo doc` warnings denied, `cargo deny`, no `unwrap`, bounded maps and queues | hooks scoped to `^engine/`, lane light checks |
| Svelte | `npm run check`, `npm run build`, vitest; `$lib` aliases; Lucide icons, no emoji | lane checks, wave Playwright |

## 6. Lanes

Each lane is one agent in its own worktree `.claude/worktrees/<lane>` on `lane/<lane>` from `int/v080`, created with
`OP_LANE_INTEGRATION=int/v080 artifacts_local/plan_hub/tools/lane_worktree.sh add <lane> int/v080`. It shares the main
checkout's `.venv` and `node_modules`, commits one concern per commit with hooks on, runs light checks only (unit and
contract tests seen red first, ruff, mypy, cargo fmt/clippy/test for touched crates, hooks on touched files), and never
runs a database, compose, GPU, e2e or full suite, never pushes or merges. Rust: the `CARGO_TARGET_DIR` the lane script
prints, `CARGO_BUILD_JOBS=6`, `nice -n 10`. Tests that need the database, a GPU or the stack are written in the lane
and listed as "pending wave run".

**Corner-cut checklist (every brief):** (1) names from the code, checked with `rg`; (2) no shim, alias or retired field
left readable, superseded code deleted in the same change; (3) `make contracts` and `contracts/` in the same commit;
(4) `check_docs_vs_code.py` on every touched doc; (5) user text in US English; (6) fail closed: a refusal with a reason,
nothing guessed; (7) dependency effects served by the backend, shown by the UI; (8) every behavior change has a test
seen red, the red output quoted in the commit body; a test that pins today's behavior (marked **guard** in the cards)
passes before and after and is not counted as the red proof. Every brief starts: find the documented pattern or
library for the packages you touch, read the pinned version's docs, cite them in the commit body.

### 6.1 The open lanes and the order (updated 11 Dec, second fix pass)

Checked with `git worktree list`, `git -C .claude/worktrees/<lane> status --short` and `git diff --name-only
int/v080...lane/<lane>` on `int/v080` at `ef6bb677e5`:

- **Merged since the first pass:** F1 (`v8-vp-rect-switch`, `3228cd4f47`: video detector input shapes; it added
  `video/analyser/inputs.rs`, `video/analyser/tests/inputs.rs`, `tests/video_rig/gate.rs` and changed `analysers.rs`,
  `wiring.rs`, `settings.rs`, `golden.rs`) and E2 (`v8-vp-prep-switch`, `ef6bb677e5`: video frame conversion on the
  Rust vprep kernels). Neither gates anything any more; VC3 reads their merged code.
- **`v8-plate-names`** (C1 to C3 committed, C4 staged, C5 and C6 to come; the rename plan on branch
  `lane/v8-plate-names` under `docs/design/v080_rust/`, its section 7). It touches, or will touch, a wide surface: every
  token "identity text" in `src/`, `frontend/`, docs and tests (C4: among plan 13's files `processing_view.py`,
  `processing_words.py`, `src/schemas/curation/processing.py`, `clone_settings.py`, `src/routers/curation/__init__.py`,
  `src/db/models/analysis.py`, `src/db/table_use.py`, `src/services/erasure/{catalogue,runner}.py`,
  `wire_record.py`, `item_records.py`, `src/config/task_routes/periodic.py`, `src/config/job_kinds/`, `combine/execute.py`,
  `tests/curation/cross_project_leak/`, the processing page test, `docs/design/curation_api_contract.md`,
  `docs-site/docs/developer-guide/data-model.mdx`, `docs-site/docs/architecture/frame-engine-and-ingest.mdx`,
  `contracts/json/job_kinds.json`); C2: `models/families.rs`, `models/trt/needed.rs` and golden,
  `src/services/engine_inference.py`, `export/model_sources.py`, `scripts/lib/model_groups.sh`, `docker-compose.yml`,
  `contracts/json/frame_engine_v1.json`, migrations 0075 and 0076 with `tests/db/_schema_head.py`; C5: `env.template`,
  `docker-compose.yml`, `pyproject.toml`, `CLAUDE.md`; C6: `docs/design/v080_rust/{00_plan,01_lane_cards,02_sources,
  10_selectable_pipeline_plan}.md`, `CHANGELOG.md`. **Rule: a card that touches any of those files, a migration,
  the frontend, docs-site, `env.template`, `02_sources.md` or the TensorRT/export files starts after `v8-plate-names`
  merges.** VC2a, VC3 and VC4a touch none of them (checked file by file), so they are exempt.
- **`v8-vc-perfile`** (VC2a, one commit `2153fd3c96`, more staged) and **`v8-vc-pose-engine`** (VC4a, staged:
  `frame_engine/src/{branches/{detect,mod,pose,pose_tests},models/yolo,photo/*,stub*,wire/plan}.rs`, the contract
  generator and plan cases with their generated files, `src/domain/{frame_engine_detectors,frame_engine_wire,
  processing_plan}.py`, `tests/test_{frame_engine_contract,frame_engine_wire,processing_choice,processing_plan}.py`).
  The plan names these lanes by their worktree names. VC3's files (`frame_engine/src/video/`, the proto, the video
  client, `src/config/video_engine.py`, `analyse_job.py`, the video tests) share nothing with either.

Generated files (`contracts/**`, `engines_needed_cases.json`) are regenerated on the merged tree by the coordinator
(`make contracts`, the golden script), never merged by hand; a lane still commits its own regenerated output, as the
drift hook requires. That is the only overlap the order below allows.

| Wave | Lane | Start condition | Model, effort |
|---|---|---|---|
| 1 (running) | VC2a `v8-vc-perfile` | started | Sonnet, high |
| 1 (running) | VC4a `v8-vc-pose-engine` | started; its only shared file is the generated `contracts/json/frame_engine_v1.json` | Sonnet, high |
| 1 (now) | VC3 `v8-vc-engine` | none: F1 and E2 are merged, and no open lane touches its files | Sonnet, high; Opus review of the engine change |
| 2 | VC1 `v8-vc-domain` | `v8-plate-names` merged (its commit 3 after VC3 merged) | Sonnet, high; Opus review of the core extraction and the fail-closed rules |
| 3 | VC4b `v8-vc-pose-serving` | `v8-plate-names` and VC4a merged | Sonnet, high |
| 3 | VC6 `v8-vc-job` | VC1 and VC3 merged | Sonnet, high; Opus review |
| 3 | VC9a `v8-vc-ui-choice` | VC1 merged (its dialog commit after VC6) | Sonnet, medium; review with screenshots |
| 4 | VC5 `v8-vc-photo-stages` | VC1, VC4b merged | Sonnet, high; Opus review of migration 0078 |
| 4 | VC2b `v8-vc-perfile-video` | VC2a, VC6 merged | Sonnet, medium |
| 5 | VC7 `v8-vc-labeling` | VC5 and VC6 merged | Sonnet, high; Opus review (lock rule, erasure, isolation) |
| 6 | VC8 `v8-vc-prompts-video` | VC7 merged | Sonnet, high |
| 6 | VC9b `v8-vc-ui-labeling` | VC5, VC7 merged | Sonnet, medium; review with screenshots |
| later | VC10 `v8-vc-plates-video` | owner yes (question 9) and `v8-plate-names` merged | Sonnet, high; Opus review (privacy) |

The independent card check of VC3, VC6 and VC7 asked for by the first review was done on 11 Dec; its findings are
resolved in this file (section 11, second table). VC6 and VC7 changed in design (the reset moves into the first
window; still copies are combine provenance with a `VideoStillOrigin`), so a short second read of those two cards
against the code is worth doing before their lanes start (waves 3 and 5).

**Overlap check per wave.** Wave 1: VC2a (`internal_ingest.py`, `uploaded_ingest.py`, `ingest_library_settings.py`,
`bulk_ingest/{source,sender}.py`, `op_ingest/src/upload/`, `op_api/src/upload/`, two scripts, one guide), VC4a (the
list above) and VC3 (proto, generated stubs, `src/clients/video_engine.py`, `src/config/video_engine.py`,
`analyse_job.py` (`build_request`, `pick_replica`, `_attempt`, the error loop), proto clients and fakes,
`frame_engine/src/video/`, video tests, `tests/library/test_video_analyse_job.py`) share nothing; `analyse_job.py` is
no other wave-1 lane's. Wave 2: VC1 alone (Python choice core, Processing store/view/words/backfill/router/schemas,
settings repo and models, migration 0077, one line of `analyse_ports.py`). Wave 3: VC4b (`families.rs`, `models/trt/`,
export, `model_groups.sh`, `src/config/settings.py`, `model_residency.py`, `engine_inference.py`, `env.template`,
`02_sources.md`, the engine doc), VC6 (`src/services/library/video/`, `src/services/library/health_report.py`,
`library_video_analysis.py`, `library_video.py` schema, `video_frames.py`, `video_dispatch_reads.py`, the four
`video_*_reads.py` spacing reads, `video_analysis.py`, `video_words.py`, `docs/CURATION.md`, the scripts and tests of
4.3 and the card, `pyproject.toml`) and VC9a (frontend processing and video files, two guides) are disjoint. Wave 4:
VC5 (photo choice, ingest pose reader, item wire path, open-vocabulary files, reprocess, migration 0078) and VC2b
(`internal_ingest.py`, `uploaded_ingest.py`, `bulk_ingest/`, `op_ingest`, `op_api`, `video/uploads.py`) are disjoint.
Waves 5 and 6: VC7 alone, then VC8 (`prompts_job.py`, its registration, `video_choice.py` `built`, `analyse_ports.py`
follow-up kinds) and VC9b (frontend item viewer, send dialog, filter chip) are disjoint.

### VC1 `v8-vc-domain`: one choice core, the video choice, its store and routes, migration 0077

- **Commit 1 (refactor, the core):** new `src/domain/stage_choice.py` (4.1); `src/domain/processing_choice.py` keeps
  the photo family and its photo-only functions; `ChoiceError` moves to the core and every import moves (`rg
  "ChoiceError" src tests`); `src/services/curation/processing_store.py`, `processing_view.py`,
  `processing_backfill.py` take the family where they read plan 10's tables; `src/schemas/curation/processing.py`
  `StageRow`, `PresetOption`, `BackfillStep` become generic (Pydantic "Generic models"). **Guard:** every existing
  photo choice, store, view, backfill and route test passes unchanged; `make contracts-check` shows only the
  generic models' names if Pydantic renames them (the lane checks the generated names and keeps the photo ones
  stable with explicit titles if they would change).
- **Commit 2 (storage):** `src/db/models/config.py` (`ProjectSettings.video_processing`), `src/db/models/library.py`
  (`LibraryVideo.requested_choice`, `analysed_choice`, `analysed_stages`, `sample_every_s`, `reanalyse_from_zero`),
  `src/db/models/analysis.py` (the `ix_analysis_ledger_reopen` index), `src/db/repos/settings.py`
  (`SETTINGS_COLUMNS`, `SettingsRow`, `get_settings`), `src/services/projects/clone_settings.py` (copy
  `video_processing`), `src/db/migrations/versions/0077_video_processing.py` + `schema_0077/`,
  `tests/db/_schema_head.py`, and `src/services/library/video/analyse_ports.py` (the one `faces_disabled` literal of
  `finish_video` becomes `STAGE_OFF_REASON`, 4.12).
- **Commit 3 (the video choice; after VC3 merged, which adds `video_object_model()` to `src/config/video_engine.py`):** new `src/domain/video_choice.py` (4.1, `reanalysis_plan` of 4.5); the video section
  of `src/domain/processing_words.py` (`LINKED_VIDEO` replaced by served words); a facts service `src/services/curation/video_processing_facts.py` (installed detectors,
  their task and classes, pose installed, segmenter configured; 4.1); `processing_store.py` and `processing_view.py`
  gain the video column and view; `processing_backfill.py` the video step; `src/schemas/curation/processing.py` the
  video wire models, `VideoBackfillRequest` and `VideoBackfillStep` (not served until VC6: the analyze route rejects its body today); `src/routers/curation/processing.py` the three `processing/video` routes;
  `src/services/curation/processing_view.py` `_linked`; `docs/design/curation_api_contract.md` (the three
  routes); `contracts/`.
- **Scope:** sections 4.1, 4.2 (columns, store, defaults), 4.3 (the three `processing/video` routes; `VideoDetail` and
  the analyze routes are VC6's), 4.5 (`reanalysis_plan`, pure), 4.12, 4.13 (0077). `VIDEO.built` = `{detect, faces,
  embed_frame, ocr}`; `VIDEO.presets` = `full`, `find_in_videos` (VC7 adds `label_objects`); `pose` and
  `open_vocab` are refused `stage_not_built` until VC7 and VC8 add them.
- **Tests (offline, red first):** new `tests/test_video_choice.py` (presets; `faces` refused past either switch;
  `unknown_class`; `detector_not_detect`; `bad_interval`; stored malformed; `narrow_video`; `still_branches` and
  `engine_tasks` of every preset; `reanalysis_plan`: `{ocr}` asked after `full` stored runs all four stages and
  loses nothing, a new detector is a `detector_replaced` loss, faces now off is a `faces_off` loss, a legacy video with
  `analysed_choice` `NULL`; **guard:** the default's `engine_tasks` and `still_branches` equal what today's
  `build_request` and `still_plan` use); new `tests/curation/test_video_processing_routes.py` (GET default
  `full`; PUT preset and custom; 409 stale revision; 422 bodies; preview writes nothing; a workspace is refused); the
  words test over both families; the cross-project leak route bodies (`tests/curation/cross_project_leak/_route_bodies.py`);
  an offline statement test of `schema_0077` (frozen lists, the ledger move only for videos, downgrade mirror), seen
  red before `schema_0077` exists; `make contracts-check`.
- **Pending wave:** migration 0077 up and down on a copy (`tests/db/test_migrations.py`, a new
  `tests/db/test_video_processing_migration.py`), the data step on a library with analyzed videos with faces on and off.

### VC2a `v8-vc-perfile`: per-file stage sets for images

- **Files:** `src/schemas/curation/internal_ingest.py` (`UploadedPhoto.stages`), `src/services/curation/uploaded_ingest.py`
  (grouping, `MAX_STAGE_SETS_PER_REQUEST`), `src/services/curation/ingest_library_settings.py` (a recipe per set,
  reading the stored choice once per request), the Python upload route's form parameter (found by `rg "run_id"
  src/routers/curation` and following it), `src/services/curation/bulk_ingest/{source,sender}.py` (manifest line
  `stages`, batches of one set), `engine/crates/op_ingest/src/upload/{core,form,intake,sink}.rs` (`Dialect::Curation`
  `text_fields` gains `stages_by_file` after `stages`; the core dialects unchanged), `engine/crates/op_api/src/upload/{wire,sink}.rs`,
  `scripts/curation/bulk_ingest.py` and `scripts/curation/ingest_upload.py` (per-file sets from a manifest),
  `contracts/json/upload_validation_cases.json` if its cases cover the curation form (by `make contracts`),
  `docs-site/docs/guides/ingest-large-folder.mdx`.
- **Not in this card:** the `video` key (VC2b), any UI (owner question 13), `CHANGELOG.md` (coordinator).
- **Tests:** a batch of three photos with three sets stores each photo with its own branches (asserted on the engine
  plan each photo's call carried, not on a policy object); a file's `true` past the run's set is 422; 9 sets is 422;
  a bad `stages_by_file` part (unknown key, index with no file, `video` key before VC2b, not an object) is 422 before any
  byte lands (Rust unit test in `op_ingest`); `stages_by_file` on `POST /ingest/batch` is refused as an unknown field;
  the manifest reader keeps `stages` per line and the sender never mixes sets in one body. Pending wave: the live
  harness upload of a mixed batch.

### VC2b `v8-vc-perfile-video`: the per-file video choice on upload and in a manifest

- **Files:** `src/schemas/curation/internal_ingest.py` (`UploadedPhoto.video`), `engine/crates/op_ingest/src/upload/{form,intake}.rs`
  (the `video` key accepted), `src/services/curation/bulk_ingest/{source,sender}.py` (manifest `video`; batches keep
  one `(stages, video)` pair), `src/services/library/video/uploads.py` (`register_landed_videos` stores `narrow_video`
  of the file's choice as `requested_choice`), `docs-site/docs/guides/ingest-large-folder.mdx`.
- **Tests:** an uploaded video with a `video` choice is registered with that `requested_choice`; a choice widening
  the library's is 422 `stage_not_in_choice` before any byte lands; a photo with a `video` key is refused; the
  manifest keeps `video` per line.

### VC3 `v8-vc-engine`: the video service runs each request's own tasks

- **Files:** `engine/video_engine/proto/video_engine_v1.proto` (4.9); `src/clients/_video_engine_pb/` (regenerated by
  `scripts/codegen/video_engine_stubs.py`); `src/clients/video_engine.py` (`ReplicaStatus.tasks_version`,
  `load_model(url, name)` with `LOAD_TIMEOUT_S`, `VideoEngineModelNotLoadedError` for `FAILED_PRECONDITION`
  `model_not_loaded`, translated in `_translate` before the general `FAILED_PRECONDITION`/`INVALID_ARGUMENT` to
  `VideoEngineRejectedError` mapping, `EngineApi` protocol gains `load_model`); `src/config/video_engine.py`
  (`video_object_model()`, 4.1); `src/services/library/video/analyse_job.py`, only `build_request`, `pick_replica`,
  `_attempt` (it passes the picked replica's `tasks_version` to `build_request`) and the error loop (it catches
  `VideoEngineModelNotLoadedError` before `VideoEngineRejectedError`, and until VC6 treats it as the backoff, not as
  `JobFailedError('video_engine_rejected')`): the request to a `tasks_version` 2 replica states today's tasks
  (`tasks_version=2`, `run_objects=True`, `object_model=video_object_model()`, `want_faces` as today) and the request
  to a version-0 replica leaves fields 13 to 15 unset, because the Rust engine refuses an unstated request from the
  moment VC3 merges (the choice itself is VC6's); `tests/library/test_video_analyse_job.py`,
  `tests/clients/_video_engine_fake.py`, `tests/clients/test_video_engine_client.py`, `tests/library/_video_analyse_fakes.py`,
  `scripts/research/bench3/clients/video.py` and `tests/research_scripts/test_bench3_clients.py`;
  `frame_engine/src/video/{service,analyser,analysers,sampling,stage,wiring,models,proto}.rs` (`models.rs`
  `object_detector` gains the manifest task check) and their tests: `video/analyser/tests.rs`,
  `video/analyser/tests/golden.rs` (its `request(clip)` builder states `tasks_version: 2, run_objects: true,
  object_model: <the fixture's detector>`, and the dump must stay bit-equal), `video/analyser/tests/inputs.rs`,
  `video/sampling/tests.rs`, `video/service/tests.rs`, `video/service/tests/call.rs` (where the `check_request` cases
  are; the task-statement and `check_tasks` cases go here), `video/service/tests/stages.rs`;
  `frame_engine/tests/video_rig/{mod,drive}.rs`, `tests/video_gate_device.rs`, `tests/video_analyse_device.rs` (device
  legs compile only; run in the wave). `video/metrics.rs` is not touched (4.9, no series to label).
- **Scope:** section 4.9 whole, the client half of capability (`ReplicaStatus.tasks_version`, `load_model`, the
  default request stated per replica). The C++ engine is not edited; its build with the changed proto is a wave row
  (a new method in the proto gives its generated service base class a default `UNIMPLEMENTED` handler).
- **Tests (offline, red first), on the existing harness:** per video, the analyzer `Driver` with its per-stub `Log`
  (`video/analyser/tests.rs`), one driver per task set {none}, {objects}, {objects, faces}, {faces}: each `Log.models`
  holds only that set's models, {none} submits no model call, and {none} converts a frame only when a still is due
  (count the stub card's converts: red today, where NvDCF makes `visual` true and every frame converts) and steps no
  correlation filter; a video with no detector gets a still at every mark; service tests (`video/service/tests/call.rs`
  and `tests.rs`): a request with `tasks_version` 0, `run_objects` without a model, or a model without `run_objects`
  is `INVALID_ARGUMENT`; a non-detect manifest is `INVALID_ARGUMENT` `object_model_not_detect` and a detector that is
  not loaded is `FAILED_PRECONDITION` `model_not_loaded`, both answered **before admission** (the admission snapshot
  shows no slot taken, no source opened) while another video's call in the same service runs on; `LoadModel` loads a
  detect model, refuses a non-detect one and a ninth name; `Status` reports `tasks_version` 2 and lists a model loaded
  through `LoadModel`; `counted_shadow_age` for faces-only. Python (`tests/library/test_video_analyse_job.py`,
  `tests/clients/test_video_engine_client.py`): a test pinning `video_object_model()`'s default to the literal in
  `engine/crates/frame_engine/src/video/settings.rs`; `build_request` states the default tasks for a version-2 replica
  and leaves fields 13 to 15 unset for a version-0 one (red: today it sets neither); `FAILED_PRECONDITION`
  `model_not_loaded` becomes `VideoEngineModelNotLoadedError`, any other `FAILED_PRECONDITION` stays
  `VideoEngineRejectedError`. **Guards:** the default request's stills, boxes, tracks and windows equal today's golden
  (`video/analyser/tests/golden.rs`), and the service is ready exactly when the two defaults are loaded. The
  shared-batch property (two videos that chose objects share an object batch) is `gpu_sched`'s and is proved only on
  GPU row 2 (section 7).
- **Pending wave (GPU 2):** the 12 capture clips with the default request: dumps equal to before (bit identity); the
  mixed six-video row of section 7; `LoadModel` of a second detector while videos run.

### VC4a `v8-vc-pose-engine`: the photo engine's `pose` branch (no serving files)

- **Files:** `src/domain/frame_engine_wire.py` (`EngineBranch`, `BRANCH_OUTPUTS`, `BUILT_BRANCHES`, the crop list
  rule), `src/domain/processing_plan.py` (`Branch`, `ALLOWED['library_ingest']`, `ALLOWED['curation_ingest']`),
  `scripts/codegen/frame_engine_contract.py` (`STAGES`, `STAGE_BRANCH`), the plan cases
  (`scripts/codegen/frame_engine_plan_cases.py`) and the generated `contracts/json/frame_engine_v1.json`,
  `frame_engine_plan_cases.json`, `frame_engine_plan_build_cases.json` (by `make contracts`);
  `frame_engine/src/models/{yolo,rows}.rs` and their tests, new `frame_engine/src/branches/pose.rs` and its tests,
  `frame_engine/src/branches/mod.rs`, the photo phase that runs a branch and the crop round
  (`frame_engine/src/photo/`, found by `rg "Branch::Detect|embed_crops" engine/crates/frame_engine/src/photo`),
  `frame_engine/src/photo/clock.rs` (stage `pose`), `frame_engine/src/wire/plan.rs` (`PoseSpec`), the golden
  `frame_engine/tests/golden/metrics_families.json` (the new stage).
- **Not in this card** (VC4b): `models/families.rs`, `models/trt/`, export, install group, settings, `engine_inference.py`,
  `env.template`, docs. The pose model is placed on the Rust executor by today's default placement in the tests.
- **Tests:** the plan parser cases (missing `PoseSpec`, wrong task) through the contract-generated cases; the YOLO
  family serves a pose manifest and refuses a segment one, and the detect branch refuses a pose model's answer; the
  branch's rows against the `yolors` reference forward on the CPU tier with the tiny pose fixtures
  (`rg -l pose engine/crates/yolors/tests`; YOLO26 and YOLO11 pose: key points within 1e-3 px of the reference); the
  answer's tensors are normalized to the displayed photo after orientation (a rotated fixture); a plan with `pose` and
  `embed_crops` answers crop rows for detect boxes then pose boxes (4.6; stop and report if the rounds forbid it); the
  stage clock pins `pose` in `STAGE_BRANCH`.

### VC4b `v8-vc-pose-serving`: the pose model installed, loaded and placed

- **Files:** `frame_engine/src/models/families.rs` (pose placement, rows of `6 + 3K` channels), `models/trt/needed.rs`
  and `models/trt/needed/tests.rs`, the golden `frame_engine/tests/golden/engines_needed_cases.json` (by
  `scripts/codegen/frame_engine_trt_goldens.py`), `export/trt/build_engines.py` and `export/trt/sources/` (a pose source,
  [U] as 4.6 says), `export/model_sources.py` (`Source` and `Recipe`), `scripts/lib/model_groups.sh` (group `pose`) and
  its installer test, `src/config/settings.py` (`TritonModelConfig.POSE_MODEL`), `src/clients/model_residency.py`
  (`opt_in_models`, `loads_on_demand`), `src/services/engine_inference.py` (`pose_spec()` beside `ocr_spec()`),
  `env.template` (`OP_POSE_MODEL`), `docs/design/v080_rust/02_sources.md` (the proposed key-point bar row, 4.6),
  `docs-site/docs/architecture/frame-engine-and-ingest.mdx`.
- **Tests:** `loads_on_demand(POSE_MODEL)` is true with `OP_MODEL_ON_DEMAND` off (red on today's code), and false for a
  preloaded model; `pose_spec()` names the model and its input size from the manifest; `engines_needed` lists the pose
  engine only when the group is installed (golden regenerated); the install group test.
- **Pending wave:** 64 photos through the engine `pose` branch on GPU 2 against the reference rows, in FP32, FP16 and
  (if placed there) TensorRT; the figures recorded in `02_sources.md` section E.

### VC5 `v8-vc-photo-stages`: `pose` and `open_vocab` as photo stages; `run_on_ingest` retired

- **Files:** `src/domain/processing_choice.py` (photo family + `pose`, `open_vocab`; `KIND_ALLOWED`;
  `_STAGE_BRANCHES['pose'] = ('pose',)`; `FEATURE_NEEDS` `poses`, `prompt_objects`), `src/domain/processing_words.py`,
  `src/schemas/curation/processing.py` (`ProcessingStages`, `StageOverride`), `src/services/curation/ingest_gpu_decode.py`
  (`ingest_engine_plan` adds `pose` with `pose_spec()`), new `src/services/curation/ingest_pose_items.py` (the pose
  answer reader beside `ingest_detector_items.py`: items through `index_items`, class by name, `keypoints`, crop
  vectors from the crop rows), the key-point wire path of 4.6 (`src/db/models/items.py`, `src/db/repos/item_records.py`,
  `src/services/curation/ingest_objects.py`, `src/services/curation/wire_record.py` or `wire.py`,
  `src/routers/curation/_item_models.py`), `src/services/curation/review_filter_specs.py` (`has_pose`), the
  open-vocabulary files of 4.7 (`open_vocab_ingest.py`, `_open_vocab_schema.py`, `_open_vocab_models.py`,
  `open_vocab.py` router, `open_vocab_set.py`, `open_vocab_sweep.py`, `examples/open_vocab/street_objects.json`,
  the frontend open-vocabulary page, types, fixtures and contract test, the stubbed e2e, the guide),
  `src/services/curation/{reprocess_models,reprocess_vocabulary,reprocess_targets}.py` (scope `pose`,
  `analysis_skipped` `pose`, `open_vocab_status` `not_run`), `src/domain/staged_analysis.py`,
  `src/services/curation/processing_backfill.py`, migration `versions/0078_pose_and_prompt_stages.py` + `schema_0078/`,
  `tests/db/_schema_head.py`, `docs-site/docs/guides/{processing,reprocess}.mdx`, `contracts/`.
- **Tests:** stage rules and effects; a library with `pose` on sends a plan with `pose` and stores items with class
  `person` by name, key points and crop vectors (asserted on the stored rows the fake store receives); a pose item's
  wire carries its triples (contract test); a stored choice with `pose` and no installed model is 409 `model_missing`
  at ingest; `open_vocab` on marks new photos `pending` for the drain and off writes `skipped`/`stage_off` (red on
  today's code, which reads `run_on_ingest`); a set body with `run_on_ingest` is refused by the schema; the reprocess
  `pose` scope selects only `skipped`/`stage_off` rows; the `not_run` selector's clause; the lock rule: a pose item next
  to an import-validated person item leaves that item's class and box as they were; an offline statement test of
  `schema_0078` (trigger disabled and enabled around the body rewrite, `body_sha256` recomputed, frozen lists,
  downgrade), red before `schema_0078` exists. Done check: `rg -n "run_on_ingest" src frontend/src examples docs-site/docs
  contracts` prints only `src/db/migrations/versions/0078_*` and `src/db/migrations/schema_0078/`. Pending wave: 0078 up
  and down with stored documents and set bodies; query plans of the new selectors.

### VC6 `v8-vc-job`: the analysis job follows each video's choice

- **Files:** `src/services/library/video/{analyse_job,analyse_ports,analyse_run,analyse_stills,analyse_window,reanalyse,recheck,detail,moments,list_moments,objects}.py`;
  `src/services/library/health_report.py` (calls `reopen_choice_refusals` beside `requeue_refusable` and
  `requeue_outdated`); `src/routers/curation/library_video_analysis.py` (`VideoAnalyseRequest`, the analyze preview
  route); `src/schemas/curation/library_video.py` (`VideoAnalyseRequest`, `VideoAnalyseStarted`,
  `VideoAnalysePreview`, `AnalysedWith`); `src/db/repos/video_frames.py`
  (`reset_for_analysis` called from the first window's transaction and returning the dropped still keys,
  `store_window` writing `analysed_choice`, `analysed_stages`, `sample_every_s` and clearing `reanalyse_from_zero` on
  window 0, `finish_video`); `src/db/repos/video_dispatch_reads.py` (`outdated_videos` and the selectors exclude
  flagged and `would_drop_outputs` videos; new `videos_missing_stage`; the re-open page read); the spacing reads
  `src/db/repos/video_moment_reads.py`, `video_object_reads.py`, `video_people_reads.py`, `video_highlight_reads.py`
  (4.2); `src/domain/video_analysis.py` (`shown_span` with a step, `gap_s`); `src/domain/video_words.py` (refusal and
  skip sentences); the callers of 4.3 (`scripts/release/acceptance_phases_library.sh`, `scripts/bench/_video_eval_names.py`,
  `scripts/bench/live_checks/rows_video.py`, `docs/CURATION.md`, `pyproject.toml`); `docs/design/curation_api_contract.md`;
  `contracts/`. Tests: `tests/library/test_video_analyse_job.py`, `test_video_reanalyse.py`, `test_video_recheck.py`,
  `test_video_dispatch.py`, `test_health_report.py`, `test_video_moments.py`, `test_video_objects.py`,
  `test_list_moments.py`, `tests/domain/test_video_analysis_shapes.py`, new `tests/library/test_video_analyse_route.py`
  (route-level, the recorder-session harness of `test_video_reanalyse.py`), `tests/bench/test_library_eval_video_engine.py`,
  `tests/release/test_acceptance_layout_phases.py`, `tests/schemas/test_library_video_analysis_wire.py` (its pinned route
  list gains the preview route), `tests/library/test_video_ids_name_a_selection.py`, and the plan tests
  `tests/db/test_video_plans.py`, `test_video_moment_list_plans.py`, `test_video_object_search_plans.py`,
  `tests/db/_video_plan.py` (pending wave).
- **Scope:** sections 4.2 (the reset in the first window, resolve once per run and persist it, spacing, refusals and
  the re-open pass), 4.3 (the analyze routes and answers, `VideoDetail.analysed_with`, the backfill request), 4.5
  (explicit, backfill and nightly paths, the `video_reanalysis` skip rows), 4.9's client half (`build_request` sets
  `run_objects`, `object_model`, `classes`, `want_faces`, `sample_every_s`, `tasks_version`, or the fixed set for a
  version-0 replica; `pick_replica(statuses, stated)`; no capable replica is the refusal `video_engine_lacks_tasks`;
  `load_model` before the stream when needed, once more on `model_not_loaded`, then `video_tasks_rejected`).
  Not here: `pose`, `keep_stills` storage and `label_objects` (VC7), the per-file video choice (VC2b).
  **Added by the VC1 review (12 Dec):** VC6 serves the video backfill step (`VideoBackfillStep`, action
  `videos_reanalyse`, `request {missing_stage}`) in `PUT /processing/video`'s `backfill`, from the stages the write turned
  on, only together with the `VideoAnalyseRequest` body that route takes, and adds a round-trip test: every served
  `request` validates as a `VideoAnalyseRequest`. VC6 also adds `VideoChoiceView.waiting` (4.2) and the per-row
  `engine_note` (4.2), which need the replicas' `Status` and the ledger counts, and removes the vulture whitelist
  entries of `reanalysis_plan`, `engine_tasks` and `still_branches` (`scripts/codegen/vulture_whitelist.py`) once it
  calls them; VC2b removes the one of `narrow_video`.
- **Order inside the job (card check VC6-6).** `analyse_run.run_job` reads the facts and the row, resolves the choice
  (or reads `analysed_choice` for a run already started, 4.2), runs the refusable checks, and only then builds the
  ports: `open_ports` takes the resolved choice, so `StillAnalyser`, `poster` and `face_analysis` follow it.
  `still_plan(choice, values)` takes the choice for the branches and `values` for the encoder; the poster always runs
  `signals` (its quality pick) and `embed_frame` only when the choice has it. With `embed_frame` off,
  `StillAnalysis.vector` and `PosterResult.vector` are `Optional`, `finish_video` writes no frame vector, and motion and
  the cut rule (they read vectors) give no cut, so the poster pick falls back to quality alone; the effects list says
  "Newly analyzed videos cannot be found by meaning" already.
- **Tests (red first):** a refused start (`model_missing`) and an engine failure before the first window leave a
  flagged video's frames, faces, text lines, tracks and vectors in place (fake store: no delete statement ran; red
  today, where the route deletes); the first window's transaction holds the delete and the new window together; a
  backfill of N videos deletes nothing at request time; analyze `{ocr}` asked after a `full` analysis: the job resolves
  the union, so faces, text, tracks and vectors are written again, and the route without `confirm_losses` answers 409
  when the ask changes the detector; an automatic backfill skips a video with a loss, writes its
  `would_drop_outputs` row and does not scan it the next night; a library default `find_in_videos` with only a
  version-0 replica ends each video in `failed` `video_engine_lacks_tasks` and the dispatcher queues none of them again
  (red today: it would loop on `VideoEngineUnavailableError`); the nightly pass re-opens it once a version-2 replica
  answers; a new job after a failed one keeps the run's choice when the library default changed in between (it reads
  `analysed_choice`); `still_plan` of a library with photo `ocr` off and video `ocr` on reads text and of a video
  choice with `ocr` off does not; an `{ocr}`-only analysis stores no frame vector and finishes; a `choice` on the
  analyze route is stored as `requested_choice` and used by the nightly re-check; a non-default detector not ready is
  loaded with `load_model` first, and a second `model_not_loaded` refuses with `video_tasks_rejected`; a 10 s video's
  moments join frames 10 s apart and its spans are at least 10 s; the video `face_detector` row is `stage_off` with
  faces off. **Guards:** the default choice's request equals the request VC3 left; the existing 2 s moment and span
  tests pass with the step read from the row. Pending wave: plan tests as the app role of the re-open read (on
  `ix_analysis_ledger_reopen`), `videos_missing_stage` and the spacing joins; a live harness video with an OCR-only
  choice, one re-analyzed with a narrower set, and one refused before its first window.

### VC7 `v8-vc-labeling`: per-still boxes, pose on stills, kept stills, videos sent to a labeling project

- **Files, analysis side:** new table model in `src/db/models/library_video.py` (`VideoStillBox`;
  `VideoFrame.still_sha256`), `src/db/repos/video_frames.py` (`store_window` writes still boxes delete-then-insert per
  source, writes `still_sha256`), new `src/db/repos/video_still_reads.py`, `src/services/library/video/analyse_window.py`
  (`EngineStill.objects`, `Pick.boxed`, `Carry.deletable`, `_keep`), `analyse_job.py` (`_Window.add`: `still.objects`,
  class names, the track `base` offset and `0` to `NULL`), `analyse_ports.py` (the analyzer rows per source),
  `analyse_stills.py` (pose rows of a still through VC5's reader), `src/domain/video_choice.py` (`VIDEO.built` +
  `pose`, `still_branches` + `pose`, `keep_stills` rules, preset `label_objects`), `src/domain/processing_words.py`
  (the preset's and the switch's words), `src/services/erasure/catalogue.py`, `src/db/table_use.py`,
  `src/db/phone_marks.py`, `src/domain/photo_refresh.py`, `tests/curation/cross_project_leak/_pg_rows.py`,
  `docs-site/docs/developer-guide/data-model.mdx`, migration `versions/0079_video_still_boxes.py` + `schema_0079/`,
  `tests/db/_schema_head.py`.
- **Files, send side:** `src/services/library/send_to_project.py` (videos in the selection, dry-run counts),
  `src/schemas/curation/library_people.py` (`SendToProjectResponse.n_video_stills`, `n_still_boxes`, default 0),
  `src/services/projects/combine/job.py` (`run_send_job` runs the still phase after the photos),
  `src/services/projects/combine/selection.py` (`SendSelection.keep` applied to video keys), new
  `src/services/library/video/send_stills.py`, `src/clients/photo_path.py` (`land_copy` for still keys) and the front's
  key class [U of 4.10], `src/services/curation/ingest_objects.py` (`VideoStillOrigin`, `origin_analyser`,
  `detection_row`), `src/services/curation/ingest_index.py` (`index_items` and `_refuse_unknown_origins` accept the
  origin), `src/services/curation/item_doc.py` (the item fields `keypoints`, `track_no`),
  `src/services/curation/ingest_rerun.py` (`Replaces.video_still`), `src/db/models/items.py` (`Detection.track_no`),
  `src/db/models/photos.py` (`PhotoProvenance.origin_t_s`), `src/db/repos/item_records.py` and
  `src/services/curation/wire_record.py` (`origin_t_s` in the provenance wire), `docs-site/docs/guides/send-to-project.mdx`,
  `docs-site/docs/developer-guide/send-to-project-dev.mdx`, `docs/CURATION.md` (send section), `contracts/`. The
  frontend files that build `SendToProjectResponse` by hand (`frontend/src/lib/library/sendToProject.ts` and its test,
  `frontend/e2e/stubbed/library/viewer_stub.py`) belong to VC9b; the new fields have defaults, so the frontend check
  stays green in between. No new job kind: the still phase runs in the send job.
- **Tests (red first):** a window's object boxes are stored per still with class names from the registry and track
  numbers that join `video_object_tracks` (offset applied, `0` stored `NULL`); a frame kept through a reset and a
  replayed window hold one set of still boxes, not two; a still's pose rows are stored as `pose` still boxes with key
  points; with `keep_stills` off (`full`), `_keep` keeps exactly what it keeps today and no still box is written
  (**guard**: the existing `_keep` and poster tests, `tests/library/test_video_poster_pick.py`,
  `test_video_window_store.py`, adapted only for the new dataclass fields); with `label_objects`, a boxed still is kept
  and a boxed poster candidate replaced by a better still keeps its file; send (modelled on
  `tests/sharing/test_share_copy.py`'s fake front and target): two kept stills land through `land_copy` with their
  sha256 and ingest with `detect` and `region` off, the provenance rows are kind `combine` with `origin_t_s`, each
  still box becomes one item with a machine opinion by name, `keypoints`, `mask_polygon` and `track_no` on its
  detection row (red today: `_refuse_unknown_origins` refuses a non-project detector, and `detection_row` drops the
  mask and has no key points), `frame_for_items` is called once per still, and a second send replaces the earlier still
  items without touching a person's claim; a trashed video, a video under a hide rule and a locked-folder video are left
  out of the still phase (video cases added to `tests/library/test_exclusion_surfaces.py`,
  `test_send_to_project_exclusions.py`, `test_send_trashed_left_out.py`, `test_locked_folder.py`); a videos-only
  selection to a new target creates and activates the target; erasing the library video deletes its sent still photos
  and their items (`tests/erasure/test_erasure_copies.py` gains the video case: red if the copies used any kind but
  `combine`) and the catalog lists the table (`tests/storage/test_erasure_catalogue.py`); cross-project leak rows for
  the table; an offline statement test of `schema_0079` (RLS, unique key). Pending wave: 0079 up and down; plan tests as
  the app role for `video_still_reads` and the still page read; the live harness send, with the still items seen in a
  cluster after the send.

### VC8 `v8-vc-prompts-video`: SAM 3 on kept stills

- **Files:** new `src/services/library/video/prompts_job.py` (kind `library_video_open_vocab`), its registration:
  `src/tasks/library_video_open_vocab.py`, `src/tasks/app.py` includes, `src/config/job_kinds/library_video_open_vocab.py`
  and `src/config/job_kinds/__init__.py` (import and list), `src/config/task_routes/library_video_open_vocab.py` (queue
  `open_vocab`; no `queue=` on the decorator) and `src/config/task_routes/__init__.py` (import and list),
  `contracts/json/job_kinds.json`; `analyse_ports.py` (`FOLLOW_UP_KINDS` gains it only when the choice has
  `open_vocab`), `src/domain/video_choice.py` (`VIDEO.built` + `open_vocab`), `src/services/curation/open_vocab_run.py`
  (its target-to-box step reused, not copied).
- **Tests:** the job writes `open_vocab` still boxes with the target's class name and `mask_polygon` when asked; a
  segmenter outage writes nothing and retries; a video whose choice has no `open_vocab` queues no job; no active set
  is a no-op with the served reason; the kind is in the job-kinds contract. Pending wave: a live run with the segmenter
  on its card; per-still time on an A6000. The worker is restarted after the task lands (CLAUDE.md rule).

### VC9a `v8-vc-ui-choice` and VC9b `v8-vc-ui-labeling`: the frontend

- **VC9a files:** `frontend/src/routes/p/[project]/settings/processing/+page.svelte` (and its test), the reused
  components of 4.14 (generalised where they hard-code a photo stage), new
  `frontend/src/lib/components/processing/{DetectorPicker,IntervalPicker}.svelte` and tests,
  `frontend/src/lib/components/library/video/VideoPane.svelte`, `frontend/src/lib/components/library/LibraryBulkBar.svelte`,
  new `frontend/src/lib/components/library/video/AnalyseWithDialog.svelte` (with the losses confirm step),
  `frontend/src/lib/api_libraryVideo.ts`, `docs-site/docs/guides/{processing,library-videos}.mdx`. The dialog commit
  needs VC6's routes.
- **VC9b files:** the item viewer's skeleton overlay (found with `rg "mask_polygon" frontend/src`), the send-to-project
  dialog's video counts, the pose filter chip.
- **Tests:** vitest for each component (served words rendered, no client-side dependency logic); `npm run check`,
  `npm run build`; pending wave: Playwright e2e (choose a video preset, analyze one video with OCR only, see "Analyzed
  with"; ask a narrower set on an analyzed video and see the losses confirm step when the detector changes; send a
  video to a project and open a still item with its box in a cluster).

### VC10 `v8-vc-plates-video` (after the owner's yes)

Section 4.8: the follow-up job, per-track plate storage under the plate-text policy, its purge and retention, the
`plates` video stage (needs `detect`), and the `VIDEO.built` entry. Its card is written when the owner answers
question 9, against the renamed vocabulary. The uploaded-detector part, VC10's plug-in detectors, is done: plan 22
(PD1 to PD5), documented in `docs-site/docs/guides/your-own-detector.mdx`.

## 7. The test wave and owed rows (coordinator)

After each merge, the offline guard tests and `make contracts` on the merged tree when generated files met. Then one
wave on the merged tree: the offline suite, the DB tier (migrations 0077 to 0079, the plan tests as the app role),
`tests/native/`, frontend check, build and vitest, `.venv/bin/pre-commit run --all-files` and pre-push, the C++ video
engine build with the changed proto, the live harness rows of VC2a, VC2b, VC6, VC7, VC8, and the Playwright e2e of
VC9a and VC9b.

GPU rows (GPU 2, short holds through the host lock wrapper, each under 10 minutes):

1. **Default unchanged:** the 12 capture clips with the default request, dumps equal to before VC3 (stills, boxes,
   tracks, windows).
2. **Mixed sets at once:** six videos together: A `{ocr}`, B `{detect}`, C `{open_vocab}` (segmenter on its own card),
   D `{detect, faces}`, E `{pose}`, F `full`. Recorded: calls per model per video owner (A, C, E make no engine call,
   B makes no face call), rows per batch per model (B, D, F share object batches), video hours per wall hour per video,
   and that D's and F's tracks equal their solo runs.
3. **A second detector:** `LoadModel` of a non-default detector while four default videos run; the four finish with
   dumps equal to their solo runs, and a video naming the new detector then runs.
4. **Pose:** the 64-photo engine rows of VC4b in FP32, FP16 and, if placed there, TensorRT.
5. **SAM 3 per still:** milliseconds per still per prompt set on the segmenter's card.

Results go to `02_sources.md` section E and the private run folder; public tables use COCO data only.

## 8. Verification: done when

- A library's video section set to "Find in videos" analyzes a new video with no object detector call (the engine's
  call log for that video owner holds only face calls) and its detail says "Analyzed with: faces, whole-frame vectors,
  text".
- Six videos with different sets run at once on one engine, and no video called a model it did not choose.
- A video analyzed with `full` and then again with `{pose}` keeps its faces, text, tracks and vectors (made again),
  stores pose still boxes and keeps its stills; sent to a project, each still is a photo whose items carry class
  `person` by name, key points and a crop vector, and appear in cluster review.
- A re-analysis that would replace the detector or drop a stage is refused until the person confirms the served
  losses; an automatic one skips the video and says so.
- A re-analysis refused or failed before its first window leaves the video's frames, faces, text, tracks and vectors
  as they were; turning a video stage on in the library default empties nothing.
- With only the C++ video engine, a library set to "Find in videos" ends each video in a visible refusal
  (`video_engine_lacks_tasks`) and the dispatcher queues none of them again; a version-2 engine re-opens them.
- The default video analysis on a default install (on-demand loading off, default preload) runs exactly as before and
  keeps no more stills than today.
- Erasing a library video deletes the still photos and items its send made in labeling projects.
- An upload of three photos with three per-file sets stores each with its own branches; a fourth file asking for a
  stage the project has off is refused 422 before anything is stored.
- A choice that needs a model that is not installed is refused on write, and a stored one is refused by the job with
  `model_missing` and re-opened once the model is installed; a video choice the C++ engine cannot run never reaches it.
- `rg -n "run_on_ingest" src frontend/src examples docs-site/docs contracts` prints only the 0078 migration files;
  `rg -nw "LINKED_VIDEO" src` prints nothing (the served words `LINKED_VIDEO_ON`, `_OFF` and `_UNREADABLE` replaced it);
  `rg -n "LibrarySelection" src/routers/curation/library_video_analysis.py` finds nothing (the route takes
  `VideoAnalyseRequest`); `rg -n "faces_disabled" src/services/library/video/analyse_ports.py` prints nothing (no stored
  video row is written with it; `analyse_choice.py` still reads the choice core's privacy-ceiling reason of that name and
  answers `would_drop_outputs`).
- `git worktree list` shows no lane worktree left behind.

## 9. Owner questions, each with a recommendation

1. **Video choice separate from the photo choice, or following it?** Recommend separate (`video_processing`), default
   = today's video analysis, with the page saying which photo stages videos do not follow. Following the photo choice
   would silently change every library's video analysis (for example, `photo_library` would turn off video objects).
2. **May a per-file or per-video choice at ingest widen the project's choice?** Recommend no: ingest narrows; an explicit
   "Analyze again with" (videos) or a reprocess (photos) may name any set the project can run, except past the faces
   and plate-text privacy switches. This keeps the project choice the honest ceiling of what automatic paths spend.
3. **The default video detector:** keep `OP_VIDEO_OBJECT_MODEL` as the default (read by the engine and, now, by the API
   and workers) and let a person pick any installed detect model (for example the library's photo detector, so photo
   and video classes match)? Recommend yes; the default stays loaded at engine start, other detectors load on first
   use.
4. **Pose now, on stills only for video?** Recommend yes: a stage off by default, photos and video stills, the model
   loading on first use; per-frame pose deferred until someone needs per-frame key points.
5. **Export and training of pose key points and SAM 3 masks** (Ultralytics pose and segment label formats, YOLO26 pose
   and segment training)? Recommend a follow-up plan after this one: this plan stores both in the shapes those writers
   need, and today's export keeps writing boxes and says so in its preview. **Not delivered by this plan.**
6. **SAM 3 on video only on kept stills, in a follow-up job, never per frame?** Recommend yes (section 4.7: inline
   would stall engine slots; `sam3rs`'s tracker takes clicks on frame 0 only).
7. **(changed by the card check) Still storage for labeling:** keep boxed stills only when the video's choice says
   "Keep stills for labeling" (on in `label_objects`, needed by pose and SAM 3; off in `full` and `find_in_videos`, so
   the default analysis stores what it stores today), every boxed still up to 900 per video (every still with
   `open_vocab`)? Recommend yes, with the bytes shown in the video detail; the alternative (decode the frame again at
   send time) risks a box drawn on the wrong frame.
8. **Send videos to a labeling project as stills with their boxes, each still ingested as a photo of the target?**
   Recommend yes, in the same send job as photos, with the target's detector off for the still (the still's boxes are
   its items, so no object appears twice) and the copy recorded like a photo copy, so erasure removes it; "label a
   whole track at once" is a later plan on top of the stored track numbers.
9. **Plate reading on video** (per vehicle track, under the plate-text policy) after the rename lane? Recommend yes, as
   VC10 after `v8-plate-names` merges. **Not delivered until the owner says yes.**
10. **Retire the open-vocabulary set's `run_on_ingest` into the `open_vocab` stage?** Recommend yes (one switch per thing,
    plan 10's F5 rule), with the migration of section 4.7.
11. **Still intervals of 1, 2, 5 and 10 s, default 2 s?** Recommend yes; 2 s is research run RV2's choice, and the
    900-still cap still widens the step for long videos.
12. **(changed by the review) How a re-analysis treats what is stored.** Recommend: every re-analysis runs the asked
    stages plus every stage the video already stores (a whole re-analysis, so nothing stored is lost); a re-analysis
    that would still replace or drop something (a different detector, fewer classes, faces now off, a stage whose model
    is gone) is shown first and needs the person's confirmation, and automatic re-analyses skip such videos and count
    them. Nothing stored is deleted until the new run's first window is written, so a refused or failed re-analysis
    changes nothing. An additive pass (only the missing stage, on stills extracted again) is built only if a measured
    backlog shows the need.
13. **Per-file sets in the upload UI?** Recommend API and manifest only for now; the upload dialog keeps its one
    "Skip for this run" for the whole batch. **No upload UI for per-file sets in this plan.**

## 10. Sources

- protobuf.dev, "Language Guide (proto 3)": "Updating A Message Type", "Unknown Fields", "Default Field Values"
  (read 11 Dec 2026); grpc.io "Core concepts, architecture and lifecycle" (unimplemented methods).
- grpc.github.io, "Status codes and their use in gRPC" (`FAILED_PRECONDITION`, `INVALID_ARGUMENT`).
- Pydantic 2 documentation, "Models", section "Generic models".
- Ultralytics 8.4 documentation, "Pose Estimation Datasets Overview" and "Instance Segmentation Datasets Overview".
- `sam3rs` 0.4.0 README (`~/.cargo/registry/src/index.crates.io-*/sam3rs-0.4.0/README.md`): speed tables, "Video
  tracking".
- Alembic "Operation Reference"; PostgreSQL 18 manual, "Arrays", "JSON Functions and Operators" and "ALTER TABLE".
- In the repository: plan 10 and its review (section 10); plans 06, 06a (cards E2, F1) and 06b;
  the rename plan of lane `v8-plate-names` (on its branch, sections 4 and 7); `02_sources.md` (pose parity rows; owner
  answers of 6 Dec); `docs/VISION_AND_GOALS.md`; migrations 0071 and 0074; the code paths named in sections 1 and 4.

## 11. Review resolution (review of 11 Dec, 26 findings)

Each finding was checked against the code on `033fc0e2a5` before it was resolved.

| # | Sev | Resolved how / declined why |
|---|---|---|
| 1 | blocking | Section 6.1 lists the files of all three open lanes (plate-names committed and planned C4 to C6, F1, E2). VC4 is split: VC4a (engine branch and wire, no file of an open lane but the generated contract) starts now; VC4b (families, TensorRT, export, install group, settings, residency, `env.template`, `02_sources.md`, docs) waits for plate-names, F1 and VC4a. Every Python, frontend, docs or migration card waits for plate-names. Per-wave overlap check written; generated files regenerated by the coordinator; `CHANGELOG.md` written by the coordinator. |
| 2 | blocking | Section 4.5: every re-analysis runs the asked set plus every stored stage (`reanalysis_plan`), so a narrower ask loses nothing; a remaining replacement or drop (detector, classes, faces now off, model gone) is served and needs `confirm_losses` (409 otherwise); automatic paths skip and count. `_REWIND` keeps `analysed_stages`/`analysed_choice`. Red-first tests in VC1 (pure) and VC6 (job and route). A stage-scoped reset was weighed and rejected: frames are the spine of every output and a new pass samples new frames. |
| 3 | blocking | Section 4.9: the video service keeps loading its two defaults at start and `ready` stays tied to them, so the default path is unchanged; other detectors load through a new per-replica `LoadModel` RPC (no replica-to-control-address mapping needed). Pose (photo engine, stills included) loads on first use via `opt_in_models` in `loads_on_demand`, the `inactive_encoder_models` precedent (4.6, VC4b, red test with on-demand off). Section 8 adds "default analysis on a default install runs as before"; GPU row 1 proves it. The VRAM saving and GPU row of the old plan are dropped. |
| 4 | major | `video_object_model()` in `src/config/video_engine.py` (VC3, so the default request is stated from the moment the engine refuses unstated ones), pinned to the Rust default by a test; the proto has explicit `run_objects` beside `object_model`; Python always sends the resolved name to a version-2 engine; the fixed set alone goes to version-0 engines. |
| 5 | major | `library_videos.sample_every_s` stored; `shown_span` takes the step, `GAP_S` becomes `gap_s(step)`; consumers `moments.py`, `list_moments.py`, `objects.py` and their reads named in VC6; a 10 s test. |
| 6 | major | The dispatcher skips nothing new. No capable engine is the existing `VideoEngineUnavailableError` backoff; invalid choice and missing model are refusals (ledger `failed`), re-opened by a bounded nightly pass with one statement per page and the page's choices resolved once each, or by "Analyze again"; plan test as the app role. |
| 7 | major | `pose` enters `VIDEO.built` and `still_branches` in VC7, which stores its rows; `label_objects` is added to the presets in VC7; VC8 moved to wave 6 after VC7. |
| 8 | major | 0078 follows 0071: trigger disabled, Python walk, `body_sha256` recomputed with `config_base.body_sha256`; new hashes for active set revisions stated; downgrade recomputes too. |
| 9 | major | Resolved by the review's second option: the pose analyzer is kind `detector`; ledger kinds have no check (`analysis_ledger.kind`), so no closed list changes in 0078. The only closed-list swap in this plan is `PROVENANCE_KINDS` in 0079. |
| 10 | major | Key-point wire path listed (models, `item_records.py`, `ingest_objects.py`, `wire_record.py`/`wire.py`, `_item_models.py`, contracts) with a contract test in VC5. Partly declined: `schema_0010/results.py` is a released migration's DDL and is not edited; the column comes from 0078. |
| 11 | major | VC7 lists the erasure catalog, `table_use.py`, `phone_marks.py`, `photo_refresh.py`, the leak rows and `data-model.mdx`, with tests. Corrected: `photo_refresh.py` holds videos in `_NA` (the path rule refuses videos), so the table goes there; no refresh drops still boxes. |
| 12 | major | Section 4.10 writes the send at implementer depth: its own job kind and registration, a keyset page read, each still created through `ingest_uploaded` in the target (the documented decode path), provenance `video_still` with `origin_t_s`, items through `index_items` with machine opinions by name, idempotent re-send, dry-run counts, wire fields; an independent card review before VC7 starts. |
| 13 | major | Photo pose items get crops and vectors in the same decode (the crop list holds detect then pose rows) and are placed by the ingest commit; sent still items get `reembed_items` then `place_new`; a test that sent items are placed, and a wave row that they appear in a cluster. |
| 14 | major | One core `stage_choice.py` with a family parameter; video pieces are an instance and new rows in the existing words, store, view, backfill, wire (generic `StageRow`, `PresetOption`, `BackfillStep`) and router; the Svelte rows are reused, only `DetectorPicker` and `IntervalPicker` are new. The duplicate modules of the old plan are gone. |
| 15 | major | VC4b lists `families.rs` placement, `models/trt/needed.rs` and golden, `build_engines.py` and the export source, with a Rust-executor fallback; the misattributed bar is corrected: no key-point bar exists, VC4b proposes one for FP32 citing the measured figures, FP16 and TensorRT get figures from the wave and no bar yet. |
| 16 | major | VC3's offline tests use the existing `Driver` + `Log`, one driver per task set; the shared-batch property is GPU row 2 only. Files added: `video/stage.rs`, `video/service/tests.rs`, `video/service/tests/stages.rs`, `video/sampling/tests.rs`, `tests/video_rig/{mod,drive}.rs`, `video_gate_device.rs`, the bench client and its test, both Python fakes. |
| 17 | major | Every `run_on_ingest` file is named in 4.7 and VC5 (frontend page, types, fixtures, contract test, e2e, example, guide, router, contracts, tests); the done grep is scoped and attainable. `load_models` is no longer deleted (finding 3), so it leaves the grep. |
| 18 | major | All callers of the analyze route body named in 4.3 and VC6, changed in the same commit, no shim. |
| 19 | major | 0077 moves the stored video `face_detector` rows to `stage_off` by the 0074 method and VC1 changes the one writer in the same commit. Note: no reader reads the video reason today (`rg "faces_disabled" src`), so nothing would have broken; the move keeps one spelling for the backfill selector. |
| 20 | minor | Migration form (`schema_00NN/` packages, frozen lists, `released_revisions.txt` untouched until release) stated in 4.13; the `analysed_at IS NOT NULL` exclusion stated in 4.5 and 4.13. |
| 21 | minor | `open_vocab` writes `skipped`/`stage_off` for new photos; the backfill uses a new wire selector `not_run` (no ledger row or `stage_off`, anti-join on the ledger key), with a plan test. |
| 22 | minor | Full Celery registration listed for both new kinds (`src/tasks/`, `app.py`, `job_kinds/`, `task_routes/`, `job_kinds.json`). |
| 23 | minor | Fixed, with a correction: the library upload uses `Dialect::Curation` (`POST .../ingest/upload`, the route the frontend uses for libraries and workspaces), not a core dialect; only that dialect takes `stages_by_file`, the core dialects refuse it, direct uploads keep the run-level set; the Python form order follows `text_fields`. |
| 24 | minor | The task comes from the manifest via `suppression.head_of`; installation via `resolve_load_dir`; classes via `get_class_names`; `OP_POSE_MODEL` in `TritonModelConfig` (`src/config/settings.py`); `OP_VIDEO_OBJECT_MODEL` in `src/config/video_engine.py`. |
| 25 | minor | Checklist item 8 now separates red tests from **guard** tests; the cards mark their guards (default request, golden stills, photo tests across the core extraction) and keep a red test per behavior change. |
| 26 | minor | Kept as owner decisions; questions 5, 9 and 13 now say "not delivered by this plan" so the summary shows the gap. |

### 11.2 Second resolution (card check of VC3, VC6, VC7, 11 Dec; 4 blocking, 13 major, 10 minor)

Each finding was checked against the code on `ef6bb677e5` (F1 and E2 merged) before it was resolved; all of them
held. Where this table changes a design of the first table, the first table's row is superseded: rows 3 (where model
refusals live), 6 (refusals instead of the backoff), 9 (no closed-list swap at all now), 12 (one send job, combine
provenance, `VideoStillOrigin`) and 13 (`frame_for_items` instead of `reembed_items`).

| # | Sev | Resolved how / declined why |
|---|---|---|
| X1 | minor | Section 6.1 rewritten: F1 and E2 are merged and gate nothing; VC3 moves to wave 1 and can start now. |
| X2 | minor | VC4a is named `v8-vc-pose-engine`, the running worktree's name; VC2a already matched. |
| X3 | minor | 6.1 says VC2a, VC3 and VC4a are exempt from the plate-names rule (no file in common, checked file by file). |
| X4 | major | The five claims are fixed where they failed: #3 (refusals in the handler, VC3-1), #5 (the reads named, VC6-4), #6 (refusals, VC6-2), #12 (combine provenance, VC7-1), #18 (`docs/CURATION.md` added to 4.3 and VC6). |
| X5 | minor | VC6 and VC7 file lists completed (`health_report.py`, the four spacing reads, `analyse_run.py`, `analyse_job.py`, `analyse_ports.py`, the positional tests). |
| VC3-1 | major | 4.9 "Where the refusals live": a new `Analysers::check_tasks` called in the handler right after `check_request` and the readiness check, before `admission.acquire`; `models::object_detector` checks the manifest task (`None` is detect); `service/tests/call.rs` in the card; the test asserts no slot is taken. |
| VC3-2 | major | 4.9 "No tracker for a video with nothing to track": no detector means `visual` false, no correlation filter, converts only for a due still; red test counts the stub card's converts. |
| VC3-3 | major | `golden.rs` (its `request(clip)` states the tasks, dump stays bit-equal), `analyser/tests/inputs.rs` and `service/tests/call.rs` added to VC3. |
| VC3-4 | minor | `_attempt` and the error loop named (`VideoEngineModelNotLoadedError` caught before `VideoEngineRejectedError`, backoff until VC6); the tests go in `tests/library/test_video_analyse_job.py`. |
| VC3-5 | minor | 4.9 says `ticket_cap` and `ring_target` keep the deployment's detector frame interval; nothing per request changes them. |
| VC3-6 | minor | The [U] is resolved: no metrics label (no video series exists); `video/metrics.rs` leaves the VC3 list. |
| VC6-1 | blocking | 4.2: `reset_to_pending` only flags (`reanalyse_from_zero`) and sets the ledger `pending`; the job does every refusable check first and runs the reset statements in the transaction of the run's first window, with the new window; a refusal or failure before that commit leaves the video as it was; backfill and nightly opening delete nothing. Red tests in VC6. |
| VC6-2 | blocking | 4.2 and 4.11: no capable replica is the refusal `video_engine_lacks_tasks`, and a rejected task statement, `too_many_detectors` or a second `model_not_loaded` is `video_tasks_rejected`: ledger `failed`, visible, out of the dispatcher's walk and budget, re-opened by `reopen_choice_refusals` when the cause is gone. Partly declined: the Processing `PUT` does not refuse a set no current engine runs (engines come and go at run time; the stored choice is configuration); it serves an `engine_note` per row instead. |
| VC6-3 | major | Resolve only when the run starts from zero; `analysed_choice`, `analysed_stages`, `sample_every_s` are written in the first window's transaction and read by any later job of the run; red test with a new job after a failed one and a changed default. |
| VC6-4 | major | 4.2 names the reads (`video_moment_reads.py`, `video_object_reads.py`, `video_people_reads.py`, `video_highlight_reads.py` [U]), the join (`coalesce(sample_every_s, 2.0)` on `uq_library_videos_photo`), the signatures (`shown_span(start, end, step)`, `gap_s(step)`, `spans_of_frames(frames, why, step)`), the plan tests, and keeps the 2 s tests as guards. |
| VC6-5 | major | `reopen_choice_refusals` is called from `health_report.py` (in VC6 with its test); the backfill is `VideoAnalyseRequest.missing_stage` with selector `videos_missing_stage` (keyset, plan test), `BackfillStep.action` `'videos_reanalyse'` with `VideoBackfillRequest`, and the skipped count is served in the answer's `skipped` and recorded as `video_reanalysis` ledger rows. |
| VC6-6 | major | VC6 states the order (facts, resolve, checks, then `open_ports` from the resolved choice), `still_plan(choice, values)`, `Optional` vectors with `embed_frame` off, the poster's quality-only fallback, and an `{ocr}`-only test; `analyse_run.py` added. |
| VC6-7 | minor | `docs/CURATION.md`, `test_video_recheck.py`, `test_video_dispatch.py`, `test_video_reanalyse.py`, the wire test's route list, and a route test file `tests/library/test_video_analyse_route.py` added. |
| VC6-8 | minor | Skipped videos get a `video_reanalysis` `skipped` row excluded by the outdated read (no rescans), the night's budget counts skips, and the re-open read uses the new partial index `ix_analysis_ledger_reopen` keyed on the reopenable reasons. |
| VC6-9 | minor | `still_plan(choice, values)` stated; the poster always runs `signals`. |
| VC7-1 | blocking | Still copies are provenance kind `combine` (with `combine_job_id` = the send's run and the new `origin_t_s`), so every erasure statement, the kept-copy walks, `combined_origins`, `path_repair.py` and the wire reader find them unchanged; no new provenance kind and no `swap_check` in 0079. Red test in `tests/erasure/test_erasure_copies.py`. |
| VC7-2 | blocking | Items follow the open-vocabulary pass on a stored photo: a new `VideoStillOrigin` beside `OpenVocabOrigin`/`ImportOrigin` (the library analyzer, deployment-wide rows), `frame_for_items` for crops and vectors, `index_items(..., video_still=origin, replaces=Replaces(video_still=...))`; `origin_analyser`, `_refuse_unknown_origins` and `detection_row` (mask for this origin, `keypoints`, `track_no`) changed; files and red tests in VC7. |
| VC7-3 | major | Landing by `land_copy` with `CopyItem(still key, still_sha256)`; `video_frames.still_sha256` written when the still is kept (the job holds `EngineStill.jpeg`); the front's key class for still keys is a [U] with a stop-and-report fallback; the still ingests with `detect` and `region` off (no doubled items); harness modelled on `tests/sharing/test_share_copy.py`. |
| VC7-4 | major | The still phase runs inside `run_send_job`, so the target lifecycle (new target, videos-only selection) is the photo send's, and each page passes `SendSelection.keep` (trash, hide and block rules failing closed, locked folder); video cases added to the four existing exclusion and trash tests. |
| VC7-5 | major | `video_still_boxes` has `ordinal` and unique `(video_frame_key, source, ordinal)`; `store_window` and the SAM 3 follow-up delete the frame's boxes of their source before inserting; red test with a frame kept through a reset and a replayed window. |
| VC7-6 | major | `Pick.boxed` beside `face`, `Carry.deletable` keeps `face or boxed`; `Pick.load` reads `boxed` as `False` when absent, which is the true value for an older checkpoint (not a compatibility default); red test. |
| VC7-7 | major | Keeping is keyed on a served `keep_stills` switch (on in `label_objects`, needed by pose and SAM 3, off in `full` and `find_in_videos`), so the default analysis keeps what it keeps today and writes no still boxes; GPU row 1 and section 8 hold; the byte figure per still is a [U] the lane reads from the still encode; owner question 7 updated. |
| VC7-8 | major | `analyse_job.py` (`_Window.add`), `analyse_ports.py` and the positional tests added; the analyzer per source named; `track_no` takes the tracks' `base` offset and `0` is `NULL`, with a test; pose rows come from VC5's reader. |
| VC7-9 | minor | The provenance insert is its own idempotent statement before `index_items`, which keeps its own commit group. |
| VC7-10 | minor | The send docs (`send-to-project.mdx`, `send-to-project-dev.mdx`, `docs/CURATION.md`) are in VC7; the new response fields have defaults, and the hand-built frontend responses are VC9b's. |
| VC7-11 | minor | The first window's reset returns the dropped frames' still keys to `to_delete` (deleted after the commit); erasure removes still files with the frames. |
| VC7-12 | minor | Nothing to change (the statement-test harness and `head.sql` notes are as the check says). |
