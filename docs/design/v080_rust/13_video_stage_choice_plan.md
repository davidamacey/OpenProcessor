# Plan 13: choose the tasks per video and per file, pose and SAM 3 as tasks, every output into labeling

Status: **open, plan only; nothing built.** Written 11 Dec 2026 on `int/v080` at `f530699708` (lane
`v8-video-choice-plan`) as the follow-up card that [plan 10](10_selectable_pipeline_plan.md) section 3.1 names
("a follow-up card extends the choice to video"). Plan 10 is built and merged (P1 to P5: `processing_choice.py`,
migrations 0071 and 0072, the Processing page). A fresh implementation agent with no memory of the planning
conversation can run the lanes of section 6 from this file alone. Paths are relative to the repository root; Rust
paths are under `engine/crates/` unless rooted. Find code by symbol, because line numbers drift. Marks: **[E]** read
in the code, **[P]** this plan's design, **[U]** unknown until a lane checks it.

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
   identity by name). Video outputs become labeling items (stills with their boxes and tracks).
5. Pose is a task, kept off by default. SAM 3 (the segmenter, `op_segment` over `sam3rs`) is in the task vocabulary.

The design in one paragraph. The photo choice of plan 10 gains two stages, `pose` (a new engine branch running a
YOLO pose model) and `open_vocab` (the SAM 3 text-prompt pass, which replaces the open-vocabulary set's
`run_on_ingest` flag). A library gets a second, separate choice for its videos (`project_settings.video_processing`)
with its own presets; a video may carry its own choice (`library_videos.requested_choice`), set on upload or on
"Analyze again with"; the choice a finished analysis ran with is stored with it (`library_videos.analysed_choice`),
so a re-run is reproducible and a backfill can find what is missing. The engine's `Analyse` request states the
video's tasks (object detector by name or none, faces or not, still interval); the video service builds each
video's analyser from its own request, submits calls only for that video's models, and refuses a request whose model
is not loaded instead of guessing. Image files may carry their own stage set per file, narrowing the project's
choice. Every new output lands as an item with a class opinion by name (pose: key points on the detection row; SAM 3:
`mask_polygon`, as it already does for photos), and a video's kept stills with their boxes can be sent to a labeling
project like photos.

## 1. Audit: what runs today

### 1.1 The video path [E]

- **Request.** `AnalyseRequest` (`engine/video_engine/proto/video_engine_v1.proto`) has `classes` (9), `want_faces`
  (10), `sample_every_s` (7), `max_stills` (8), `solo` (12). `build_request` (`src/services/library/video/analyse_job.py`)
  sets `want_faces` from `faces_on(values)`, `sample_every_s=SAMPLE_EVERY_S` (2.0) and `max_stills=MAX_FRAMES_PER_VIDEO`
  (900) from `src/domain/video_analysis.py`, and **never sets `classes`**.
- **Engine, per frame.** The video service (`frame_engine/src/video/`) holds one `AnalyserConfig` for every request
  (`video/analysers.rs` `EngineAnalysers`, built once by `video/wiring.rs` `analyser_config`). The object detector is
  `OP_VIDEO_OBJECT_MODEL` (default `yolo26_small_trt`), the face detector `OP_VIDEO_FACE_MODEL` (default
  `scrfd_10g_bnkps_uint8`), both from `video/settings.rs`. `DecodeHalf::ticket` (`video/analyser.rs`) runs the object
  detector on every `interval + 1`-th frame **always** and the face detector only when `want_faces`. The tracker steps
  on every detector frame. `classes` only filters the boxes sent (`WindowBuilder::wanted`, `video/sampling.rs`): the
  detector still runs for every class.
- **Stills.** `StillSchedule` takes a still "on the first inferred frame at or after each `sample_every_s` mark": only
  frames a detector ran on qualify, so a video with no detector would get no still.
- **Engine, models.** `wiring.rs` `load_models` loads both detectors at service start; `facts` reports the service
  `ready` only while both are loaded. A video that never wants faces still pays the face detector's memory.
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
- **Re-analysis.** `POST /curation/projects/{project}/library/videos/analyse` takes a `LibrarySelection`
  (`reanalyse.start`), resets the videos (`reset_to_pending`) and the dispatcher (`dispatch.py`) queues them with only
  `image_id` and `priority` in the job parameters. **No frontend caller exists** (`rg "videos/analyse" frontend/src`
  finds nothing, finding VF3).
- **Ledger.** `finish_video` (`analyse_ports.py`) writes `video_analysis` done and `face_detector` done or
  `skipped`/`faces_disabled` (plan 10's migration 0072 left video rows alone on purpose).
- **Two engines share the proto.** The C++ DeepStream engine (`engine/video_engine/`, compose `video-engine-0`) and
  the Rust service serve the same contract; DeepStream is deleted only at plan 00's phase 7 video gate. Proto3 ignores
  unknown fields ([protobuf.dev, "Unknown Fields"]), so a field the C++ engine does not know is silently dropped
  (finding VF4: any new request field must be paired with a capability the client checks).
- **Labeling.** Videos never reach a labeling project: the combine reads take `Photo.media_kind == 'photo'` only
  (`src/db/repos/combine_reads.py`), and a workspace never registers a video (`uploaded_ingest.py` registers videos
  in libraries only) (finding VF5).

### 1.2 The photo path after plan 10 [E]

- `ProcessingStage` = detect, region, embed_crops, embed_frame, faces, ocr, near_duplicates, signals, clustering,
  previews (`src/domain/processing_choice.py`). Per run, `StageOverride` narrows it (`narrow`); there is no per-file
  set: every photo of an ingest carries one plan (`ingest_engine_plan`: "the one plan every photo of an ingest
  carries"), built once per request by `project_recipe` (`ingest_library_settings.py`) (finding VF6).
- Re-analysis of stored photos is `POST .../reprocess` with `scopes` (a list: detect, open_vocab, region, vlm, embed,
  faces, ocr, signals) over a target filter: a per-selection task set already exists for photos.
- SAM 3 for photos is the open-vocabulary pass (`open_vocab_run.py`): an active set's targets (prompt, class name,
  `mask`) run through the segmenter's `POST /segment/prompts`; hits become items with the target's class opinion and,
  with `mask`, `detections.mask_polygon`. At ingest it runs only when the set's `run_on_ingest` is on
  (`open_vocab_ingest.py`), a second switch beside the processing choice (finding VF7, the shape of plan 10's F5).
- Pose: nothing in the product. `yolors` has the YOLO26 and YOLO11 pose heads (`yolors/src/heads/pose.rs`), the
  converter writes pose manifests (`export/weights/yolo_spec.py`), and both pass the engine parity bar on 64 photos
  (`02_sources.md`: YOLO11 s pose and YOLO26 s pose, key points 5.6e-4 and 5.8e-4 px). The frame engine refuses any
  YOLO task but detect (`models/yolo.rs` `with_shapes`: `if task != Task::Detect { return Err(YoloError::Task(task)) }`).
  Owner on 6 Dec: "pose not needed now"; on 11 Dec: pose is a selectable task.

### 1.3 Where each output goes today, and what labeling, export and training read [E]

| Output | Stored in | Labeling item? | Export (`export_writers.py`, YOLO detect lines) | Training (`TrainStartRequest.model_family: 'yolo26'`) |
|---|---|---|---|---|
| Detector boxes (main and later detectors) | `items`, `detections`, `class_opinions` by name | yes | box lines | yes (detect) |
| Region stage boxes (region profile, segmenter cascade) | `region_boxes` per item, claim log | yes | yes | yes |
| SAM 3 open-vocabulary hits | items with the target's class opinion, `detections.mask_polygon` | yes | **box only, mask dropped** | detect only |
| Plate text | `box_texts` on vehicle boxes | read on its box | `IDENTITY_TEXT_FILENAME` artifact | no |
| Faces | `faces`, people | no (people, not classes) | no | no |
| Whole-photo text | `text_lines` | no | no | no |
| Pose key points | nothing | no | no | no |
| Video object tracks | `video_object_tracks` | **no** (VF5) | no | no |
| Video per-still boxes | **dropped** (VF2) | no | no | no |

## 2. Documented patterns read first

| Topic | Source read | What it decides |
|---|---|---|
| Adding proto3 fields | protobuf.dev "Language Guide (proto 3)": "Updating A Message Type", "Unknown Fields", "Default Field Values" | new fields only add numbers; a server that does not know a field drops it, so the client checks a served capability (`tasks_version`) before sending a request that depends on it (section 4.9) |
| gRPC status codes | grpc.github.io "Status codes and their use in gRPC": `FAILED_PRECONDITION` (system not in the state the call needs) against `INVALID_ARGUMENT` | a request naming a model that is not loaded is `FAILED_PRECONDITION` (fixable by loading), a malformed task set `INVALID_ARGUMENT` |
| Pose labels | Ultralytics 8.4 docs "Pose Estimation Datasets Overview" (`kpt_shape`, `<class> <box> <px1> <py1> <v1> ...`, normalized) | the stored key point layout `[x, y, v] * K`, normalized to the displayed photo (section 4.6) |
| Segment labels | Ultralytics 8.4 docs "Instance Segmentation Datasets Overview" (polygon lines) | `mask_polygon` stays the stored mask shape; an export writer for it is an owner question (section 9) |
| SAM 3 on video | `sam3rs` 0.4.0 README in the cargo registry ("Video tracking": clicks on frame 0 only, no new objects mid-video, 29 frames/s for one object at 720p on an RTX 5090; "Text prompt on every new 2560x1600 frame": 26 frames/s) | SAM 3 runs on kept stills through the segmenter, never per frame (section 4.7) |
| The segmenter | `op_segment` and `op_segmenter` crates (`POST /segment/prompts`, one image encoded once for many prompts), `src/services/detection/segmenter_http.py` | the video follow-up reuses `segment_prompts_once` and the open-vocabulary writer |
| Alembic, PostgreSQL arrays and JSONB | Alembic "Operation Reference"; PostgreSQL 18 manual "Arrays" (`@>`), "JSON Functions and Operators" | migrations 0075 and 0076 (section 4.13) |
| Repo patterns reused | plan 10's choice module, store, view, words and backfill; `BUILT_BRANCHES` in `src/domain/frame_engine_wire.py`; `ensure_loaded` in `src/clients/model_residency.py` (the photo path loads its models on demand); the send-to-project copy (`src/services/library/send_to_project.py` over `src/services/projects/combine/`); "every detector keeps all of its own boxes" (`ingest_detector_items.py`) | sections 4.2 to 4.12 |

No library replaces the choice logic: it is a closed vocabulary with a small dependency table, pure Python beside
`processing_choice.py`, as plan 10 found.

## 3. The task vocabulary, and where each task runs [P]

"Engine, per frame" runs in the video service on decoded frames. "Still plan" runs on each sampled still through the
photo engine (`analyse_stills`), inline in the analysis job. "Follow-up" is a job queued after the analysis finishes,
because it is too slow to run inline without holding an engine slot (the engine's event queue is 8 events,
`settings.rs` `EVENT_QUEUE`; a slow reader holds the card's slot for up to `IDLE`, 600 s).

| Task | Photo stage (plan 10 + this plan) | Video stage (this plan) | Where it runs for video | Models | Default |
|---|---|---|---|---|---|
| Object detection | `detect` (profile detector) | `detect`, with `detector` (a model name) and `classes` (names) | engine, per frame (`interval`) | `OP_VIDEO_OBJECT_MODEL` or the named detector | on |
| Tracking | (none) | part of `detect` and `faces`, not a switch | engine, per detector frame | `gpu_track` | follows them |
| Faces | `faces` | `faces` | engine per frame (boxes, face tracks) + still plan (`faces`, `face_embed`) | the deployment's face pair, one per install (one vector space for people) | the library's switch |
| Whole-frame vectors | `embed_frame` | `embed_frame` | still plan, and the poster | the library's encoder | on |
| Text in frames | `ocr` | `ocr` | still plan | PP-OCRv6 (`ocr_spec()`) | on |
| Pose | `pose` (new) | `pose` (new) | still plan (new `pose` branch) | `OP_POSE_MODEL` (new) | **off** |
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
people); **per-frame pose and per-frame SAM 3** (section 4.6 and 4.7).

## 4. Design [P]

### 4.1 The video choice: vocabulary, presets, dependencies

New pure module `src/domain/video_choice.py` (no I/O, no pydantic; imports `processing_choice` for `ChoiceKind`
and shared reasons only):

```python
VideoStage = Literal['detect', 'faces', 'embed_frame', 'ocr', 'pose', 'open_vocab']
VideoPresetName = Literal['full', 'find_in_videos', 'label_objects', 'custom']
SAMPLE_INTERVALS_S: Final = (1.0, 2.0, 5.0, 10.0)
VIDEO_STAGE_REQUIRES: Final[Mapping[VideoStage, tuple[VideoStage, ...]]] = {}  # none today; plates would need detect
BUILT_VIDEO_STAGES: Final[frozenset[VideoStage]]  # what this server's code runs; lanes add one entry each
VideoChoiceErrorReason = Literal[
    'stage_not_supported', 'faces_disabled', 'stage_not_built', 'model_missing',
    'unknown_class', 'detector_not_detect', 'bad_interval', 'stored_malformed', 'stage_not_in_choice',
]

@dataclass(frozen=True)
class VideoChoice:
    preset: VideoPresetName
    stages: frozenset[VideoStage]
    detector: str | None        # None: the deployment's OP_VIDEO_OBJECT_MODEL; ignored when detect is off
    classes: tuple[str, ...]    # normalized names; empty: every class of the detector
    sample_every_s: float
```

| Preset | Label (served) | Stages | Note |
|---|---|---|---|
| `full` | Everything | detect, faces, embed_frame, ocr | today's analysis, unchanged; the default |
| `find_in_videos` | Find in videos | faces, embed_frame, ocr | search, people and text, no object detector |
| `label_objects` | Objects for labeling | detect | tracks and kept stills with boxes, for a labeling project |
| `custom` | Custom | any allowed set | pose and SAM 3 are only in custom sets |

- **Defaults.** A library with no stored video choice reads as `full` with `detector=None`, `classes=()` and 2 s:
  exactly what runs today (VF1 is not "fixed" silently: the video choice is its own, and the Processing page says
  which photo stages videos do not follow, section 4.14). A preset means its stages this server can run, less `faces`
  while `OP_FACES_ENABLED` is off, as plan 10 section 9 decided for photos.
- **Faces stay one switch.** As for photos, the video `faces` stage is on only while the library's `faces_enabled`
  and the deployment switch are both on; the stored video document never holds `faces`. A stage set naming `faces`
  while either is off is refused with `faces_disabled`. This is a privacy ceiling: no per-video choice, not even an
  explicit re-analysis, turns faces on past it.
- **Detector.** `detector` names a model of task `detect` (read through `src.utils.class_names.get_class_names` for its
  vocabulary and the model's manifest task). `classes` are class **names**, normalized with `normalize_class_name`;
  a name the detector does not have is refused with `unknown_class`. `classes` narrows what is stored (the engine
  still runs the detector on every class: the tracker needs the boxes); it is not a speed setting, and the served
  description says so.
- **Empty set.** Allowed: the video is still decoded once for its stills, so it gets a poster, a storyboard and
  captions, and nothing else (the bare store of plan 10). The effects list says what does not work.
- **Built and installed.** A stage outside `BUILT_VIDEO_STAGES` is refused with `stage_not_built` and served
  unavailable. A stage whose model is not installed (`pose` without `OP_POSE_MODEL`'s files, `open_vocab` with no
  segmenter configured, a named `detector` that is not in the model repository) is refused with `model_missing` on a
  write and served unavailable with the reason. A stored choice that later loses its model is not repaired: the job
  leaves the video `pending` with reason `model_missing` (section 4.11) and the Processing page shows the row as
  unavailable.
- **`open_vocab`** needs an active open-vocabulary set; with none it is a no-op and the row says "No prompt set is
  active" (served), as `region` does for photos.

Functions (each raising `VideoChoiceError(reason, stage)`, the shape of `ChoiceError`):
`resolve_video_choice(*, preset | stages, detector, classes, sample_every_s, faces_enabled, library_faces,
installed, detector_classes)`, `stored_video_choice(stored, *, library_faces, faces_enabled)`, `stored_video_form`,
`narrow_video(choice, override)` (ingest-time, section 4.4), `effects(choice)`, and `engine_tasks(choice) ->
EngineTasks(object_model: str | None, classes, faces: bool, sample_every_s)` and `still_branches(choice) ->
tuple[Branch, ...]` (the photo-engine branches each still runs: `embed_frame`, `ocr`, `faces` + `face_embed`, `pose`,
and always `signals`).

Words: new `src/domain/video_choice_words.py` (US English; labels, descriptions, preset texts, refusal sentences,
effects), checked by a test that every stage, preset, reason and feature has its words, as `processing_words.py` is.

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
  "classes": [str], "sample_every_s": float}`, under the settings row's one revision. Store module
  `src/services/curation/video_processing_store.py`, following `processing_store.py` (it reads the row
  `for_update=True` and writes with `settings_repo.put_settings(changes=...)` under `expected_revision`). A stored
  document that breaks the rules is refused with `VideoChoiceError` (`stored_malformed` or the rule), never repaired:
  the analysis of that library's videos then waits with reason `video_choice_invalid` and the page shows the refusal.
  A library only: a workspace never holds videos (VF5), so the routes answer the library guard's refusal
  (`require_library`).
- **The video's own choice:** new column `library_videos.requested_choice` (JSONB, nullable). `NULL`: the video follows
  the library default. Set by `POST {L}/videos/analyse` with a `choice` (section 4.3), by a per-file choice on upload or
  in a manifest (section 4.4), cleared by `choice: {"library_default": true}`. It stays with the video: the nightly
  re-check (`recheck.requeue_outdated`) and any later re-analysis use it.
- **What ran:** new columns `library_videos.analysed_choice` (JSONB: the resolved choice plus the model names and
  versions that ran: object detector, face pair, encoder, OCR spec, pose model) and `library_videos.analysed_stages`
  (`text[]`), both written by `finish_video` in the same transaction as `analysed_at`. `analysed_stages` is what the
  backfill selector reads (section 4.5).
- **Resolved once per analysis.** The job resolves the effective choice when a video's analysis starts from zero
  (`State.windows_done == 0`) and keeps it in the job checkpoint (`State.wire` gains `choice`). Every later slice,
  retry or resume reads the checkpoint, never the settings again, so a library default changed while a long video
  is half analysed cannot give it two task sets. A re-analysis (`reset_to_pending`) starts from zero and resolves
  again.
- **Dispatcher.** Unchanged in shape: it still queues `image_id` and `priority`; the job reads the video's row. A
  video whose choice needs a capability no ready engine has (section 4.9) is skipped by the dispatcher with the
  ledger reason `video_engine_lacks_tasks`, the way `WAITING_FOR_COPY` rows are skipped
  (`src/db/repos/video_dispatch_reads.py`), and counted in the backlog words.

### 4.3 Routes, wire models and contract

New wire module `src/schemas/curation/video_processing.py` (all `extra='forbid'`):

- `VideoStages` (one `bool` per `VideoStage`), `VideoChoiceBody {preset | stages, detector, classes,
  sample_every_s}` (exactly one of `preset` and `stages`), `VideoChoiceUpdate` (`VideoChoiceBody` +
  `expected_revision`), `VideoChoiceView {preset, stages, detector, classes, sample_every_s, revision, stage_rows,
  presets, effects, detectors: list[DetectorOption{model, label, classes, default}], intervals: list[float],
  not_followed: list[str]}` and `VideoBackfillStep`.
- `VideoAnalyseRequest {selection: LibrarySelection, choice: VideoChoiceBody | LibraryDefault | None}`, where
  `LibraryDefault = {library_default: Literal[True]}`. `None` keeps each video's own stored choice.

| Method and path | Body | Answer | Errors |
|---|---|---|---|
| `GET /curation/projects/{project}/processing/video` | none | `VideoChoiceView` | library guard |
| `PUT /curation/projects/{project}/processing/video` | `VideoChoiceUpdate` | `VideoChoiceView` with `backfill` for stages turned on | 422 `processing_invalid` `{reason, stage, sentence}`; 409 `revision_conflict` |
| `POST /curation/projects/{project}/processing/video/preview` | `VideoChoiceBody` (`READ_ONLY_POST`) | `VideoChoiceView` of the proposal, nothing written | 422 as above |
| `POST /curation/projects/{project}/library/videos/analyse` | **`VideoAnalyseRequest`** (was a bare `LibrarySelection`; no frontend caller exists, VF3) | `JobRefWire` | as today, plus 422 `processing_invalid` |

- The `analyse` route stores `choice` as each chosen video's `requested_choice` in the same transaction as
  `reset_to_pending`. An explicit re-analysis may name **any** set the library can run (it is a person's explicit ask,
  as plan 10 section 3.9 allows a reprocess scope the choice has off), within the two privacy ceilings: `faces`
  (section 4.1) and, when built, `plates` (the plate-text policy).
- `ProcessingView.linked` (`processing_view.py` `_linked`): the `video` row serves `on` (whether any video stage is
  on) and the sentence from the video choice, and links to the new video section; `LINKED_VIDEO` in
  `processing_words.py` is replaced, not kept.
- `VideoDetail` (`src/schemas/curation/library_video.py`) gains `analysed_with: AnalysedWith | None` (stage labels,
  detector, interval, and `differs_from_library: bool`).
- `make contracts`; commit `contracts/` with each route or wire change.

### 4.4 Per-file task sets for images and videos at ingest

- **Rule: narrowing.** A file's set narrows the run's set, which narrows the project's choice (`narrow`). An ingest is
  an automatic path: the project choice is the ceiling that says what this project may spend card time and storage
  on, and what its effects page promises. A widening is an explicit re-analysis afterwards (photos: `POST
  .../reprocess` with `scopes`; videos: `POST {L}/videos/analyse` with `choice`). Owner question 2.
- **Upload.** `UploadedPhoto` (`src/schemas/curation/internal_ingest.py`) gains `stages: StageOverride | None` and
  `video: VideoChoiceBody | None`. The Rust receiver reads an optional multipart text part `stages_by_file`: a JSON
  object from the file part's 0-based send index to `{"stages": StageOverride, "video": VideoChoiceBody}`; unknown
  keys, an index with no file, or a value that is not an object answer 422 before any byte is stored. It follows the
  existing `stages` part through `op_ingest/src/upload/` (`form.rs`, `intake.rs`, `sink.rs`) and `op_api/src/upload/{wire,sink}.rs` (plan 10
  review item 8; follow `run_id`).
- **Bulk manifest.** A JSON Lines manifest line may carry `"stages"` and `"video"` beside its path
  (`src/services/curation/bulk_ingest/source.py` `_manifest_entry`); the bulk sender (`bulk_ingest/sender.py`) forms
  batches of one stage set each, so a batch body never mixes sets and the resume key keeps its set.
- **Grouping.** `uploaded_ingest.py` groups a request's photos by effective set (the canonical sorted override) and
  runs one recipe per group (`project_recipe(stages)`); at most `MAX_STAGE_SETS_PER_REQUEST = 8` distinct sets per
  request, else 422 `too_many_stage_sets`. Results are reassembled by position. The engine already takes a plan per
  photo call and batches per model, so photos with different sets share a model batch only for the models both use.
- **Videos at ingest.** A file's `video` choice is resolved against the library's video choice with `narrow_video`
  and stored as the registered video's `requested_choice` (`register_landed_videos`); its analysis runs later as
  today.
- **Sources** (`IngestSourceRequest`) keep their one run-level override; no per-file set for a watched folder.

### 4.5 Changing a choice: stored data, backfill

Plan 10's rules carry over. Turning a stage off never deletes or rewrites stored data; turning one on offers a
served next step:

- **Photos:** `pose` backfill is a new reprocess scope `pose` with the `analysis_skipped=['pose']` selector (ledger
  kind `pose`, reason `stage_off`); `open_vocab` backfill is the existing `open_vocab` scope with
  `open_vocab_status: ['skipped']` [U: the lane checks the status vocabulary of `src/domain/open_vocab_status.py` and
  uses its "never run" state].
- **Videos:** a stage turned on in the library default serves one `VideoBackfillStep{stage, sentence, videos,
  action: 'videos_reanalyse'}`: a re-analysis of the library's analysed videos whose `analysed_stages` lack the stage
  and whose `requested_choice` is `NULL` (a video with its own choice is left alone). The whole video is analysed
  again, because every video stage needs a decode pass and the kept stills are only a few (`_keep`). An additive
  pass (run only the missing stage on stills the engine extracts again, keep the rest) is not built: owner question
  12.
- The selector reads in chunks of the library selection (`query.resolve_selection`, keyset) with
  `photo_key = ANY(:keys) AND NOT (analysed_stages @> ARRAY[:stage])`, on the `uq_library_videos_photo` index, at most
  `MAX_VIDEOS` (1,000) per request, the bound `reanalyse.start` already has; a query-plan test runs it as the app role.

### 4.6 Pose, for photos and video

- **Model.** New setting `OP_POSE_MODEL`, default `yolo26_small_pose` (the converter's naming of
  `yolo26_small_trt`; lane VC4 confirms the name against `export/model_sources.py` and adds the `Source` for
  Ultralytics' `yolo26s-pose.pt`, asset `v8.4.0`, and a `Recipe`), in a new install group `pose`
  (`scripts/lib/model_groups.sh`), not preloaded (`OP_MODEL_PRELOAD` unchanged): it loads on first use through
  `ensure_loaded`.
- **Engine branch `pose`.** Added to `EngineBranch`, `BRANCH_OUTPUTS` and `BUILT_BRANCHES`
  (`src/domain/frame_engine_wire.py`), to `Branch` and `ALLOWED['library_ingest']` and `ALLOWED['curation_ingest']`
  (`src/domain/processing_plan.py`), to the contract generator (`scripts/codegen/frame_engine_contract.py` `STAGES`,
  `STAGE_BRANCH`: a clock stage `pose` mapped to branch `pose`) and to the Rust plan parser (`wire/plan.rs`
  `PoseSpec {model, input_size, fill, suppression}`, reusing `SuppressionSpec`). The YOLO family serves `Task::Pose`
  (`models/yolo.rs`, `models/rows.rs`: rows of `[x1, y1, x2, y2, score, class, kpts...]`, the `yolors` head's
  `RowsExtra`); the branch (`branches/pose.rs`, new) letterboxes the oriented photo like `detect` and answers
  `pose_boxes` `[n, 4]` and `pose_keypoints` `[n, K * 3]` normalized to the displayed photo (`x`, `y` in 0 to 1,
  visibility 0 to 1), `pose_scores` `[n]` and `pose_classes` `[n]`; `K` is the manifest's `kpt_shape[0]`. YOLO26 pose
  is one-to-one (no NMS); YOLO11 pose uses the K10 NMS tail, both already in `yolors`.
- **Photo storage.** Pose rows are items like a detector's (the rule of `ingest_detector_items.py`: "every detector
  keeps all of its own boxes", so with `detect` on too a person can be two items, one per model, and the item list
  says which model found each). Each is written through `index_items` with the pose model as its detector and a class
  opinion by name (`person`, from the pose model's manifest class names), never a raw index. The key points go in a
  new column `detections.keypoints` (`real[]`, `CHECK (keypoints IS NULL OR cardinality(keypoints) % 3 = 0)`), beside
  `mask_polygon`. Pose items are stored with embedding state `deferred` (their crops are not in the engine's crop list,
  which belongs to `detect`); `embed_crops` on serves the backfill "Fill object vectors" (`embed`, `only_missing`).
  A machine pose never overwrites a human- or import-validated class or box (the fold lock rule is untouched: the pose
  item is a new item, not a write to an existing one).
- **Choice.** Photo stage `pose` (both kinds; needs nothing), off in every preset. Effect `poses`: "Poses are not
  found in new photos." Ledger kind `pose` (`done`, or `skipped`/`stage_off`). Reprocess scope `pose`.
- **Video.** `pose` runs in the still plan only: each sampled still's pose rows are stored as still boxes (section
  4.10, source `pose`). Per-frame pose is not built: it would be a third detector per frame with no reader for
  per-frame key points (labeling reads stills), and plan 06's budget has no room for it at 16 videos. Owner question 4.
- **Use.** Labeling: the item view draws the skeleton (COCO's 17-point edges, a constant in the frontend's drawing
  module, read-only); the boxes are labeled like any item. Library: an item filter `has_pose` [U: the lane checks the
  item filter specs in `src/services/curation/review_filter_specs.py`]. No pose search. Export and training of key
  points: owner question 5 (the stored layout is the Ultralytics label layout, so the writer is a format step).

### 4.7 SAM 3, for photos and video

- **Photos.** The open-vocabulary pass becomes the photo stage `open_vocab` (both kinds; needs nothing; off in every
  preset). It runs at ingest when the stage is on and a set is active: `open_vocab_ingest.py` reads the stage instead
  of the set's `run_on_ingest`, which is deleted from the set body, its schema (`_open_vocab_schema.py`,
  `_open_vocab_models.py`), `open_vocab_set.py` and the sweep (`open_vocab_sweep.py`). Migration 0076 moves it:
  a project whose active set has `run_on_ingest: true` gets `processing.stages.open_vocab = true`; every stored
  `processing` document gains `pose: false` and `open_vocab` (the shape check `_stored_on` requires every key); the
  `run_on_ingest` key is removed from every `config_revisions.body` of kind `open_vocab_set` (rewritten in SQL with the
  JSONB `-` operator, the precedent of lane v8-plate-names' 0073). Output, labeling and the lock rule are as today.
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
renames that whole vocabulary now (migrations 0073 and 0074). Owner question 9.

### 4.9 Engine: the video service runs each video's own tasks

**Proto** (`engine/video_engine/proto/video_engine_v1.proto`), additive only:

```proto
message AnalyseRequest {
  // ... fields 1 to 12 unchanged; `classes` (9) applies to the object detector named below
  // The object detector by model name; empty runs no object detector (and no object tracks).
  string object_model = 13;
  // 2: this request states its tasks (object_model, want_faces). The engine refuses any other value.
  uint32 tasks_version = 14;
}
message EngineStatus {
  // ... fields 1 to 10 unchanged
  // The highest tasks_version this engine runs; 0 for an engine that runs a fixed task set.
  uint32 tasks_version = 11;
}
```

- **Fail closed on two engines (VF4).** The Rust service answers `tasks_version = 2` in `Status` and refuses a request
  whose `tasks_version` is not 2 (`INVALID_ARGUMENT`, "the request does not state its tasks"); there is no
  "version 0 means the old fixed set" path in Rust (the Python worker is its only client, and both change together).
  The C++ engine is not edited: it answers 0. The Python client sends a request to a replica only when the replica's
  `tasks_version` is 2, or, for a choice whose tasks equal the fixed set (default detector, faces as the library has
  them), to an engine answering 0 with the old field meaning. `pick_replica` filters by that, so a choice the C++
  engine cannot run never reaches it; with no capable replica ready, the video waits (`video_engine_lacks_tasks`).
- **Per-request analyser.** `AnalyserConfig` splits into the shared part (tracker, face model, intervals, DCF tables)
  and the per-video part, built in `EngineAnalysers::create` from the request: `objects: Option<ObjectModel>` and its
  `labels`. Detector facts (`models::object_detector`: input size, class names) are read once per model name into a
  bounded map (at most `MAX_VIDEO_DETECTORS = 8` names, a refusal past it) held by `EngineAnalysers`; a name that is
  not a detect manifest is `INVALID_ARGUMENT` `object_model_not_detect`. `Analysers::labels()` and
  `max_shadow_tracking_age()` become functions of the request (the `WindowBuilder::new` call in `service.rs` passes the
  video's labels), and `counted_shadow_age` counts only the detectors the video runs. The face tracker class id
  (`face_class`, one past the labels) follows the video's labels.
- **Calls only for chosen models.** `DecodeHalf::ticket` sets `Ran.objects` only when the video has an object model
  and `Ran.faces` only when `want_faces`; the submit path (`object_canvas`, the object call at `model:
  &self.config.objects.name`) reads the video's own config. A video with neither detector submits no model call at all.
- **Stills with no detector.** `StillSchedule` takes a still at each mark from **any** shown frame when the video runs
  no detector (with a detector, the rule stays "first inferred frame at or after the mark", so the default choice's
  stills are bit-identical to today's). The decode side then converts a frame only when a detector runs, the visual
  tracker needs it, or a still is due.
- **Models on demand (VRAM).** `wiring.rs` no longer loads the two detectors at start (`load_models` is deleted) and
  `facts` no longer ties `ready` to them: the service is ready when its card, kernels and NVDEC are. `Status.models`
  lists the video's known models (the default object model, the face model and every model in the facts map) with
  `engine_built` as their ready state. A request naming a model that is not loaded is refused at `create`, before
  admission, with `FAILED_PRECONDITION` `model_not_loaded: <name>`: no load inside a request (a load captures graphs
  for seconds and would hold the slot). The Python job calls `ensure_loaded` (`src/clients/model_residency.py`) for the
  video's engine models before the stream (the photo path's pattern), and on `model_not_loaded` once more; then the
  usual backoff counts it. A deployment that never chooses faces for video never loads the face detector for video.
  Unloading an idle model is the residency governor's (plan 05 L-h), not this plan's.
- **Batching and scheduling of mixed sets.** Unchanged mechanism, now exercised: each video submits only its models'
  calls, each model's queue round-robins its owners (`Card::next_owner`, A1), and a batch is one model's rows. Video A
  (OCR only) submits no engine call; B (objects) and D (faces + objects) share the object detector's batches; D alone
  uses the face detector's; C's SAM 3 runs on the segmenter's card in its follow-up. Admission by bytes, the look-ahead
  (`ticket_cap`, `ring_target`, now from the video's own interval) and the slots are per video as today.
- **Failure isolation unchanged.** A refused request (`model_not_loaded`, `object_model_not_detect`) fails before
  admission and touches no other video; a fault inside one video's run ends that call only (plan 06b section 5).
- **Metrics.** The video run totals (`video/metrics.rs`) gain the video's task set as a bounded label
  (`objects+faces`, `objects`, `faces`, `none`: four values) on the per-run counters [U: the lane reads which run
  series exist and adds the label only where the cardinality stays four].

### 4.10 Video outputs into labeling

- **Per-still boxes are stored (VF2).** New table `video_still_boxes`: `still_box_key bigint identity` (PK),
  `project_id` (project column, RLS like every project table), `photo_key` (the video), `video_frame_key` (FK
  `video_frames`, `ON DELETE CASCADE`), `source` (`CHECK` in `object`, `pose`, `open_vocab`), `track_no int NULL`
  (the engine's object track for `object`), `class_name text` (by name; the registry's spelling through
  `ensure_detector_classes`, as `_class_names` does for tracks), `analyser_id` (FK `analysers`: the model),
  `box real[4]`, `score real`, `keypoints real[] NULL`, `mask_polygon real[] NULL`. Index
  `(photo_key, video_frame_key)`. Written by `store_window` in the window's one transaction (objects from
  `Still.objects`, pose from the still plan), by the SAM 3 follow-up (open_vocab), dropped by `reset_for_analysis`.
  Face boxes stay in `faces` (they already have their frame).
- **Kept stills.** `_keep` also keeps a still that has a still box when the video's choice has a labeling stage
  (`detect`, `pose`, `open_vocab`), and every still when it has `open_vocab` (4.7). Owner question 7 (storage).
- **Send to a labeling project (VF5).** `POST {L}/send_to_project` accepts videos in the selection: each kept still of
  a selected video that has at least one still box becomes a photo in the target (the still JPEG's bytes, deduplicated
  by `sha256` like any photo), and each still box an item with a machine class opinion by name (never validated, so
  every later human decision wins: the lock rule is untouched), its detector the box's analyser, its key points and
  mask on the detection row. Provenance: `photo_provenance` with `origin_image_id` = the video's id and a new column
  `origin_t_s real` (the still's time), so the erasure of a library video (`ix_photo_provenance_origin`, ER-b) also
  finds its still copies. The object track number goes on the copied detection as `detections.track_no int NULL`
  [U: the lane checks whether the combine copy path has a per-detection provenance field to reuse first], so
  labeling can later offer "label the whole track" (not in this plan). The combine reads
  (`src/db/repos/combine_reads.py`, today `media_kind == 'photo'`) gain a video-still read with its own keyset and
  query-plan test; `count_send` reports stills and boxes per class name in the dry run.
- **Faces, text, tracks.** Face boxes and text are not labeling items (people and search, as for photos); tracks
  travel only as the still boxes' `track_no`.

| Output | Lands in (after this plan) | Labeling | Export today | Training today |
|---|---|---|---|---|
| Photo pose | items + `detections.keypoints`, class `person` by name | yes, skeleton shown | box lines (key points: owner question 5) | detect (pose: owner question 5) |
| Photo SAM 3 | items + `mask_polygon` (unchanged) | yes | box lines (masks: owner question 5) | detect |
| Video objects | `video_object_tracks` + `video_still_boxes` | after send: items per still | box lines | detect |
| Video pose | `video_still_boxes` (`keypoints`) | after send | as photo pose | as photo pose |
| Video SAM 3 | `video_still_boxes` (`mask_polygon`) | after send | as photo SAM 3 | as photo SAM 3 |
| Video faces, text | `faces`, `text_lines` (unchanged) | no | no | no |

### 4.11 Refusal rules (fail closed)

| Where | Condition | Answer |
|---|---|---|
| `PUT`/preview video choice | stage not built / model not installed / faces past a switch / unknown class / detector not of task detect / interval not in the list / stored document malformed | 422 `processing_invalid` with `reason`, `stage`, served `sentence` |
| `POST {L}/videos/analyse` | as above for `choice` | 422 `processing_invalid` |
| Upload, manifest, bulk | a file's set turns on a stage the run's set has off | 422 `processing_invalid` `stage_not_in_choice` |
| Upload | more than 8 distinct sets | 422 `too_many_stage_sets` |
| Ingest of a project | stored photo choice names `pose` and the pose model is not installed | 409 `processing_invalid` `model_missing` |
| Analysis job | stored video choice invalid | ledger `pending`, reason `video_choice_invalid`; the dispatcher skips it; the page shows the refusal |
| Analysis job | a chosen model missing from the repository | ledger `pending`, reason `model_missing` |
| Analysis job | no ready replica runs the task set | ledger `pending`, reason `video_engine_lacks_tasks` |
| Video engine | `tasks_version != 2` / not a detect model / more than 8 detectors | `INVALID_ARGUMENT` |
| Video engine | model not loaded | `FAILED_PRECONDITION` `model_not_loaded` (the job loads it and tries again once) |
| Frame engine | `pose` branch with no `PoseSpec`, or a non-pose model in it | plan fault `missing_field` / `bad_field` (contract-generated cases) |

Nothing is added, dropped or guessed to make a set valid.

### 4.12 Ledger

- Video `face_detector` rows: `skipped` with reason `stage_off` whenever the video's choice has `faces` off (either
  switch or the video's own choice), replacing `faces_disabled` for videos too; lane VC6 runs `rg
  "faces_disabled" src frontend/src` first and moves every video reader. A `pose` ledger kind for photos (4.6). No new
  per-stage ledger rows for videos: `analysed_stages` records what ran.

### 4.13 Migrations

- **0075_video_processing** (lane VC1; down revision `0074_plate_text_names`, lane v8-plate-names'): adds
  `project_settings.video_processing jsonb`, `library_videos.requested_choice jsonb`,
  `library_videos.analysed_choice jsonb`, `library_videos.analysed_stages text[]`. Data: every analysed video
  (`analysed_at IS NOT NULL`) gets `analysed_stages` from what its version ran: `{detect, embed_frame, ocr}` plus
  `faces` where its `face_detector` ledger row is `done`, and `analysed_choice` `NULL` (unknown models: the detail says
  "analyzed before choices were recorded"). Downgrade drops the columns. `tests/db/_schema_head.py` `HEAD` moves.
- **0076_pose_and_prompt_stages** (lane VC5): `detections.keypoints real[]` with its check; the stored `processing`
  documents gain `pose` and `open_vocab` (4.7); `run_on_ingest` leaves the set bodies; the `pose` ledger kind. Batched
  by key range as the owner role, idempotent, reversible (the downgrade restores `run_on_ingest` from
  `processing.stages.open_vocab` on the active set only, and says so in its docstring).
- **0077_video_still_boxes** (lane VC7): the table of 4.10 with RLS, `detections.track_no`,
  `photo_provenance.origin_t_s`.

### 4.14 Frontend (Cropwright)

The backend serves every decision; the frontend renders.

- **Processing page, video section** (`frontend/src/routes/p/[project]/settings/processing/+page.svelte`, library
  only): video preset cards, a "Custom" disclosure with one switch per video stage row, the detector picker (served
  `detectors`), a class chooser (served class names; chips), the still interval (served `intervals`), effects as
  warnings (Lucide `TriangleAlert`), the served `not_followed` line ("Videos read text although new photos do not"),
  Save with confirmation, then the `backfill` button. Components under `frontend/src/lib/components/processing/`
  (`VideoChoicePicker.svelte`, `VideoStageRow.svelte`, `DetectorPicker.svelte`).
- **Per video:** "Analyze again with..." in the video pane (`components/library/video/VideoPane.svelte`) and in the
  library bulk bar (`LibraryBulkBar.svelte`) for a selection: a dialog with "Library default" or a custom set (the
  same picker, preview route for live effects), calling `POST {L}/videos/analyse`; an "Analyzed with" line in the
  video details from `VideoDetail.analysed_with`. API wrapper in `frontend/src/lib/api_libraryVideo.ts`.
- **Photos:** the `pose` and `open_vocab` rows appear on the page from the served view with no new code beyond
  their icons; the skeleton overlay in the item viewer [U: the lane finds the item box overlay component with `rg
  "mask_polygon" frontend/src`]; per-file sets have no UI (API and manifest only): owner question 13.
- **Send to project:** the dialog shows the served still and box counts for videos.
- Wire types from `contracts/ts/curationWire.ts` (`$contracts`). Opened in a browser before reporting done (desktop
  and 430 px, full-page screenshots viewed).

### 4.15 Docs

`docs-site/docs/guides/processing.mdx` (video section, pose, SAM 3 stage), `guides/library-videos.mdx` ("Analyze
again with", what each video task needs), `guides/reprocess.mdx` (`pose` scope), `guides/ingest-large-folder.mdx`
(per-line `stages` and `video`), `architecture/frame-engine-and-ingest.mdx` (the `pose` branch),
`docs/design/curation_api_contract.md` (routes), `env.template` (`OP_POSE_MODEL`), `CHANGELOG.md` `[Unreleased]`.
Each touched doc passes `.venv/bin/python scripts/docs/check_docs_vs_code.py`.

## 5. Standards this plan applies, and how each is checked

| Rule | Applied | Check |
|---|---|---|
| Database: integer keys in, UUIDs out; SQL only in repositories; no query per row; cursor paging; an index and a query-plan test per query | new reads in `src/db/repos/` (`video_still_boxes`, the backfill selector, the video-still combine read), keyset pages, one statement per chunk | `tests/db/` plan tests as the app role (`tests/db/_app_plan.py`), wave DB tier |
| API: thin handlers, no blocking, long work to jobs, bounds everywhere, contract from code | routes call store and service functions; SAM 3 and plates are jobs; bounds 8 sets, 8 detectors, 1,000 videos, 900 stills | route tests, `make contracts-check` |
| Fail closed | section 4.11 | refusal tests per row |
| No shims, no dead code | `LibrarySelection` body replaced, `run_on_ingest` and `load_models` deleted, `LINKED_VIDEO` replaced; `BUILT_VIDEO_STAGES` grows only when a stage's runner merges | unused-code ratchet, `rg` checks in section 8 |
| Class identity by name | detector classes, still boxes, pose `person`, SAM 3 targets, send copies: all by name | tests on a renamed registry index |
| Rust | fmt, clippy `-D warnings`, `cargo doc` warnings denied, `cargo deny`, no `unwrap`, bounded queues | hooks scoped to `^engine/`, lane light checks |
| Svelte | `npm run check`, `npm run build`, vitest; `$lib` aliases; Lucide icons, no emoji | lane checks, wave Playwright |

## 6. Lanes

Each lane is one agent in its own worktree `.claude/worktrees/<lane>` on `lane/<lane>` from `int/v080`, created with
`OP_LANE_INTEGRATION=int/v080 artifacts_local/plan_hub/tools/lane_worktree.sh add <lane> int/v080`. It shares the main
checkout's `.venv` and `node_modules`, commits one concern per commit with hooks on, runs light checks only (unit and
contract tests seen red first, ruff, mypy, cargo fmt/clippy/test for touched crates, hooks on touched files), and never
runs a database, compose, GPU, e2e or full suite, never pushes or merges. Rust: the
`CARGO_TARGET_DIR` the lane script prints, `CARGO_BUILD_JOBS=6`, `nice -n 10`. Tests that need the database, a
GPU or the stack are written in the lane and listed as "pending wave run".

**Corner-cut checklist (every brief):** (1) names from the code, checked with `rg`; (2) no shim, alias or retired field
left readable, superseded code deleted in the same change; (3) `make contracts` and `contracts/` in the same commit;
(4) `check_docs_vs_code.py` on every touched doc; (5) user text in US English; (6) fail closed: a refusal with a reason,
nothing guessed; (7) dependency effects served by the backend, shown by the UI; (8) every new test seen red, the red
output quoted in the commit body. Every brief starts: find the documented pattern or library for the packages you
touch, read the pinned version's docs, cite them in the commit body.

**Order and the open video lanes.** `v8-vp-prep-switch` (E2: `video/{kernel,card}.rs`) and `v8-vp-rect-switch` (F1:
`video/{analyser,wiring,settings}.rs`, with `engine/native.rs` and `engine/gpu_native.rs`) are open. VC3 edits
`analyser.rs`, `wiring.rs`, `settings.rs` and must start after both merge. VC4 avoids their files; if it needs
`engine/native.rs` or `engine/gpu_native.rs` (the family choice by task), that commit waits for F1's merge (stop and
report). Lane `v8-plate-names` holds migrations 0073 and 0074, so VC1 starts after it merges.

| Wave | Lane | Start condition | Model, effort |
|---|---|---|---|
| 1 | VC1 `v8-vc-domain` | `v8-plate-names` merged | Sonnet, high; Opus review of the fail-closed rules |
| 1 | VC2 `v8-vc-perfile` | now (after plan 10 code, merged) | Sonnet, high |
| 1 | VC4 `v8-vc-pose-engine` | now; a `native.rs`/`gpu_native.rs` commit after F1 | Sonnet, high |
| 2 | VC3 `v8-vc-engine` | E2 and F1 merged | Sonnet, high; Opus review of the engine change |
| 2 | VC5 `v8-vc-photo-stages` | VC1 and VC4 merged | Sonnet, high; Opus review of migration 0076 |
| 3 | VC6 `v8-vc-job` | VC1, VC3, VC4 merged | Sonnet, high; Opus review |
| 3 | VC9a `v8-vc-ui-choice` | VC1 merged (VC6 for the per-video dialog commit) | Sonnet, medium; review with screenshots |
| 4 | VC7 `v8-vc-labeling` | VC5 and VC6 merged | Sonnet, high; Opus review (lock rule, erasure, isolation) |
| 4 | VC8 `v8-vc-prompts-video` | VC6 and VC7 merged | Sonnet, high |
| 5 | VC9b `v8-vc-ui-labeling` | VC5, VC7 merged | Sonnet, medium; review with screenshots |
| later | VC10 `v8-vc-plates-video` | owner yes (question 9) and `v8-plate-names` merged | Sonnet, high; Opus review (privacy) |

File overlap check: VC1 (new video choice modules, settings repo and model, `library_videos` model, migration 0075,
`processing_view.py`, `processing_words.py`) and VC2 (`internal_ingest.py`, `uploaded_ingest.py`,
`ingest_library_settings.py`, `bulk_ingest/`, `op_ingest`, `op_api/src/upload/`) are disjoint; VC2 adds the `video`
field to `UploadedPhoto` only after VC1 merged (its last commit), else it ships the photo half. VC4 (engine models,
branches, wire, contract, `frame_engine_wire.py`, `processing_plan.py`, export) is disjoint from both. VC5 and VC3 are
disjoint (Python choice and ingest against the Rust video tree and proto). VC6 owns `src/services/library/video/` and
the client; VC9a owns frontend processing files. VC7 owns the new table, `analyse_window.py`'s `_keep` and the combine
reads; it edits `video_frames.py` after VC6.

### VC1 `v8-vc-domain`: the video choice, its store and routes

- **Files:** new `src/domain/video_choice.py`, `src/domain/video_choice_words.py`,
  `src/schemas/curation/video_processing.py`, `src/services/curation/video_processing_store.py`,
  `src/services/curation/video_processing_view.py`, `src/routers/curation/video_processing.py` (mounted in
  `src/routers/curation/__init__.py`); `src/db/models/config.py` (`ProjectSettings.video_processing`),
  `src/db/models/library.py` (`LibraryVideo.requested_choice`, `analysed_choice`, `analysed_stages`),
  `src/db/repos/settings.py` (`SETTINGS_COLUMNS`, `SettingsRow`, `get_settings`),
  `src/services/projects/clone_settings.py` (copy `video_processing`), migration
  `src/db/migrations/versions/0075_video_processing.py`, `tests/db/_schema_head.py`;
  `src/services/curation/processing_view.py` (`_linked` video row) and `src/domain/processing_words.py`
  (`LINKED_VIDEO` replaced by served words); `contracts/`.
- **Scope:** sections 4.1, 4.2 (columns, store, defaults), 4.3 (the three `processing/video` routes, `VideoDetail` is
  VC6's), 4.13 (0075). `BUILT_VIDEO_STAGES` = `{detect, faces, embed_frame, ocr}` (what today's job runs); `pose` and
  `open_vocab` are refused `stage_not_built` until VC6 and VC8 add them. The `detect` stage with a non-default
  `detector` and the empty set are allowed by the domain; the job (VC6) is what waits for a capable engine.
- **Tests (offline, red first):** new `tests/test_video_choice.py` (presets; `faces` refused past either switch;
  `unknown_class`; `detector_not_detect`; `bad_interval`; stored malformed; `narrow_video`; `still_branches` and
  `engine_tasks` of every preset; the default equals today's `build_request` and `still_plan`), new
  `tests/curation/test_video_processing_routes.py` (GET default `full`; PUT preset and custom; 409 stale revision;
  422 bodies; preview writes nothing; a workspace is refused), the words test, the cross-project leak route bodies
  (`tests/curation/cross_project_leak/_route_bodies.py`), `make contracts-check`.
- **Pending wave:** migration 0075 up and down on a copy (`tests/db/test_migrations.py`), the data step on a library
  with analysed videos with faces on and off.

### VC2 `v8-vc-perfile`: per-file stage sets for images (and the video field on upload)

- **Files:** `src/schemas/curation/internal_ingest.py` (`UploadedPhoto.stages`, later `video`),
  `src/services/curation/uploaded_ingest.py` (grouping, `MAX_STAGE_SETS_PER_REQUEST`),
  `src/services/curation/ingest_library_settings.py` (a recipe per set, reading the stored choice once per request),
  `src/services/curation/bulk_ingest/{source,sender}.py` (manifest line fields, batches of one set),
  `engine/crates/op_ingest/src/upload/{form,intake,sink}.rs` (the `stages_by_file` part) and
  `engine/crates/op_api/src/upload/{wire,sink}.rs`; `scripts/curation/bulk_ingest.py` and
  `scripts/curation/ingest_upload.py` (per-file sets from a manifest); `contracts/`.
- **Tests:** a batch of three photos with three sets stores each photo with its own branches (asserted on the engine
  plan each photo's call carried, not on a policy object); a file's `true` past the run's set is 422; 9 sets is 422;
  a bad `stages_by_file` part is 422 before any byte lands (Rust unit test); the manifest reader keeps `stages` per
  line and the sender never mixes sets in one body. Pending wave: the live harness upload of a mixed batch.

### VC3 `v8-vc-engine`: the video service runs each request's own tasks

- **Files:** `engine/video_engine/proto/video_engine_v1.proto`; `src/clients/_video_engine_pb/` (regenerated by
  `scripts/codegen/video_engine_stubs.py`); `src/clients/video_engine.py` (`ReplicaStatus.tasks_version`, a
  `VideoEngineModelNotLoadedError` for `FAILED_PRECONDITION` `model_not_loaded`, kept apart from
  `VideoEngineRejectedError`); `frame_engine/src/video/{service,analyser,analysers,sampling,wiring,settings,models,metrics}.rs`
  and their tests; `frame_engine/tests/video_analyse_device.rs` (device leg, pending wave).
- **Scope:** section 4.9 whole. The C++ engine is not edited; its build with the changed proto is a wave row.
- **Tests (stub card, red first):** a request with `tasks_version` 0 is `INVALID_ARGUMENT`; four videos at once on the
  stub card (`video/test_support.rs`) with sets {none}, {objects}, {objects, faces}, {faces}: the call log per owner key
  holds only each video's own models, and two videos share an object batch only when both chose objects; a video with
  no detector gets a still at every mark and no model call; the default request's stills, boxes, tracks and windows are
  equal to today's golden (`video/analyser/tests`); an unknown detector name, a non-detect manifest and a ninth
  detector are refused before admission; a model not loaded is `FAILED_PRECONDITION` and the other videos run on;
  `Status` reports `tasks_version` 2 and the service is ready with no model loaded; `counted_shadow_age` for faces-only.
- **Pending wave (GPU 2):** the 12 capture clips with the default request: dumps equal to before (bit identity); the
  mixed six-video row of section 7; VRAM of a video-only engine whose videos never choose faces (no face session).

### VC4 `v8-vc-pose-engine`: the photo engine's `pose` branch

- **Files:** `frame_engine/src/models/{yolo,rows,families}.rs`, new `frame_engine/src/branches/pose.rs` and its
  tests, the photo phase that runs a branch (`frame_engine/src/photo/`, by `rg "Branch::Signals|\"signals\""`),
  `frame_engine/src/photo/clock.rs` (stage `pose`), `frame_engine/src/wire/plan.rs` (`PoseSpec`),
  `scripts/codegen/frame_engine_contract.py`, `contracts/json/frame_engine_v1.json` and the plan cases,
  `src/domain/frame_engine_wire.py`, `src/domain/processing_plan.py` (`Branch`, `ALLOWED`), `src/services/engine_inference.py`
  (`pose_spec()` beside `ocr_spec()`), `src/config/` (`OP_POSE_MODEL`, read once), `export/model_sources.py`,
  `scripts/lib/model_groups.sh` (group `pose`), `env.template`, golden `frame_engine/tests/golden/metrics_families.json`
  (the new stage), `docs-site/docs/architecture/frame-engine-and-ingest.mdx`.
- **Tests:** the plan parser cases (missing `PoseSpec`, wrong task); the YOLO family serves a pose manifest and refuses
  a segment one; the branch's rows against the `yolors` reference forward on the CPU tier fixture (YOLO26 and YOLO11
  pose: key points within 1e-3 px of the reference, the bar of `02_sources.md`); the answer's tensors are normalized to
  the displayed photo after orientation (a rotated fixture); the stage clock pins `pose` in `STAGE_BRANCH`.
- **Pending wave:** 64 photos through the engine `pose` branch on GPU 2 against the reference rows; the row in
  `02_sources.md` section E.

### VC5 `v8-vc-photo-stages`: `pose` and `open_vocab` as photo stages; `run_on_ingest` retired

- **Files:** `src/domain/processing_choice.py` (`ProcessingStage` + `pose`, `open_vocab`; `KIND_ALLOWED`;
  `_STAGE_BRANCHES['pose'] = ('pose',)`; `FEATURE_NEEDS` `poses`, `prompt_objects`), `src/domain/processing_words.py`,
  `src/schemas/curation/processing.py` (`ProcessingStages`, `StageOverride`), `src/services/curation/ingest_gpu_decode.py`
  (`ingest_engine_plan` adds `pose` with `pose_spec()`), the pose answer reader beside `ingest_detector_items.py`
  (items through `index_items`, class by name, `keypoints`), `src/db/models/items.py` (`Detection.keypoints`),
  `src/services/curation/open_vocab_ingest.py` and the set's schema, model and sweep files of section 4.7,
  `src/services/curation/{reprocess_models,reprocess_vocabulary}.py` (scope `pose`, `analysis_skipped` `pose`),
  `src/domain/staged_analysis.py`, `src/services/curation/processing_backfill.py`, migration `0076_pose_and_prompt_stages.py`,
  `tests/db/_schema_head.py`, `contracts/`.
- **Tests:** stage rules and effects; a library with `pose` on sends a plan with `pose` and stores items with class
  `person` by name and key points (asserted on stored rows); a stored choice with `pose` and no installed model is 409
  `model_missing` at ingest; `open_vocab` on marks new photos `pending` for the drain and off marks nothing (red on
  today's code, which reads `run_on_ingest`); a set body with `run_on_ingest` is refused by the schema; the reprocess
  `pose` scope selects only `skipped`/`stage_off` rows; the lock rule: a pose item next to an import-validated
  person item leaves that item's class and box as they were. Pending wave: 0076 up and down with stored documents and
  set bodies; query plans of the new selector.

### VC6 `v8-vc-job`: the analysis job follows each video's choice

- **Files:** `src/services/library/video/{analyse_job,analyse_ports,analyse_stills,reanalyse,recheck,detail}.py`,
  `src/routers/curation/library_video_analysis.py` (`VideoAnalyseRequest`), `src/schemas/curation/library_video.py`
  (`AnalysedWith`), `src/db/repos/video_frames.py` (`finish_video` writes `analysed_choice`, `analysed_stages`),
  `src/db/repos/video_dispatch_reads.py` (the skip reasons), `src/services/library/video/dispatch.py` (backlog words),
  `src/domain/video_choice.py` (`BUILT_VIDEO_STAGES` + `pose`), `src/domain/video_words.py`, `contracts/`.
- **Scope:** sections 4.2 (resolution at start, checkpoint, requested choice), 4.3 (the analyse route body,
  `VideoDetail.analysed_with`), 4.4 (the video field of an uploaded file is stored at registration), 4.9's client half
  (`build_request` sets `object_model`, `classes`, `want_faces`, `sample_every_s`, `tasks_version`; `pick_replica` by
  capability; `ensure_loaded` before the stream, once more on `model_not_loaded`), `still_plan(choice)` and the poster
  plan from `still_branches`, 4.12 (ledger).
- **Tests (red first):** `still_plan` of a library with photo `ocr` off and video `ocr` on reads text (the video choice
  is its own) and of a video choice with `ocr` off does not; a checkpoint written under one choice resumes with it after
  the library default changed; a `choice` on the analyse route is stored as `requested_choice` and used by the nightly
  re-check; a C++-only replica set (`tasks_version` 0) gets the default request and a custom one waits with
  `video_engine_lacks_tasks`; `model_not_loaded` loads and tries once; `finish_video` writes `analysed_stages`; the
  video `face_detector` row is `stage_off` with faces off. Pending wave: a live harness video with an OCR-only choice and
  one with `label_objects`.

### VC7 `v8-vc-labeling`: per-still boxes, kept stills, videos sent to a labeling project

- **Files:** new table model in `src/db/models/library_video.py` (`VideoStillBox`), `src/db/repos/video_frames.py`
  (`store_window` writes still boxes, `reset_for_analysis` drops them), `src/services/library/video/analyse_window.py`
  (`EngineStill.objects`, `_keep`), `analyse_stills.py` (pose rows of a still), `src/db/models/items.py`
  (`Detection.track_no`), `src/db/models/photos.py` (`PhotoProvenance.origin_t_s`), `src/db/repos/combine_reads.py` (a
  video-still read), `src/services/library/send_to_project.py`, `src/services/projects/combine/{page_plan,item_copy,record_copy}.py`
  [U: the lane confirms which combine modules copy items], the erasure runner's read of `ix_photo_provenance_origin`
  (by `rg "origin_image_id" src/services`), migration `0077_video_still_boxes.py`, `tests/db/_schema_head.py`,
  `contracts/`.
- **Tests:** a window's object boxes are stored per still with class names from the registry and their track numbers;
  `_keep` keeps a boxed still for `label_objects` and drops it for `find_in_videos`; send of a video with two kept stills
  makes two target photos and one item per box with a machine opinion by name; a second send adds nothing (sha256);
  erasing the library video finds the copies by `origin_image_id`; a human-validated class on a target item survives a
  re-send; cross-project leak bodies for the changed route. Pending wave: 0077 up and down; plan tests as the app role
  for the still-box read and the combine read; the live harness send.

### VC8 `v8-vc-prompts-video`: SAM 3 on kept stills

- **Files:** new `src/services/library/video/prompts_job.py` (kind `library_video_open_vocab`, registered with its
  route in `src/config/task_routes/`, queue `open_vocab`), `src/config/job_kinds/` (the kind module), `analyse_ports.py`
  (`FOLLOW_UP_KINDS` gains it only when the choice has `open_vocab`), `src/domain/video_choice.py`
  (`BUILT_VIDEO_STAGES` + `open_vocab`), `src/services/curation/open_vocab_run.py` (its target-to-box step reused, not
  copied).
- **Tests:** the job writes `open_vocab` still boxes with the target's class name and `mask_polygon` when asked; a
  segmenter outage writes nothing and retries; a video whose choice has no `open_vocab` queues no job; no active set
  is a no-op with the served reason. Pending wave: a live run with the segmenter on its card; per-still time on an A6000.

### VC9a `v8-vc-ui-choice` and VC9b `v8-vc-ui-labeling`: the frontend

- **VC9a files:** `frontend/src/routes/p/[project]/settings/processing/+page.svelte`, new
  `frontend/src/lib/components/processing/{VideoChoicePicker,VideoStageRow,DetectorPicker}.svelte` and tests,
  `frontend/src/lib/components/library/video/VideoPane.svelte`, `frontend/src/lib/components/library/LibraryBulkBar.svelte`,
  new `frontend/src/lib/components/library/video/AnalyseWithDialog.svelte`, `frontend/src/lib/api_libraryVideo.ts`,
  `docs-site/docs/guides/{processing,library-videos}.mdx`. The dialog commit needs VC6's route body.
- **VC9b files:** the item viewer's skeleton overlay (found with `rg "mask_polygon" frontend/src`), the send-to-project
  dialog's video counts, the pose filter chip.
- **Tests:** vitest for each component (served words rendered, no client-side dependency logic); `npm run check`,
  `npm run build`; pending wave: Playwright e2e (choose a video preset, analyze one video with OCR only, see "Analyzed
  with"; send a video to a project and open a still item with its box).

### VC10 `v8-vc-plates-video` (after the owner's yes)

Section 4.8: the follow-up job, per-track plate storage under the plate-text policy, its purge and retention, the
`plates` video stage (needs `detect`), and the `BUILT_VIDEO_STAGES` entry. Its card is written when the owner answers
question 9, against the renamed vocabulary.

## 7. The test wave and owed rows (coordinator)

After each merge, the offline guard tests. Then one wave on the merged tree: the offline suite, the DB tier
(migrations 0075 to 0077, the plan tests as the app role), `tests/native/`, frontend check, build and vitest,
`.venv/bin/pre-commit run --all-files` and pre-push, the live harness rows of VC2, VC6, VC7, VC8, and the Playwright
e2e of VC9a and VC9b.

GPU rows (GPU 2, short holds through the host lock wrapper, each under 10 minutes):

1. **Default unchanged:** the 12 capture clips with the default request, dumps equal to before VC3 (stills, boxes,
   tracks, windows).
2. **Mixed sets at once:** six videos together: A `{ocr}`, B `{detect}`, C `{open_vocab}` (segmenter on its own card),
   D `{detect, faces}`, E `{pose}`, F `full`. Recorded: calls per model per video owner (A, C, E make no engine call,
   B makes no face call), rows per batch per model, video hours per wall hour per video, and that D's and F's tracks
   equal their solo runs.
3. **VRAM:** a video-only engine whose videos never choose faces holds no face session; base VRAM against today.
4. **Pose:** the 64-photo engine rows of VC4.
5. **SAM 3 per still:** milliseconds per still per prompt set on the segmenter's card.

Results go to `02_sources.md` section E and the private run folder; public tables use COCO data only.

## 8. Verification: done when

- A library's video section set to "Find in videos" analyzes a new video with no object detector call (the engine's
  call log for that video owner holds only face calls) and its detail says "Analyzed with: faces, whole-frame vectors,
  text".
- Six videos with different sets run at once on one engine, and no video called a model it did not choose.
- A video analyzed again with `{pose}` stores pose still boxes and keeps its stills; sent to a project, each still is a
  photo whose items carry class `person` by name and key points.
- An upload of three photos with three per-file sets stores each with its own branches; a fourth file asking for a
  stage the project has off is refused 422 before anything is stored.
- A choice that needs a model that is not installed is refused on write, and a stored one waits with `model_missing`;
  a video choice the C++ engine cannot run never reaches it.
- `rg "run_on_ingest|load_models|LINKED_VIDEO" src engine/crates frontend/src` finds nothing; `rg "LibrarySelection"
  src/routers/curation/library_video_analysis.py` finds only the field of `VideoAnalyseRequest`.
- `git worktree list` shows no lane worktree left behind.

## 9. Owner questions, each with a recommendation

1. **Video choice separate from the photo choice, or following it?** Recommend separate (`video_processing`), default
   = today's video analysis, with the page saying which photo stages videos do not follow. Following the photo choice
   would silently change every library's video analysis (for example, `like_immich` would turn off video objects).
2. **May a per-file or per-video choice at ingest widen the project's choice?** Recommend no: ingest narrows; an explicit
   "Analyze again with" (videos) or a reprocess (photos) may name any set the project can run, except past the faces
   and plate-text privacy switches. This keeps the project choice the honest ceiling of what automatic paths spend.
3. **The default video detector:** keep `OP_VIDEO_OBJECT_MODEL` as the default and let a person pick any detect model
   (for example the library's photo detector, so photo and video classes match)? Recommend yes.
4. **Pose now, on stills only for video?** Recommend yes: a stage off by default, photos and video stills; per-frame
   pose deferred until someone needs per-frame key points.
5. **Export and training of pose key points and SAM 3 masks** (Ultralytics pose and segment label formats, YOLO26 pose
   and segment training)? Recommend a follow-up plan after this one: this plan stores both in the shapes those writers
   need, and today's export keeps writing boxes and says so in its preview.
6. **SAM 3 on video only on kept stills, in a follow-up job, never per frame?** Recommend yes (section 4.7: inline
   would stall engine slots; `sam3rs`'s tracker takes clicks on frame 0 only).
7. **Still storage for labeling:** keep every sampled still that has a box when the video's choice has a labeling stage
   (and every still with `open_vocab`), up to 900 per video? Recommend yes, with the bytes shown in the video detail;
   the alternative (decode the frame again at send time) risks a box drawn on the wrong frame.
8. **Send videos to a labeling project as stills with their boxes?** Recommend yes; "label a whole track at once" is a
   later plan on top of the stored track numbers.
9. **Plate reading on video** (per vehicle track, under the plate-text policy) after the rename lane? Recommend yes, as
   VC10 after `v8-plate-names` merges.
10. **Retire the open-vocabulary set's `run_on_ingest` into the `open_vocab` stage?** Recommend yes (one switch per thing,
    plan 10's F5 rule), with the migration of section 4.7.
11. **Still intervals of 1, 2, 5 and 10 s, default 2 s?** Recommend yes; 2 s is research run RV2's choice, and the
    900-still cap still widens the step for long videos.
12. **Backfill a video stage by a whole re-analysis, not an additive pass?** Recommend whole re-analysis now; build the
    additive pass only if a measured backlog shows the need.
13. **Per-file sets in the upload UI?** Recommend API and manifest only for now; the upload dialog keeps its one
    "Skip for this run" for the whole batch.

## 10. Sources

- protobuf.dev, "Language Guide (proto 3)": "Updating A Message Type", "Unknown Fields", "Default Field Values"
  (read 11 Dec 2026).
- grpc.github.io, "Status codes and their use in gRPC" (`FAILED_PRECONDITION`, `INVALID_ARGUMENT`).
- Ultralytics 8.4 documentation, "Pose Estimation Datasets Overview" and "Instance Segmentation Datasets Overview".
- `sam3rs` 0.4.0 README (`~/.cargo/registry/src/index.crates.io-*/sam3rs-0.4.0/README.md`): speed tables, "Video
  tracking".
- Alembic "Operation Reference"; PostgreSQL 18 manual, "Arrays" and "JSON Functions and Operators".
- In the repository: plan 10 and its review (section 10); plans 06, 06a (cards E2, F1) and 06b; `02_sources.md`
  (pose parity rows; owner answers of 6 Dec); `docs/VISION_AND_GOALS.md`; the code paths named in sections 1 and 4.
