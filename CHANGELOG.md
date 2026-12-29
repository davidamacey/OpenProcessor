# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Releases 0.2.0, 0.2.1 and 0.3.0 are published on GitHub; their entries below are
the content of those tags. The entry headed `Pre-release 0.1.0` is the earliest private
history of this codebase and was never published. This release is `[0.8.0]`.

## [Unreleased]

### Added

- **Rotated boxes at ingest (stage `obb`, off by default).** A rotated-box model's objects become items with their upright bounds and their four corners, drawn on the photo; their class is the model's label, by name, under the detect filter and class rule of the ingest policy. A reprocess scope `obb` covers the photos stored before. The model is not part of a model group yet.

### Changed

- The people of the pose model follow the ingest policy's detect filter, as the detectors' boxes do: a person that `classes`, `exclude_classes`, `min_confidence`, `min_box_area_frac` or `max_per_image` leaves out is no longer stored. At ingest `max_per_image` counts the boxes of all models together.

### Fixed

- A file edited in place no longer keeps the earlier people beside the new ones.
- A correct oriented-box model with a 1024 px input is no longer refused at upload: the check of the converted file now compares a trained `.pt` in 64-bit, so rounding is not read as a wrong file.

## [0.8.0] - 2026-12-17

This release moves the GPU work from NVIDIA Triton to a native Rust engine, which runs each network on a TensorRT engine built on the install's card or, where none is current, on its own GPU kernels. Entries marked **Breaking** change what a script, a setting or a command must use; the upgrade notes at the end of this section list who is affected, and `docs/releases/upgrade_0.7.0_to_0.8.0.md` lists every change and what the upgrade does with it.

### Highlights

- **One native engine replaces NVIDIA Triton.** A Rust frame engine decodes each photo once on the GPU and runs every network from that frame (the optional segmenter and VLM run as their own services), FP16 by default, on TensorRT engines built for your card or on its own kernels.
- **Your detectors run like ours.** Upload a YOLO detector or promote one you trained; it gets its own TensorRT engines and is offered for photos. In 0.8.0 videos run the default detector on every class; another detector, a class list or detection off leaves videos waiting.
- **Models load by task.** The library set stays loaded together; every other model loads when a task needs it, and an idle one is unloaded when another needs the room, so one card serves more features than it can hold at once.
- **Choose what a project runs**: a processing choice of stages per project, and `plan` or `stages` per request.
- **Review what the auto-label loop wrote**, with its measured precision and rate.
- **Camera RAW** is read in full where its embedded JPEG is not good enough.
- **Vehicles**: plate search finds look-alike characters, videos are included, and each vehicle has sightings, a map and what was seen with it.
- **Settings in the app**: sign-in, email, phones, videos, exports and project features moved out of `.env`, which is now a short starter file.
- **Two deployment layouts**: `home` (one application container) and `scale` (one per queue).

### Breaking changes

The upgrade moves your data and settings; a script, monitor or client of your own must change its calls.

- **Breaking: every gRPC port of the frame engine needs a sign-in.** Each call sends `authorization: Bearer <secret>`, `op-client` and, when it is not `bulk`, `op-queue-class` as call metadata; only the liveness call is open. The product's services do this themselves, with the secret the installer makes in `secrets/engine/`. A script of yours that called the engine directly must send the three entries, with a client made by `./openprocessor engine-clients add NAME`. Running a model directly and loading or unloading one need the product's own operator client.
- The home layout is no longer a footprint overlay of merged `worker` and `worker-fast` containers beside `api-py`
  and `jobs-beat`: those are members of `api`. `docker-compose.home-data-dir.yml` and
  `docker-compose.home-backup-nas.yml` are gone (the base data-dir and backup-NAS overlays now serve both layouts);
  `OP_HOME_CURATION_QUEUES`, `OP_STOP_GRACE_HOME` and the per-service `OP_HOME_*_MEM_LIMIT` keys are replaced by
  `OP_HOME_APP_MEM_LIMIT`, one limit for the combined container. The PgBouncer overlay is refused on home.
- **Names that carried the old model server's name are renamed, with no alias.** Request fields `triton_name` and
  `triton_model` are `served_name` and `served_model` (an old one is refused with 422 naming the new one), and so
  are the response fields (`frame_engine_status`, `frame_engine_loaded`, `frame_engine_unloaded`). The health key
  and the backend value `triton` are `frame_engine`. The error codes `triton_name_invalid`,
  `triton_name_reserved_separator`, `triton_unreachable`, `triton_deadline_exceeded` and `triton_unavailable` are
  `served_name_invalid`, `served_name_reserved_separator`, `frame_engine_unreachable`,
  `frame_engine_deadline_exceeded` and `engine_unavailable`. The bake-off flag `--triton-model` is
  `--served-model`. The engine metric `op_frame_engine_triton_call_errors_total` is
  `op_frame_engine_model_call_errors_total`. The upgrade renames the stored values (database revision
  `0110_served_names`).
- The frame engine is the only model server. `/health` and `/ready` report it under `frame_engine` (was `triton`).
- `models install` and `models repair` fetch hash-verified weight pairs (`model.safetensors` and `model.json`), and the
  `engines` group then builds the TensorRT engines the frame engine's settings need on its card (none with `--executor rust`);
  `models status` reads `models/` and works while the engine is down. The `model-export` and `model-export-worker`
  services convert checkpoints and build those engines; Triton's `.plan` builds are gone.
- The GPU placement key `triton` of `--gpu-plan` is `engine`.
- The Triton settings and the TensorRT build settings `OP_TRT_BUILD_TARGET` and `OP_TRT_WORKSPACE_GB` are retired and refused at start; `./openprocessor upgrade` removes them from `.env`.
- The Rust workspace moved from `native/` to `engine/`: workspace files in `engine/`, every crate in `engine/crates/<crate>/`, the C++ video engine in `engine/video_engine/`. Crate names, the `native` CI job and the `native` pytest marker are unchanged; build output is `engine/target/`.
- The segmenter is the Rust `op-segmenter` (`engine/crates/op_segmenter`, SAM 3 through sam3rs 0.4.0): it needs no PyTorch and no Hugging Face token, runs as a non-root user from a `debian:trixie-slim` image (about 680 MB unpacked) with cuBLAS 13 from a hash-pinned wheel, and reads its weights from a read-only directory. `POST /segment` and `GET /health` keep their bodies; the `SEGMENTER_INSTANCES`, `SEGMENTER_SHARED_WEIGHTS`, `SEGMENTER_COMPILE`, `SEGMENTER_ENABLE_MASKS` and `SEGMENTER_DEVICE` settings are retired and refused at start.
- The open-vocabulary pass asks the segmenter once per image, with every prompt of the set, through the new `POST /segment/prompts` (the image is encoded once, up to 32 prompts, a prompt that fails alone is reported in its slot and fails that image, never reading as "no hit"). The dry run's `estimated_calls` is the number of images, not images times targets, and `op_open_vocab_call_seconds` times the whole image call.

- The MobileCLIP image tower, the PE encoder, the plate reader and the OCR networks run on kernel runtimes of their own in the engine, replay captured graphs at FP32 as well as FP16, and a convolution tile is chosen for the served batch.
- Ingest asks the engine for crops and crop vectors whenever detection or poses run; a pose-only plan cuts them from the pose boxes. A pose box over an item a person validated or an import brought joins the item and leaves its class and box alone.
- **Breaking: the core ingest routes take one `stages` object, and the `/v1` copies of the upload routes are gone.** `POST /ingest`, `POST /ingest/batch` and `POST /ingest/directory` no longer take `enable_detection`, `enable_clip`, `enable_faces`, `enable_ocr`, `detect_near_duplicates` or `defer_heavy_ops`; they take the `stages` object the curation upload takes (`StageOverride`: `detect`, `embed_frame`, `faces`, `ocr`, `near_duplicates`, ...), as a form field on the two upload routes and as a JSON body on the directory route. A request that still sends a removed field is refused 422 naming the `stages` key that replaces it, and an upload form field the routes do not know is refused 422 `extra_forbidden` instead of being ignored. Replacements: `enable_detection=false` is `stages.detect=false`, `enable_clip=false` is `stages.embed_frame=false`, `enable_faces=false` is `stages.faces=false`, `enable_ocr=false` is `stages.ocr=false`, `detect_near_duplicates=false` and `defer_heavy_ops=true` are `stages.near_duplicates=false`. The batch answer no longer carries `deferred_ops` (it only counted `defer_heavy_ops`). `POST /v1/ingest` and `POST /v1/ingest/batch` (the Rust front's copies) are removed with the other `/v1` twins. Old: `curl -F image=@a.jpg -F enable_ocr=false -F detect_near_duplicates=false http://localhost:4603/ingest`. New: `curl -F image=@a.jpg -F 'stages={"ocr": false, "near_duplicates": false}' http://localhost:4603/ingest`. Directory, old: `POST /ingest/directory?directory=/photos&enable_faces=false`; new: `POST /ingest/directory?directory=/photos` with the JSON body `{"stages": {"faces": false}}`.

### Added

- The segmenter makes masks from clicks and from words over an internal gRPC port (`op.segment.v1`, SAM 3): the picture is encoded once, every further click on an object is answered from that. One click alone is asked in one pass, which on 200 COCO objects left 55 poor masks instead of 80. No app reaches the port by itself: the engine asks it. A `live` or `interactive` call goes before waiting `bulk` and `backfill` ones, which still get their turn, and a panic of the model ends the segmenter so that it is started again.
- **The segmenter can load its model only when it is needed.** With `SEGMENTER_LOAD=on_demand` SAM 3 takes no card memory until somebody asks for a mask, a labeling pass or a test, and `SEGMENTER_IDLE_UNLOAD_S` gives the memory back after a quiet time. The project screens say ready or waiting for memory, never broken, and a long labeling pass waits for the load and skips no photo. The default, `start`, loads at start as before.
- **One command installs the engine with AI masks.** `./setup-openprocessor.sh --tiers engine,segmenter` installs the image engine and SAM 3 for your other apps, with no port of the segmenter published and the model loaded only when a mask is asked for. A product install with the segmenter gets the engine's `SegmentPrompt` switched on (`OP_FRAME_ENGINE_SEGMENTER`), at its next upgrade or repair too, and the tiny and small footprints load its model on demand. The installer's licence notice says that the SAM License also covers what the apps that call your engine do with it. The Helm chart has a segmenter, off by default.
- **The frame engine loads YOLO classification models.** A converted classification model in the model repository loads and answers `output0`, the probability of each class in the head's order, over the engine's `ModelInfer` tensor call; the names of the columns are the model's `class_names`. No ingest stage calls one. The reason `pose_head` of the metric `op_frame_engine_model_executor` is now `task_head`, given for every YOLO model that is neither a box detector nor a pose model.
- **The frame engine loads YOLO classification models.** A converted classification model in the model repository loads and answers `output0`, the probability of each class in the head's order, over the engine's `ModelInfer` tensor call; the names of the columns are the model's `class_names`. No ingest stage calls one. The reason `pose_head` of the metric `op_frame_engine_model_executor` is now `task_head`, given for every YOLO model whose task has no TensorRT form.
- **Pose models run on TensorRT.** A YOLO pose model has TensorRT engines like a box detector: the install builds them, and `auto` uses a current one, else the engine's own kernels. The rows are the same; their last digits may differ between the two executors. A pose engine that fails to build fails the install's engines step, as a detector's does; pose is still served on the engine's own kernels.
- **The frame engine loads YOLO oriented-box models.** A converted oriented-box model in the model repository loads and answers `output0`, 300 rows of `cx, cy, w, h, score, class, angle` per image in the model's input pixels, over the engine's `ModelInfer` tensor call. The values are the model's own, with no angle rule applied; a call can set a score floor and a row limit. A class number is a column of the model's `class_names`. No ingest stage calls one.
- **Oriented-box models run on TensorRT.** A YOLO oriented-box model (`OBB`, `OBB26`) has TensorRT engines at its own input size: `models engines` and the export worker build them, and `auto` uses a current one, else the engine's own kernels. The rows are the same; their last digits may differ between the two executors.
- **Classification models run on TensorRT.** A YOLO classification model has TensorRT engines at its own input size: `models engines` and the export worker build them, and `auto` uses a current one, else the engine's own kernels. The engine runs the network up to the logits and the softmax stays on the engine's own kernels; the last digits of the probabilities may differ between the two executors.
- **A classification stage for photos.** The stage `classify` of the processing choice (off, and in no preset; migration `0113` adds the stored key) runs a classification model on each detected object. Its answer becomes the object's class only when the model is sure and the name is one of your classes; otherwise it is kept as a suggestion, and a person's decision always outranks it. The reprocess scope `classify` runs it on the objects stored while the stage was off. No model group installs a classification model yet: turning the stage on is refused until `yolo26_small_cls` and its class names are in the model repository.
- **Contact sheets for labeling.** A VLM endpoint has a new setting, `crop_layout`: `sheet` shows the model four crops on one image, each at its own size up to 936 px in a numbered cell. `separate`, one image per crop, stays the default. A reply that misses, repeats or invents a cell labels nothing. Where a model would shrink the sheet (the default catalog model, older Claude models with large crops, a model not in the catalog) the crops go as separate images and the endpoint form says so (`vlm_sheet_unsupported`). Labeling quality of a sheet against separate images is not measured yet.
- **A Models screen, with a switch for every model.** Settings, Administration, Models lists the built-in models,
  the plate add-on and your detectors with their purpose, state and card memory; load, unload, delete, add a
  detector and use it in processing from the same screen. `GET /models/catalog` serves the list. A model turned
  off (server settings, section `models`) takes its stages with it, and a call that names it is refused 409
  `model_disabled`. The plate models are off on a fresh install; an upgrade keeps them on when the install holds a
  supplied plate detector. A `model_memory_full` refusal lists each loaded model and whether it could be unloaded.
- **Your promoted and uploaded detectors run on TensorRT.** A model promoted from a training run, uploaded (`POST /models/upload`, Admin, Add a detector) or converted by the upgrade from 0.7.0 now gets its TensorRT engines from the same build as the shipped models (`export/trt/build_engines.py`), on the frame engine's card: the conversion keeps the checkpoint beside the weights (`models/<name>/<version>/source.pt` or `source.onnx`), the export worker builds the engines the frame engine asks for before it loads the model, and the installer's engines step, `--repair`, the upgrade and `./openprocessor models engines` rebuild them for a new card or TensorRT version. Under `yolo=tensorrt` an engine that cannot be built refuses the promote or upload (`engine_build_failed`, nothing is added); under `auto` the model runs on `rust` and the export status or the promote result (`engine_message`) says why. The `model-export-worker` now reserves `FRAME_ENGINE_GPU_ID` instead of `API_GPU_ID`.
- Server settings screen for administrators (Settings, Administration): sign-in, email, phones, videos and exports are changed in the app instead of `.env`; every option and sentence comes from the server.
- **A labeling project can filter its objects by the faces inside them (server side; the filter controls come next).** A new stage `face_traits` (off in every preset, so off until a person stores it, and only while `OP_FACES_ENABLED` allows faces) makes a workspace find the faces of its new photos and judge their eyes and smiles. It runs the engine branches `faces` and `expressions` and never `face_embed`, so no person, no face vector and no face cluster is made. New optional filters `face_eyes` (`open` or `closed`), `face_smiling` and `min_face_sharpness` on every item list, search and export (400 on a library or while faces are off); a face counts for an object when the middle of its box lies inside the object's box. `openprocessor faces purge` removes workspace faces with the library's. Migration `0106_face_traits_stage` adds the stored key, off, to every stored processing choice
- **The photo info shows the model's short caption, and Library settings has its own switch.** The info panel prints the served `machine_caption` under your own caption, labelled "Written by a model" with the served model name; nothing is drawn while none is served (not made yet, or the switch is off). **Write short captions for photos** in Library settings sends `machine_captions`. Docs: Library settings, Search and ask.
- **A local store moves into a bucket.** `./openprocessor storage move --to s3://<bucket> [--storage-endpoint URL] [--storage-region REGION] [--storage-access-key-id-file PATH --storage-secret-key-file PATH] [--dry-run] [--yes]` stops the stack, copies every file of the local store to the bucket key equal to its relative path, reads every object back and compares its SHA-256 with the file, and only after a clean verify writes the bucket settings to `.env` (and the key files under `secrets/storage_s3/`) and starts the stack again; it refuses while a container of the install is still running. The bucket must be this install's: the move refuses a bucket that holds any other object or the marker (`.openprocessor/install.json`, this install's id) of another install, and a bucket whose listing cannot be read, so two installs never share keys in one bucket (a resumed move finds its own marker and carries on). A different object already in the bucket stops the move and nothing is overwritten; a re-run copies only what is missing; the old folder is kept until you remove it. The installer still refuses every other storage change on an installed product, and its refusal now names this command. `scripts/test/two_host_s3.sh` is the proof run on two compose projects that share only the bucket, the database and the broker.
- **The engine decodes a camera RAW in full.** A RAW file (DNG, CR2, CR3, NEF, ARW, RAF and the rest of the table of accepted types, a TIFF-shaped one included) is found by its content and developed by LibRaw 0.22.3 on the engine's CPU decode lanes: camera white balance, sRGB, AHD (one pass for an X-Trans sensor), 8 bit, no crop, then the engine's own orientation. Its `decode_route` is the new `cpu_raw`; a file LibRaw reads as damaged is answered `corrupt`, one it does not support `decoder`, one past a size limit `huge`, and the counter `op_frame_engine_host_refusals_total{container,reason}` counts every host-route refusal. RAW suffixes are now upload types, so `OP_UPLOAD_ACCEPTED_EXTENSIONS` may name them (an upload is still capped by `MAX_FILE_SIZE_MB`, which most RAW files exceed). `op-frame-engine host-decode` (`--png OUT FILE`, `--sweep LIST --root DIR`) shows on the CPU what the host route makes of a photo and why one is refused. The hybrid rule that prefers the embedded JPEG is a separate change.
- **A camera RAW is shown by its embedded JPEG only when that is big enough; otherwise it is decoded in full.** The JPEG inside a RAW serves as the photo when its long side is at least 3,000 px, its shape matches the frame's and it holds every cut asked of it (the constant `RAW_PREVIEW_MIN_LONG_SIDE`, no setting). A smaller or missing preview (Panasonic GH6, Phase One, Canon R5 Mark II) no longer refuses the photo as `no_embedded_jpeg`: the engine decodes the RAW itself. A preview the engine cannot read is retried once with the RAW. The photo is stored at the RAW's full size, so zoom to 8,192 px, prints and exports decode the RAW in full. Counted by `op_raw_decode_source_total{source,reason}`; the ingest error kind `no_embedded_jpeg` is gone.

- **One reference page for every environment variable.** The new page Configuration > Environment reference lists each variable the product reads with its default, a one-line help text and who reads it, grouped by what it is for; it is generated from the catalog `src/config/env_catalog.toml`, which also feeds the installer's list of computed keys. A guard test keeps the catalog and the code in step: a variable the code reads (any name, not only `OP_*`) without a catalog row, or a row nothing reads, fails the offline suite.
- **A person can review what an auto-label loop wrote, and the loop reports its measured rate.** `GET /curation/projects/{project}/assist/loops/{loop_id}/review?queue=verify|blind_audit` serves the loop's machine labels a page at a time: `verify` shows each with its class, grouped by class (the class holding the largest propagated cluster first, then the least agreeing cluster), with a seeded 5 percent random share mixed in so that a precision read from the answers is not biased by the order; `blind_audit` serves a seeded sample of at least 30 labels (about 1 percent) and never shows a class. `POST .../review` takes 1 to 200 decisions (accept, correct, reject, skip): the accepted and corrected items are written as one label operation (undo it with `POST /label_ops/{op_id}/undo`), an item whose class a person, a validated import or the test holdout owns answers `item_locked` and is not touched, and a decision sent twice answers the stored one. `GET .../metrics` answers labels per hour, VLM crops per label, the loop's own audit agreement, its precision against a person with a Wilson interval (blind audit only) and the review minutes per 100 labels (each decision counts at most two minutes). The `assist_loop.review_queue` event carries the sizes of the two queues after each batch.
- **Cropwright has a review screen for the auto-label loop, and shows its metrics.** In the loop's run view, **Review the labels** opens the two queues the server serves: verify (the label with its class: Accept, Correct, No class fits, Skip) and the blind audit (never a class). Answers go out in batches with the served time and the time the person was actually looking, which stops while the tab is hidden. A locked item shows the server's refusal and is not counted. Below it a metrics block shows labels per hour, VLM crops per label, the audit agreement, the precision against a person with its Wilson range and the review minutes per 100 labels, or "not measured yet". The loop wire types are now pinned to the generated contract by a test.
- **Four more dead-code and supply-chain gates.** `knip --production` (`frontend/knip.production.jsonc`) reports an export or a file that only tests use; `noUnusedLocals`, `noUnusedParameters` and `allowUnreachableCode: false` are on in `frontend/tsconfig.json`; `scripts/codegen/check_rust_unused_pub.py` finds `pub` Rust items nothing names (rustc cannot see them in a library crate; its baseline is empty and only shrinks); `scripts/codegen/check_unreferenced_files.py` finds tracked scripts, docs, fixtures and examples that no reached file names (a reviewed allow-list holds the files a tool or loader reaches by layout). `scripts/dev/audit_advisories.sh` runs `pip-audit` over the pinned requirements files and `npm audit --audit-level=high` over the frontend and docs-site lock files, at push (`advisories-pip`, `advisories-npm`) and in the Security Scan workflow (weekly too). Dependabot now also watches the `op-server`, `postgres` and `segmenter` Dockerfiles, and its Docker updates are weekly.

- **The analyst of one vehicle.** `GET .../library/vehicles/{vehicle_id}/map` (positioned sightings as drives, at most 2,000 points), `/together` (plates read in the same photo, or in the same video within `window_s` seconds) and `/nearby` (plates read within `radius_m` metres of its places); `GET .../library/videos/{image_id}/plates` (the plates read in one video, by track, with the second to seek to) and `GET .../library/videos/{image_id}/still?t_ms=` (the kept still a plate was read on).
- A project runs only the stages it needs. Every project has a **processing choice** (a preset or a custom set of stages: detection, region stage, object vectors, whole-photo vectors, faces, text, near-duplicates, quality signals, clustering, previews), read and written with `GET`, `PUT` and `POST .../preview` of `/curation/projects/{project}/processing`. An impossible set is refused with 422 `processing_invalid` and a reason; nothing is added or dropped to make it valid. Ingest follows it: the engine plan holds exactly the branches the choice runs, so a project with detection off needs no detector, one with whole-photo vectors off computes none, and one with clustering off places no new object in a cluster. A stage that is left out writes a `skipped` ledger row with the reason `stage_off`. The plate pass does nothing while detection is off. A project that never picked a choice runs everything, as before.
- One run can leave stages out of the project's choice, never add one: `stages` (only the stages to skip, each `false`; the stages that need them go too) on `POST /ingest/batch`, `/ingest/objects`, the bulk start, a source (`POST` and `PATCH`, `{}` clears; served on the source status), the upload form and the direct-upload finish, dataset import options, and `--skip STAGE` of `bulk_ingest.py` and `ingest_upload.py`. A `true` for a stage the choice has off is refused with 422 `processing_invalid`, reason `stage_not_in_choice`. The core `enable_*` and `detect_near_duplicates` switches (and `defer_heavy_ops`) of `/ingest` and `/ingest/directory` are the same override: absent says nothing, `false` skips, an explicit `true` for a stage the library has off is refused; `/ingest/directory` now honors them instead of answering 422.
- Turning a stage on offers a backfill: the answer of `PUT .../processing` lists, for each stage the write turned on, the reprocess that fills it (`backfill`). The reprocess selector `analysis_skipped` finds the photos stored while `faces`, `ocr` or `signals` was off, and the new `signals` scope measures colors, sharpness and exposure for them.
- An FP16 path for the vision-transformer family in the native engine: PE-Core (both buckets), the MobileCLIP image tower and the plate reader take a `Precision` parameter on their session builders, as the detectors and the face networks do (`vit_rs`). FP16 activations, cuBLASLt products with FP16 operands and FP32 accumulation, layer norm and softmax with FP32 statistics, the final projection and normalisation in FP32, and a per-image FP32 rerun of any image whose casts flag a value FP16 cannot hold (the guard of the other families). Attention of heads of 64 and 32 channels runs on tensor cores (new kernel area `vit16`, FlashAttention-2's forward pass on `mma.m16n8k16`). On an RTX 3080 Ti PE-Core-L14-336 takes 9.9 ms per image at FP16 against 42.4 at FP32 and 34.5 with TF32 products (batch 8; 5.9 against 17.8 and 14.8 for the 224 crops), every image at cosine 0.9999 or better with its FP32 embedding. The plate reader reads the same slots as FP32 on 99.7% of 600 real plate crops. The FP32 path is unchanged.
- `./openprocessor config image SERVICE TAG|IMAGE` sets the image of one service in the install (its `OP_*_IMAGE` key) after checking that the service is one of the install's compose services and that the image exists locally or in its registry; it never prints other values of `.env`. `./openprocessor config workers [N]` shows or sets `API_WORKERS`, the API's process count, on both layouts (a `WEB_CONCURRENCY` line in `.env` was and stays ignored; the command says so).
- A detector's score floor, overlap threshold, class rule (per class or agnostic) and maximum detections are settings, not constants. `GET` and `PUT /models/{model_name}/suppression` (and the `/v1` twins) read and store them per model (the table `model_suppression_settings`); ingest, the library and the region cascade use the stored values, and `/detect` and `/detect/batch` take `confidence`, `iou`, `agnostic` and `max_det` per request, each either side of the model's own value. The suppression runs on the GPU for every detector from one kernel whose per-image parameters are written to a device buffer before each replay, so one captured graph serves every setting; the Python post-filter on `confidence` is gone (the engine's comparison is strictly above the floor). A head with no suppression (YOLO26) takes only `confidence` and `max_det` and refuses the other two with 422 naming the model and the field.

- Two deployment layouts, chosen with `--layout auto|home|scale` (`OP_LAYOUT`). **home**, the default on a fresh
  install, runs the front, the Python API, two Celery workers and the beat (and, with the curation tier, the two
  stream workers) as members of one `api` container under s6-overlay: 8 containers always on, for one machine of any
  size. **scale** is one container per queue (19 with the default tiers) and needs the `standard` footprint. An
  install from 0.7.0 keeps its shape on upgrade (`tiny` and `small` are home, `standard` is scale). Both run the same
  images and database.
- `./openprocessor layout [show]` and `layout set home|scale [--wait] [--timeout SECONDS]` change the layout with no
  data step; the installer stops the containers the new layout does not run before it starts the new set.
  `./openprocessor reload MEMBER` restarts one process of the combined container (code edits only).
- In the combined container a retired setting stops the container with a nonzero exit code and a log line that names
  the variable; a member that keeps crashing waits 5 s to 60 s between starts; the container's health is the front
  and the Python API, and `./openprocessor status` lists every member. Logs carry a `member` field and Prometheus has
  a `home-members` job. `backup-worker` stays its own container on home, so the database owner and superuser
  passwords and the backup secrets are not mounted in the combined one.
- Acceptance: `scripts/release/acceptance_run.sh --layout home|scale` and `--upgrade-from vX.Y.Z`, with `layout` and
  `upgrade_layout` phases; the release checklist runs the acceptance once per layout. The upgrade run seeds a 0.7.0
  install (`upgrade_seed`, and the files `--prepare-only` writes) and `upgrade_carry` checks each row of the upgrade
  ledger that the upgrade carries: the raw-detector profile, the retired `.env` names, plate reads, search results, a
  share link, a paired phone, a paused job and the converted legacy models.
- Every model runs inside the frame engine, in process, on GPU kernels written in Rust (cuda-oxide): the YOLO box detectors
  and the YOLO pose model, SCRFD and ArcFace faces, PE-Core and MobileCLIP2-S2 encoders and text towers,
  PP-OCRv6 and the plate reader. Nothing is compiled for your card at install.
- Model upload and export accept YOLO26, YOLO11, YOLOv8, YOLOv5u and original YOLOv5 checkpoints (`.pt`) and ONNX exports of the
  Ultralytics families. An original YOLOv5 `.pt` is read with PyTorch's restricted loader and a short list of safe classes; a
  checkpoint that needs any other class is refused and the message names it. Each conversion is checked against its source
  framework on two public photos before the weights are placed.
- FP16 tensor-core paths on cards of compute capability 8.0 and newer, FP32 on older ones. `OP_FRAME_ENGINE_FACES_PRECISION`
  (`auto`, the default, `fp32`, `fp16`) and `OP_FRAME_ENGINE_YOLO_PRECISION` (`auto` by default, `fp32`, `fp16`) choose. One precision
  per loaded model: an FP16 model holds no FP32 copy of its weights, and its softmax, layer norm, attention scores and reductions
  compute in FP32 inside the kernels. An image whose FP16 pass still reaches a value that is not finite fails with
  `fp16_non_finite` and is counted in `op_frame_engine_model_fp16_non_finite_total`; it is never run again in FP32.
- FP16 engines for the image encoders (PE-Core, MobileCLIP image tower) and the OCR networks and plate reader on the TensorRT
  executor, with the safety of the detectors: ModelOpt AutoCast engines, an image whose outputs hold a NaN or an infinity failed with
  `fp16_non_finite` and counted. A named `fp16` builds the FP16 engine only; `auto` builds both so either resolution has one. `OP_FRAME_ENGINE_ENCODER_PRECISION` and `OP_FRAME_ENGINE_OCR_PRECISION`
  (`auto`, the default: FP16 on compute capability 8.0 and newer; `fp32`; `fp16`).
- The PE image encoder's linear layers run on TF32 tensor cores on cards of compute capability 8.0 and newer, FP32 on older
  ones. `OP_FRAME_ENGINE_PE_PRECISION` (`auto`, the default, `fp32`, `tf32`) chooses; the other steps of the encoder stay FP32.
- Scheduling in the engine: priority classes with a turn for the lower ones, one turn per video, batches counted in rows, and a
  zero-wait call for video frames.
- The OCR networks (PP-OCRv6 detector and recogniser, crate `ppocr_rs`) have an FP16 tensor-core path, chosen by the `Precision` of the session builder like the YOLO and face ones: FP16 convolutions, windows, squeeze-excite, GELU, layer norm and attention with FP32 statistics and softmax, cuBLASLt linear layers with FP32 accumulation, the class head and its softmax kept FP32, and an image whose FP16 pass is not finite failed with `fp16_non_finite`. The FP32 path is unchanged.
- The native executor runs the FP16 forms of the image encoders, the plate reader and the OCR networks. `OP_FRAME_ENGINE_ENCODER_PRECISION` and `OP_FRAME_ENGINE_OCR_PRECISION` now choose them on the `rust` executor too: `auto` is FP16 on compute capability 8.0 and newer for PE, the MobileCLIP image tower and the plate reader, and FP32 below; both OCR networks stay FP32 under `auto` (the recogniser's FP16 form reads 97.98% of lines the same, below the 99% bar; the detector's FP16 map matches the FP32 mask at 0.889 IoU at worst as a TensorRT engine, below the 0.95 bar) and run FP16 only when `fp16` is named (committed accuracy rows for a model's own weights and card class can later switch one of the two to FP16 per executor, in the `[auto]` table of `engine/kernels/precision_bars.toml`; none is switched on, and the engines step builds the FP16 engine of one only once it is switched on for the TensorRT executor, or when `fp16` is named); `fp16` on a card below 8.0 refuses the model, naming the setting and the card. An image whose FP16 pass is not finite fails with `fp16_non_finite` and is counted in `op_frame_engine_model_fp16_non_finite_total`. The text towers stay FP32.
- Two histograms on the frame engine's metrics port: `op_frame_engine_model_batch_rows` and `op_frame_engine_model_queue_wait_seconds`.
- A photo or query on an idle model no longer waits the batch delay; a vector can move in its last bits with its batch size.
- The frame engine gives back a photo's decode memory once the photo is decoded. A photo waits for card memory no longer than its request deadline still allows, and the overload message says the wait it was given. The limit of one model call (`OP_FRAME_ENGINE_CALL_TIMEOUT_SECONDS`) counts from the start of the call's own batch, not from its place in the queue.
- `OP_FRAME_ENGINE_WAIT` chooses how the engine's threads wait for the card: `auto` (the default, the driver's own choice), `block` (a waiting thread sleeps and frees its CPU core) or `spin`.
- `OP_FRAME_ENGINE_TILE_TABLE` names a table of convolution tile choices timed on this card (written by `yolors sweep` or `yolors tune --write`), which the FP16 convolutions of the detector, face and text networks on the engine's own kernels then use. A tile changes speed only, never an answer; a table written for another card model refuses the start.
- The video analyser in the engine (NVDEC decode, resident detector and face sessions, a correlation-filter visual tracker, nvJPEG
  stills). The `video` tier still runs the DeepStream engine until the native video path passes its gate.
- The Rust `op-segmenter` replaces the Python segmenter (see Changed).
- A library chooses which tasks run on its videos, apart from its photo choice: `GET` and `PUT /curation/projects/{project}/processing/video` and `POST .../processing/video/preview` (libraries only; a workspace answers 409 `project_not_library`). The video choice names the tasks (detection, faces, whole-frame vectors, text, poses, prompts), the detector and the classes kept from it, the still interval (1, 2, 5 or 10 s) and `keep_stills`, in the presets `full`, `find_in_videos` and `label_objects` (detection with the stills kept) or a custom set. A task the server cannot run is refused with the reason, never dropped. The Processing page of a library has a Videos section for it, with a **Run now** step for each task turned on and a note under a task no video engine here runs.
- A file's own video choice at upload (`stages_by_file`, `--file-stages`): the library's choice narrowed for that file and stored as the video's own. **Analyze again with...** (`POST /library/videos/analyse` and `.../analyse/preview`, the video page and the selection bar) analyzes chosen videos with other tasks, lists every result the new run would replace or drop and runs only after the person confirms; the video page says **Analyzed with** what ran. A video's spans are served at its own sample step.
- Keep stills for labeling: with `keep_stills` on, the analysis keeps every still that holds a box and stores the boxes of the video's objects and people with it (migration `0079`). Sending a video to a labeling project copies its kept stills with their boxes, classes by name; the dry run counts them as `n_video_stills` and `n_still_boxes`; sending again replaces the items made from the stills and keeps every label. An item copied from a still shows its **Video time**.
- Poses: the pose model (`OP_POSE_MODEL`, default `yolo26_small_pose`, install group `pose`, loaded on first use) runs in the engine. The stage `pose` of the processing choice makes each person in a new photo an item of the class `person` with its 17 key points (`detections.keypoints`, migration `0078`), a crop and a crop vector; crops and crop vectors are cut whenever detection or poses run. A reprocess scope `pose`, the selector `not_run` and a filter `has_pose` on `GET /crops` and the item filter are new; the item viewer draws the skeleton and the filter bar has a pose chip. Poses are in no preset.
- Prompts (SAM 3) are a stage of the processing choice for photos and for the kept stills of a video. The stage `open_vocab` replaces the set option `run_on_ingest` (retired by migration `0078`: a project whose set ran on ingest gets the stage on). On a video the job `library_video_open_vocab` runs the active set on each kept still (up to 900 a video) and stores each hit as a box of the target's class; discovery targets (no class) run on photos only and the job counts the ones it skips.
- Accuracy of the served precision: `GET /models/status` serves, for each model, the measured accuracy of the precision and executor it was placed on, the Models page shows an amber warning when it keeps less than 99% of the FP32 score and says when it was not measured on this card, and the engine exports the number as a gauge. The evidence is `contracts/json/precision_accuracy.json`, rendered from `scripts/bench/ocr_precision_accuracy.py` runs on public text sets.

### Changed

- **Labels that had moved to a class reusing an old name return to the renamed class.** The upgrade finds classes
  renamed before it and the background scheduler recomputes their projects, a second time about an hour later if
  it finds more. A class you added under the old name to get labels back stays,
  and keeps what was labeled in it; the older labels leave it. See the upgrade notes
  (`docs/releases/upgrade_0.7.0_to_0.8.0.md`).

### Removed

- **Breaking: The `/v1` twins of the core API are gone; the API has one prefix.** Every core route answers at its unversioned path only (`/v1/detect` is `/detect`, `/v1/faces/recognize` is `/faces/recognize`, and so on for `/analyze`, `/embed`, `/ocr`, `/search`, `/query`, `/persons`, `/clusters`, `/ingest/directory` and `/models`: 47 paths); a call to a `/v1` path answers 404. `GET /` no longer carries `api_versions` or "(or /v1/...)" in `endpoints`. The Rust front's `POST /v1/ingest` and `/v1/ingest/batch` go in the same release. Upgrade note: change `/v1/<path>` to `/<path>` in your scripts.
- **Breaking: Five routes and one parameter nothing calls are gone.** `GET /connection_pool_info` (a Triton pool diagnostic); `DELETE /curation/projects/{project}/crops/{crop_id}/label` (the legacy undo: call `POST .../crops/{crop_id}/label/undo`, which answers 409 when there is nothing to undo, where the old route cleared the class); `PUT .../crops/batch_regions` (write boxes per crop with `PUT .../crops/{crop_id}/regions`, or states with `POST .../regions/batch_status` and `.../regions/batch_box_state`); `POST .../cluster/umap/rebuild` (the UMAP reducer refit nothing read; the next step a finished combine or import serves is `POST .../clusters/runs`, and the optional GPU clustering overlay's `cuml` code went with it); `POST .../ingest/objects/presign` (a read URL for a source-bucket object); and the `max_workers` query parameter of `POST /ocr/batch`.
- **Breaking: `GET /health` and the core `/clusters` routes are gone.** `GET /health` was an alias of `GET /ready` (same body, same 503 rules): call `/ready` (scripts, dashboards, the CLI and the installer already do; the Prometheus dashboards leave `/ready` out of the API rate panels where they left out `/health`). `GET /health/pe_text` stays. `GET /clusters/stats/{index}`, `GET /clusters/balance/{index}` and `GET /clusters/{index}/{cluster_id}` served the FAISS-era wire (`faiss`, `is_trained`, `empty_clusters` always 0) over the core library's serving run; read the same clusters through `GET /curation/projects/core/clusters` and `GET /curation/projects/core/clusters/{cluster_uid}`. A call to a removed path answers 404, and `GET /` no longer lists `clusters` among its endpoints.
- **Breaking: the embedding-space evaluation route and the promote request body are gone.** `GET /curation/projects/{project}/embedding/spaces/{space_key}/evaluations` and its models (`EmbeddingEvaluationView`, `EmbeddingEvaluationListResponse`) are removed, and a space promote takes no body: nothing ever wrote an evaluation, so the gate refused every promote unless `force` was sent. `force` and the 409 `embedding_evaluation_missing` are gone with it; Cropwright's Evaluation button and "Promote without an evaluation" are removed.
- **Unused schema is dropped by revisions `0098_drop_unused_schema` and `0099_drop_unbuilt_research`.** The table `upgrade_runs`, ten columns nothing read (engine build and parity columns of `model_engines`, `gpu_devices.cuda_index`, `cluster_partitions.peak_vram_mb`, `near_dup_runs.summaries_named_at`, `claims.subject_key_hint`) and the research tables and columns no feature was built on (`cluster_calibrations`, `cluster_backend_validations`, `embedding_evaluation_runs`, cluster naming and anchoring columns, loop preset columns, `cluster_memberships.state`). The upgrade applies them with no step; a restore point taken before the upgrade still restores.
- **Dead code the new gates found.** Thirteen `pub` engine items nothing used (`has_fp16`, `check_clip_built`, `linear_plans`, `stream_priority_range`, the fake device's `refuse_allocations` and the fake probe's `set_free`, `buffers_mut`, `Refusal::missing_images`, `JOBS_CHANNEL`, the job context's `slice_due` and its `started` field, `default_owner`, `source_objects::allowlist`, `run_image_from_device`), seven frontend helpers only their own specs called (`hasAcceptedBox`, `dominantShareTitle`, `conditionAt`, `orderOf`, `rejectKeyGlyph`, `endpointForTab`, `putBatchRegions` and the unused locals and parameters `tsc` reports), seventeen stale `vulture_whitelist.py` lines, the Triton-era label files under `pytorch_models/`, `scripts/create_ocr_test_images.py`, `scripts/validation/scrfd_pipeline_check.py` with its two helpers (it needed Triton), and the finished batch record `cc10_vlm_batch_evidence.md`.

- NVIDIA Triton, its model repository of `.plan` files and their builds, the Triton model-server path in the API and the benchmark
  scripts that read Triton's metrics.
- The promote request's `fp16` field (precision is the engine's setting).
- The Python segmenter: `docker/segmenter/{main.py,sam3_backend.py,requirements.txt}`, the `builder-segmenter` and `segmenter` stages of the root `Dockerfile`, the unused `POST /segment/batch` route, and the `segmenter-wire-cases-drift` hook with its generator (`contracts/json/segmenter_wire_cases.json` stays, frozen and guarded by the Rust tests).

### Fixed

- An object that the left edge of the picture cuts off has an outline: `mask_polygon` of the segmenter was null for it.
- **Number plates are read again on TensorRT engines.** The plate reader's engine already answers probabilities; the
  frame engine took them for raw scores, so every reading fell under the lowest accepted score and a plate was found but
  its text stayed empty.
- On a narrow screen the arrows of the video page stand in its bottom corners; they lay on the names of the people under the video.
- The release round refuses a loaded host also where `awk` is gawk: the check stopped with an error there and the host passed.
- **Transcripts work with the current OpenTranscribe.** It dropped the status route OpenProcessor asked, so every video
  it was sent was marked as deleted there; an upload sent again under a new file id was lost; a transcript that was not
  ready was never asked for again. A video it has no free place for now waits its turn and is offered again within
  minutes, not after an hour.
- **A video says when its transcript waits for an analysis that does not run.** A video is sent to OpenTranscribe only
  after it was analyzed; without the `video` tier it said "Waiting to be transcribed." for ever.
- **Erasing a video says when its recording is still in OpenTranscribe**, and counts it as erased only once it is gone.
- **Renaming a class no longer loses the class of its items.** After a rename, items labeled under the old name lost
  their class at their next recompute, and moved without a word to a new class that later took the old name. A
  rename now records the old name: labels, detector results, combine, reviewed negatives and the review tabs follow
  the class. Where it cannot be told which class a stored name means, the item has no class and is marked
  `class_unresolved`. Ingest now gives a detection named after a merged class the class it was merged into. A
  class merge computes the items without a class again, a dismissed suggestion stays dismissed when its class is
  merged, and the Disagreements tab now reads a detector's label with punctuation (`Monitor/TV`) as its class.
- **A held-out test item no longer changes class after a later run.** A detect or pose pass that joined an item of the frozen test set could write its answer over the stored one with the old date; once a person moved the item, it then took that class. The stored answer of a held-out item now stays.
- **A combine no longer changes the class of a held-out test item.** Combining projects could copy a source's machine label, with its old date, onto an item of the target's frozen test set; once a person had moved the item, it took that class. A held-out item now takes no machine label from a merge; the merge is still recorded.
- **A combined project keeps the class of a held-out test item after a person moves it.** A source's machine label given after that source froze its test set was copied with its old date, so in the combined project it took over once a person moved the item. It now counts as after the freeze there too.
- **A combine keeps a class you cleared.** An item whose class a person had cleared got its machine class again in the combined project, a held-out test item included. It now arrives with no class, as in its source. On duplicates of one photo a cleared item counts as having no class, so a class that another source has for the same object can still apply.
- **A VLM answer no longer changes a test item frozen while the model was answering.** If you froze an item into the test set while a VLM call on it was running, its answer replaced the stored one, and the item lost the class it was frozen with once a person moved it. The class answer for such an item is now dropped, in a VLM run and in the detection worker alike, and the stored one stays.
- **A photo with nobody in it is stored while pose is on.** With the `pose` stage on, one photo without a person failed the whole ingest request, a `pose` reprocess counted it failed and kept it waiting, and a video analysis ended at its first such still.
- **A model loads while another one is unloaded.** Freeing a TensorRT model at the moment another model recorded its CUDA graphs could fail the load with `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`; the model then stayed off until the next try. The engine now makes the two take turns. On a one-card install, a model that cannot be loaded again after a GPU job no longer stops the unloading of idle models.
- **A busy engine or one slow to accept a connection is no longer taken for one that is down.** The API and the workers gave the first connection attempt to the frame engine, a model server or the video engine about 0.3 seconds, whatever the call's own deadline, so a healthy server on a loaded host or a slow network was taken for down (`engine_unavailable`), and a worker could decide wrongly about a model. An attempt now has up to 10 seconds, within the call's deadline, as the Rust client's does. A refused connection still fails at once, and a restarted engine is still reached in seconds.
- **A job cut short by a database outage is no longer shown as completed.** A job that cannot reach the database for 90 seconds stops itself. When the database came back before the periodic check had run, the job was stored as `completed` (or `failed`) with only part of its work done. It is now `interrupted`, so it can be resumed, and the kinds that resume by themselves do
- **A failed face model no longer fails the whole photo in a project with face traits.** The engine also reported the face vectors, which such a project never asks for, as failed, so ingest refused the photo instead of storing it without faces.
- **An install with `--executor tensorrt` starts.** The two face landmarker models (`facemesh_v2`, `blendshape_v2`) have no TensorRT engine and the install builds none, but the frame engine asked for one and restarted without end. They now run on the engine's own kernels under every executor setting, as the text towers and the pose model do; the gauge reason is `landmark_model`.
- **One object is one item with the YOLO26 detector.** The default detector has no overlap suppression in its network and could answer the same object twice, at two sizes or as two classes (car and truck), so clusters showed near-identical crops: 40 of 200 COCO photos had such a pair. The engine now keeps the best-scoring box when another of the same class overlaps it by more than 0.7, or one of any class by more than 0.95; a person in a car keeps both boxes. This applies to photos, imports, videos, `/detect` and the pose model. Items already stored are not changed.
- **A promoted or uploaded detector that finds little gets its TensorRT engine.** The check that an engine carries the model's weights compared class probabilities relative to the best score of its test photos, so for a model that finds nothing on them the rounding of one operator read as other weights, and the model ran on the slower executor. The weights are now compared before the sigmoid, at the same tolerance. Promote or export such a model again to build its engine.
- **Deleting a model stops the work on it.** Deleting a model while it was being exported or promoted left the job holding the GPU, and the job then put the model's files back. The job is now stopped first and nothing is deleted until it has ended (409 `job_busy` if it is still stopping after a minute). A canceled promote now also stops while its engines are built.
- **An export says which engine it is building.** The page stood at 40% and "Building" for up to 20 minutes; it now reads "Building TensorRT engine 1 of 2 (FP16)" and moves with each engine.
- **The vision model sees the crops in detail.** A crop was reduced to 224 px before a model named it, too small for a badge or a lamp shape. It is now sent at its source size up to 1024 px (`OP_VLM_CROP_MAX_SIDE`), and one under 256 px is enlarged to 256. A request carries fewer images when large crops would not fit the model's context. A model that takes images at their own size (Qwen, hosted models) uses more tokens per crop. The crop details and the review of the auto-label loop also show the crop large, up to 1024 px, in place of a small thumbnail.
- **An ingest that meets models still loading is answered within its timeout.** On a one-card install that had just trained a model, a batch of 16 photos waited 76 seconds, longer than its client. The models an ingest needs, the box encoder included, now come back first; a request waits at most 30 seconds for them and is then told to retry (503 with `Retry-After`) while the load goes on; and a model a request has just loaded is no longer unloaded and loaded again.
- **An upload that meets loading models goes on by itself.** The web upload stopped with "Upload paused" and the server's technical text, and waited for a press of Resume; the command-line uploader gave a batch up after three tries. Both now wait as the server's `Retry-After` asks and send the photos again, one photo the engine could not take included, and the web page says that the server is getting its models ready. The import scripts wait up to an hour. A picture search asks again too. A direct-to-bucket finish that is sent again after such an answer no longer loses its large files.
- **The models come back without idle gaps after a GPU job.** On a one-card install the reload waited for the sequencer's next 15-second tick, once when the job ended and again when a pass reached its time limit before the box encoder. Both now ask for the next pass at once.
- **An upload no longer waits for ever for a model that cannot load.** With the GPU filled by another program, or a custom detector that does not load, the web upload kept saying that the server was getting its models ready. The 503 `engine_unavailable` now carries `load_failed` and the reason in `detail`; the web upload pauses and shows it, after five minutes when only room on the card is missing, and never waits longer than 30 minutes for a server that stays not ready. The command-line uploader, the import scripts and the acceptance script tell the two apart too.
- **A promote that is stopped leaves no model on the GPU.** The periodic reload could load a first-time promote while its engines were still being built; stopping or deleting it removed its rows and files but left it loaded, out of sight until the engine restarted. The reload now leaves a promotion alone until its job has ended, a promote that is rolled back unloads the model, and `DELETE .../models/{name}` answers `frame_engine_unloaded` from the engine, with a warning when it did not confirm.
- **An import no longer loads models onto a card that a build or a training run holds.** On a one-card install a dataset import that started during an engine build kept loading its models, the server kept unloading them, and one load failed with a CUDA error. An import or another job now waits until the card is free, and an ingest is told to retry. A job that reserved the card also no longer starts while a model is still loading on it.
- **A photo with many objects is stored several times faster on a slow disk.** Its crops and thumbnails were written and synced one after the other: a photo with 40 objects took 11 seconds on a RAID of hard disks. They are now written together.
- **The PE encoders start faster.** Their weights are checked and converted on up to eight threads instead of one.
- **A dataset import works on eight photos at a time** instead of one, and an import that had to wait for a model does not import the finished photos of that chunk again.
- **A thumbnail that fails while the database is busy is asked for again after the wait the server names**, twice, before the tile says it has no preview.
- **Your name for a shared person stays when the owner's library regroups faces.** A regroup that gave the person a new identity in the owner's library broke the link you had accepted, and the name was gone from the shared photos. The link now follows the person. A person kept out of sharing still shows no name.
- **A photo erased after a move to a bucket is erased from the old folder too.** The folder is kept until you remove it, and until now it kept the original, the pictures made from it and its entry in the `readable/` tree.
- **A restore keeps out what your keep-out rules kept out just before it.** A rule about a class, a text, a date or a place read the restored photos, so a photo it had covered by a newer label, text line or date could show in a share again.
- **Undoing a restore does not bring back a photo you added again and then erased.** It comes back in the trash, hidden, as other erased photos do.
- **Restoring a very large shared album takes time in step with its size.** The album was read again from its start for every 1,000 photos.
- **A photo that lies exactly on the 0.01 degree grid gets its new place name.** After new places data it was taken for a rounded position and kept the old one.
- **The phone apps say "Everything is backed up" only when it is.** Both said it as soon as the last file was sent, while the server was still working on it. They now say that everything is sent and the server is still processing, until the server has proved every file.
- **The iPhone's backup counts photos, not files.** A Live Photo counted as two and an edited one as up to four, in the app and on the Phones page. Each is now one, backed up when all its files are.
- **The Phones page no longer calls a slow photo engine stopped.** An engine that did not answer in time, or was still loading its models, was reported as "not running". The page and the phone now say that it is slow or still starting.
- **The phone apps say in plain words why a call failed.** With the server away the Backup tab said "error sending request". The apps now say that the server could not be reached, did not answer in time, or that the connection was lost.
- **The iPhone's backup ends on the screen when it has ended.** An upload that finished just as the app was opened again was counted twice: the Backup tab stayed at "Backing up 33 of 42" and never named the last backup, although every photo was on the server.
- **A favorite or an edit made on the iPhone is not lost when the backup is ended early.** The list of changed photos was kept only in memory; it is now on the phone's disk before the first of them is read, and the next backup goes on with it.
- **A paused backup on the iPhone can be resumed after a change of library.** With nothing listed yet the Backup tab said that new photos are backed up as they arrive, with Back up now switched off and no word of the pause; only the switch in Settings ended it. It now shows "Paused" and "Resume backup", and neither the tab nor the list behind "Waiting" says "Everything is backed up" before the app has looked at the photos.
- **The Android app says "Everything is backed up" only after it has looked at the photos.** Right after pairing or a change of library the Backup tab said it with every count at 0, and so did the list behind "Waiting", which now says "Nothing to back up yet".
- **A photo edited on the iPhone counts as backed up.** The server kept the edited picture and its recipe, and then told the phone it held other bytes, because it compared only the original and Live clips. The phone put both files back in its queue and never finished. Each file a phone sends is now proved by its own bytes.
- **A video with no picture says why on its tile.** A video's picture is chosen by video analysis, so with analysis off its tile showed only a faint mark. The reason now stands on the tile ("No preview: not analyzed", "Waiting to be analyzed"), where a touch screen shows it too.
- **A refused CalDAV server says why.** A server on the home network was refused with "this address cannot be used" and nothing more. The answer now gives the reason (a private network, plain http, a name that does not resolve) and the rule: a CalDAV server needs a public https address.
- **A dataset import shows its progress photo by photo.** The bar moved only when a whole chunk was done, so an import looked stuck at 0 for minutes. It now moves about once a second.
- **A finished memory video is found from any device.** Only the browser tab that started a video could show it again. The memory's page now asks the server (`GET {L}/memories/{memory_id}/renders`) and offers Watch video when one is finished, also where new videos are switched off.
- **The Models screen and the capabilities page name the right card on a host with several.** The frame engine reports the card it opened (`op_frame_engine_card_memory_bytes`, by NVML UUID); the host's card number was compared with each container's own numbering, so an engine off card 0 read "not known" for ever or named another card.
- **The Android app says why a backup is waiting when the network goes away.** Android stops a running backup and holds it until the network is back; the Backup tab went on saying "Backing up" the whole time. It now says "No network" or "Waiting for Wi-Fi".
- **A backup the phone's system stops half way loses no favorite and no folder.** Android ends an app without warning when it needs memory; the favorites and folders of the photos sent in that run were kept only in memory and never reached the library. They are now on the phone's disk before the first photo is sent.
- **An Android phone sees by itself that the server finished its photos.** After a run the app asked the server once and then not again until the next run, so photos stayed at "Processing" for hours and their favorites and folders were not sent. It now asks again after the time the server names, also while the app is closed, and at once when the app is opened.
- **A photo edited on an Android phone keeps its favorite and albums.** The server refused what the phone said about the edited photo ("This id was imported for another photo before"), and the phone showed that as its last error for good. The favorite and the albums now go to the edited photo, which is backed up as a second photo; the first version stays.
- **A phone's backup no longer stops with "the server failed (500)".** The server read the library's settings for the phone outside the library's own database scope, which worked only while they were cached, so a backup could end with nothing sent, for example right after Change library. An empty review queue filtered by a mistakenness floor failed the same way.
- **Photos sent by a phone are finished like photos from a folder.** The jobs that follow a folder run (the clip of a motion photo, videos and GPX files, people, similar photos, meanings, plates, the first statistics and health check) now also follow a phone's uploads; before, an Android motion photo had no clip until the nightly work found it.
- **One photo the server cannot process no longer keeps the photos around it out of the library.** When a phone's upload batch failed three times, every photo in it was marked "could not process" and none was tried again. Each is now tried on its own, so the others are stored, and a photo the server gave up on is tried again every day; the phone keeps its copy and shows it as backed up once it is stored.
- **Breaking: the GPU clustering overlay is gone.** `deploy/compose/docker-compose.gpu-clustering.yml`, `make
  cluster-gpu`, `make cluster-cpu` and `OP_CLUSTER_GPU_DEVICE` configured a GPU path the clustering code no longer
  has. The upgrade deletes the line from `.env`; a line left by hand is refused at start.
- **The `model_memory_full` error names the models on the card.** Its `resident` list was always empty.
- **Jobs a restore paused no longer stay paused** after its preparation was killed, or after the restore was
  undone.
- **A search with an excluded word no longer says where a memory was made.** While a tightened location policy
  has stored titles waiting to be rewritten, the collection hits of a search ignore its `-word` terms.
- **A queued library edit no longer overwrites a change made after it.** A bulk act or a batch edit that waited for a worker leaves alone each mark, title, caption, time, place or album membership the person changed in the meantime.
- **A large library edit is no longer lost in the queue, and History can undo it.** Bulk photo acts run on the queue a person waits on and, like the nightly library jobs, may wait a day for a worker. An act whose job or request died reads `interrupted` in the operations list and can be undone; one still being written reads "In progress". Once an undo begins, the writer it interrupted writes nothing more.
- **Phone apps: an edit is never taken for backed up, and freeing up space never deletes one.** An answer of the server to a file that was sent before the photo was edited no longer marks the edit as backed up; the edit is sent. Free up space proves each batch again right before it is deleted, keeps every photo that was edited since, and makes its offer again when you come back to the app. Photos the app removed are recorded batch by batch, so a later batch that fails or an app closed halfway no longer lists them as deleted by you (which offered the library's copy for the trash), also when you free up space again before the next backup. An edit that an earlier version already took for backed up is read and sent again once after the upgrade. On iPhone, the first backup after the upgrade reads the whole library once, so hidden photos and unpicked burst frames that 0.7.0 left out are backed up, and Pause and Change library also stop a backup that started while the one before it was sending its report.
- **Phone apps: leaving, signing out and backing up hold up.** Change library no longer ends the phone's own key, so the list of libraries that follows loads; it stops the old library's backup first, cancels a status report still on its way, and also works from an archived or read-only library, which now lets a phone remove its row there; any other refusal keeps the library and says why. Sign out ends the key when the phone has no device row (a new `DELETE /curation/auth/device/key` ends the key that signed the request). A free-up setting of 0 days reads as Never and offers nothing, in both apps. The iPhone app also goes on past its export budget until nothing waits, starts again when the network returns, keeps the Backup tab's counts after a failed pass, offers Connect again when the server no longer accepts it, says why a favorite, a cover, the camera or a shared album failed, and shows what the phones read on the info sheet. Both apps spell on-screen text in US English.
- **Sign-in from `https://localhost:<port>` is accepted on an install with TLS at the Cropwright edge.** The origin rule allowed the loopback names (`localhost`, `127.0.0.1`, `[::1]`) on the product's ports over `http` only, so the address `./openprocessor network status` prints for this computer answered 403 `csrf_origin_mismatch`. The rule, in the Python API and the Rust front alike, now allows `http` and `https` on those names; any other port, and any private-network address other than `OP_PUBLIC_URL`, is still refused.
- **An item whose region was rejected says why on every list.** `region_rejection_reason` was served as null on each item although its boxes held the reason; it is now the reason of the best rejected box, as the contract says.
- **Accepted regions get their vector when the region worker writes them.** The worker embedded its boxes without naming the project, so every one was stored without a vector until a re-index filled it.
- **A region export can be trained and promoted.** A single-class export with boxes from the region stage wrote an empty `export_id_map` (or, with a parent-class filter, mapped the parent class to the one dataset class), so the trainer failed the run with `ClassRemapWriteError` before training. The map now names the project class called like the region class (`region_class_name`), the trainer names the model's class from the export's own names, and promote labels it by that name. An export whose classes do not resolve to project classes by name (a region class no project class is named after, or an older export) is refused by `POST /train/start` and `/train/start_campaign` with `422 export_class_map_missing`, `force` or not, and the preflight shows the row `export_class_map`.
- **The engines step of an upgrade no longer stops at a detector from 0.7.0.** `op-frame-engine engines needed --all` read every installed version's `model.json`, and a 0.7.0 upload or promotion holds only its old `model.plan` until the upgrade converts it, so the list failed and the engines group with it under a TensorRT executor. Such a version now counts as not installed, and its engines are built once it is converted.
- **A model load that does not fit the card is refused with the figures, never failed by the driver.** On the 12 GB card of the release round, loading `pe_crop_encoder` after the other models failed inside the CUDA driver (`CUDA_ERROR_OUT_OF_MEMORY`) while the engine's memory ledger still showed 1.6 GB of room: the ledger counted only leases, and memory no lease named (the CUDA context, library pools, the nvJPEG and colour buffers, and the execution contexts and graphs a TensorRT load makes beside its leases, 72 MiB for the detector and 138 MiB for the PE crop encoder on an A6000) had grown past the 1 GiB reserve. Now every lease is also checked against what the card reports free, keeping the arena leases of the load in progress (granted before their memory is allocated) and `OP_FRAME_ENGINE_VRAM_RESERVE_MIB` free beside it; what a load holds beyond its leases is measured on the card and put on the ledger until the model unloads; and memory an unloaded model left in the allocator's pool is given back to the driver before the card is read. A load that does not fit is refused as `RESOURCE_EXHAUSTED` naming what was asked, what is free and what must stay free.
- **An administrator sees the jobs of no project on the global event stream again.** Since a person's global stream carries only their own projects, the `job.state` and `job.progress` events of the deployment-level jobs (the ones `GET /jobs` lists) reached nobody. `GET /curation/events` now sends them to an administrator.

- **`/ready` names a stopped database to a caller that sends a key.** The probes looked up the key first, so with PostgreSQL down a monitor or script that sent its key got an error of the key lookup instead of the readiness body. `/live`, `/ready` and `/metrics` now look at no credential.

- **A new text-line width on TensorRT costs one call's work, and its card memory is leased.** The OCR range engines made every batch size of a new recognizer width on its first call, sixteen execution contexts and graphs: 3 to 5.5 s and 58 to 94 MiB per width on an A6000, up to 2.2 GB for the 32 widths held, none of it declared to the memory governor. Under load the line reader's first calls ran past the call deadline, and on a 12 GB card the engine grew until the next model could not load. A new width or detector size is now made at the batch the call asks for alone, with a context given back by the least recently used one (creating a context is the slow step), and the cap of 32 widths and 64 detector sizes counts these width-and-batch keys. On the same card a new width's first call takes 150 to 280 ms while the engine still creates contexts and 8 to 30 ms after, and 80 new keys took 60 MiB. The engine's lease declares every context its caps allow, so the governor refuses a load before the card fills.

- **Text is read in every photo, region and line again on a default install.** The OCR detector and recognizer TensorRT engines were built for a fixed list of input sizes (15 detector sizes, one recognizer width), so text in a region cut, in a photo of an uncommon size or in a line wider than the list was refused (`model_error`). Each network is now one FP32 engine with one range of sizes (detector sides 32 to 1920, recognizer widths 16 to 2048), served on TensorRT under `auto`. An install whose OCR engines are missing or fixed-size runs OCR on the native executor until the install or `./openprocessor models engines` builds them.

- **A home install puts the media workers on the API card again.** Since the starter `.env` holds the GPU ids, the installer took the card it had just planned for `MEDIA_GPU_ID` for a value you had set and kept it, so the home layout left the media workers on another card than the API (`MEDIA_GPU_ID` did not follow `API_GPU_ID`). The installer now replaces a value it wrote itself in the same run and still keeps one you set.

- **Add a detector works in a browser.** The page called the core `/models` routes (upload, export status and list, served models, load, unload, delete) at the app address, where the web server answered `not_served_here`. The server now passes exactly those paths to the API, with the 500 MB upload cap; every other `/models` path and the other core routes (`/detect`, `/embed`, ...) are still served only on the API port.

- **The "stop these emails" link in a notification email opens a page that unsubscribes you.** It opened the API's raw JSON, so a person who clicked it was not unsubscribed (only the one-click button of a mail client worked). The link now opens Cropwright's `/unsubscribe/<token>` page, which says what will be switched off and does it on one button. The one-click header keeps the API address.

- **`./openprocessor start` ends an upgrade that was run with `--no-start`.** Once the services are up and the API answers ready, it clears the upgrade record (`upgrade_from_version`, `upgrade_from_image_tag`, `upgrade_backup`) from `.install/state.json`, as the installer's own run does; the backup stays in `backups/`. Before, the record stayed for ever.

- **The video engine's detector list no longer fills up for good, and a re-uploaded detector is read again.** The engine holds at most eight video detectors; a name whose model the engine has unloaded gives its place to a new one (all eight serving still refuses the ninth with `too_many_detectors`, and the default is never dropped), and a detector uploaded again with other class names or input size is served with its newest version's, not the first one read.
- **The two VLM vocabulary routes no longer serve an old state when the config store cannot be read.** `GET /regions/vocabulary` and `GET /config/vocabulary` answer 503 `config_store_unavailable` (logged) instead of swallowing the failure and showing the previous VLM endpoints as current.
- **Project stats say "unknown" for bytes they cannot read.** `stats.disk.exports_bytes` and `uploads_bytes` are `null`, not 0, when a folder cannot be read, and that answer is not cached.
- **An unreadable worker heartbeat counts as busy.** The delete and archive check no longer reads a project as idle when a fresh detection-worker liveness file cannot be read or parsed; a file nobody wrote for a heartbeat window is still stale, and one that vanished between the listing and the read is skipped.
- **The trainer fails early when it cannot write `class_remap.json`.** A whole-export run stops before it trains, with an error that names the file, instead of training a model that promote then refuses.
- **The Google Takeout importer lists the video types the server accepts.** `import_takeout.py` read its own list; it now reads the product's.
- **`eval_regions_vs_gt.py` reads datasets through the importer.** It needs a `data.yaml` or a names file (`classes.txt`, `obj.names`, `names.txt`) beside `images/`, and its split key for `valid:` is `val`; a dataset with no split keys is `all`.
- **The Android core builds in release again.** The workspace's release profile strips symbols, which removed the UniFFI metadata the bindings generator reads, so `build_core.sh` stopped with "No UniFFI metadata found". The library is built unstripped, read by the generator, and the copies that ship are stripped afterwards.
- **The phone viewers draw the faces and plates you hid.** The detail the phone reads already named the blur and cover boxes (`redact`, `redact_pending`), but neither app drew them, so a face or plate hidden in the library showed on the phone. The viewer of both apps now draws the served boxes over the picture (blur or opaque fill), shows a placeholder while the boxes are unread or pending, plays no clip and runs no Live Text for a covered photo. The grids and the album covers draw them over their thumbnails too: the cells on screen ask `POST /library/phone/photos/redaction` for them (up to 200 photos), because the sync feed carries no boxes and a stored box would go stale when a privacy setting or an analysis changes.
- **The open-vocabulary sweep and drain find the photos ingest marked pending.** The pending-photo read left out every row with no reason (`reason IS DISTINCT FROM NULL` is false for a NULL reason), so the sweep started no drain and a drain read nothing.
- **The memberless-alert delete probes each alert's members by key.** The `NOT EXISTS` became an anti join over a scan of every project's sightings; it is one probe of `pk_following_alert_sightings` per alert.
- **The re-analysis read of videos that lack a stage probes each video's ledger row by its primary key.** The `NOT EXISTS` became an anti join that sorted or hashed the refusal rows; it is a per-video probe again.
- **A burned copy names a fallback only with its method.** Revision `0093_outbound_fallback_check` makes `ck_outbound_copies_fallback` refuse a fallback with no method: the expression of revision `0082` was NULL there, and a CHECK passes a NULL.
- **A photo's plate can be found by its look-alike key.** `box_state.text_key` (revision `0092_box_state_text_key`) is the look-alike key of a plate's stored fold as a stored generated column, and `ix_box_state_text_key` is on it: the expression index of revision `0081` could not be an index condition for the application role (`txt.lookalike_key` is not leakproof), so a read by key filtered every plate row of the project. Adding the column rewrites `box_state` once.
- A detector or oriented-box model whose FP16 activations overflow (valid FP16 weights that make a convolution sum exceed 65,504) no longer faults the GPU. The end-to-end heads indexed with the top-k selection's pad id when an image held fewer selectable scores than rows (a NaN is never selected), and the box-row kernel trapped (`CUDA_ERROR_LAUNCH_FAILED`) at load or on the first batch. The gather, box rows, extras and oriented rows now write a NaN candidate or a zero row for such a rank, and the engine's existing guard flags the image and reruns it in FP32.
- `./openprocessor models install --only <group>` on a TensorRT or auto install builds that group's engines after its weights (a full install built them in its last group only), so the model is served at once.
- The install builds and checks the engines of every installed model (`engines needed --all`), not only the preload list, so the encoder family the install does not serve by default (PE or MobileCLIP) has its engines and switching to it is not refused; `engines needed --all` leaves out a model whose weights are not installed instead of failing on it.
- TensorRT logged "The logger passed into createInferRuntime differs from one already registered" once per model: the engine now gives TensorRT one logger for the process.
- The engine waits before it starts again after a failed run, as a crash-looping Kubernetes pod does (10 s, doubling, at most 5 minutes, forgotten after 10 minutes of running), and says why in `/ready` while it waits; Docker alone restarted it in milliseconds and kept no reason.
- An upgrade that stopped part way (a model engine build killed for memory, say) could not be resumed: the re-run took its pre-upgrade dump with the new images against the old schema and refused. The installer now records the upgrade in `.install/state.json` once its backup is whole, a re-run resumes from that backup without a second dump, and the record is dropped when the new release has migrated the database and passed its health check. A backup is also published whole or not at all.
- A video decode race on the NVDEC map stream, and a capped, shared set of still encoders for video.
- The video colour conversion matches its host reference bit for bit.
- Models with a class tower of another width, and a detector head below the detection floor, convert and compare correctly.
- The photo panel no longer says the text "has not been read yet" when the read failed: the photo detail serves `text.failure` (a plain reason) and `text.retry_scope`, and the panel shows the reason with a Try again button that reprocesses that photo's text.
- `POST /ingest/path_lookup` finds a photo read in place from a source folder: it matches the absolute path of the file against the photo's storage key as well as against the client identifier of an upload.
- The ingest profile list no longer answers 500 when a stored profile does not read as one: the row is listed as invalid with the reason, the Ingest profiles screen shows it without an Activate button, and opening or activating it answers a served refusal.
- A video re-analysis keeps the detector's own classes, refuses malformed stored class names, deletes the still boxes of the frames it keeps, runs a loss the person confirmed, starts clean when asked while a job is paused and reads one page at a time for a backfill. The nightly re-open of refused videos keeps its cursor in a PostgreSQL row, not in Valkey. `label_objects` with the stills stated off is refused instead of switched on.
- A wrong video engine setting no longer stops the start, and an off video analysis says nothing about engines.
- The still phase of a send to a project names every stored still, checks its lease, resumes after a restart and honours `include_items`; a kept video still is fetched from a bucket store.
- Two sends to one project that share photos no longer count a shared photo as failed or as copied twice: the photo is copied by the send that stored it first.
- Search by picture (`POST /curation/projects/{project}/search/image`) says `image_encoder_unavailable` when the image engine is down and `model_memory_full` when the card has no room for the model, instead of `image search failed`.
- A photo stored without a pose run while the stage is on waits for one in the ledger; an ingest service requires the pose model only when the stage runs.
- The native Rust workspace pins serde 1.0.230: 1.0.229 was yanked from crates.io after the 0.7.0 release, and the dependency
  check refuses yanked crates.
- The iOS screen-walk waits for the app in the foreground and warms the simulator's screenshot service before its first
  screenshot, so a cold simulator no longer fails the run with "Timed out while requesting screenshot".
- The release round scripts use `grep` and `find`, not ripgrep: a host without `rg` (every GitHub runner) stopped at the preflight.
- The guards that scan the tree start their worker processes from a fork server, so one beside a thread that holds a lock no longer hangs.
- The crate rule guard prints what cargo said when `cargo metadata` fails, not a traceback.
- The three-stack benchmark bed stops when it cannot read stack C's model conversions; it converted nothing and went on.

### Security

- `transformers` moves from 5.24.1 to 5.25.0 (CVE-2026-145808, its `serve` command; nothing here runs it).
- The frontend lock file moves `cross-spawn` from 7.0.6 to 7.1.2 (three advisories, one critical: argument and command injection when a Windows batch file is spawned), found by the new `npm audit` gate. It is a dev-only dependency of the build tools.

- An uploaded `.pt` is read with PyTorch's restricted loader (`weights_only`, plus a short allow-list of classes for original YOLOv5);
  nothing else in the file runs, and the upload is refused when it needs more.
- `GET /health`, the core `/clusters` routes and every `/v1` twin of the core API are gone.
- `/analyze` and `/analyze/batch` take a `plan`, and the core ingest routes take `stages`, in place of their flags.
- The embedding-space evaluations route, the promote request body and five unused routes are gone.
- The API prefix is fixed at `/curation`.
- Identity text is plate text in every route, field, error code, job kind, export option and command.
- Four secrets are files, and many settings moved from `.env` into the app.
- The default detector is YOLO26 (`yolo26_small_trt`); the old default stays installed and loads when a profile or a call names it.
- `OP_MODEL_ON_DEMAND` and `OP_TRITON_ON_DEMAND` are retired: every model loads on first use.
- Plate reading needs a plate detector you supply, since none is published: without one it is off; an upgraded install that holds one keeps reading plates.
- A new install on a 12 GB card, one that also drives a display included, gets the `small` GPU profile (from 11 GiB free); an upgrade keeps the installed profile.
- `POST /models/upload` requires a `purpose` field (1 to 256 characters, else 422 `purpose_invalid`); a file that is not a detector is refused (`task_not_served`).

### Upgrade notes

**Upgrading from 0.7.0.** `./openprocessor upgrade` carries the install over: it rewrites `.env` (renamed and retired
settings; the old file is kept as `.env.pre-0.8.0`), copies the plate model files to their new names, installs the
new model files, applies the database revisions and keeps the layout of the footprint. Library, settings, profiles,
paired phones and shares carry over. Every change and what the upgrade does with it is listed in
[`docs/releases/upgrade_0.7.0_to_0.8.0.md`](docs/releases/upgrade_0.7.0_to_0.8.0.md); the items below are the ones
that need you.

- **The frame engine asks for a sign-in.** Who: every install. What you see: a new folder `secrets/engine/` (the clients file and the product's secret), a second compose network `engine_net` on the engine, and the port 4620, which stays closed until you run `engine-clients publish`. The upgrade makes the files and recreates the engine and its callers together; while they change over, a worker with the old settings can be refused for a few seconds and the photo ends as `engine_unavailable`, which costs no attempt of a bulk run. If you edit compose by hand and skip the installer, `up` stops and names the missing file: run `./openprocessor repair`.
- **The OpenTranscribe service token needs a third scope.** Who: an install that connects to OpenTranscribe with a
  token. Issue one with `media:submit`, `media:read` and `media:delete`; without the last, the recordings of videos you
  erase stay in OpenTranscribe, and the connection's status says so.
- **Scripts and clients of the API use the new names.** Who: anyone calling the API or the installer from their own
  scripts. What you see: 404 or 422. What to do: identity text is plate text in every route, field, error code, job
  kind and export option (`/plate_text/...`, `plate_text*`, `include_plate_text`); request fields that are gone
  (`formats` of model upload and export, `embedded_nms`, promote `fp16`, an ingest detector's `output`, the ingest
  policy's `clustering`, `embedding.mode` `lazy` and `none`, an open-vocabulary set's `run_on_ingest`) answer 422;
  `GET /models/status` serves `served` in place of `triton_trt` and `triton_trt_end2end`; bulk ingest failures,
  cluster representatives and dataset import entries page by `next_cursor`; the installer's `--gpu-plan triton=N` is
  `engine=N`; `./openprocessor identity-text purge` is `plate-text purge`, and `download status`,
  `make download-face-models` and `make download-paddleocr` are gone.
- **`.env` is the short file; moved settings are in the app.** Who: every install. The upgrade rewrites `.env` once to the starter file with your own settings kept in one block (the old file is `.env.pre-0.8.0`); the values the installer computes are in `.install/managed.env`, and a value in `.env` wins. Sign-in, single sign-on, email, phone hints and title drafts, video transcode and export retention are in Settings, Server settings; the curation feature switches and labelling words are per project in Settings, Features; the default region profile, prompt packs and ingest detectors are config documents. The upgrade imports the old values into the app by itself (a value the app refuses stops it, naming the setting). In a checkout run `python -m src.services.settings_import .env` once and delete the moved lines; the start names any left. Retired and refused at start: `GPU_ID`, `OP_PE_TEXT_TRITON_MODEL` (use `PE_TEXT_MODEL`), `OP_EMBEDDING_DIM`, `OP_ENCODER_EMBEDDING_DIM`, `OP_API_PREFIX`, `OP_API_TAG`, `PUBLIC_API_PREFIX`.
- **Four secrets are files.** Who: an install that set the Grafana admin password, the Hugging Face token, the OpenTranscribe password or the built-in VLM key in `.env`. The upgrade moves each into `secrets/` (mode 600) and removes the line; a name left behind is refused at start with the file to use. A new install gets a random Grafana password.
- **The source weights moved to `./cache/pytorch_models`.** Who: an install of 0.7.0 with no `OP_MODEL_CACHE_DIR`
  (its weights were in `./pytorch_models`). Without the setting the model files now live in one folder, `./cache`:
  the hub cache, the vLLM cache and the weights. The upgrade moves the old folder there once (a rename; on another disk
  a copy compared byte for byte before the old folder is removed) and prints what moved. It refuses, changing nothing,
  when both `./pytorch_models` and a non-empty `./cache/pytorch_models` hold files; keep the weights you want in
  `./cache/pytorch_models` and run the upgrade again. What stays: an install with `OP_MODEL_CACHE_DIR` set (its folder is
  `<dir>/pytorch_models` as before), the path inside the containers and the storage key `models/pytorch_models/<file>`.
  A checkout or a script that read `./pytorch_models` on the host reads `./cache/pytorch_models` now.
- **The upgrade needs internet access.** Who: every install of 0.7.0. Every model is now the publisher's own file,
  downloaded and converted on your machine, and a 0.7.0 install does not hold those files yet. What you see without
  access: the summary names the model groups that failed, and the engine does not serve those models. What to do: run
  `./openprocessor models install` once access is back.
- **A detector you uploaded or promoted in 0.7.0 is converted by the upgrade, unless its source file is gone.** Who: an
  install with a model added through `POST /models/upload` or promoted from a training run. Its folder holds only a
  0.7.0 engine, which 0.8.0 cannot load; the upgrade converts it again in place (see Changed). What you see: nothing,
  or for a model whose source file is gone, a line in the install summary that names it. What to do: upload it again
  with `POST /models/upload`, or promote the run again (`POST /curation/projects/{project}/train/promote/{job_id}` with
  `"overwrite": true`); `./setup-openprocessor.sh --repair` retries the conversion.
- **Update the phone apps right after the server.** Who: everyone with a paired phone. A 0.7.0 phone app cannot use a
  0.8.0 server: it refuses answers with fields it does not know, so it backs up nothing and cannot connect. A 0.8.0
  phone app cannot report to a 0.7.0 server either. What to do: upgrade the server, then the app on every phone. The
  phone stays connected, nothing on the phone or in the library is lost, and the next backup sends what is missing.
- **Export worker on every install, and a detector list that follows its allowed set.** Every install with the core tier now starts the model-export worker, which is a larger download for a library-only install. A project's detector list (and the video choice) no longer shows models outside the set that project may use.
- **Moving the local store into a bucket has a command.** `./openprocessor storage move --to s3://<bucket>` (see Added; `--dry-run` first).
- **Promote refuses a training run that has no `class_remap.json`, and `force` no longer bypasses it.** Who: anyone promoting a run trained before v0.4.0. What you see: 422 `class_remap_missing` with `force_allowed: false`. What to do: retrain the run on 0.8.0; the trainer has written the file for every run since v0.4.0 (commit `749a76894b`), so a recent run is unaffected.
- **Models unload on a refusal on small cards.** Who: an install whose card cannot hold every model at once. A task that needs room unloads idle models, and the next task that needs one of them pays a reload of a few seconds.
- **The upgrade builds every engine once for your card: about an hour for the full set on first upgrade; a later repair or reinstall reuses them.** The install's timings file shows how long each step took.
- **Four job settings that did nothing are refused.** Who: a `.env` that sets `OP_DB_SSLROOTCERT`, `OP_JOB_DRAIN_S`, `OP_JOB_MAX_RUNNING` or `OP_JOB_POLL_INTERVAL_S`. The upgrade removes the line, and a start refuses one left behind.
- **A model start list you wrote is kept.** Who: an install with `OP_MODEL_PRELOAD` (0.7.0 `OP_TRITON_PRELOAD`). A list the installer computed is taken out of `.env` and computed again; a list you wrote stays, and the install summary prints it.
- **An erasure that 0.7.0 left unfinished is finished.** Who: an install where an erasure job stopped part way. The first trash check after the upgrade removes the files still on disk and, for a photo erased from a library, its copies in other projects.

### Added

#### The image engine for other apps

- **Other apps can use the image engine.** A gRPC service, `op.vision.v1beta1`, takes an encoded picture or a text and answers detections, poses, faces, lines of text, vectors, text-and-picture scores and several tasks on one decode (`Capabilities`, `Detect`, `Pose`, `Faces`, `EmbedImage`, `EmbedBoxes`, `Classify`, `Analyze`, `Text`, `EmbedText`, `Score`). `Oriented` and `Segment` are in the contract and answer `TASK_NOT_BUILT`. It is a beta name: it changes once, to `v1`, when it is frozen.
- **A video clip of another app, frame by frame.** `AnalyzeVideo` takes a clip as bytes (up to 200 MB and one hour) and answers the objects, faces, text, number plates and vector of each sampled frame in time order, and each track when it ends. The clip is deleted when the call ends. Clips use the video slots of the library, behind its own videos, and run in the queue class and share of the app that sends them. It is on in an install of the engine alone and off beside the product (`OP_FRAME_ENGINE_CLIPS`).
- **Masks from clicks and words.** `SegmentPrompt` takes points on and off an object, or words, and has fields for full-size masks (COCO run lengths) and outlines. SAM 3 makes them in the segmenter, which `OP_FRAME_ENGINE_SEGMENTER` names; a second click on the same photo is quicker than the first. The Python client turns a mask into an array, and the fake engine answers the method too. On one card the engine books the segmenter's memory beside its own models (`op_frame_engine_segmenter_leased_bytes`): a mask call with no room answers `MEMORY_BUDGET`, and a model of the engine that does not fit has an idle on-demand segmenter give its memory back first.
- **Named clients with their own secret, queue class and limits.** `./openprocessor engine-clients list|add|rotate|remove|check|publish|unpublish` manages them; a change is in force with no restart. Each call is `live`, `interactive`, `bulk` or `backfill`, up to what its client may ask for, and a client's calls in flight are bounded. Another compose project joins `<project>_engine_net` and calls `openprocessor-engine:8001`; `publish` opens port 4620 on this computer, or on a private address with TLS.
- **The engine alone.** `--tiers engine` installs the frame engine with no database, accounts or web page.
- **A Python client package,** `openprocessor-vision` in `clients/python`, adds the sign-in, the deadline and the message limits, reads a refusal's reason and retry time, and cuts a large page before `Text`.
- **Busy answers say when to come back, and people go first.** A refusal that passes by itself carries the time to wait; a picture a person waits for no longer stands behind every queued bulk photo.
- **Calls by client on `/metrics`.** `op_frame_engine_client_calls_total{client,method,outcome}` and `op_frame_engine_client_in_flight{client}`.

#### Models and engine

- **Models load by task.** The library ingest set (one detector, the face and expression models, the OCR pair and the active encoder family) is loaded together at start on a card with 11 GiB (11,264 MiB) or more free; on a smaller card only the text encoder is, and the rest loads with the first photo. Every other model loads for the work that needs it, and when the card is full the least recently used idle model is unloaded.
- **An uploaded detector is a model like any other.** The upload takes what it is for, the server reads its task from the file, and it loads, unloads and stores results as the built-in models do. Only detectors can be uploaded. On a `tiny` or `small` footprint an upload or a promote holds the card while its engines build, and a job that waits for a busy card ends as `gpu_busy`.
- **A refused load makes room and tries again.** Idle models are unloaded for the one a task needs; a refusal that stands is a typed 503 `model_memory_full` with the memory asked for and free, and a `Retry-After`.
- **Your promoted and uploaded detectors run on TensorRT.** A model promoted from a training run, uploaded (`POST /models/upload`, Settings, Administration, Add a detector) or converted by the upgrade from 0.7.0 now gets its TensorRT engines from the same build as the shipped models (`export/trt/build_engines.py`), on the frame engine's card: the conversion keeps the checkpoint beside the weights (`models/<name>/<version>/source.pt` or `source.onnx`), the export worker builds the engines the frame engine asks for before it loads the model, and the installer's engines step, `--repair`, the upgrade and `./openprocessor models engines` rebuild them for a new card or TensorRT version. Under `yolo=tensorrt` an engine that cannot be built refuses the promote or upload (`engine_build_failed`, nothing is added); under `auto` the model runs on `rust` and the export status or the promote result (`engine_message`) says why. The `model-export-worker` now reserves `FRAME_ENGINE_GPU_ID` instead of `API_GPU_ID`.
- Every model except the optional segmenter and VLM runs inside the frame engine, in process, on GPU kernels written in Rust (cuda-oxide): the YOLO box detectors
  and the YOLO pose model, SCRFD and ArcFace faces, PE-Core and MobileCLIP2-S2 encoders and text towers,
  PP-OCRv6 and the plate reader.
- Model upload and export accept YOLO26, YOLO11, YOLOv8, YOLOv5u and original YOLOv5 checkpoints (`.pt`) and ONNX exports of the
  Ultralytics families. An original YOLOv5 `.pt` is read with PyTorch's restricted loader and a short list of safe classes; a
  checkpoint that needs any other class is refused and the message names it. Each conversion is checked against its source
  framework on two public photos before the weights are placed.
- FP16 tensor-core paths on cards of compute capability 8.0 and newer, FP32 on older ones. `OP_FRAME_ENGINE_FACES_PRECISION`
  (`auto`, the default, `fp32`, `fp16`) and `OP_FRAME_ENGINE_YOLO_PRECISION` (`auto` by default, `fp32`, `fp16`) choose. One precision
  per loaded model: an FP16 model holds no FP32 copy of its weights, and its softmax, layer norm, attention scores and reductions
  compute in FP32 inside the kernels. An image whose FP16 pass still reaches a value that is not finite fails with
  `fp16_non_finite` and is counted in `op_frame_engine_model_fp16_non_finite_total`; it is never run again in FP32.
- FP16 engines for the image encoders (PE-Core, MobileCLIP image tower) and the OCR networks and plate reader on the TensorRT
  executor, with the safety of the detectors: ModelOpt AutoCast engines, an image whose outputs hold a NaN or an infinity failed with
  `fp16_non_finite` and counted. A named `fp16` builds the FP16 engine only; `auto` builds both so either resolution has one. `OP_FRAME_ENGINE_ENCODER_PRECISION` and `OP_FRAME_ENGINE_OCR_PRECISION`
  (`auto`, the default: FP16 on compute capability 8.0 and newer; `fp32`; `fp16`).
- The PE image encoder's linear layers run on TF32 tensor cores on cards of compute capability 8.0 and newer, FP32 on older
  ones. `OP_FRAME_ENGINE_PE_PRECISION` (`auto`, the default, `fp32`, `tf32`) chooses; the other steps of the encoder stay FP32.
- Scheduling in the engine: priority classes with a turn for the lower ones, one turn per video, batches counted in rows, and a
  zero-wait call for video frames.
- The OCR networks (PP-OCRv6 detector and recogniser, crate `ppocr_rs`) have an FP16 tensor-core path, chosen by the `Precision` of the session builder like the YOLO and face ones: FP16 convolutions, windows, squeeze-excite, GELU, layer norm and attention with FP32 statistics and softmax, cuBLASLt linear layers with FP32 accumulation, the class head and its softmax kept FP32, and an image whose FP16 pass is not finite failed with `fp16_non_finite`. The FP32 path is unchanged.
- The native executor runs the FP16 forms of the image encoders, the plate reader and the OCR networks. `OP_FRAME_ENGINE_ENCODER_PRECISION` and `OP_FRAME_ENGINE_OCR_PRECISION` now choose them on the `rust` executor too: `auto` is FP16 on compute capability 8.0 and newer for PE, the MobileCLIP image tower and the plate reader, and FP32 below; both OCR networks stay FP32 under `auto` (the recogniser's FP16 form reads 97.98% of lines the same, below the 99% bar; the detector's FP16 map matches the FP32 mask at 0.889 IoU at worst as a TensorRT engine, below the 0.95 bar) and run FP16 only when `fp16` is named; `fp16` on a card below 8.0 refuses the model, naming the setting and the card. An image whose FP16 pass is not finite fails with `fp16_non_finite` and is counted in `op_frame_engine_model_fp16_non_finite_total`. The text towers stay FP32.
- An FP16 path for the vision-transformer family in the native engine: PE-Core (both buckets), the MobileCLIP image tower and the plate reader take a `Precision` parameter on their session builders, as the detectors and the face networks do (`vit_rs`). FP16 activations, cuBLASLt products with FP16 operands and FP32 accumulation, layer norm and softmax with FP32 statistics, the final projection and normalisation in FP32, and an image whose casts flag a value FP16 cannot hold fails with `fp16_non_finite` (the guard of the other families). Attention of heads of 64 and 32 channels runs on tensor cores (new kernel area `vit16`, FlashAttention-2's forward pass on `mma.m16n8k16`). On an RTX 3080 Ti PE-Core-L14-336 takes 9.9 ms per image at FP16 against 42.4 at FP32 and 34.5 with TF32 products (batch 8; 5.9 against 17.8 and 14.8 for the 224 crops), every image at cosine 0.9999 or better with its FP32 embedding. The plate reader reads the same slots as FP32 on 99.7% of 600 real plate crops. The FP32 path is unchanged.
- A detector's score floor, overlap threshold, class rule (per class or agnostic) and maximum detections are settings, not constants. `GET` and `PUT /models/{model_name}/suppression` read and store them per model (the table `model_suppression_settings`); ingest, the library and the region cascade use the stored values, and `/detect` and `/detect/batch` take `confidence`, `iou`, `agnostic` and `max_det` per request, each either side of the model's own value. The suppression runs on the GPU for every detector from one kernel whose per-image parameters are written to a device buffer before each replay, so one captured graph serves every setting; the Python post-filter on `confidence` is gone (the engine's comparison is strictly above the floor). A head with no suppression (YOLO26) takes only `confidence` and `max_det` and refuses the other two with 422 naming the model and the field.
- Two histograms on the frame engine's metrics port: `op_frame_engine_model_batch_rows` and `op_frame_engine_model_queue_wait_seconds`.
- Accuracy of the served precision: `GET /models/status` serves, for each model, the measured accuracy of the precision and executor it was placed on, the Models page shows an amber warning when it keeps less than 99% of the FP32 score and says when it was not measured on this card, and the engine exports the number as a gauge. The evidence is `contracts/json/precision_accuracy.json`, rendered from `scripts/bench/ocr_precision_accuracy.py` runs on public text sets.
- The Rust `op-segmenter` replaces the Python segmenter (see Changed).

#### Ingest, projects and labeling

- A project runs only the stages it needs. Every project has a **processing choice** (a preset or a custom set of stages: detection, region stage, object vectors, whole-photo vectors, faces, text, near-duplicates, quality signals, clustering, previews), read and written with `GET`, `PUT` and `POST .../preview` of `/curation/projects/{project}/processing`. An impossible set is refused with 422 `processing_invalid` and a reason; nothing is added or dropped to make it valid. Ingest follows it: the engine plan holds exactly the branches the choice runs, so a project with detection off needs no detector, one with whole-photo vectors off computes none, and one with clustering off places no new object in a cluster. A stage that is left out writes a `skipped` ledger row with the reason `stage_off`. The plate pass does nothing while detection is off. A project that never picked a choice runs everything, as before.
- One run can leave stages out of the project's choice, never add one: `stages` (only the stages to skip, each `false`; the stages that need them go too) on `POST /ingest/batch`, `/ingest/objects`, the bulk start, a source (`POST` and `PATCH`, `{}` clears; served on the source status), the upload form and the direct-upload finish, dataset import options, and `--skip STAGE` of `bulk_ingest.py` and `ingest_upload.py`. A `true` for a stage the choice has off is refused with 422 `processing_invalid`, reason `stage_not_in_choice`.
- Turning a stage on offers a backfill: the answer of `PUT .../processing` lists, for each stage the write turned on, the reprocess that fills it (`backfill`). The reprocess selector `analysis_skipped` finds the photos stored while `faces`, `ocr` or `signals` was off, and the new `signals` scope measures colors, sharpness and exposure for them.
- **A labeling project can filter its objects by the faces inside them.** A new stage `face_traits` (off in every preset, so off until a person stores it, and only while `OP_FACES_ENABLED` allows faces) makes a workspace find the faces of its new photos and judge their eyes and smiles. It runs the engine branches `faces` and `expressions` and never `face_embed`, so no person, no face vector and no face cluster is made. New optional filters `face_eyes` (`open` or `closed`), `face_smiling` and `min_face_sharpness` on every item list, search and export (400 on a library or while faces are off); a face counts for an object when the middle of its box lies inside the object's box. `openprocessor faces purge` removes workspace faces with the library's. Migration `0106_face_traits_stage` adds the stored key, off, to every stored processing choice
- **A person can review what an auto-label loop wrote, and the loop reports its measured rate.** `GET /curation/projects/{project}/assist/loops/{loop_id}/review?queue=verify|blind_audit` serves the loop's machine labels a page at a time: `verify` shows each with its class, grouped by class (the class holding the largest propagated cluster first, then the least agreeing cluster), with a seeded 5 percent random share mixed in so that a precision read from the answers is not biased by the order; `blind_audit` serves a seeded sample of at least 30 labels (about 1 percent) and never shows a class. `POST .../review` takes 1 to 200 decisions (accept, correct, reject, skip): the accepted and corrected items are written as one label operation (undo it with `POST /label_ops/{op_id}/undo`), an item whose class a person, a validated import or the test holdout owns answers `item_locked` and is not touched, and a decision sent twice answers the stored one. `GET .../metrics` answers labels per hour, VLM crops per label, the loop's own audit agreement, its precision against a person with a Wilson interval (blind audit only) and the review minutes per 100 labels (each decision counts at most two minutes). The `assist_loop.review_queue` event carries the sizes of the two queues after each batch.
- **Cropwright has a review screen for the auto-label loop, and shows its metrics.** In the loop's run view, **Review the labels** opens the two queues the server serves: verify (the label with its class: Accept, Correct, No class fits, Skip) and the blind audit (never a class). Answers go out in batches with the served time and the time the person was actually looking, which stops while the tab is hidden. A locked item shows the server's refusal and is not counted. Below it a metrics block shows labels per hour, VLM crops per label, the audit agreement, the precision against a person with its Wilson range and the review minutes per 100 labels, or "not measured yet". The loop wire types are now pinned to the generated contract by a test.
- Poses: the pose model (`OP_POSE_MODEL`, default `yolo26_small_pose`, install group `pose`, loaded on first use) runs in the engine. The stage `pose` of the processing choice makes each person in a new photo an item of the class `person` with its 17 key points (`detections.keypoints`, migration `0078`), a crop and a crop vector; crops and crop vectors are cut whenever detection or poses run. A reprocess scope `pose`, the selector `not_run` and a filter `has_pose` on `GET /crops` and the item filter are new; the item viewer draws the skeleton and the filter bar has a pose chip. Poses are in no preset.
- Prompts (SAM 3) are a stage of the processing choice for photos and for the kept stills of a video. The stage `open_vocab` replaces the set option `run_on_ingest` (retired by migration `0078`: a project whose set ran on ingest gets the stage on). On a video the job `library_video_open_vocab` runs the active set on each kept still (up to 900 a video) and stores each hit as a box of the target's class; discovery targets (no class) run on photos only and the job counts the ones it skips.
- **The engine decodes a camera RAW in full.** A RAW file (DNG, CR2, CR3, NEF, ARW, RAF and the rest of the table of accepted types, a TIFF-shaped one included) is found by its content and developed by LibRaw 0.22.3 on the engine's CPU decode lanes: camera white balance, sRGB, AHD (one pass for an X-Trans sensor), 8 bit, no crop, then the engine's own orientation. Its `decode_route` is the new `cpu_raw`; a file LibRaw reads as damaged is answered `corrupt`, one it does not support `decoder`, one past a size limit `huge`, and the counter `op_frame_engine_host_refusals_total{container,reason}` counts every host-route refusal. RAW suffixes are now upload types, so `OP_UPLOAD_ACCEPTED_EXTENSIONS` may name them (an upload is still capped by `MAX_FILE_SIZE_MB`, which most RAW files exceed). `op-frame-engine host-decode` (`--png OUT FILE`, `--sweep LIST --root DIR`) shows on the CPU what the host route makes of a photo and why one is refused. The hybrid rule that prefers the embedded JPEG is a separate change.
- **A camera RAW is shown by its embedded JPEG only when that is big enough; otherwise it is decoded in full.** The JPEG inside a RAW serves as the photo when its long side is at least 3,000 px, its shape matches the frame's and it holds every cut asked of it (the constant `RAW_PREVIEW_MIN_LONG_SIDE`, no setting). A smaller or missing preview (Panasonic GH6, Phase One, Canon R5 Mark II) no longer refuses the photo as `no_embedded_jpeg`: the engine decodes the RAW itself. A preview the engine cannot read is retried once with the RAW. The photo is stored at the RAW's full size, so zoom to 8,192 px, prints and exports decode the RAW in full. Counted by `op_raw_decode_source_total{source,reason}`; the ingest error kind `no_embedded_jpeg` is gone.

#### Video

- The video analyser in the engine (NVDEC decode, resident detector and face sessions, a correlation-filter visual tracker, nvJPEG
  stills). The `video` tier still runs the DeepStream engine until the native video path passes its gate.
- A library chooses which tasks run on its videos, apart from its photo choice: `GET` and `PUT /curation/projects/{project}/processing/video` and `POST .../processing/video/preview` (libraries only; a workspace answers 409 `project_not_library`). The video choice names the tasks (detection, faces, whole-frame vectors, text, poses, prompts), the detector and the classes kept from it, the still interval (1, 2, 5 or 10 s) and `keep_stills`, in the presets `full`, `find_in_videos` and `label_objects` (detection with the stills kept) or a custom set. A task the server cannot run is refused with the reason, never dropped. On a shipped 0.8.0 install the video engine takes the default detector on every class only: another detector, a class list or detection off leaves videos waiting, and the Processing page says "No video engine here can run this; videos will wait." The Processing page of a library has a Videos section for it, with a **Run now** step for each task turned on and a note under a task no video engine here runs.
- A file's own video choice at upload (`stages_by_file`, `--file-stages`): the library's choice narrowed for that file and stored as the video's own. **Analyze again with...** (`POST /library/videos/analyse` and `.../analyse/preview`, the video page and the selection bar) analyzes chosen videos with other tasks, lists every result the new run would replace or drop and runs only after the person confirms; the video page says **Analyzed with** what ran. A video's spans are served at its own sample step.
- Keep stills for labeling: with `keep_stills` on, the analysis keeps every still that holds a box and stores the boxes of the video's objects and people with it (migration `0079`). Sending a video to a labeling project copies its kept stills with their boxes, classes by name; the dry run counts them as `n_video_stills` and `n_still_boxes`; sending again replaces the items made from the stills and keeps every label. An item copied from a still shows its **Video time**.

#### Library

- **The photo info shows the model's short caption, and Library settings has its own switch.** The info panel prints the served `machine_caption` under your own caption, labelled "Written by a model" with the served model name; nothing is drawn while none is served (not made yet, or the switch is off). **Write short captions for photos** in Library settings sends `machine_captions`. Docs: Library settings, Search and ask.
- **The analyst of one vehicle.** `GET .../library/vehicles/{vehicle_id}/map` (positioned sightings as drives, at most 2,000 points), `/together` (plates read in the same photo, or in the same video within `window_s` seconds) and `/nearby` (plates read within `radius_m` metres of its places); `GET .../library/videos/{image_id}/plates` (the plates read in one video, by track, with the second to seek to) and `GET .../library/videos/{image_id}/still?t_ms=` (the kept still a plate was read on).
- **Calendar, birthdays, memories from words and print documents.** The web app connects and reconnects a CalDAV calendar, links a birthday to a person, makes a memory from words you type, and deletes a print or book document after asking. `GET .../calendar/events` takes `event_type=birthday` and each birthday carries the linked person.

#### Install, layouts and settings

- Two deployment layouts, chosen with `--layout auto|home|scale` (`OP_LAYOUT`). **home**, the default on a fresh
  install, runs the front, the Python API, two Celery workers and the beat (and, with the curation tier, the two
  stream workers) as members of one `api` container under s6-overlay: 8 containers always on, for one machine of any
  size. **scale** is one container per queue (19 with the default tiers) and needs the `standard` footprint. An
  install from 0.7.0 keeps its shape on upgrade (`tiny` and `small` are home, `standard` is scale). Both run the same
  images and database.
- `./openprocessor layout [show]` and `layout set home|scale [--wait] [--timeout SECONDS]` change the layout with no
  data step; the installer stops the containers the new layout does not run before it starts the new set.
  `./openprocessor reload MEMBER` restarts one process of the combined container (code edits only).
- In the combined container a retired setting stops the container with a nonzero exit code and a log line that names
  the variable; a member that keeps crashing waits 5 s to 60 s between starts; the container's health is the front
  and the Python API, and `./openprocessor status` lists every member. Logs carry a `member` field and Prometheus has
  a `home-members` job. `backup-worker` stays its own container on home, so the database owner and superuser
  passwords and the backup secrets are not mounted in the combined one.
- **An install says where its time went.** Each step's time is written to `.install/timings-<utc>.tsv` and printed slowest first; a health wait stops, with the last log lines, when its container has exited.
- **Readiness names what blocks it.** The wait prints each blocking model, the engine's reason and the repair command, and ends when nothing is loading and nothing has changed for 10 minutes.
- `./openprocessor config image SERVICE TAG|IMAGE` sets the image of one service in the install (its `OP_*_IMAGE` key) after checking that the service is one of the install's compose services and that the image exists locally or in its registry; it never prints other values of `.env`. `./openprocessor config workers [N]` shows or sets `API_WORKERS`, the API's process count, on both layouts (a `WEB_CONCURRENCY` line in `.env` was and stays ignored; the command says so).
- **A local store moves into a bucket.** `./openprocessor storage move --to s3://<bucket> [--storage-endpoint URL] [--storage-region REGION] [--storage-access-key-id-file PATH --storage-secret-key-file PATH] [--dry-run] [--yes]` stops the stack, copies every file of the local store (not the `readable/` folder tree, which only links to originals) to the bucket key equal to its relative path, reads every object back and compares its SHA-256 with the file, and only after a clean verify writes the bucket settings to `.env` (and the key files under `secrets/storage_s3/`) and starts the stack again; it refuses while a container of the install is still running. The bucket must be this install's: the move refuses a bucket that holds any other object or the marker (`.openprocessor/install.json`, this install's id) of another install, and a bucket whose listing cannot be read, so two installs never share keys in one bucket (a resumed move finds its own marker and carries on). A different object already in the bucket stops the move and nothing is overwritten; a re-run copies only what is missing; the old folder is kept until you remove it. The installer still refuses every other storage change on an installed product, and its refusal now names this command. `scripts/test/two_host_s3.sh` is the proof run on two compose projects that share only the bucket, the database and the broker.
- Server settings screen for administrators (Settings, Administration): sign-in, email, phones, videos and exports are changed in the app instead of `.env`; every option and sentence comes from the server.
- **One reference page for every environment variable.** The new page Configuration > Environment reference lists each variable the product reads with its default, a one-line help text and who reads it, grouped by what it is for; it is generated from the catalog `src/config/env_catalog.toml`, which also feeds the installer's list of computed keys. A guard test keeps the catalog and the code in step: a variable the code reads (any name, not only `OP_*`) without a catalog row, or a row nothing reads, fails the offline suite.

#### Development

- Acceptance: `scripts/release/acceptance_run.sh --layout home|scale` and `--upgrade-from vX.Y.Z`, with `layout` and
  `upgrade_layout` phases; the release checklist runs the acceptance once per layout. The upgrade run seeds a 0.7.0
  install (`upgrade_seed`, and the files `--prepare-only` writes) and `upgrade_carry` checks each row of the upgrade
  ledger that the upgrade carries: the raw-detector profile, the retired `.env` names, plate reads, search results, a
  share link, a paired phone, a paused job and the converted legacy models.
- **Four more dead-code and supply-chain gates.** `knip --production` (`frontend/knip.production.jsonc`) reports an export or a file that only tests use; `noUnusedLocals`, `noUnusedParameters` and `allowUnreachableCode: false` are on in `frontend/tsconfig.json`; `scripts/codegen/check_rust_unused_pub.py` finds `pub` Rust items nothing names (rustc cannot see them in a library crate; its baseline is empty and only shrinks); `scripts/codegen/check_unreferenced_files.py` finds tracked scripts, docs, fixtures and examples that no reached file names (a reviewed allow-list holds the files a tool or loader reaches by layout). `scripts/dev/audit_advisories.sh` runs `pip-audit` over the pinned requirements files and `npm audit --audit-level=high` over the frontend and docs-site lock files, at push (`advisories-pip`, `advisories-npm`) and in the Security Scan workflow (weekly too). Dependabot now also watches the `op-server`, `postgres` and `segmenter` Dockerfiles, and its Docker updates are weekly.

### Changed

#### Engine and models

- The frame engine is the only model server. The wire keeps the 0.7.0 names: `/ready` reports the engine in its `triton` entry, and model routes still serve `triton_name`, `triton_status` and the other `triton_*` fields.
- **Breaking: One default detector, YOLO26.** Photos use `yolo26_small_trt`, as video already did. The old default `yolov11_small_trt_end2end` stays installed and loads when a profile names it; an upgraded install follows the new default unless a person chose another detector.
- **Breaking: `OP_MODEL_ON_DEMAND` is retired.** Every model loads on first use on every footprint; `OP_MODEL_PRELOAD` only says what is warm at start.
- **Breaking: A 12 GB card gets the `small` profile.** Card thresholds are in MiB (11,264 MiB free or more is the 12 GB class), where a card with 11.9 GiB free got the 8 GB profile before.
- `models install` and `models repair` fetch hash-verified weight pairs (`model.safetensors` and `model.json`), and the
  `engines` group then builds the TensorRT engines the frame engine's settings need on its card (none with `--executor rust`);
  `models status` reads `models/` and works while the engine is down. The `model-export` and `model-export-worker`
  services convert checkpoints and build those engines; Triton's `.plan` builds are gone.
- Every default model is the publisher's own file, converted on your machine at install: nothing is republished by this project. `./openprocessor models install` downloads each checkpoint from its publisher (Ultralytics, InsightFace mirrors, PaddlePaddle, Meta, Apple, the plate reader's GitHub release), checks it against a pinned SHA-256, converts it into verified weights and keeps the source so a second run downloads nothing. The release bundle carries no weights and the release asset set (`scripts/release/publish_onnx_assets.py`) is gone.
- The plate detector is the project's own and is not published. A public install has no plate detector: plate finding stays off and says why, and the engine starts without it. An upgraded install that holds a supplied detector keeps plates on, and where a detector is installed plates are read until the privacy setting of the library or project turns them off. Supply a one-class detector at `pytorch_models/plate_detector/plate_detector.pt` (or an ONNX export) and run `./openprocessor models install --only plate_detector` to turn it on.
- The yolo model group also installs `yolo26_small_trt` (the default detector). The export image carries Apple's `mobileclip` package (MIT) to read the MobileCLIP2-S2 checkpoint.
- A model folder that holds only its config (no weights) is no longer counted as installed.
- `./openprocessor download [all|essential|ocr|<model>]` and `make download-models` fetch the publishers' pinned files through the same downloader the install uses, without converting them; `download status`, `make download-face-models` and `make download-paddleocr` are gone.
- **A library-only install is sized and loaded as a library.** An install without the `curation` tier (for example `--tiers core,cropwright,render`) gets the new GPU profile `library` in place of `standard` or `full` (a smaller card's profile, the footprint's cap and `--profile` still win): max batch 16, a 512 MiB input region, a 1536 MiB pool, 8 workers and 8 decode lanes, and a `vram_budget_mib` of 5,120 MiB. Models load by task on every install (see Added), so the detector, crop encoder and plate models do not sit on the card of a library that never calls them. Adding the `curation` tier on a later installer run moves the install back to the card's profile and its resident models. Every profile file names its `vram_budget_mib`, the number the memory gate and the GPU sizing page read. The budgets are proposals until the measurement wave replaces them. Plan: `docs/design/v080_rust/19_library_gpu_memory_plan.md`.
- The two video detectors, `yolo26_small_trt` and the face detector `scrfd_10g_bnkps_uint8` (and `scrfd_10g_bnkps`), are planned for at most 16 rows per call (they were 32 and 64), with preferred sizes 4, 8 and 16. A session's arena is sized for the largest batch and a graph is captured for every size up to it, so the engine's resident memory falls with it; a video call is at most about 4 rows. The photo path shares these sessions, so a photo batch is also at most 16.
- The frame engine reports its frame pool's reserved and peak device bytes and the ledger bytes by kind (`weights`, `workspace`) on `/metrics`, and gives the frame pool's cached memory back to the driver after 30 seconds with no photo in flight (`cuMemPoolTrimTo`); `scripts/bench/gpu_memory_budget.py` reads the engine's memory from `/metrics` and `nvidia-smi` and checks it against a profile's `vram_budget_mib`.
- The OCR detector on the native executor is ready at load for the shapes the library plan asks for most: the 736-side shapes of 4:3, 3:2, 1:1 and 16:9 photos and the 1920-side ones of 12 to 24 MP cameras, 83 to 85 % of COCO photos. It keeps up to 64 other shapes it has lowered (32 before) and loads a new shape in about 0.7 s (1.2 s before), because the weight store hashes a computed weight once. The TensorRT executor serves the OCR networks from one range engine each (see Fixed). `op_frame_engine_model_shape_loads_total` and `op_frame_engine_model_shape_load_seconds_total` count the shapes an OCR network loads on their first call.
- The MobileCLIP image tower, the PE encoder, the plate reader and the OCR networks run on kernel runtimes of their own in the engine, replay captured graphs at FP32 as well as FP16, and a convolution tile is chosen for the served batch.
- The segmenter is the Rust `op-segmenter` (`engine/crates/op_segmenter`, SAM 3 through sam3rs 0.4.0): its container needs no PyTorch and no Hugging Face token (the installer still needs one to fetch the gated SAM 3 weights), runs as a non-root user from a `debian:trixie-slim` image (about 680 MB unpacked) with cuBLAS 13 from a hash-pinned wheel, and reads its weights from a read-only directory. `POST /segment` and `GET /health` keep their bodies; the `SEGMENTER_INSTANCES`, `SEGMENTER_SHARED_WEIGHTS`, `SEGMENTER_COMPILE`, `SEGMENTER_ENABLE_MASKS` and `SEGMENTER_DEVICE` settings are retired and refused at start.
- The open-vocabulary pass asks the segmenter once per image, with every prompt of the set, through the new `POST /segment/prompts` (the image is encoded once, up to 32 prompts, a prompt that fails alone is reported in its slot and fails that image, never reading as "no hit"). The dry run's `estimated_calls` is the number of images, not images times targets, and `op_open_vocab_call_seconds` times the whole image call.
- **The upgrade converts detectors you uploaded or promoted in 0.7.0.** Such a model has only a 0.7.0 engine (`model.plan`), which this release cannot load, and the engine refuses to start with one in `OP_MODEL_PRELOAD`. The installer takes each out of that list before the start (the old `.env` stays as `.env.pre-0.8.0`), and once the stack is healthy converts it again in the same version folder (same version number, the old engine file stays): an uploaded model from the weights `pytorch_models/` kept, a promoted model from the checkpoint of the training run behind its live promotion (`export/convert_legacy.py`, run in the `model-export-worker` image). A converted model goes back into `OP_MODEL_PRELOAD`. One whose source is gone stays out of the list and the installer's summary names it with the command to fix it (upload it again with `POST /models/upload`, or promote the run again with `"overwrite": true`), then `./setup-openprocessor.sh --repair` converts it. A promote now stores `models.artifact_storage_key` as `models/<name>/<version>/model.safetensors` (it said `model.plan`).
- **A detector can be uploaded on every install, and a model the engine cannot serve is refused with a code.** `POST /models/upload` and the re-export no longer answer 409 `feature_off` on the `tiny` and `small` footprints, and the capability `model_upload` is on for every footprint: a stopped export worker is a 503 whose sentence names the start command, the same everywhere. The upload is refused before it is read when `UploadFile.size` is over the 500 MB cap, an ONNX file that keeps any weight in an external data file is refused (it was read from the converter's working folder), and a model is refused `family_not_served` when its architecture is not one the engine builds (YOLO26, YOLO11, YOLOv8, YOLOv5u and the original YOLOv5, with their P6 forms; YOLOv3, YOLOv6, YOLOv9, YOLOv10 and YOLO12 are refused before conversion) or `class_names_invalid` when a class name is empty, has edge whitespace or a character that does not print, holds no letter or digit a-z, 0-9, or folds to the same registry class as another. `GET /models/export/{task_id}` serves the refusal's `error_code` and, when the automatic load was refused, the engine's sentence as `load_message`. The list of served architectures is rendered to `contracts/json/yolo_architectures.json`, and a Rust test holds it equal to the one the engine builds.
- **One list of detectors for photos and video, and it no longer lists other projects' models.** The ingest profile editor (`GET /curation/projects/{project}/config/vocabulary`) and the video choice (`GET .../processing/video`) read the same detector catalogue: the detectors your installation holds (shipped or uploaded), your project's own promoted models and, with `include_other_projects=true` (always for video), the models other projects shared with it, each with a served manifest of task `detect`. Before, the vocabulary listed every model in the model repository (another project's unshared model, an encoder, an OCR model), and the video choice offered only the defaults and the ingest profile's detectors, cut at eight. A detector `source` is now `shipped`, `uploaded`, `promoted` or `shared`; past 64 detectors the answers say `more_not_listed`. A library is offered the same detectors as a workspace. An unreadable manifest of an offered model answers 409 `model_manifest_unreadable` on the vocabulary too.
- **Engine builds keep their prepared graphs**, and built engines in the model cache, so a repeated build, a repair or a reinstall on the same card does not do the same work again.

#### API and ingest

- **Breaking: The API prefix is fixed at `/curation`.** `OP_API_PREFIX`, `OP_API_TAG` and Cropwright's `PUBLIC_API_PREFIX` are removed: the prefix is the constant `CURATION_PREFIX` in the API, one constant in the web app and one literal in the nginx edge, and the OpenAPI tag is `Curation`. `./openprocessor upgrade` deletes a line that holds the default (`/curation`, `Curation`) and refuses to continue past one that holds another value, since that install served its API somewhere else; a start with one of the names still set is refused. Scripts and the trainer no longer read `OP_API_PREFIX`.
- **Breaking: `/analyze` and `/analyze/batch` run the branches of a `plan`, and the request flags are gone.** The form field `plan` is JSON, `{"branches": ["detect", "faces"], "if_detected": {"faces": ["person"]}}`; without it the routes run their default (`/analyze`: detect, faces, ocr; `/analyze/batch`: detect, faces). A plan the route cannot run exactly as written is refused 422 `plan_invalid` with the reason (`faces_disabled`, `missing_dependency`, `unknown_class`, ...). The answer carries `branches`, how each branch ended: one failed branch is a 200 with that branch `status: error` and a null output; a branch whose `if_detected` condition did not hold is `status: skipped` (not a failure, null output); the call is a 502 `all_branches_failed` only when every branch that could run failed. `plan` in the query string is refused 422 `plan_in_query` (it is a form field). The counts and lists of a branch that did not run are `null`, not `0` and `[]`. Removed, each refused 422 `parameter_removed` naming its replacement: `include_embedding` (plan `embed_frame`, `embed_crops`), `include_face_embeddings` (plan `faces`, `face_embed`), `enable_ocr` (plan `ocr`). Before: `POST /analyze?include_embedding=true&enable_ocr=false`; after: `POST /analyze` with form field `plan={"branches": ["detect", "faces", "embed_frame", "embed_crops"]}`. The batch route returns vectors only with `include_full_results=true` and refuses a plan with `embed_frame`, `embed_crops` or `face_embed` without it. The ingest routes follow in the same release.
- **Breaking: the core ingest routes take one `stages` object, and the `/v1` copies of the upload routes are gone.** `POST /ingest`, `POST /ingest/batch` and `POST /ingest/directory` no longer take `enable_detection`, `enable_clip`, `enable_faces`, `enable_ocr`, `detect_near_duplicates` or `defer_heavy_ops`; they take the `stages` object the curation upload takes (`StageOverride`: `detect`, `embed_frame`, `faces`, `ocr`, `near_duplicates`, ...), as a form field on the two upload routes and as a JSON body on the directory route. A request that still sends a removed field is refused 422 naming the `stages` key that replaces it, and an upload form field the routes do not know is refused 422 `extra_forbidden` instead of being ignored. Replacements: `enable_detection=false` is `stages.detect=false`, `enable_clip=false` is `stages.embed_frame=false`, `enable_faces=false` is `stages.faces=false`, `enable_ocr=false` is `stages.ocr=false`, `detect_near_duplicates=false` and `defer_heavy_ops=true` are `stages.near_duplicates=false`. The batch answer no longer carries `deferred_ops` (it only counted `defer_heavy_ops`). `POST /v1/ingest` and `POST /v1/ingest/batch` (the Rust front's copies) are removed with the other `/v1` twins. Old: `curl -F image=@a.jpg -F enable_ocr=false -F detect_near_duplicates=false http://localhost:4603/ingest`. New: `curl -F image=@a.jpg -F 'stages={"ocr": false, "near_duplicates": false}' http://localhost:4603/ingest`. Directory, old: `POST /ingest/directory?directory=/photos&enable_faces=false`; new: `POST /ingest/directory?directory=/photos` with the JSON body `{"stages": {"faces": false}}`.
- Ingest asks the engine for crops and crop vectors whenever detection or poses run; a pose-only plan cuts them from the pose boxes. A pose box over an item a person validated or an import brought joins the item and leaves its class and box alone.
- `embedding.mode` `lazy` and `none` and the ingest policy's `clustering.automatic` are retired: they are the `embed_crops`, `embed_frame` and `clustering` stages of the processing choice, moved there by migration `0074_processing_from_policy` (a project that had `lazy` or `none` also has `clustering` off, since clustering needs object vectors). A request that still sends them answers 422. The ledger reasons `text_disabled` and `faces_disabled` of a photo are `stage_off` now.
- The built-in `core` library ingests through the library route like every other library, so its photos gain the `signals` branch (sharpness, exposure and colors, for colour search and culling).
- Every detector answers fused boxes, with the suppression inside the model's own program, so the ingest profile's detector `output` field (`fused` or `raw`) is gone. A request that still names it is refused, naming the field. The upgrade removes it from every stored profile: `"fused"` by revision `0071_retire_detector_output`, and `"raw"` by revision `0094_raw_detector_output`, since the boxes a detector now gives are already suppressed, as `raw` asked; each revision it changed says so in its description, shown with the profile's history. `OP_INGEST_PRIMARY_DETECTOR_OUTPUT`, `OP_INGEST_SECONDARY_DETECTOR_OUTPUT` and `OP_REGION_DETECTION_DETECTOR_OUTPUT` are retired settings the process refuses to start with; the upgrade removes them from an existing `.env`. The engine's plan loses the `output` field of a later and of the region detector, and the `confidence_floor` of a later detector.

#### Settings, secrets and install

- **Breaking: How people sign in is a server setting, not an environment variable.** Password sign-in on or off, the shortest password, and the single sign-on provider (issuer, client id, scopes, role and quota claims, administrator group, plain http, auto-create, button text) are now the `sign_in` section of the server settings (`GET` and `PATCH /curation/admin/settings`), read by every sign-in route and by every worker process within about a second of a change. The 11 variables `OP_PASSWORD_SIGN_IN`, `OP_PASSWORD_MIN_LENGTH` and `OP_OIDC_ISSUER`, `_CLIENT_ID`, `_SCOPES`, `_ROLE_CLAIM`, `_QUOTA_CLAIM`, `_ADMIN_GROUP`, `_ALLOW_HTTP`, `_AUTO_CREATE`, `_BUTTON_TEXT` are retired: the upgrade imports their values and removes them from `.env`, and a start with one still set is refused with the place it moved to. `OP_OIDC_CLIENT_SECRET_FILE` stays a file. Turning password sign-in off is refused unless a provider is set and its discovery document answers, so an administrator cannot lock everyone out; `./openprocessor user password-sign-in on` turns it back on from the server's terminal, with the database only. Sign-in reads and checks only its own `sign_in` section: a stored `sign_in` section that cannot be read refuses sign-in (503 `server_settings_unreadable`) and never falls back to the defaults, but a broken other section (email, say) never stops sign-in, hides the passkey button or stops the terminal command. Turning password sign-in off is also refused while the provider's client secret file is missing or empty.
- **The installer keeps what it computes in `.install/managed.env`; `.env` keeps what you set.** Image digests, GPU cards, memory sizing, ports and the other values the installer works out from your host are written to `.install/managed.env` and no longer to `.env`, which holds the starter settings and your own. Every service, the installer, `./openprocessor` and `make` read the two files in that order, so a value you put in `.env` wins over a computed one, and a re-run never overwrites it. An upgrade from 0.7.0 rewrites your `.env` once as the short starter file with your own settings kept in one block, and keeps the old file as `.env.pre-0.8.0` (the same upgrade cleans retired names out of `.install/managed.env`, and runs once, marked by `.install/env-rewritten-0.8.0`). A bare `docker compose` reads only `.env` for `${...}` values: use `./openprocessor`, or set `COMPOSE_ENV_FILES=.install/managed.env,.env` in your shell first. The backup's install files include `.install/managed.env` and the recovery sheet lists it among the files to keep. `openprocessor vlm use`, `transcribe connect`, `quarantine` and `storage move` write the names the installer computes to `.install/managed.env` (and drop an old line of them from `.env`), and the installer writes a model's parser, chat template and extra arguments with the rest, so an earlier model's can no longer outlive a switch. The settings import of an upgrade can now read a region profile or prompt pack file the old `.env` named under your photo folder, the object store or the model cache.
- **Breaking: Four secrets are files, not environment values.** The Grafana admin password (`secrets/grafana/admin_password`, a random value on a new install), the Hugging Face token (`secrets/huggingface/token`), the OpenTranscribe user's password (`secrets/transcribe/password`, named by `OP_TRANSCRIBE_PASSWORD_FILE`) and the key of the built-in VLM endpoint (`secrets/vlm/env_endpoint`) no longer come from `GF_SECURITY_ADMIN_PASSWORD`, `HF_TOKEN`, `OP_TRANSCRIBE_PASSWORD` and `OP_VLM_API_KEY`. `./openprocessor upgrade` moves each value from `.env` into its file (mode 600, never printed) and removes the line; a name left in `.env` is refused at start with the file to use. Upgrade notes: Grafana reads the password file only when it creates its database, so on an existing `grafana_data` volume the start sets the file's password with `grafana cli admin reset-admin-password` (an install that never set `GF_SECURITY_ADMIN_PASSWORD` has its old `admin` replaced by the random file value; read it from `secrets/grafana/admin_password`, and change it in that file, not in Grafana's screen). A 0.7.0 key kept as `secrets/vlm/env` is moved to `secrets/vlm/env_endpoint` (0.7.0 used that file ahead of `OP_VLM_API_KEY`, so a different `.env` value stops the upgrade and names the variable); a stored endpoint that named `secret:env` shows its key as missing, so set it again with `./openprocessor vlm key set <slug>`. `.env.pre-0.8.0` keeps the four old values in plain text at mode 600: delete it once the upgrade is verified. The secret folders are read as uid 1000 inside `model-export`, so an installing user with another uid must hand the folders over (the installer already warns about it).
- **The upgrade carries your moved settings into the app and your Hugging Face token into its file with no manual step.** The installer (and `./openprocessor start`, for an upgrade run with `--no-start`) now imports the values it took out of `.env` (sign-in, email, phones, videos, exports, project features) right after the database migration and before any service starts, in a one-off `db-migrate` container that runs as the owner of the private import file (`.install/settings-import.env`, deleted once imported). A value the app already has is kept; a value the app refuses (or a name the app has no place for) stops the upgrade naming the setting and keeps the file, so the next run imports again; the database is already migrated then, so the way on is to fix the value and run the same command again, not `--rollback`. Until the import has run, `./openprocessor start` imports and every other command that would start the app is refused. A token given as `HF_TOKEN_FILE` or `HF_TOKEN` is stored in `secrets/huggingface/token` (mode 600), never in `.env`, and `--reset-hf-token` replaces that file.
- **The region profile, its item text and the prompt packs are documents, not environment values.** `OP_REGION_PROFILE`, `OP_REGION_PROFILE_PATH`, every `OP_REGION_DETECTION_<FIELD>`, `OP_ITEM_TEXT_ENABLED`, `OP_ITEM_TEXT_MIN_CONFIDENCE`, `OP_PROMPT_PACK_PATH` and `OP_PROMPT_PACK_PATHS` are gone and refused at start. Whether item text is stored and its minimum confidence are two fields of each region profile (`item_text_enabled`, `item_text_min_confidence`, shown on the Region profiles screen). The upgrade imports a 0.7.0 profile as a document under the name 0.7.0 gave it (so its region results stay current), activated in each project that had none; the item text values go into the active profile of every project that has its own; each pack file becomes a prompt pack document (the `OP_PROMPT_PACK_PATH` pack is activated where no pack is active, an off pack axis included); a value or file it cannot read stops the upgrade, before anything is written, naming the variable.
- **`env.template` is a 24-setting starter.** It is generated from the env catalog (`src/config/env_catalog.toml`) and holds only what a first install needs (project name, tiers, addresses and ports, GPU ids, folders, encoder and face switch), each under a one-line comment. Every other setting keeps its default and is on the new environment reference page; `docs/configuration/advanced` is gone and its content is that page.
- **Email, phone, video and export settings are set in the app.** An administrator sets the mail server, port, security, user name and sender, whether the server keeps phone hints and takes title drafts, whether the graphics card prepares video versions, and how many finished exports a project keeps under Settings, Server settings (`PATCH /curation/admin/settings`, sections `email`, `phones`, `videos`, `exports`); a change reaches every process within a second. `OP_SMTP_HOST`, `OP_SMTP_PORT`, `OP_SMTP_SECURITY`, `OP_SMTP_USERNAME`, `OP_SMTP_FROM`, `OP_PHONE_HINTS`, `OP_PHONE_TITLE_DRAFTS`, `OP_MEDIA_TRANSCODE` and `OP_EXPORT_KEEP_LAST` are no longer read: the upgrade imports each value of an existing `.env` (never over a value already set in the app) and removes the line, and the app refuses to start on a leftover one, naming where to set it. A half-set mail account is refused when it is saved instead of at start, and an account with a user name whose password file (`OP_SMTP_PASSWORD_FILE`, still a file) cannot be read turns email off with a sentence that says why, on the notification settings and the remote-access page. The page of what leaves this host names the Settings screen, not a variable.
- **Server settings are stored in the database, with admin routes and an upgrade import.** `GET` and `PATCH /curation/admin/settings` serve and save five sections (sign-in, email, phones, videos, exports) with the defaults and bounds the environment variables had; a `PATCH` changes the fields it sends and keeps the rest, a stale save is refused (409 `revision_conflict`) and each save adds an audit line that names the person and the sections, never a value. Migration `0103_server_settings_key` adds the row's key and the audit kind. The upgrade moves the values of settings that live in the app into `.install/settings-import.env`, and the secrets that were environment values into files under `secrets/` (a secret Docker Compose would read differently, or one that differs from its file, stops the upgrade naming the variable); `python -m src.services.settings_import <file>` imports them without overwriting a value set in the app. The lists of moved names start empty and each later change fills its own; nothing reads these settings from the database yet, so the environment variables still apply until those changes land.
- **Eight feature settings are now per project, in a Features page of the project settings, not environment variables.** `GET` and `PATCH /curation/projects/{project}/settings/features` serve and save item scores (off, shadow or on, replacing `OP_SCORES_ENABLED` and `OP_SCORES_SHADOW`), search by meaning (`OP_SEMANTIC_SEARCH_ENABLED`), the map of the vectors (`OP_VIZ_PROJECTION_ENABLED`), diverse selection (`OP_SELECT_DIVERSE_ENABLED`), the too-general and not-an-object class-name lists (`OP_NEW_CLASS_GENERIC_TERMS`, `OP_NEW_CLASS_NON_OBJECT_TERMS`) and the probe confidence floor (`OP_PROBE_ACTIONABLE_MIN_CONFIDENCE`), each with its words and bounds; a save carries `expected_revision` and a stale one answers 409 `revision_conflict`. `GET .../methods`, the review sorts and the scores, viz, select and search routes follow the project's own choice, so two projects on one server differ. A project that never saved the page reads the old defaults, and the upgrade copies the old `OP_*` values into every project without a saved page (a value that cannot be read stops the upgrade and names the variable, never the value). The eight variables are retired. The proposal terms answer no longer carries `generic_terms_env` and `non_object_terms_env`. Migration `0104`. The Features page is in the Settings of a workspace project (a photo library has no such page).
- **Settings that nothing read are gone.** `GPU_ID` (the installer wrote it to `.env`, nothing read it: the per-service GPU ids place each service), `OP_EMBEDDING_DIM` and `OP_ENCODER_EMBEDDING_DIM` (they only changed the width shown on the model choices, never a vector; the served width is now the encoder's own) and the unread `Settings` fields `DEFAULT_MAX_RESIZE`, `MIN_MODEL_SIZE`, `EMBEDDING_CACHE_SIZE`, `EMBEDDING_CACHE_TTL`, `AFFINE_CACHE_SIZE`, `API_TITLE`, `API_DESCRIPTION` and `API_VERSION` (the served version is `OP_BUILD_VERSION` or the VERSION file). `OP_PE_TEXT_TRITON_MODEL` is renamed `PE_TEXT_MODEL`, the one name of the text encoder. The upgrade of an existing `.env` deletes the first three, renames the last, and the app refuses to start on a leftover one.
- `OP_ONNX_ASSET_SOURCE` is retired; the process refuses to start while it is set (the upgrade removes it from an existing `.env`).
- The Triton settings and the TensorRT build settings `OP_TRT_BUILD_TARGET` and `OP_TRT_WORKSPACE_GB` are retired and refused at start; `./openprocessor upgrade` removes them from `.env`.
- The GPU placement key `triton` of `--gpu-plan` is `engine`.
- The home layout is no longer a footprint overlay of merged `worker` and `worker-fast` containers beside `api-py`
  and `jobs-beat`: those are members of `api`. `docker-compose.home-data-dir.yml` and
  `docker-compose.home-backup-nas.yml` are gone (the base data-dir and backup-NAS overlays now serve both layouts);
  `OP_HOME_CURATION_QUEUES`, `OP_STOP_GRACE_HOME` and the per-service `OP_HOME_*_MEM_LIMIT` keys are replaced by
  `OP_HOME_APP_MEM_LIMIT`, one limit for the combined container. The PgBouncer overlay is refused on home.
- **Every install runs the model-export worker.** The installer turns on the compose profile `export` for every install with the `core` tier, on every footprint and layout (`tiny` and `small` included), so a person can add their own detector on a library-only install. On an upgrade the profile is added too. It means one more image to download (the export image) and one more container.
- **Config files keep their mode when the installer rewrites them, and uninstall needs no `sudo`** for the caches a container wrote as root.
- **The installer starts about 45 % fewer processes.** `setup-openprocessor.sh` checks the release with one hash run and one checksum table, places the release files with one `mkdir` and two `chmod` runs, and reads its own plan, image-lock and template values with bash built-ins instead of `awk`, `dirname`, `cut` and `chmod` per file. What it installs and the modes of the files are unchanged, as are the messages except that a release file whose name holds a backslash, a carriage return or a newline is now refused by name and the checksum list must be loaded before it is used; an install on the shimmed test host runs in about 6 s instead of 9 s.
- **A re-run of the installer no longer reports its own earlier values as yours.** The starter settings it writes (GPU ids, ports, the project name) are recorded in `.install/state.json` (`starter_values`); a later run replaces a value that is still the one it wrote and logs `keeping your NAME=value` only for a value a person changed. An install made before this release has no record and keeps the old, safe behaviour for one run.

#### Library, vehicles and phones

- **An administrator can add a detector from a page.** Settings, Administration, Add a detector (`/admin/models`) takes a `.pt` or `.onnx` file and a name, follows the check, export and load in the server's words (with the refusal and the engine's load message when there is one), lists the models with their class names and offers Load, Unload and Delete. The ingest policy and video detector pickers say when more detectors are allowed than the list shows.
- **An album in "The order I set" can be arranged.** Arrange moves its photos one place at a time, and the owner's album page shows the photos in the album's photo order instead of always newest first.
- **Box and face filters in the Workspace.** More filters now offers Minimum box sharpness and Maximum dark or bright share, and, in a project that stores the stage `face_traits`, Eyes, Smiling and Minimum face sharpness. The controls are drawn from what the server serves for the queue, and the cluster list sends them too.
- **A plate search finds look-alike characters, and a vehicle is read in videos too.** `AB0123` now finds `ABD123` and `AB0I23` (the letters `O Q D I Z S G B` read as the digits `0 0 0 1 2 5 6 8`): migration `0081` made the search copy hold the look-alike keys while the query side still compared the typed text, so a stored `A8C123` could not be found by `ABC123`. The three plates stay three vehicles; a search ranks the plate you typed first. `GET /curation/projects/{project}/library/vehicles` counts the plates read in videos (`sighting_count`, `photo_count`, `video_count`, `clearness`, `has_places`, `cover_kind`) and lists in plate order (`sort=plate`, keyset on the plate: the aggregate sorts at a million plate boxes took 7.2 s, measured for plan 15); with `q` it also sorts by `count`, `last_seen`, `first_seen`, `confidence` and, for a fuzzy search, `closest`, and `sort_options` says which, each with its label. `GET .../vehicles/{vehicle_id}/photos` is replaced by `GET .../vehicles/{vehicle_id}/sightings` (photos and videos, newest or oldest first, bounded to 20,000 a plate). The plate filter and the typed search read videos too. Migration `0095_plate_search_reads` adds three definer readers (`op_video_plate_near_keys`, `op_video_plate_fragment_keys`, `op_tracks_in_box`) because an array containment, a `LIKE` or a point in a box of a column cannot be an index condition under row-level security; a photo's key is the stored column `box_state.text_key`.
- **A vehicle's page is an analyst: sightings, map, seen together and nearby, and a video lists the plates read in it.** The Vehicles list is in plate order and offers only the sorts the server serves with the page (a search adds sightings, last seen, first seen, clearness and, for a close match, closest), shows the served words of how clear the reading is, and says the server's sentence when it refuses a search. A vehicle's page (`/library/vehicles/{id}`) replaces its photo grid with four tabs kept in the address: **Sightings** (photos and videos in one list, newest or oldest first, narrowed by day when the server asks, a video opening at the second the vehicle came into view), **Map** (the drives on the library map), **Seen together** and **Nearby** (each with the window or radius to choose). The video panel gains **Plates in this video**, each a press to seek the player. The route `GET .../vehicles/{vehicle_id}/photos` is gone from the frontend, and the library contract exports the video plates models (`VideoPlates`).
- **The vehicle screens show the server's words and covers, and a place on the map opens.** The clearness of a vehicle's best reading (`Vehicle.clearness`) is worded by `GET /plate_text/words` (`clearnesses`), and the vehicle list serves its sorts as `sort_options` (`{id, label}`, replacing `sorts`); the screens hold no word of their own for either. A sighting (`VehicleSighting`) and a plate read in a video (`VideoPlate`) carry `redact` and `redact_pending` like every in-app picture, and the covers are drawn over their thumbnails; for a video the boxes are those of the kept still's own frame (its faces, and the plates placed at that time), read in one batched statement per page. A point of the vehicle map (`MapPoint`) carries `open`, the same as its sighting, and pressing it opens the photo, or the video at the second the vehicle came into view.
- **Copy text and the word search no longer depend on plate settings.** The text read from the whole photo is always stored, shown and searchable, a line that lies on a plate box included, in a library and in a workspace, whatever the plate mode, the ceiling `OP_PLATE_TEXT_MAX_MODE` or the display actions; the plate-text purge and the retention run keep it. The general word search reads title, caption, keywords, copy text and the text read on the photo's boxes as one document, with no plate argument. The plate mode governs only the plate feature (the Vehicles screen, the Plate text filter, the plate part of the typed search, the groups and the reading edits) and what the app draws. Revision `0085_copy_text_searchable` removes the weight and the two-argument `op_photos_matching` of revisions `0067` and `0068` and remakes the search documents that held a reading on a box or a line on a box. Lines an earlier purge or workspace scrub deleted come back only when the photo's text is read again.
- **The plate models and the plate feature have plain names.** The models are `plate_detector` and `plate_reader` (they were `identity_text_detector` and `identity_text_reader`), and the feature called identity text is plate text: the install groups `plate_detector` and `plate_reader`, the routes under `/plate_text/` and `/library/photos/{image_id}/plate_text`, the fields `plate_text`, `plate_text_match`, `plate_text_to_check`, `plate_text_mode`, `plate_text_available`, `plate_text_unavailable_reason` and `plate_text_reader`, the export option `include_plate_text` with the file `plate_text.jsonl`, the error codes `plate_text_*`, the region profile flag `plate_text`, the job kinds `library_plates` and `plate_text_purge`, the screen "Plate text", the command `./openprocessor plate-text purge` and the setting `OP_PLATE_TEXT_MAX_MODE`. `OP_IDENTITY_TEXT_MAX_MODE`, `OP_INGEST_PRIMARY_IDENTITY_TEXT`, `OP_INGEST_SECONDARY_IDENTITY_TEXT` and `OP_REGION_DETECTION_IDENTITY_TEXT` are retired settings: the process refuses to start while one is set, and the upgrade renames each in an existing `.env`. The upgrade also copies a supplied detector from `pytorch_models/identity_text_detector/` to `pytorch_models/plate_detector/` (the old file stays), moves a converted model folder and renames the models in `OP_MODEL_PRELOAD`. Revisions `0075_plate_model_names` and `0076_plate_text_names` rename every stored model name, the policy table, the analyser kinds and the job kinds, and keep the hash of the plate reading analyser, so no stored plate is searched or read again.
- **Shares and zips are not blurred or covered in 0.8.0.** Owner decision of 13 December 2026: covering faces and plates applies inside the app only. The switch `OUTBOUND_COVERS_ENABLED` (`src/domain/redaction.py`) is off, so a share's pictures, a share video, a share zip, a library zip and a print export send the plain picture (the share's location and metadata rules still apply) and start no burn job. The burn pipeline stays in the tree and is tested with the switch on. `GET` and `PUT .../privacy` gain `outbound_covers` (read only, `false`); the Privacy table then shows only the In the app column, and the stored Shares and Exports choices are kept. The "N new in the album" email counts videos too.
- **A contributor's copy into a shared album copies videos too, and the hidden Shares and Exports choices change nothing.** A video of the selection is copied as its original file and registered as a video in the album's library, and a video the library already holds is added to the album like a photo (also for an upload's duplicate). While covering is off, a stored Shares or Exports choice of Blur or Hide no longer withholds plate text and linked names from a share or names from a sidecar and a zip's tags (`outbound_action()` in `src/domain/redaction.py`); a share's own plate text switch and `OP_PLATE_TEXT_MAX_MODE` still apply.
- **A zip of photos writes tags into its copies.** Each copy carries the photo's title, caption, keywords, rating (5 for a favourite, -1 for a reject), capture time, the place the location choice allows, an export template (creator, rights, credit, usage terms; Settings, Export template) and, only with faces on, the Exports faces choice on Show and a choice other than "Only the picture", the names of the people. `ZipExportRequest` gains `embed_tags` and `raw_sidecars`: a camera RAW other than DNG is never written to and gets an XMP sidecar instead. A covered photo's copy is made from its burned picture, with the place only from the stored position. A share's zip carries no tag. The front call `location_copy` is replaced by `export_copy` and the config kind `export_template` is new (revision `0090_export_template_kind`); the XMP sidecar export follows the same rules
- **The photos of one History operation follow the library's list rules.** `GET .../library/operations/{op_id}` builds its photos through the one list builder: a photo a hide rule covers, or one in the locked folder, is no longer served there (a photo the operation trashed or hid still is).
- **A phone's upload is answered at once and analysed as job work.** The tusd `pre-finish` hook no longer ingests: it checks the SHA-256, keeps the file in the store, records it in the new table `phone_uploads` (revision `0091_phone_uploads`), queues the job `phone_upload_process` (queue `phone_ingest`, service `phone-ingest-worker`, with a one-minute tick `op.periodic.phone_upload_drain` that starts a drain the hook's own start missed) and answers within a fraction of a second; before, it ran the whole ingest and the phone waited 8 to 12 s per photo. The answer header `OP-Result` is `accepted`, `duplicate` or `member` (`ingested` is gone), and a part of a photo whose original is still processing waits for it. Verify answers `processing` (with `recheck_after_s`) for bytes the server holds safely and has not finished, and `not_stored` with a `reason` for a file it kept and could not store; the presence check counts accepted originals as present; the device row gains `processing`, `processing_note`, `not_stored`, `not_stored_note` and the state `processing`. New codes: `processing_backlog` (503 with `Retry-After: 60`, at `OP_PHONE_PROCESSING_MAX_PENDING` accepted uploads of one library, default 2,000), `upload_original_not_stored` (409) and `processing_failed`; a database that is busy at the end of an upload is 503 `storage_unavailable`, not a 500. The server and the phone apps ship together: an older phone cannot read `processing`.
- **The iPhone app reads only the kinds of reading the library keeps.** `GET /library/phone/config` names `hint_kinds` (the same rule the server applies when it stores them: a face quality reading is dropped while the library's face switch is off, and none are kept while `hints` is off), and the app no longer runs Vision for the others.

#### Database and performance

- **Class registries lose two unused columns.** Migration `0101_drop_registry_migrated` drops `class_registries.migrated_from` and `migrated_at` (with their check) left from the 0.6 upgrade; nothing reads them.
- **Turning off "store descriptions" clears them through an index.** Migration `0100_calendar_described` adds `ix_calendar_events_described` (a library's calendar entries that hold a description); the clear read every entry of the library, since `ix_calendar_events_start` holds them all. The index is built without blocking writes.
- **Ending a person's keys and reading the active bake-offs use an index.** Migration `0097_live_keys_active_jobs` adds `ix_api_keys_user_live` (the live keys of a person, of every kind: disabling, scheduling the deletion of and erasing a person end their job keys as well as their own, and the statement read the whole table because `ix_api_keys_user_created` holds person keys only) and `ix_jobs_active` (jobs by kind that are queued, running, paused or cancelling; the read of the active bake-offs, which no index held, now names kind `bakeoff`). Both are built without blocking writes.
- **The audit log's time window reads from one index.** Migration `0096_audit_at_covers_subject` rebuilds `ix_audit_events_at` with `INCLUDE (subject_user_key)`, the column the log's row-level read policy tests, so a person's capped count of the last 30 days no longer visits a heap row per entry or falls to a skip scan of the person index. The index is built without blocking writes.
- **Erasure counts the rows that still name an original through the hash indexes.** The count compared the hash as hex text decoded in SQL, which cannot be an index condition under row-level security (`decode` is not leakproof), so each hash read every row of the project in `photos`, `photo_files` and `phone_uploads`. It compares the hash as bytes now.
- **Seven metrics nothing updated are gone, with their dashboard panels.** `op_vlm_call_combined_count`, `op_vlm_call_separate_count`, `op_vlm_combined_parse_failure`, `op_source_image_prefetch_hits`, `op_source_image_prefetch_misses`, `op_source_image_decode_count` and `op_worker_skip_human_won` always read zero. The panels "VLM calls / s" and "Combined-call parse failure ratio" (API and labeling dashboard) and "Source image decodes / s" and "Prefetch hit ratio" (Ingest pipeline dashboard) go with them.

#### Development and docs

- The Rust workspace moved from `native/` to `engine/`: workspace files in `engine/`, every crate in `engine/crates/<crate>/`, the C++ video engine in `engine/video_engine/`. Crate names, the `native` CI job and the `native` pytest marker are unchanged; build output is `engine/target/`.
- **The wheel example runs end to end.** `scripts/examples/wheel_example_live.py` now continues past the export: it trains YOLO26n for a few epochs on the segmenter's wheel boxes, promotes the model, compares it with the teacher on held-out photos in a second project (bake-off) and calls `POST /detect`, then writes one results file. It reads two pinned public COCO car sets (200 train photos, 50 held-out photos, SHA-256 checked); `make sample-coco-cars-train` fetches them. `fetch_coco_subset.py` gains `--train-only`, the counterpart of `--val-only`.
- **The test round runs the wheel example.** Tier `example-wheel` (track `inst`) adds the `curation`, `segmenter` and `trainer` tiers to the round's fresh install with a second installer run, mounts the COCO car sets at `/data/source`, starts the evaluator and runs `wheel_example_live.py`; it needs the round inputs `OP_EXAMPLE_COCO_CARS_DIR` and `OP_EXAMPLE_HF_TOKEN_FILE`. The guide `docs-site/docs/guides/wheel-example.mdx` describes the eight steps and the form of the results table.
- **Your own detector has a guide.** `docs-site/docs/guides/your-own-detector.mdx` walks adding a YOLO model (Settings, Administration, Add a detector) and using it on photos, in a project and in the library, says why videos keep the default detector in 0.8.0, and gives the limits table and the executor rule; the upload and model-export pages, the inference-path page and `export/README.md` name the served families, the refusal codes and `load_message`.
- Docs and CLI: `./openprocessor health` and `gpu plan` help, the services tables of `CLAUDE.md` and `docs/ARCHITECTURE.md` (the media, probe and engine-build services) and `INSTALLATION.md` now match the code: the probes are `/ready` and `/live`, and computed values live in `.install/managed.env` beside the starter `.env`.
- **Development: commit hooks run side by side.** `.pre-commit-config.yaml` gives every hook a `priority` for [prek](https://prek.j178.dev) (pinned in the `dev` extra; `prek install --force` replaces the hooks of a clone), and the repo's guards parse on up to 8 processes. No check was removed; upstream `pre-commit` still reads the file.
- **The stage-cost benchmark can run a second round.** `scripts/bench/stage_cost.py run` suffixes every run tag with a round (`--round`, default the start time), so the comparison projects of a new round no longer collide with retired slugs (409 `slug_retired`).
- **The bench clients send the 0.8 request shape and can send 0.7's for the paper benchmark.** `--api-version 0.7|0.8` (Go ingest clients, `engine_route_compare.py`, `ingest_sweep_suite.py`) maps the same intended work to the old flags or to `plan` and `stages`; the mapping lives in `scripts/bench/api_shape.py` only, and a test pins that both shapes ask for the same branches. The `make test-faces-quick` and `make test-analyze-full` calls use the unversioned routes and `plan`.
- **The PE exporter writes rectangular shape buckets.** `export/weights/pe.py --buckets` takes `HxW` beside a square side (`336,128x384`); `model.json` records a rectangle as `[height, width]` and a square as its side, as `vit_rs` reads them. The NumPy check resamples the position embedding and builds the rotary grid per `(rows, columns)`.
- **Every `make` target that calls the API sends your API key.** The model, export and reload targets (`models-list`, `api-models`, `api-exports`, `api-export-status`, `api-upload-model`, `api-load-model`, `api-unload-model`, `api-delete-model`, `api-test-quick`, `reload-promoted`, `pe-text-status`) now check `OP_API_KEY` first and send it as a header the way the `test-*` and `bench-*` targets do, instead of failing with 401.
- **orjson is gone.** Four advisories (`PYSEC-2026-4403` to `4406`; still allowlisted for the e2e test tool that pulls it in) cover `dumps` and `loads`, which the API used, and no fixed release exists. JSON responses of hand-built wire dicts and the timing middleware now use `pydantic_core.to_json` and `from_json`. A UTC time in such a dict is written with `Z` instead of `+00:00`; `NaN` is still `null`.

### Removed

- **Breaking: The `/v1` twins of the core API are gone; the API has one prefix.** Every core route answers at its unversioned path only (`/v1/detect` is `/detect`, `/v1/faces/recognize` is `/faces/recognize`, and so on for `/analyze`, `/embed`, `/ocr`, `/search`, `/query`, `/persons`, `/clusters`, `/ingest/directory` and `/models`: 47 paths); a call to a `/v1` path answers 404. `GET /` no longer carries `api_versions` or "(or /v1/...)" in `endpoints`. The Rust front's `POST /v1/ingest` and `/v1/ingest/batch` go in the same release. Upgrade note: change `/v1/<path>` to `/<path>` in your scripts.
- **Breaking: `GET /health` and the core `/clusters` routes are gone.** `GET /health` was an alias of `GET /ready` (same body, same 503 rules): call `/ready` (scripts, dashboards, the CLI and the installer already do; the Prometheus dashboards leave `/ready` out of the API rate panels where they left out `/health`). `GET /health/pe_text` stays. `GET /clusters/stats/{index}`, `GET /clusters/balance/{index}` and `GET /clusters/{index}/{cluster_id}` served the FAISS-era wire (`faiss`, `is_trained`, `empty_clusters` always 0) over the core library's serving run; read the same clusters through `GET /curation/projects/core/clusters` and `GET /curation/projects/core/clusters/{cluster_uid}`. A call to a removed path answers 404, and `GET /` no longer lists `clusters` among its endpoints.
- **Breaking: Five routes and one parameter nothing calls are gone.** `GET /connection_pool_info` (a Triton pool diagnostic); `DELETE /curation/projects/{project}/crops/{crop_id}/label` (the legacy undo: call `POST .../crops/{crop_id}/label/undo`, which answers 409 when there is nothing to undo, where the old route cleared the class); `PUT .../crops/batch_regions` (write boxes per crop with `PUT .../crops/{crop_id}/regions`, or states with `POST .../regions/batch_status` and `.../regions/batch_box_state`); `POST .../cluster/umap/rebuild` (the UMAP reducer refit nothing read; the next step a finished combine or import serves is `POST .../clusters/runs`, and the optional GPU clustering overlay's `cuml` code went with it); `POST .../ingest/objects/presign` (a read URL for a source-bucket object); and the `max_workers` query parameter of `POST /ocr/batch`.
- **Breaking: the embedding-space evaluation route and the promote request body are gone.** `GET /curation/projects/{project}/embedding/spaces/{space_key}/evaluations` and its models (`EmbeddingEvaluationView`, `EmbeddingEvaluationListResponse`) are removed, and a space promote takes no body: nothing ever wrote an evaluation, so the gate refused every promote unless `force` was sent. `force` and the 409 `embedding_evaluation_missing` are gone with it; Cropwright's Evaluation button and "Promote without an evaluation" are removed.
- NVIDIA Triton, its model repository of `.plan` files and their builds, the Triton model-server path in the API and the benchmark
  scripts that read Triton's metrics.
- The promote request's `fp16` field (precision is the engine's setting).
- The Python segmenter: `docker/segmenter/{main.py,sam3_backend.py,requirements.txt}`, the `builder-segmenter` and `segmenter` stages of the root `Dockerfile`, the unused `POST /segment/batch` route, and the `segmenter-wire-cases-drift` hook with its generator (`contracts/json/segmenter_wire_cases.json` stays, frozen and guarded by the Rust tests).
- **Unused schema is dropped by revisions `0098_drop_unused_schema` and `0099_drop_unbuilt_research`.** The table `upgrade_runs`, ten columns nothing read (engine build and parity columns of `model_engines`, `gpu_devices.cuda_index`, `cluster_partitions.peak_vram_mb`, `near_dup_runs.summaries_named_at`, `claims.subject_key_hint`) and the research tables and columns no feature was built on (`cluster_calibrations`, `cluster_backend_validations`, `embedding_evaluation_runs`, cluster naming and anchoring columns, loop preset columns, `cluster_memberships.state`). The upgrade applies them with no step; a restore point taken before the upgrade still restores.
- **Dead code the new gates found.** Thirteen `pub` engine items nothing used (`has_fp16`, `check_clip_built`, `linear_plans`, `stream_priority_range`, the fake device's `refuse_allocations` and the fake probe's `set_free`, `buffers_mut`, `Refusal::missing_images`, `JOBS_CHANNEL`, the job context's `slice_due` and its `started` field, `default_owner`, `source_objects::allowlist`, `run_image_from_device`), seven frontend helpers only their own specs called (`hasAcceptedBox`, `dominantShareTitle`, `conditionAt`, `orderOf`, `rejectKeyGlyph`, `endpointForTab`, `putBatchRegions` and the unused locals and parameters `tsc` reports), seventeen stale `vulture_whitelist.py` lines, the Triton-era label files under `pytorch_models/`, `scripts/create_ocr_test_images.py`, `scripts/validation/scrfd_pipeline_check.py` with its two helpers (it needed Triton), and the finished batch record `cc10_vlm_batch_evidence.md`.

### Fixed

#### Install, upgrade and sign-in

- **An upgrade or a re-run with `--gpu-plan` keeps the installed GPU profile** instead of picking one from the card again; `--profile` still changes it.
- An upgrade that stopped part way (a model engine build killed for memory, say) could not be resumed: the re-run took its pre-upgrade dump with the new images against the old schema and refused. The installer now records the upgrade in `.install/state.json` once its backup is whole, a re-run resumes from that backup without a second dump, and the record is dropped when the new release has migrated the database and passed its health check. A backup is also published whole or not at all.
- **The engines step of an upgrade no longer stops at a detector from 0.7.0.** `op-frame-engine engines needed --all` read every installed version's `model.json`, and a 0.7.0 upload or promotion holds only its old `model.plan` until the upgrade converts it, so the list failed and the engines group with it under a TensorRT executor. Such a version now counts as not installed, and its engines are built once it is converted.
- **A home install puts the media workers on the API card again.** Since the starter `.env` holds the GPU ids, the installer took the card it had just planned for `MEDIA_GPU_ID` for a value you had set and kept it, so the home layout left the media workers on another card than the API (`MEDIA_GPU_ID` did not follow `API_GPU_ID`). The installer now replaces a value it wrote itself in the same run and still keeps one you set.
- **`./openprocessor start` ends an upgrade that was run with `--no-start`.** Once the services are up and the API answers ready, it clears the upgrade record (`upgrade_from_version`, `upgrade_from_image_tag`, `upgrade_backup`) from `.install/state.json`, as the installer's own run does; the backup stays in `backups/`. Before, the record stayed for ever.
- **Sign-in from `https://localhost:<port>` is accepted on an install with TLS at the Cropwright edge.** The origin rule allowed the loopback names (`localhost`, `127.0.0.1`, `[::1]`) on the product's ports over `http` only, so the address `./openprocessor network status` prints for this computer answered 403 `csrf_origin_mismatch`. The rule, in the Python API and the Rust front alike, now allows `http` and `https` on those names; any other port, and any private-network address other than `OP_PUBLIC_URL`, is still refused.
- **`/ready` names a stopped database to a caller that sends a key.** The probes looked up the key first, so with PostgreSQL down a monitor or script that sent its key got an error of the key lookup instead of the readiness body. `/live`, `/ready` and `/metrics` now look at no credential.
- **A 12 GB card with 336 px crops gets the curation tier.** With `PE_CROP_SIZE=336` an idle 12 GB card was offered the core tier only.

#### Models and card memory

- **A model load that does not fit the card is refused with the figures, never failed by the driver.** On the 12 GB card of the release round, loading `pe_crop_encoder` after the other models failed inside the CUDA driver (`CUDA_ERROR_OUT_OF_MEMORY`) while the engine's memory ledger still showed 1.6 GB of room: the ledger counted only leases, and memory no lease named (the CUDA context, library pools, the nvJPEG and colour buffers, and the execution contexts and graphs a TensorRT load makes beside its leases, 72 MiB for the detector and 138 MiB for the PE crop encoder on an A6000) had grown past the 1 GiB reserve. Now every lease is also checked against what the card reports free, keeping the arena leases of the load in progress (granted before their memory is allocated) and `OP_FRAME_ENGINE_VRAM_RESERVE_MIB` free beside it; what a load holds beyond its leases is measured on the card and put on the ledger until the model unloads; and memory an unloaded model left in the allocator's pool is given back to the driver before the card is read. A load that does not fit is refused as `RESOURCE_EXHAUSTED` naming what was asked, what is free and what must stay free.
- **A new text-line width on TensorRT costs one call's work, and its card memory is leased.** The OCR range engines made every batch size of a new recognizer width on its first call, sixteen execution contexts and graphs: 3 to 5.5 s and 58 to 94 MiB per width on an A6000, up to 2.2 GB for the 32 widths held, none of it declared to the memory governor. Under load the line reader's first calls ran past the call deadline, and on a 12 GB card the engine grew until the next model could not load. A new width or detector size is now made at the batch the call asks for alone, with a context given back by the least recently used one (creating a context is the slow step), and the cap of 32 widths and 64 detector sizes counts these width-and-batch keys. On the same card a new width's first call takes 150 to 280 ms while the engine still creates contexts and 8 to 30 ms after, and 80 new keys took 60 MiB. The engine's lease declares every context its caps allow, so the governor refuses a load before the card fills.
- **Text is read in every photo, region and line again on a default install.** The OCR detector and recognizer TensorRT engines were built for a fixed list of input sizes (15 detector sizes, one recognizer width), so text in a region cut, in a photo of an uncommon size or in a line wider than the list was refused (`model_error`). Each network is now one FP32 engine with one range of sizes (detector sides 32 to 1920, recognizer widths 16 to 2048), served on TensorRT under `auto`. An install whose OCR engines are missing or fixed-size runs OCR on the native executor until the install or `./openprocessor models engines` builds them.
- **Engine and models.** A detector or oriented-box model whose FP16 activations overflow no longer faults the GPU; the image fails with `fp16_non_finite`. `./openprocessor models install --only <group>` builds that group's engines after its weights, and the install builds and checks the engines of every installed model, so a model is served at once and switching encoder family is not refused. Models with a class tower of another width, and a detector head below the detection floor, convert and compare correctly. The engine waits longer after each failed start and says why in `/ready`, and TensorRT no longer logs a second-logger warning per model. A model that another caller is loading is waited for, not reported as failed.

#### Product

- **A large library edit is no longer lost in the queue, and History can undo it.** Bulk photo acts run on the queue a person waits on and, like the nightly library jobs, may wait a day for a worker. An act whose job or request died reads `interrupted` in the operations list and can be undone; one still being written reads "In progress". Once an undo begins, the writer it interrupted writes nothing more.
- **A region export can be trained and promoted.** A single-class export with boxes from the region stage wrote an empty `export_id_map` (or, with a parent-class filter, mapped the parent class to the one dataset class), so the trainer failed the run with `ClassRemapWriteError` before training. The map now names the project class called like the region class (`region_class_name`), the trainer names the model's class from the export's own names, and promote labels it by that name. An export whose classes do not resolve to project classes by name (a region class no project class is named after, or an older export) is refused by `POST /train/start` and `/train/start_campaign` with `422 export_class_map_missing`, `force` or not, and the preflight shows the row `export_class_map`.
- **Add a detector works in a browser.** The page called the core `/models` routes (upload, export status and list, served models, load, unload, delete) at the app address, where the web server answered `not_served_here`. The server now passes exactly those paths to the API, with the 500 MB upload cap; every other `/models` path and the other core routes (`/detect`, `/embed`, ...) are still served only on the API port.
- **The timeline stays live during a long import.** New photos appear while a long import or phone backup runs, and a failed background refresh no longer removes photos already on screen.
- **A video page follows its analysis.** The progress updates, people, plates and moments appear when the analysis ends, and a video preparation that stalls offers Retry instead of spinning.
- **A shared album counts a multi-photo upload and can stop it,** and the length of a shared video is no longer hidden by the contributor's name.
- **A memory video or zip you started is shown again** when you reopen its dialog in the same browser tab, and a failed video says why.
- **Make video is off where slideshow videos are not installed,** with the reason; the render route answers 409 `feature_off` instead of queueing a job that no worker runs. Music uploaded there is stored without queueing an analysis, and is analyzed once slideshow videos are on; an analysis that never ran is queued again.
- **Daily and weekly housekeeping runs on a host that restarts every day.** A restart started the long intervals again and a missed time was not caught up; these checks now run every hour and do their work once per day or week. The drift check runs one project at a time, and a failed weekly duplicate build is tried again the next day.
- **Sending library photos to a project keeps what a person set on them:** the corrected time, place, title and caption, with the place under the project's location policy (combining projects carries them too, and a later re-read of the file keeps them). A photo trashed or hidden after the send was asked for is left out, the result counts the photos that could not be copied, copied objects reach the region stage, and an erasure also removes the copies a stopped send left behind.
- **A restored backup keeps access ended and hidden things hidden.** A restore, and its undo, never show more in a share than just before it: hidden, archived, trashed and locked photos, positions, keep-out rules, removals from shared albums, deleted comments and the location and privacy choices carry over, and revoked links, removed grants, ended shares, old keys and old passwords do not come back. A photo erased since the restore point comes back trashed and hidden, and the result counts those photos and names the originals it could not put back. A restore of a point from before the upgrade keeps the imported settings, and a restore whose preparation died no longer leaves the install read-only.
- **A failed backup never becomes a restore point, and pruning keeps every good one.** The keep rules apply to whole runs, so a failed run no longer takes a good run's place and erased originals no longer stay in the backup; a run whose worker died is kept as partial, a failed run is tried again at the next check, a clock step during a run does not lose it, no run starts while a restore is in progress, and undoing a restore works while the backup place is away. A failed run made by 0.7.0 carries no mark and can still be listed.
- **A tightened location policy covers every stored and served position.** Photos, videos, tracks, events, memories, search hits, new prints, vehicle sightings and phone facts keep or show no more than the policy allows, also while the purge is still running, and an exclusion rule never hides fewer photos than before. A share zip or library zip that holds more than the policy now allows answers 410 and is removed. A change of the policy waits for the writes under way instead of answering 503. Saved slideshows, the titles of a rendered video and saved print layouts are left as made.
- **An upload says what it did not send and why.** A batch that fails no longer ends the run as complete: it ends with the count of unsent files, the reason and Retry. Skipped file types are counted, and the progress bar follows the bytes sent.
- **Screens that start a job follow it to its end.** Jobs, Health, Statistics, people, rules, exclusions, settings and sharing show the job's state and why it failed and read their lists again, and a refused setting is shown beside its control.
- **Grouping faces again keeps the people you acted on:** hidden, pinned and edited people, never-share marks, decided links and birthday links, and people that a saved album or search, an automation rule or a print document names.
- **A smart album whose landmark is no longer in the loaded places is listed as broken,** with the reason, instead of failing the whole list.
- **A common word no longer hides videos from search.**
- **Freezing a test set says how many photos will move before you confirm.** A photo with one held-out object is exported to the test set with all its objects, and each class holds out at least 5, so a 10 percent sample can move many photos. `GET /curation/projects/{project}/test_holdout/freeze/preview` serves the counts.
- **A memory from your words is no longer made from one scene.** The minimum of 6 photos is counted after look-alikes and bursts are left out; with fewer, the job says how many matched.
- **Importing a dataset into a new project maps all its classes with one press** (Use all suggestions), instead of one press per class.
- **Phone backup.** A phone can leave an archived or read-only library and keeps its sign-in key, and signing out ends the key. A photo the phone still holds is not offered for deletion, and a server that asks the phone to wait is not taken for a lost connection. On Android one backup runs at a time and leaving or signing out stops it, a scan no longer misses photos, a server error mid-transfer keeps the upload, and unused upload copies are removed. The iPhone app now shows the setup sentence for a server that is not set up yet.
- **An erasure that stops part way is finished or says it failed.** The daily trash check removes the files left on disk, and a person whose forget failed can be forgotten, renamed or merged again. A photo added again since keeps its files.
- **The "stop these emails" link in a notification email opens a page that unsubscribes you.** It opened the API's raw JSON, so a person who clicked it was not unsubscribed (only the one-click button of a mail client worked). The link now opens Cropwright's `/unsubscribe/<token>` page, which says what will be switched off and does it on one button. The one-click header keeps the API address.
- **The phone viewers draw the faces and plates you hid.** The detail the phone reads already named the blur and cover boxes (`redact`, `redact_pending`), but neither app drew them, so a face or plate hidden in the library showed on the phone. The viewer of both apps now draws the served boxes over the picture (blur or opaque fill), shows a placeholder while the boxes are unread or pending, plays no clip and runs no Live Text for a covered photo. The grids and the album covers draw them over their thumbnails too: the cells on screen ask `POST /library/phone/photos/redaction` for them (up to 200 photos), because the sync feed carries no boxes and a stored box would go stale when a privacy setting or an analysis changes.
- **An administrator sees the jobs of no project on the global event stream again.** Since a person's global stream carries only their own projects, the `job.state` and `job.progress` events of the deployment-level jobs (the ones `GET /jobs` lists) reached nobody. `GET /curation/events` now sends them to an administrator.
- **Video.** A video decode race on the NVDEC map stream is fixed and the still encoders are capped and shared; the colour conversion matches its host reference bit for bit. The engine's list of video detectors no longer fills up for good, and a detector uploaded again is read again. A re-analysis keeps the detector's own classes, refuses malformed stored class names, deletes the still boxes of the frames it keeps, runs a loss the person confirmed, starts clean when asked while a job is paused and reads one page at a time for a backfill; `label_objects` with the stills stated off is refused. A wrong video engine setting no longer stops the start, and an off video analysis says nothing about engines. The still phase of a send to a project names every stored still, checks its lease, resumes after a restart and honours `include_items`; a kept still is fetched from a bucket store. A video tile with no poster yet asks for no picture and shows the server's words.
- **Ingest, search and the library.** A photo ingested with detection off is stored. `POST /ingest/path_lookup` finds a photo read in place from a source folder. A stored ingest profile that does not read is listed as invalid with the reason, not answered with a 500. A failed text read says why and offers Try again. The open-vocabulary sweep and drain find the photos ingest marked pending. A photo stored without a pose run while the stage is on waits for one. A plate is found by its look-alike key through an index (revisions `0092` and `0093`), and the alert and re-analysis reads probe by key. The Vehicles list loads and counts a vehicle known only from a typed plate.
- **Tools and clients.** Project stats say unknown for bytes they cannot read, an unreadable worker heartbeat counts as busy, and the two vocabulary routes answer 503 `config_store_unavailable` instead of an old state. The trainer fails early when it cannot write `class_remap.json`. The Takeout importer lists the video types the server accepts, and `eval_regions_vs_gt.py` reads datasets through the importer. The Android core builds in release again, and the iOS screen walk no longer fails on a cold simulator. The Rust workspace pins serde 1.0.230 (1.0.229 was yanked). The wheel example reads the served model name from the promote job. The label-lock mark has an accessible name, and a closed event stream is no longer logged as an error.

### Security

- The frontend lock file moves `cross-spawn` from 7.0.6 to 7.1.2 (three advisories, one critical: argument and command injection when a Windows batch file is spawned), found by the new `npm audit` gate. It is a dev-only dependency of the build tools.
- An uploaded `.pt` is read with PyTorch's restricted loader (`weights_only`, plus a short allow-list of classes for original YOLOv5);
  nothing else in the file runs, and the upload is refused when it needs more.

## [0.7.0] - 2026-12-08

### Highlights

0.7.0 turns OpenProcessor from a dataset-curation backend into a photo library and a curation workspace on one engine. The record
moves from OpenSearch to PostgreSQL 18 (pgvector and VectorChord), jobs run on Celery and Valkey, every photo is decoded once on the
GPU by a native Rust frame engine, and a Rust front answers on port 4603 and forwards the rest to the Python API. Cropwright, the web
app, gains the library: a timeline, albums, a map, people, memories, search, video, print products, sharing, accounts and backup.
Eleven images are published, each audited against the committed tree before it is pushed.

### Upgrade notes / behaviour changes

Read these before moving from 0.6.x.

- **0.6.x cannot be upgraded in place.** The installer refuses an install recorded as 0.6.x or older ("this version cannot upgrade in
  place; export your datasets and import them"), before it changes anything. Export your labelled datasets from 0.6.0 and import them
  into a new 0.7.0 install, or stay on 0.6.0. Photos in the old core indexes are not carried over: send them again.
- **Sign-in is required on every route** except the probes, the docs assets and the sign-in routes. The first person to open
  Cropwright sets up the owner account from a one-time link (`./openprocessor user setup-link`); scripts use API keys
  (`Authorization: Bearer op_...`). The shared basic-auth login in front of Cropwright is gone. The API is still not meant for the
  open internet (`SECURITY.md`).
- **An NVIDIA GPU and the NVIDIA container runtime are required.** `--control-plane-only` and `OP_CONTROL_PLANE_ONLY` are removed:
  every service needs its dependencies, and the API refuses to start without Triton.
- **OpenSearch is gone.** Projects, items, classes, vectors, recognised text, configs, jobs and events are PostgreSQL rows
  (schema migrations `0001` through `0069`, applied at start). The `op_*` indexes, the OpenSearch dashboards,
  `./openprocessor curation migrate-registry` and the file job protocols are removed.
- **The image set changed.** Published as `davidamacey/<name>:0.7.0`: `openprocessor`, `openprocessor-server` (the Rust front),
  `openprocessor-frame-engine`, `openprocessor-triton`, `openprocessor-ml`, `openprocessor-export`, `openprocessor-segmenter`,
  `openprocessor-trainer`, `openprocessor-library-render`, `openprocessor-postgres` and `cropwright`. The `media` and `evaluator`
  images no longer exist (folded into the main and `ml` images).
- **Rebuild the model engines** (`./openprocessor models repair`); Triton is 26.11.
- **Retired variables are refused at start.** The list is in `env.template` and `contracts/json/retired_env.json`; `./openprocessor`
  and the installer exit 2 and name each one. Among them: `OP_LOAD_PROFILE`, `OP_DB_BACKUP_INTERVAL_H`,
  `OP_SEARCH_IMAGE_MAX_PIXELS`, `OP_INGEST_GPU_DECODE`, `OP_INGEST_INFLIGHT_MB`, `OP_CROP_CACHE_DIR` and `OP_CROP_CACHE_MAX_BYTES`.
- **New tiers and footprints.** The installer adds the `render` and `video` tiers (eight tiers in all) and
  `--footprint tiny|small|standard`, which sizes the stack for a laptop, a home server or a workstation.
- **The library encoder is a choice:** `--encoder pe|mobileclip|both` (PE-Core by default, Apache-2.0; MobileCLIP2-S2 is under
  Apple's research licence and is fetched only when you pick it). Changing it later re-embeds the library.
- **Removed routes:** the Python `/ingest` routes and the `directory_ingest` job, `POST /clusters/train|assign|rebalance`,
  `GET /clusters/albums`, the region-cluster refine routes, `/vlm/verify_region_batch`, `/vlm/region_visible_batch`,
  `classes/sync_to_opensearch`, and `pool` and `assign` on the cluster profile body. `GET /clusters/stats/{index}` serves `clusters`
  and `total_clusters` in place of the OpenSearch-named fields.

### Added

- **Release tooling.** `scripts/release/preflight.sh` (also `make release-preflight`) runs release checklist step 1 in one go, and
  `scripts/release/post_release_verify.sh --version vX.Y.Z` checks a published release: assets, installer, digests against
  `images.lock`, and every image at the version and `latest`.
- **Photo library in Cropwright.** A timeline with a zoom, albums and smart albums (rules, holidays, calendar entries), events and
  trips, stacks of near-copies, marks, picks, archive and trash, a map with places and landmarks, people and pets, search by meaning
  in English, Spanish, French, German, Portuguese and Chinese, "What is this?" on a photo, an image editor, a table view, a command
  palette and a 430 px layout that works on a phone.
- **Memories and calendar.** Standout memories with evidence-backed titles (an ordinary day is no memory), a saved memory stays as
  saved, birthdays and holidays picked by country, and a Google, CalDAV or `.ics` calendar.
- **Video as a library item.** Posters, storyboards, playback (HLS when the browser needs it), captions from the file or a
  `.srt`/`.vtt`, GoPro and phone video metadata, Live Photos and motion photos, and the video engine (C++ on DeepStream, the opt-in
  `video` tier, built on your machine after you accept NVIDIA's licence): faces, people and tracks, and a word spoken or shown in a
  video finds it.
- **Print products.** Photo books, calendars, prints, collages and contact sheets exported as PDF by `op-print`, with colour
  profiles and a 300 ppi density.
- **Accounts.** Passwords (Argon2id), passkeys, single sign-on through the household's identity provider, API keys with scopes,
  sessions, administrators and roles, a locked folder behind a PIN, an audit log, and account deletion with seven days to change
  your mind.
- **Sharing.** Share an album or chosen photos with people or groups (viewer or contributor, comments and likes), share the whole
  library with a partner, public links with a password and an expiry, and zip downloads that can strip or coarsen location.
- **Backup and restore.** `./openprocessor backup ...` (restic) to a local folder, a NAS or S3, with schedules and retention,
  restore points, a recovery sheet, a restore with a journal that survives a crash, a count check after every restore and a
  maintenance mode while it runs; `./openprocessor db backup|restore|verify` for the database.
- **Installer and CLI.** `--storage local|bucket|local-s3` with direct-to-bucket upload, `--source-root` and `--extra-source-root`,
  `--data-dir`, `--backup-dir`, `--tls-cert` and `--tls-key`, `./openprocessor network lan|local`, `--transcribe-url` for
  OpenTranscribe, `./openprocessor quarantine on|off|status`, `./openprocessor user list|disable|enable|setup-link|reset-link`, and a
  home layout of about ten containers for the `tiny` and `small` footprints. A Helm chart and a cloud-init file set up a cloud GPU box.
- **Plate text.** Text on an object, such as a registration plate, is read by default and kept as ordinary data of your photos:
  shown and corrected in the photo's info panel, searched (with two wrong characters allowed), shared on request and listed as
  vehicles. A library can switch it off, which removes the stored readings.
- **Native frame engine** (`native/`, Rust). Every photo is decoded once on the GPU (nvJPEG, libheif and Rust decoders for the
  other formats); detection, faces, OCR and embeddings run from that one frame, with a plan per request and crops cut from the kept
  frame.
- **Curation workspace.** Label operations with undo, near-duplicate levels, embedding spaces, versioned cluster partitions, accept
  machine labels, training cohorts and selective VLM and segmenter assist, as in 0.6.0 with a reworked Workspace, Review and Train.
- **Phone, server side.** Devices, connect by approval or by scanning a code, backup answers and resumable upload through tusd. The
  iPhone and Android apps are in development and are not part of this release.
- **Release tooling.** `./openprocessor` and the installer verify image digests from `images.lock`; the release script audits every
  built image against the committed tree, checks each image's size and refuses an FFmpeg that links `libfdk-aac`.

### Changed

- **Triton preloads only the encoder family that serves.** `OP_TRITON_PRELOAD`'s default held both embedding families and the PE crop encoder, so an install with MobileCLIP built beside PE kept the idle family's engines on the card for nothing (finding F2 of `docs/design/rust_gpu_crates_plan.md`). The CLI, the installer and the Makefile now leave out of the default the models of the family `OP_CORE_ENCODER` does not name (the MobileCLIP image and text models with the default `pe`; the PE models with `mobileclip` unless the curation tier needs them), as they already did for the face models with faces off. The other family loads through Triton's model control API when a call needs it, on every footprint and whatever `OP_TRITON_ON_DEMAND` says: choosing it for a library, or a call of a library already on it, loads it first (a few seconds once; a load that fails fails the call with Triton's error, an engine that was never built is still refused). `/ready` accepts such a model while Triton holds it unloaded and still waits for one that is loading; a model that is missing or failed to load keeps it red. A job that calls the engine now always has the Triton pool a load needs (`triton_pool_for_job`, was `triton_pool_if_on_demand`). A list you set in `.env` or the shell still wins as written. To see it: `nvidia-smi --query-compute-apps=pid,used_memory --format=csv` before and after `./openprocessor restart triton-server`.
- **A single photo no longer waits 40 to 65 ms in Triton's batching queues.** The detectors (`yolov11_small_trt_end2end`, `yolo26_small_trt`, `identity_text_detector`, and the config a promoted detector is written with) waited up to 25 ms for a batch, MobileCLIP image 25 ms, PE image and crop and ArcFace 15 ms, and the second round of a photo waited behind the first. The delays are now 5 ms for the detectors and ArcFace and 2 ms for the three image encoders; the preferred sizes are unchanged, so a bulk ingest, which keeps 32 to 128 requests in flight, fills its batches as before (finding F5 of `docs/design/rust_gpu_crates_plan.md`; the sweeps in `docs/PERFORMANCE.md` lost nothing at 2 ms for the encoder and 5 ms for the detector). An upgrade refreshes an unedited installed `config.pbtxt`; a config you edited is kept and the shipped one is saved beside it as `config.pbtxt.dist`.
- **The plate detector and reader, the PaddleOCR pair and the MobileCLIP text tower run one Triton instance.** Each instance of a TensorRT plan holds its own activation memory for the profile's largest batch, and a second instance gave no throughput in the measured sweeps, so these five models shipped `count: 2` for nothing (finding F1 of `docs/design/rust_gpu_crates_plan.md`). Their `config.pbtxt` and the exporters now say one; the installer's profile pass (`triton_instance_cap` in `scripts/lib/config.sh`, which now also visits the plate pair) keeps them at one on every GPU profile, so an upgrade that carries an installed count of two brings it down on its next run. The two detectors keep two instances. The larger saving, a smaller `max_batch_size` for ArcFace, SCRFD and MobileCLIP image (128 and 64 to 32), needs the TensorRT engine profiles rebuilt and is left to the native runtime.
- **The plate reader is in the default install.** The model group `identity_text` (Triton model `identity_text_reader`, fast-plate-ocr's line reader) is built by every install that has the core tier and is preloaded by Triton (`OP_TRITON_PRELOAD` default), so a plate is read by both readers and a reading they agree on is `confident`. Like OCR and the plate detector it never holds `/health` red: without it PP-OCR reads alone. Owner decision of 5 December 2026; ATTRIBUTION.md records that the weights' licence and training data are not stated by their publisher.
- **A video's poster is never a frame next to a scene cut.** A cut lies between two sampled stills (a new segment starts at the second), and the two stills on either side of it can show a dissolve, a fade or half of a flash. The poster is now the best usable still of the first third that is neither of them; when every candidate is next to a cut the poster is the best still anywhere, as before. The stored `poster_t_s` is still the second of the frame the poster is cut from. Videos analysed before this keep their poster until they are analysed again (the analysis version is unchanged: a poster alone does not justify opening every video again).
- **The blur limit starts at 60 (was 30) now that sharpness is measured at 1024 px.** The default `blur_max` of the culling profile (and the limit of the `low` quality filter and of the memories score) is fitted on the new scale to flag the share of real photos the old limit flagged (1.5 % of a 4,289-photo phone library, 0.9 % of 1,500 public photos); the memories span (`SHARP_SPAN` 4, full marks at 240) and the print neutral (0.5, a sharpness of 120) keep their values and their quantiles. A saved profile keeps its own number. Photos stored at the old scale are re-analysed to carry the new one. Evidence: `docs/research/sharpness_thresholds.md`.
- **The `media` image is folded into the main image.** The root `Dockerfile` has no `media` target; `openprocessor` (the `api` target) carries the pinned jellyfin-ffmpeg, its GPL licence text and the CUDA kernel cache folder, and `media-remux-worker` and `media-transcode-worker` run it (`OP_API_IMAGE`). `openprocessor-media`, `OP_MEDIA_IMAGE` and the `media` images.lock key are gone. The main image's licence label reads `AGPL-3.0-or-later AND GPL-3.0-or-later`, as the media image's did. Its size bar rises by the ffmpeg layers (109,992,960 bytes, measured on the w34d build): 3,109,992,960.
- **The api and render images take ffmpeg from a pinned image built without libfdk-aac.** The Fraunhofer AAC library is incompatible with the GPL, and the jellyfin-ffmpeg 8.1.3-2 release binary links it. The root `Dockerfile` now reads the build argument `FFMPEG_BASE_IMAGE` (default `davidamacey/ffmpeg-base:8.1.3-2-nofdk`, a from-scratch image holding `ffmpeg` and the GPL-3.0 text, built from jellyfin's own builder with its fdk-aac step removed, so `tonemap_cuda` and `transpose_cuda` stay); the encoder for AAC is ffmpeg's native `aac`. `scripts/release/build_and_publish.sh` passes `FFMPEG_BASE_IMAGE` when it is set. `tests/docker/test_render_image_licence.py` checks the built image.
- **Every language in the tree is formatted and linted by a hook, and the Rust is held to clippy's pedantic group.** New hooks: `shfmt` (every shell script was reformatted once), `yamllint`, `actionlint`, `taplo`, `markdownlint-cli2` (and the findings fixed), `gofmt` through golangci-lint, `cargo shear` (unused dependencies and unlinked sources; also a step of the CI job `native`) and Periphery for unused Swift code on the Mac build host (`phone/ios/scripts/test.sh --dead-code-only`). `native/rustfmt.toml` writes the Rust style out, `native/Cargo.toml` denies `clippy::pedantic` and names the 15 lints it allows, each with its reason, and every pedantic finding was fixed. The table of formatter, linter and dead-code tool per language is in CONTRIBUTING.md. A script that read the old one-line `case` labels of `./openprocessor` now reads them with spaces around the bars.
- **Text on an object (a registration plate) is read by default and is ordinary data of your photos.** A project with no privacy setting now reads as `raw` instead of `off` (`GET identity_text/policy` answers mode `raw`, revision 0); `OP_IDENTITY_TEXT_MAX_MODE=off` still turns it off everywhere and a setting of `off` still stores nothing new. A library no longer hides or scrubs its own copy text on a plate box, and the text read on a photo's objects joins the photo's word-search document, so the library's word search finds a plate. Owner decision of 6 December 2026, replacing the off-by-default rule of the plate plan.
- **Vector search runs on VectorChord instead of pgvector's HNSW.** Every space's index is a `vchordrq` index (`halfvec_cosine_ops`, residual quantization, spherical centroids, the vectors reranked from the table): at 957,196 PE vectors it built in 206 CPU-s against 1,914 for HNSW and takes 0.204 GB against 2.61 GB at the same recall (docs/research/vector_index_vectorchord.md). Its lists follow the row count (Immich's rule) and a search reads a share of them, `OP_VECTOR_PROBES_PERCENT` (default 12.5). A filter that keeps 20,000 to 200,000 rows is evaluated inside the index scan (`vchordrq.prefilter`) with the probes raised to cover the depth, and falls back to the exact read when the probed lists hold too few; the near-duplicate reads use the same probes. A build makes the new index beside the live one and renames it into place, so search keeps an index throughout. The embedding-backfill beat starts a `relist` run (a new run mode, `Resizing the index`) for a ready space that outgrew its lists. Revision `0054_vchord_indexes` rewrites every space's spec and swaps each HNSW index for a `vchordrq` one built concurrently as `op_vector` (about 206 CPU-s per million vectors; the way down rebuilds HNSW). The capacity estimate of a new space is its table plus the index codes.
- **The database answers its hottest statements by index, and a foreign key is never looked up by a scan.** Migration `0055_query_indexes` (built without blocking writes) adds `ix_item_state_project_key`, `ix_photo_capture_project_key` (it replaces `ix_photo_capture_project_id`), `ix_faces_project_key`, `ix_geo_places_admin1`, the job-gauge, pause-sweep and retention indexes of `jobs`, and an index for each of 62 foreign keys that had none (a deleted job scanned `events`, `near_dup_pending`, `ingest_source_files` and `label_operations` once each). The VLM worker keeps a keyset cursor per project instead of restarting at the first item on every poll (its read was 74 percent of database time on a library of many projects) and sweeps the whole range again every five minutes; the pool count of the cluster refresh and the search coverage count probe the vector key index instead of reading the vector table; place and region suggestions start from the library's own places; the class facet reads its items once instead of once per photo; text lines are inserted many to a statement. `tests/db/test_foreign_key_indexes.py` fails on any foreign key, present or future, without a leading index.
- **A vector key probe under row security reads no vector row.** Migration `0057_vector_key_cover` makes every vector table's primary key `PRIMARY KEY (subject_key) INCLUDE (project_id)` (rebuilt concurrently and swapped in per table; a new space's table is made that way): the row security policy tests `project_id`, so the key alone sent the pool count of the cluster refresh and the search coverage count to the heap, about 2 kB per candidate; they are index-only scans now.
- **An API-key lookup and a library's settings are kept per process under a revision counter, so the idle statement rate drops.** The `api_keys` join and the `project_settings` row were read for nearly every request (3.2M and 3.9M statements in 2.3 days). Counter rows in `deployment_counters` (`accounts` and `project_settings:<project id>`) are bumped in the same transaction as every write that revokes a key, ends or changes a person (state, role), or changes the settings; each process reads them in the one statement the project registry already runs, at most once a second. A revoked key, a disabled person or a changed setting therefore shows in every process within about a second (the writer's own process at once). A key that is not found is never kept, and while the counters cannot be read nothing is served from the cache. `tests/auth/test_accounts_bump_guard.py` fails for a repository function that writes `api_keys`, `users` or `project_settings` without the bump.
- **A week of standout days is several memories, not one: a chain is cut at three days.** Consecutive standout days join into one event memory, so in a library without positions (no trips) every busy stretch was one memory: on the owner library (108 events, May to July) an 8-day chain of days judged 3.5 to 4.5 was one memory of 30 photos from 172 distinct moments, and only 6 event memories were made over three months (July had none served). A chain longer than `standout.run_max_days` (new, default 3; 0 never cuts) calendar days is now cut into even pieces of at most that many days, each a memory when it holds a notable day; the events of one day stay in one piece. Measured read-only on that library with the product's own rules: 6 event memories (May 2, June 3, July 1) become 9 (3 a month). The threshold, the routine-day floor (`minimums.day_moments` 24), the monthly cap (5) and every curation rule are unchanged: lowering the threshold to 0.6 adds no memory, and the single days the 24-moment floor keeps out hold 8 and 9 moments and were judged 2.0 and 3.0 of 5. `GENERATOR_VERSION` is `memories/9`: rebuild with `POST {L}/memories/build`.
- **A change of the memory rules reaches the memories already made.** A suggested memory is rebuilt by every build, but a rebuild the rules no longer allow (fewer than eight moments after look-alikes and bursts are thinned, a twin of an earlier kind, no eligible photo) was not written and the memory kept the picks the old rules made, so a one-photo memory and bursts of 18 pairs stayed served. A memory made under an older version of the rules (`memory_details.generator_version`) whose rebuild is not written is now retired and deleted at the end of the build; one a person saved, edited or rendered is never touched.
- **Face tiles are cut before anyone looks.** The job `library_face_thumbs` writes the 160-pixel crop of every face a person holds and every face the review band asks about, one engine call per photo, after a grouping run, after an assignment that placed faces, and once for a library that had faces before the job existed. A first view of the Faces tab reads stored files instead of waiting for the engine on each. The tiles ask for the url as served (its `c=` content key), which the face thumbnail answer already marks `private, max-age=31536000, immutable`; the first screen of tiles loads eagerly with high priority and a failed load is asked again twice, so a face the engine could not cut at once (the next face after a confirm in the review) shows when it can. The tiles used to append `?size=` to a url that already had `?c=`, so the size was never read; the `size` argument is gone from the face picture.
- **Everything a person reads is US English: "Favorites", "color", "canceled", "labeled", "analyze", "license".** The words the server serves to the screens (display names, status and error sentences, memory titles, sort and nav labels, the shortcut list), the OpenAPI descriptions, the installer and CLI output, the `env.template` comments, the example profiles and packs, and the README and user docs now use US spelling. Wire field names, routes, query parameters, enum and stored values, columns, env vars, config keys and service names keep their spelling (`colour` filter, `photo_colours`, `analyse` job words, `OP_ACCEPT_DEEPSTREAM_LICENCE`, `media-analyse-worker`): they are contracts and data. `scripts/codegen/check_us_spelling.py` and `tests/test_us_spelling.py` fail on a UK spelling in user-visible text; `tests/test_served_words_spelling.py` now keeps "labeled" instead of "labelled".
- **Every keyset-paged list takes `cursor` and answers `next_cursor`.** The prints list and its candidates, the auto-label loop's nodes and members, the label operations list, the share links list and the shared album's activity took `after` and answered `next_after` (or a raw id as the marker). They now take the shared `cursor` query and answer an opaque `next_cursor`; a cursor another list served is `400 cursor_invalid`. `after` and `next_after` are gone.
- **The neighbours answer serves each neighbour's preview url.** `GET {L}/photos/{image_id}/neighbours` adds `before_preview_urls` and `after_preview_urls`, parallel to `before` and `after` and carrying the content cache key, so the viewer can load the next and previous photo before a step.
- **A photo's thumbnail or file url that carries its content key (`?c=`) is cached for a year and marked `immutable`.** `GET /images/{image_id}/thumbnail` and `GET /images/{image_id}/file` answered `Cache-Control: public, max-age=3600` for every url, so a browser fetched every grid thumbnail again each hour. A url with `c` names bytes that never change (an edit gives a new `c`), so it now answers `public, max-age=31536000, immutable`, as the photo preview already does; a url without `c` keeps the one-hour rule.
- **A memory holds distinct moments and standout days only, whatever its kind, and no photo is the pick of two memories.** The choice of photos is the same for an event, a trip, a person, a group, a last time together, the rediscovered photos and a month or year. Two photos of one memory are never within `selection.burst_seconds` (new, 10 s) of each other, and never at or above `selection.lookalike_cosine` (0.80); a photo with no frame vector or no look score yet is judged by the clock or kept and no longer switches the thinning and the weak-photo floor off for the whole memory. A memory with fewer than `minimums.event_moments` (8) distinct moments is not made, now for every kind and not only an event or a trip (`minimums.last_seen` default 4 becomes 8 to match); an event of one ordinary day (nothing but its photo count behind it) needs `minimums.day_moments` (new, 24). A small event on the evening of a standout day no longer splits two standout days in a row. The cover shows people, is a favorite or is a clear picture (look score 0.5 or more), never a hazy frame with nobody in it, and is not the cover of another memory (`select` takes `avoid_covers`). A person, a group, a last time together, a trip, the rediscovered photos and a month or year are chosen from the photos the event, calendar and theme memories (and the aggregates before them) do not hold as picks (`yields_to`, statement H1 `held_by_photos`), and a trip holds only the photos of its days away from home. A person or group title says "year by year" or "over the years" only for picks from three years or more, else it names the year or the two years (new title rows `year` and `span`; the plain group title is "Together, {year}"). `GENERATOR_VERSION` is `memories/5`: rebuild with `POST {L}/memories/build`.
- **Memories are curated: an ordinary day is no memory, a day's pieces are one outing, a memory holds distinct moments and a weak match does not title it.** The events job now joins events of one local day within `SAME_DAY_MERGE_GAP` (4 h) and at one place into one event (segmenter version 2, so every photo is regrouped). An event memory is made only when the event stands out (`memories_profile.standout`: an outing away from home or a trip, a stay of several days, six times the library's usual day, a rare place, or many people; the threshold, weights and factors are fields), consecutive notable days are one memory, and a month keeps at most `surfacing.max_events_per_month` (5). `GET /library/events` takes `notable` (default `true`) and the Events screen has a Notable / Every day switch. A memory is chosen from its distinct moments (`selection.lookalike_cosine` 0.80, no time window), holds `min(24, moments)` photos (one more a day for a stay, at most 30), is not made as an event under `minimums.event_moments` (8) moments, drops the weakest 30 percent of its pool by a zero-shot look score of the frame vector (15 percent for a photo with a face) and ranks with that score (`selection.quality_look`). An event kind names an event, sets its mood and feeds the hosted title only with `theme_evidence` (share 0.6, score at the encoder's phrase floor, margin 0.02), and a meaning threshold is never set under the phrase floor. A month memory is chosen from the photos of the standout events that start in it and the best `selection.period_rest_share` (0.25) of its other photos, behind the same look floor and thinning, not from all its photos; the Events list shows no event or trip of fewer photos than `minimums.event_moments`. `GENERATOR_VERSION` is `memories/3`: rebuild with `POST {L}/memories/build` and, after the events job has regrouped, `POST {L}/events/rebuild` with `full`.

- **`OP_FRAME_ENGINE_MAX_MEGAPIXELS` is the largest frame the engine holds, not a refusal limit.** A photo above it (100 MP by default) is decoded once, reduced, on the host (a JPEG by TurboJPEG scaling) and the original file is kept; host decodes wait for the new host decode budget. The refusal words now say what is too large and what to change: `huge` (past 2^30 pixels or a JPEG side over 65,500), `over_budget` (raise `OP_FRAME_ENGINE_BUDGET_MIB` or `OP_FRAME_ENGINE_HOST_DECODE_MIB`) and `too_large` (the file is above `OP_FRAME_ENGINE_MAX_MESSAGE_MIB`). Stated limits: libheif keeps its own 2^30-pixel limit and refuses as `decoder`; the host memory formulas for HEIF, JXL and JP2 are not yet measured on real files.
- **Copy text finds more of a sign's or menu's lines: OCR now runs the PP-OCRv6 medium detector and recogniser** (`PaddlePaddle/PP-OCRv6_medium_det_onnx` and `_rec_onnx`, pinned by commit and SHA-256, Apache-2.0) in place of the small ones. On 400 public photos it found 0.044 more lines (95% confidence interval +0.032 to +0.057) at 1.31 times the time per photo and about 1.2 GB more GPU memory per detector and recogniser pair. The dictionary is unchanged, and the recognition export now refuses to build if the model repo's `character_dict` ever differs from `ppocrv6_dict.txt`. Rebuild the OCR engines with `openprocessor models repair`.
- **Colours are named by lightness, chroma and hue, and a photo's colours are rows with a strength.** The engine's `colour_counts` is INT64 `[2, 12]` (the eleven colours and an unnamed class, for the whole picture and its centre box) under the `lch3` rule of `docs/design/colour_naming_v2_plan.md`; muted, skin-like and beige pixels count toward no colour, and snow is white. `photo_colours` (migration `0047_colour_strengths`) replaces `photo_signals.colours`, and `photo_signals.colours_read` says the colours were counted under this rule. Colours the old rule stored are not kept: ingest a photo again to give it colours (`GET {L}/colours` counts the photos that have none).
- **The health job writes a finding or a check stamp only for a photo whose content is still the one it read.** The statements are conditional on `content_sha256` (the photo rows are locked in key order, the order a refresh locks them in), so a refresh that commits between the job's read and its write is not undone by a stale finding, and a photo stored without a hash is still stamped.
- **`image_id` is derived from the content at first ingest and stays the photo's id when a folder file is edited in place; the content is `content_sha256`.** The wording is changed where the invariant was stated.
- **One rule for the spans of a video.** An object, a person, a picture or text moment and a caption cue that last less than a sample interval are served as one sample interval (2 seconds, `shown_span` in `src/domain/video_analysis.py`); the stored times stay as measured. A one-frame object track was 0.1 seconds long on the wire and is now 2 seconds; a caption cue with no length is served instead of refused.
- **`PhotoDetail.motion_note` is replaced by `PhotoDetail.motion`**: `{code, note}`, the refusal code of a motion photo's clip (`MotionRefusalCode`) and its sentence, null for every other photo. A client that read `motion_note` reads `motion.note`.
- **A search for a class lists each video at the moment the class is seen.** The class chip or the typed name of a class gives the video tile a `moment` with `why: object` at the best track's best second, and the moments of that video list every track of the class; a class that only a hide rule or a smart album names gives none.
- **A transcript from OpenTranscribe is a caption track written by the one caption store and read by the one caption parser.** Its cues keep their speakers (the WebVTT voice span, `Cue.speaker`), a finished transcript with no speech stays a finished, empty transcript, and a language change writes the new file and removes the old after the commit. OpenTranscribe's own statements, parser and key helper are gone; `tests/library/test_caption_writers.py` fails for a second writer of the caption rows or a second importer of webvtt-py.
- **The shortest password is a setting, `OP_PASSWORD_MIN_LENGTH`, 8 to 64 and 8 by default** (it was fixed at 15); a value outside the range refuses the start, and a public install should raise it to 15. The common-password list is optional: with no `src/domain/common_passwords.txt` there is no blocklist and the API logs that once at start, instead of answering 503 `password_list_unavailable` (that code is gone). The gate kits give the people they make one generic password, `OP_TEST_PASSWORD` or `openprocessor-test`.
- The record store is PostgreSQL 18 with row-level security per project; vectors live in per-space tables with VectorChord indexes.
  PostgreSQL runs from our own image and its memory is sized from the host.
- Jobs run on Celery and Valkey with leases and scheduled ticks; events are PostgreSQL rows streamed over SSE with resumable ids;
  `/ready` probes the database, the queue and free disk. PostgreSQL and Valkey publish no port and need passwords.
- The API is a Rust front on port 4603 in front of the FastAPI app. The API image is slim (no CUDA machine-learning stack), model
  export moved to `openprocessor-export`, and the evaluator is the `ml` image.
- Triton 26.06 to 26.11 and TensorRT 11.1 to 11.5; Python dependencies moved to their latest releases (the pins, and the ones kept
  back, are listed in `requirements.txt`). The Triton image carries only the TensorRT backend.
- One setting, `OP_TRITON_PRELOAD`, says which models Triton loads at start and `/ready` follows it; with `OP_TRITON_ON_DEMAND`
  idle base models give their card memory back.
- Near-duplicates replace the duplicate threshold; search ranks recognised text by PostgreSQL text-search rank; colours are named by
  lightness, chroma and hue.
- `/faces/search` and `/faces/identify` search the library's face space; core ingest is answered by the Rust front on the built-in
  `core` library.
- Copy text reads more of a sign's or menu's lines (PP-OCRv6 medium); the blur limit starts at 60 now that sharpness is measured at
  1024 px.
- Everything a person reads is US English.

### Removed

(See Upgrade notes.) OpenSearch, its indexes and its dashboards; `--control-plane-only`; the Python `/ingest` routes; the file job
protocols and the file event bus; the `curation-cluster-refresh` service; the hourly database dump of the periodic worker (the
schedule is per backup target now); the ONNX Runtime serving fallback of the PE encoders; the shared basic-auth login in front of
Cropwright; the `OP_LOAD_PROFILE` setting and the `docker-compose.ingest-focus.yml` and `docker-compose.faces-off.yml` overlays;
`./openprocessor curation migrate-registry`; the vendored Ultralytics export fork; and the `detector` field of the ingest policy
(it moved to ingest profiles; a stored value is reset when the policy is next read).

### Fixed

- The two-edit plate search reads its key index at any planner cost setting. The key probe of `txt.near_folds` could be planned as a sequential scan of the text copy with the key test as a join filter (2.7 s in a CI run; the index is about three times cheaper at the product's `random_page_cost` of 1.1, within a few percent at the PostgreSQL default of 4, dearer at 8). Each key probe is now planned alone (`OFFSET 0`), and revision `0069_near_folds_fence` installs the body on a database already at `0065_near_folds_key_probe` or later (safe to replay; nothing to undo).
- `/ready` no longer answers 503 "required models not READY" after a Triton restart on an install with both encoders. Triton lists a
  model it has not loaded since it started by name alone, with no state, and the check accepted the idle embedding family only when
  the index said `UNAVAILABLE` / `unloaded`; the family now passes while Triton holds it unloaded either way and loads on its first use.
- The installer no longer refuses a release install with "service image tusproject/tusd ... is not pinned by images.lock". The phone-upload (tusd), valkey and valkey-exporter images were literal or unkeyed in `docker-compose.yml`, so the release script never pinned their digests; they now have keys in `scripts/lib/image_keys.sh` (`TUSD_IMAGE`, `VALKEY_IMAGE`, `VALKEY_EXPORTER_IMAGE`), a test fails when any compose service image lacks a key, and `build_and_publish.sh --third-party-only` adds missing third-party lines to `images.lock` without a rebuild.
- The album total in the album list and the Albums count in the library summary no longer count a deleted album. The count read
  the albums that are active and not merged but not the hidden flag a deletion sets; it now shares the list's own condition.
- A member on the Backup screen sees it named in the library sidebar and in the narrow section select, not a blank select.
- Photos can be added to an album from the timeline: the bulk bar's More menu has "Add to album" (pick an album or make a new one; Undo in the toast).
- "Group new faces" on a library with no people yet now makes people: an incremental request runs the full grouping, and the answer says which job ran.
- An uploaded video keeps the name its owner gave it, not its content hash.
- A new library gets its first statistics and health check by itself instead of showing "Not computed yet".
- The Backup page is for administrators only; a member no longer sees a red error panel.
- The OpenAPI `info.version` comes from the one version source, so it matches `/health`.
- The 0.6.0 API image shipped local, untracked model files; every published image is now built from an archive of the committed
  revision and audited against the committed tree before a push (`scripts/release/audit_image_files.py`).
- GoPro speeds were 3.6 times too high with ExifTool 13.04 or newer.
- A JPEG with a RAW name is a photo, not a refused RAW; photos above 100 MP import.
- A video is as long as its video and audio tracks play, not as its movie header says; a poster is never a mostly black frame or
  a frame next to a scene cut; an AV1 video and an iPhone movie play the original in a browser that can.
- A Live Photo or Android motion photo whose clip a browser cannot open plays in every browser.
- A photo you save over in a watched folder stays the same photo.
- A phone video is kept as a video and backs up by default; an upload that is refused part way reaches the browser as its 413,
  401 or 404, not as a 502.
- A forced project delete cancels the project's running jobs and no longer comes back.
- `./openprocessor restart <service>` applies the current configuration; an upgrade rebuilds an engine whose pinned model changed
  and says so when it cannot.
- A fresh install with `--data-dir` starts, and the segmenter image starts again.
- A sentence search no longer loses photos to a keyword or an object it only guessed, and a word spoken or shown in a video puts the
  video on the first page of a search.

### Security

- The docs site's dependency lock moves to fixed releases of cross-spawn, websocket-driver, ws, http-proxy-middleware and
  dompurify, which clears the fifteen high and critical findings in the release scan.
- Every route asks who is calling; a route nobody classified is closed. CORS allows your own address and the product's loopback
  ports, not the whole LAN, and the front believes a forwarded client address only from Cropwright.
- The image routes serve only images the project ingested. A library no longer answers the workspace routes that read its photos,
  and a combine no longer takes a library as a source, so a trashed or hidden photo cannot be reached around the library's own views.
- Share-route refusals send `Cache-Control: no-store` and carry no server timing, so a cache never keeps "no such link"; a share
  page sends one `Referrer-Policy: no-referrer`.
- Cropwright speaks https when a certificate is mounted and its pages carry a content security policy.
- The PostgreSQL image now upgrades its Debian packages when it is built (krb5, openssl, zstd and zlib fixes the pinned base predates),
  and the release gate scans for fixable HIGH findings as well as CRITICAL ones, the same bar as the CI image scan.
- Model upload and export refuse a model name that is not a slug; a detector `labels_path` must name a file inside the model
  repository; the segmenter image builds SAM 3 from a pinned commit.
- Error responses no longer include the underlying exception text; the cause is logged server-side.
- Examples no longer use a real LAN address; they use the RFC 5737 documentation address.

## [0.6.0] - 2026-10-16

### Highlights

0.6.0 makes ingest much faster and adds a way to point the VLM at exactly the crops you choose. Images are decoded once and (for large photos) on the GPU, detector and embedding inputs travel to Triton as uint8, the embedding engine is FP16, the PE image encoder can spread across several GPUs, and ingest writes to OpenSearch are batched; on the pinned public COCO set one RTX A6000 went from 8.9 to 17.4 images/s through `/ingest/upload` on the FP16 engine alone, with the rest of the gains measured in `docs/PERFORMANCE.md`. The new **assist runs** (`/assist/runs`) send a crop, a selection, a cluster, a sub-cluster or a filter to the VLM, with cluster label proposals you apply explicitly. Bulk ingest runs in the background from a folder, a manifest or S3, with a preview first, and ingest can be detection-only. A project calls no VLM until you activate one. The repository itself was cleaned up (guards, dead code removed, large files split, one typed env module, one docs source of truth).

### Upgrade notes / behaviour changes

Read these before upgrading from 0.5.0.

- **New projects start with the VLM off** (#282). A project calls no VLM until it activates one (`GET .../vlm/endpoints/active` answers `source: "off"`). Projects that exist already are pinned once, at the first start of this version, to what they had (`env` when `OP_VLM_URL` was set, else `off`), so their behaviour does not change.
- **`make` and `model` are no longer hard-coded VLM outputs.** The reply keys, `vlm_item_make` and `vlm_item_model` are gone (old values stay in old documents, unread). Declare such facts as prompt-pack `attributes`; assist runs store them in the item's `assist` object.
- **`POST /vlm/label_cluster/{cluster_id}` and `POST /vlm/verify_regions` are removed.** Use `POST /assist/runs` (a `cluster` target, or `verify` on a `crops` or `boxes` target), or `?cluster_id=` on `auto_label/start`.
- **`curation-evaluator` moved from the `curation` profile to its own `evaluator` profile**, so `--profile curation up -d` no longer reserves a GPU for it. Start it with `./openprocessor curation up curation-evaluator`.
- **`CROPWRIGHT_*` env names are now `OP_CROPWRIGHT_*`** (`_IMAGE`, `_BIND_ADDRESS`, `_PORT`, `_INGEST_MAX_REQUEST_MB`, `_DATASET_UPLOAD_MAX_MB`). A `.env` that still sets an old name is refused at startup (`./openprocessor` and the installer exit 2, the container exits). Rename the keys and run `./openprocessor restart`.
- **Region-profile fields `aspect_min` and `aspect_max` are retired** (and `OP_REGION_DETECTION_ASPECT_MIN` / `_MAX`). A stored profile that carries either is rejected by name, and skipped with a warning when the registry loads; re-save it without them.
- **Rebuild the detector and PE image encoder engines** (`./openprocessor models repair`): both now take uint8 input, and a model whose plan and `config.pbtxt` disagree does not reach READY.
- **GPU decode is on by default** for the `full` profile (`OP_INGEST_GPU_DECODE`; `minimal` and `standard` default off). It adds about 8.5 GB to the Triton card.
- **New projects use the Lucene vector engine** (`ef_construction` 128); existing projects keep their faiss fields (no migration; re-ingest to move one).
- **Tests default `OPENSEARCH_URL` to a refused local address**, so an offline test run never reaches a live OpenSearch; set `OPENSEARCH_URL` for the live suite.
- **Retired region statuses `pending` and `pending_verify`, `regions.by_human` (use `regions.by_human_drew`) and `scripts/curation/region_worker_main.py` are removed.** `scripts/curation/ingest_walker.py` is replaced by `scripts/curation/bulk_ingest.py` (`--folder` instead of the old flags).
- **`TRITON_WORKERS`, `MAX_BATCH_SIZE` and `SHM_SIZE` are gone** from `.env`, `env.template` and the profile JSON (nothing read them); `setup.sh` no longer writes `docker-compose.override.yml`.
- **New environment variables** (all optional, documented in `env.template`): `OP_ASSIST_JOBS_DIR`, `OP_BULK_INGEST_DIR`, `OP_API_LOOPBACK_URL`, `OP_CPU_POOL_THREADS`, `OP_INGEST_INFLIGHT_MB`, `OP_INGEST_GPU_DECODE`, `OP_INGEST_GPU_MIN_MEGAPIXELS`, `OP_INGEST_DISPATCH_S`, `OP_CLUSTER_REFRESH_INTERVAL_S`, `_GROWTH_THRESHOLD`, `_MAX_DEFERRAL_S`, `_RETRY_BACKOFF_S` and `_AUTO_LABEL`, `OP_S3_ALLOWED`, `OP_S3_ENDPOINT_URL`, `OP_S3_REGION`, `OP_S3_PATH_STYLE`, `OP_S3_FETCH_WORKERS`, `OP_S3_LIST_WORKERS`, `OP_S3_INFLIGHT_MB`, `OP_S3_MAX_OBJECT_MB`, `OP_SOURCE_ROOT_HOST`, `OP_VLM_POLL_S`, `OP_VLM_WAIT_S`, plus the renamed `OP_CROPWRIGHT_*` set. `OP_HNSW_EF_CONSTRUCTION` now documents the new default of 128.
- **Compose changes**: the `evaluator` profile above; Triton gets `CUDA_DEVICE_ORDER=PCI_BUS_ID` (so `TRITON_GPU_ID=0,2` means the lowest listed id first), `CUPY_CACHE_DIR` and glibc malloc tuning for the API; Triton runs with `--log-verbose=0`; the API's memory reservation uses the `deploy.resources.reservations` form; an optional git-ignored `docker-compose.local.yml` is loaded after the stock files; the `gateway-wrap` message names `OP_CROPWRIGHT_BIND_ADDRESS`. Image defaults now point at `0.6.0`.

### Added

- Stage timers `file_read` and `gpu_decode` in `op_pipeline_stage_seconds` and the bulk run's `stage_s`, so time spent reading source files and in the GPU decode call no longer lands in `opensearch_write`.
- `OP_OPENSEARCH_DATA` (compose): the OpenSearch data directory as a Docker volume name (default) or a host path; docs-site Operations > Storage and sizing recommends local NVMe with measured numbers and the steps to move.

- `scripts/bench/scale_run.py`, a driver for 100k-image ingest benchmarks (forced stop, resume, 15 s progress polls and 30 s resource samples, `--folder` or `--manifest` source), and `scripts/datasets/fetch_openimages_bench.py`, a seeded, checksum-pinned fetcher for a CC BY 2.0 Open Images v7 train set (pin in `scripts/datasets/manifests/openimages_bench_100000.sha256`). Results are in `docs/PERFORMANCE.md`, "Scale ladder: 10k and 100k".

- `scripts/docs/check_docs_vs_code.py` gains an `envnames` check: a non-`OP_` variable a doc names in a code span, on a line about env or variables, must be read by a compose file, script or code (#287).

- Example prompt pack `examples/prompt_packs/general_objects.json`: the generic item prompts plus three domain-neutral item attributes (`brand`, `colour`, `material`) for COCO-style objects; validated by the pack validation in a test.

- `GET /clusters` cards serve `subcluster_ids` (the sorted sub-cluster ids, at most 200; `n_subclusters` stays the exact count).

- The item wire serves the accuracy audit state (#166): `audit_sample`, `audit_batch_id`, `audit_sampled_at`, `audit_label_name`, `audit_label_source`, `audit_outcome` and `audit_human_name` (null for an item never drawn), so `GET /audit/queue` items can show the machine label they were drawn with.

- Cropwright **Assist…** (cluster page, one crop, one box, Matching items): a dialog to pick what the VLM sees (selected, all, a representative sample), the actions (classify, attributes, verify, segment) and the VLM and prompt pack, with the server's dry run; the cluster and sub-cluster label proposal card with the agreement, an explicit dry-run-first **Apply** and the `scope_changed` refusal; dashed "VLM suggests" attribute chips; and a **Region verification** switch (`region_verify`) on the VLM scope panel. See the guide [Selective VLM and segmenter assist](docs-site/docs/guides/selective-assist.mdx).

- Pack attributes in whole-project VLM runs: `vlm_attributes=true` on `POST /pipeline/auto_label` and `/start` makes the VLM stage use the pack's combined `assist` call and store the item attributes in each item's `assist` slot. The region worker's combined call asks for the pack's item attributes on the items it classifies and writes them to `assist.attributes` too.

- Selectable segmenter verification: the VLM policy takes `region_verify` (`vlm`, the default, or `none`) for the region worker, and an assist run with the `segment` action re-segments chosen crops, a cluster or a filter, with `segment.verify` (`vlm` or `none`) for those items only. The run waits in the new status `waiting_region` and reports `result.segment`. Refusals: `409 region_profile_required`, `no_segmenter_leg`, `region_stage_paused`, `verify_endpoint_mismatch`. With the worker's VLM requested but unreachable, an item is written as `detection_failed` (`vlm_unavailable`).

- Assist runs on boxes: a `boxes` target (chosen `{crop_id, box_id}` pairs) takes `verify` and `attributes`. The `verify` action replaces `POST /vlm/verify_regions` (one verdict per box, only the named boxes, never a human- or import-owned one); box attributes the pack declares with `applies_to: box` are stored under the item's `assist.boxes[]`, apart from the box.

- Cluster and sub-cluster label proposals from an assist run: `result.proposal` (top class, agreement, vote distribution, new-class proposals by name, attribute summary) with an agreement gate (at least 3 answers, `min_agreement`), `scope_now` on every read (membership overlap against the members the run resolved, so a re-refine shows as a changed scope), `GET /assist/runs` for a cluster or sub-cluster, and `POST /assist/runs/{run_id}/apply`: the explicit, dry-run-first action that labels the scope's current members as a human would, skips locked and validated ones and refuses a changed scope (`409 scope_changed`). Assist class suggestions leave the item in its cluster.

- Assist runs, `POST /assist/runs` (dry run by default), `GET /assist/runs/{run_id}` and `POST /assist/runs/{run_id}/cancel`: one request shape sends a crop, a selection, a cluster, a sub-cluster or an item filter to the VLM, whole or as a seeded, size-scaled representative sample stratified by sub-cluster, with `classify` and `attributes` actions. Class answers go through the guarded VLM class writer (a locked, validated or holdout item keeps its class); every answer, a locked item's included, is stored in the item's new `assist` object (shown on the item wire), apart from the labels. One run per project (`409 assist_busy`); `OP_ASSIST_JOBS_DIR`.

- Prompt packs declare `attributes` (up to 16 free-form facts about an item or a box, with an optional closed vocabulary) and carry the `assist` (classify plus item attributes) and `attributes` (attributes alone) prompts. The labeler gains `assist_batch` and `attributes_batch`, and `POST /prompt_packs/test` accepts `call: assist` and `attributes`. Pack validation checks the attribute list and the prompts it needs (`pack_attribute_invalid`, `pack_attribute_duplicate`). The `vehicle_wheel` example pack declares `make`, `model`, `body_style` and a wheel `rim_material`.

- `GET /crops?cluster_subid=` and the item filter's `cluster_subid` select one AHC sub-cluster on the server, so a sub-cluster larger than a page can be listed whole.

- Detection-only ingest (#279): ingest policy `embedding.mode: "none"` stores boxes with no vector
  of any kind (the whole-frame vector included) and `clustering.automatic: false` keeps ingest and
  the embed scope from placing items in clusters, the `curation-cluster-refresh` daemon from
  refreshing the project and the auto-label worker's idle retrain from running. Embed and cluster
  later on demand. Cropwright's ingest-policy page offers both.

- The cluster-refresh daemon reads `OP_CLUSTER_REFRESH_INTERVAL_S`, `_GROWTH_THRESHOLD`,
  `_MAX_DEFERRAL_S`, `_RETRY_BACKOFF_S` and `_AUTO_LABEL` (#292); a command-line flag overrides
  each. No compose override file is needed.

- Pipeline modes guide: a recipe, run on public data, for "ingest without the VLM, cluster, name
  clusters by hand, then run the VLM for one cluster, filter or batch" (`vlm=<name>` per run).

- `./openprocessor` and `make` load an optional, git-ignored `docker-compose.local.yml` after the
  stock compose files: a second read-only source root, a changed `shm_size` or a mounted credentials
  file no longer need hand-built `docker compose` commands (#283).

- `./openprocessor curation up [service...]` and `make curation-up SERVICES="..."` start a subset of the
  curation services; a name that is not a curation service is refused (#285).

- `capture_docs_screenshots.py` requires `--public-projects` (`OP_CROPWRIGHT_PUBLIC_PROJECTS`), refuses
  a `--project` outside it, and refuses the pages that list every project (project list, combine,
  copy-settings, clone-from, model sharing) while the backend holds any project outside it (#284).

- `scripts/docs/check_docs_vs_code.py` checks `./openprocessor` commands and flags, `make` targets,
  `<Screenshot>` file names and `NAME=` lines in fenced blocks against the code; the version test
  scans the frontend docs; `docs.yml` also runs on `docs/**` and type-checks the site; a weekly
  `docs-links.yml` checks external links (#287, #293).

- `scripts/codegen/check_cited_paths.py` (pre-commit): a comment or docstring that cites a `docs/`,
  `scripts/` or similar file cites one that exists. Citations of design notes that left the tree
  in the frontend sit in a shrink-only baseline (#289).

- Bulk-ingest preflight (#278): `POST /curation/projects/{project}/ingest/bulk/preview`,
  `scripts/curation/bulk_ingest.py --preview` and a Preview button on the Cropwright Ingest page report,
  without ingesting anything, a folder's, manifest's, S3 prefix's or registered source's file count, total
  bytes, extension breakdown, a header-sampled megapixel histogram, unreadable directories, symlinks and
  missing manifest entries, and an estimate of the ingest time and the OpenSearch footprint. The estimate
  uses only figures measured in `docs/PERFORMANCE.md`, served (with the section each came from) in
  `GET .../ingest/bulk/config` under `preview`. The walk is capped (200,000 files, 60 seconds) and answers
  `partial: true` with the reason, stops when the client disconnects, and refuses an unreadable root.

- `docs/design/engineering_standards.md`: the portable standards and lessons from the repo cleanup
  (principles, the lint, type and test config that worked, every guard with its baseline format,
  `--tighten` workflow and plant-a-violation proof, an ordered port checklist for a sister repo,
  pitfalls, before/after numbers). `CONTRIBUTING.md` points to it.

- `scripts/bench/cluster_bench.py` (#218): times the production cluster pass at a chosen pool size
  (`--sizes`, `--methods`, `--reps`) on real public COCO embeddings in a throw-away project and
  records method, wall time and counts; a pass that did not cluster the whole pool is refused.
  `docs/PERFORMANCE.md` gains a summary table of the optimization milestone's results, the k-NN
  native-memory formula checked against the stored 100k data (#56) and the go / no-go of the
  write ceiling against 100 images/s (#230).

- Ingest from S3 and S3-compatible stores (#264): `--s3` and `--source-id` on
  `scripts/curation/bulk_ingest.py`, an `s3` or `source_id` start on
  `POST /curation/projects/{project}/ingest/bulk`, and registered ingest sources under
  `/curation/projects/{project}/ingest/sources` with a poll watcher, a cron schedule and an
  S3 event webhook (`.../events`), all feeding one durable per-source queue drained by the
  bulk runner. Objects are fetched and staged through `/ingest/objects`, referenced as
  `s3://bucket/key#etag=...`, bounded in flight (`OP_S3_*`), and skipped before download when
  already stored. S3 is off until `OP_S3_ALLOWED` is set; credentials come only from the `api`
  container's environment, a mounted file or a role. A dispatcher in the API acts on due
  triggers (`OP_INGEST_DISPATCH_S`). Guide: Ingest from S3 and watched sources.

- `scripts/bench/ingest_transport_bench.py` and the "Ingest transports (#263)" measurement in
  `docs/PERFORMANCE.md`: HTTP/1.1 multipart against `grpc.aio` streaming and unary, transport only, on
  public images. A gRPC ingest channel saves under 1.2 percent of the pipeline's API CPU per image and the
  ingest rate is GPU bound, so none is built (#263).

- `scripts/bench/vectordb/` and `docker/bench/vectordb/compose.yml`: a vector store benchmark on real
  PE embeddings of pinned public COCO images (exact filtered ground truth, recall-gated operating
  points, write, streaming, rewrite and delete phases) with adapters for OpenSearch, Milvus, Qdrant,
  pgvector and LanceDB. The result at 2k, 10k and 100k vectors, in `docs/PERFORMANCE.md` and
  `docs/benchmarks/vectordb/`, is that OpenSearch stays the single store; the Lucene engine and
  `ef_construction` 128 are follow-up candidates (#221, #230, #56).

- Bulk ingest of a folder or a manifest as a background run, one runner behind both entry points: the
  `POST`/`GET /curation/projects/{project}/ingest/bulk` routes (start or resume, progress, failures,
  cancel, `/ingest/bulk/config`) and the `scripts/curation/bulk_ingest.py` command line, a client of
  those routes, with Cropwright's "Bulk ingest" panel on `/ingest`. Batches go through the existing
  `/ingest/batch` route (so every data-path improvement applies and the work spreads over all API workers)
  with bounded concurrency; a per-run ledger makes a cancelled, crashed or partly failed run resumable and
  skips what is stored, content-hash dedup makes a re-run idempotent, five whole-batch failures in a row stop
  the run, and the run reports images per second, time left and seconds per stage. `/ingest/batch` accepts
  an optional `ingest_run_id`. A live run counts as a busy project job. `OP_BULK_INGEST_DIR` (#229).

- A checksum-pinned public benchmark set: `fetch_coco_subset.py --bench-set N` draws a seeded,
  license-filtered, all-class COCO 2017 set and pins per-image SHA-256 and bytes
  (`scripts/datasets/manifests/coco_bench_2000.json`); `--verify-only` re-hashes a download offline (#45).

- Ingest stage timers for the work that ran untimed: `hash`, `persist`, `letterbox`, `triton_request`,
  `whole_frame_preprocess`, `blur`, `doc_build`, `bulk_serialize` and `admission_wait` join the
  `op_pipeline_stage_seconds` stages, and `resize` is renamed `pe_preprocess` (it is the PE crop
  preprocessing). On 12-24 MP photos the timers name 93 percent of the API CPU, on 640 x 480 frames 54
  percent; the table and the native profile of the rest are in `docs/PERFORMANCE.md` (#210).

- `OP_CPU_POOL_THREADS` (default 8) and `OP_INGEST_INFLIGHT_MB` (default 1024): the threads per API
  worker for pixel work on large images, and the megabytes of decoded pixels a worker admits into
  ingest at once (#241).

- `scripts/bench/baseline_suite.py` and `suite_report.py`: one entry point that records the
  environment, ingest through `/ingest/upload` and `/ingest/batch`, Triton statistics,
  perf_analyzer points, endpoints and VLM throughput as one JSON; the v0.5.0 numbers are in
  `docs/PERFORMANCE.md` and `docs/benchmarks/` (#45, #40).

- Wave 0 full-pipeline throughput probes: `scripts/bench/ingest_sweep_suite.py` (client concurrency and
  batch sweep, Triton instance-count, queue-delay and preferred-batch arms applied and restored
  through the model store, per-endpoint stage cost for faces, OCR and the combined analyze route,
  py-spy attribution of the API container, per-GPU clocks, power, foreign load and host CPU),
  `scripts/bench/os_write_ceiling.py` (OpenSearch bulk write ceiling with the real mapping) and
  `ingest_sweep_report.py` (the tables). `scripts/datasets/fetch_hires_set.py` pins a 500-image set of
  12 to 24 MP public photos (`manifests/commons_hires_500.json`). Results and the binding resource
  per stage are in `docs/PERFORMANCE.md` ("Wave 0: full-pipeline throughput") (#45, #210, #230).

- `scripts/bench/parity.py` with `capture` and `compare` subcommands: the accuracy gate every
  v0.6.0 change passes. `capture` ingests the pinned COCO set into a fresh project and stores the
  per-stage outputs (detector boxes, crop rectangles, PE crop and whole-frame vectors, cluster
  assignments and geometry, labels, optional MobileCLIP, face, OCR and VLM probes) as
  `capture.json` plus a float16 NPZ, with hardware, git sha, image digests, engine record and
  dataset manifest hash. `compare` measures a candidate against a reference (box matching, cosine,
  neighbour overlap, cluster agreement and purity against the COCO ground truth, label agreement),
  applies the thresholds of `scripts/bench/parity_gates.json` and exits non-zero on failure. The
  FP32 against FP16 PE engine results are in `docs/PERFORMANCE.md` (#208).

- Measured INT8 evaluation of the PE image encoder on Ampere (RTX A6000 and RTX 3080 Ti), recorded in
  `docs/PERFORMANCE.md` and `docs/benchmarks/int8_pe_eval.json`. Result: explicit Q/DQ INT8 is
  1.2-1.4x faster than FP16 but fails the parity gates (crop cosine median 0.94-0.99 against 0.999,
  neighbour overlap 0.52-0.82 against 0.95), and weight-only INT8 passes the gates with no speed or
  size gain. INT8 is not offered; FP16 stays the only PE precision and no code changed (#213).

- Measured system shared memory between the API and Triton for the detector and PE image batches,
  recorded in `docs/PERFORMANCE.md` and `docs/benchmarks/shared_memory_transport.json`. Result: it
  removes about 6 ms of client CPU per frame when the transport is measured alone, but ingest API CPU
  per image falls 0 to 3 percent (inside the 8 to 10 percent run-to-run spread) and Triton's user CPU
  rises by more than the kernel time saved, so the package is closed as measured and not adopted; the
  wire stays the only transport and no code changed (#215).

- `scripts/bench/embed_missing_bench.py`: re-embeds a project's crop and frame vectors through the
  `embed` reprocess scope (what embed-missing runs) and records images per second, the PE engine batch
  histogram and the API CPU (#216).

- Data-parallel PE image encoding: `TRITON_GPU_ID` takes a comma list (`0,2`) and `pe_image_encoder`
  runs one instance on every listed card behind one dynamic-batcher queue; every other model stays on
  the lowest listed card. Two RTX A6000 reach 44.6 images/s on the pinned COCO set against 23.4 for one
  (1.91x), an A6000 with an RTX 3080 Ti 43.7, and the stored vectors are bit-identical whichever card
  serves a request. `openprocessor gpu plan` explains the placement and exits 1 for a missing or
  repeated card, mixed compute capabilities, or a card without room; the installer takes
  `--gpu-plan triton=0+2` and refuses the same cases. `scripts/bench/pe_gpu_parity.py` compares
  embeddings of the same crops per card (#228).

- GPU decode measured and planned (`docs/design/gpu_decode_plan.md`, numbers in
  `docs/PERFORMANCE.md`): on 12-24 MP photos the CPU JPEG decode caps ingest at about 26 photos/s on
  this host; GPU decode cuts the decode's host cost 3.7x and a GPU decode cut API CPU per photo by
  65 percent through the stack, at unchanged images/s until faster GPU kernels land; COCO frames gain
  nothing. GPU decode changes the decoded pixels and fails the parity gates against today's
  references while AP and kNN precision are unchanged, so it waits for an owner decision. New probe
  tools `scripts/bench/gpu_decode_bench.py` and `scripts/bench/gpu_decode_parity.py` with tested
  kernels and helpers (#217). No product code changed.

- GPU decode for photos, opt-in with `OP_INGEST_GPU_DECODE` and gated by
  `OP_INGEST_GPU_MIN_MEGAPIXELS` (3.0): the `gpu_image_prep` Triton model decodes each JPEG once on the
  GPU (nvJPEG with GPU Huffman decoding), builds the detector letterbox and the PE squares with fused
  uint8 kernels, runs the detector and PE, computes the blur sums and encodes the crop JPEGs. On 12-24
  MP photos: 1.3x the images/s with detection and embedding, 1.55x detection only, 2.5x for one client,
  a third of the host CPU. Smaller images and any file the GPU decode declines (progressive, truncated,
  not a baseline JPEG) take the CPU path, counted in the new `op_ingest_decode_total{route}`. It changes
  the decoder's numerics once, AP-neutral on COCO (0.4378 against 0.4376); `scripts/bench/detector_capture.py` gains a gpu_decode mode and the
  benchmark suites an `--embedding-mode` (#217).

- The installer stamps the PE engine it builds (precision actually built, TensorRT version, GPU compute
  capability, ONNX sha256, builder flags) in `.install/precision.tsv` and rebuilds it when the stamp is
  missing, built as a fallback precision, or no longer matches the GPU architecture or the exported ONNX,
  instead of skipping it as up to date. `openprocessor models status` lists the stamps. Only the PE group
  is stamped; the other groups are a follow-up (#209).

- `scripts/bench/ingest_write_path.py` (the ingest write path alone at offered rates, with k-NN queries
  running next to it), `scripts/bench/store_parity.py` (ANN overlap against exact search, cluster
  agreement and purity for two engines on the product stack) and `--noise 0` for
  `os_write_ceiling.py` (real vectors only). Results in `docs/PERFORMANCE.md` and
  `docs/benchmarks/stage4_*.json` (#248, #254, #230).

### Changed

- **Behavior change**: a project calls no VLM until it activates one (#282). Before, with
  `OP_VLM_URL` set, every project that never activated an endpoint labeled with the env endpoint
  and `curation-vlm-worker` labeled every embedded item in the background. Now `GET
  .../vlm/endpoints/active` answers `source: "off"` for a project with no activation, the VLM
  worker and the auto-label VLM stage skip it, and `PUT /settings` `defaults.vlm: null` means off.
  New projects are created with an explicit off. Projects created by an earlier release are
  pinned once at the first start of this version to what they inherited (`env` when `OP_VLM_URL`
  was set, else `off`), so their behavior does not change; a `default` project created by a fresh
  install is pinned the same way. A run that names an endpoint (`vlm=<name>`) still works.
  `scripts/release/acceptance_run.sh` activates the env VLM in its `vlm_label` phase.

- `./openprocessor profile <name>` now sets `GPU_PROFILE` and `OP_INGEST_GPU_DECODE` in an existing
  `.env` and names the real restart command. `setup.sh` no longer writes `docker-compose.override.yml`,
  and `TRITON_WORKERS`, `MAX_BATCH_SIZE` and `SHM_SIZE` (read by nothing) are gone from `.env`,
  `env.template`, the profile JSON and the docs (#281).

- `curation-evaluator` moved from the `curation` profile to its own `evaluator` profile, so
  `--profile curation up -d` no longer reserves a GPU for it. Start it with
  `./openprocessor curation up curation-evaluator` or `docker compose run --rm curation-evaluator` (#285).

- In a checkout, `./openprocessor` with no `COMPOSE_PROJECT_NAME` in `.env` uses the documented default
  project `openprocessor` and says so, instead of exiting 3. An install directory still refuses (#291).

- `bulk_ingest.py` defaults `--api-base` to `localhost:8000` inside the container and `localhost:4603`
  on the host (#288).

- `docs-site/.nvmrc` follows the Node version of `docs-site/Dockerfile` (#289).

- Repo cleanup, PR 9a (typing): mypy now runs with `disallow_untyped_defs`, `disallow_incomplete_defs`
  and `warn_return_any` over `src scripts docker export` (`tests/` is outside its scope), and the
  nine-error-code relax override for the ML modules is gone. 328 errors were fixed with real types
  (route return annotations that match each `response_model`, `Protocol`s for the FAISS index and the
  ingest outcome, typed mixin attributes); the OpenAPI contracts are unchanged.

- Repo cleanup, PR 6 (backend split by concern): every `src/` and `scripts/` file of 600 lines or more
  is split into cohesive modules (routers, `src/main.py` into `src/app/`, the Triton and PE clients,
  curation, projects, training and config-store services, `src/config/curation.py`, three scripts),
  moved verbatim and imported from the new home with no re-exports; route order, the OpenAPI
  contracts and behavior are unchanged. Twenty-three functions over complexity 15 are decomposed behind
  characterization tests and leave the complexity baseline. `duplicate_detection/__init__.py` no
  longer holds logic, and the two exporters share `export_models` and `export_writers`.

- **BREAKING**: the Cropwright variables are now `OP_CROPWRIGHT_*`: `CROPWRIGHT_IMAGE`,
  `CROPWRIGHT_BIND_ADDRESS`, `CROPWRIGHT_PORT`, `CROPWRIGHT_INGEST_MAX_REQUEST_MB` and
  `CROPWRIGHT_DATASET_UPLOAD_MAX_MB` became `OP_CROPWRIGHT_IMAGE`, `OP_CROPWRIGHT_BIND_ADDRESS`,
  `OP_CROPWRIGHT_PORT`, `OP_CROPWRIGHT_INGEST_MAX_REQUEST_MB` and
  `OP_CROPWRIGHT_DATASET_UPLOAD_MAX_MB` (the live-test and docs-screenshot helpers moved the same
  way). A `.env` that still sets an old name is refused: `./openprocessor` and
  `setup-openprocessor.sh` exit 2 and print the new name, and the cropwright container exits
  at start. Rename the keys in `.env` and run `./openprocessor restart`.

- Every Dockerfile base image is pinned by digest (`image:tag@sha256:...`); the bump procedure is
  in `docs/releases/RELEASE_CHECKLIST.md`. The evaluator and segmenter images build their Python
  environment in a separate stage (no compilers or pip cache in the evaluator runtime; the
  segmenter keeps gcc for `torch.compile`), the fake VLM test image runs as `nobody`, and the
  api image copies only the `scripts/` it runs (`scripts/curation`, `scripts/datasets`, six shell
  libraries) instead of the whole tree. The root `.dockerignore` also excludes `artifacts_local/`,
  `docs-site/`, `frontend/`, `.claude/`, `.install/` and `export_*/`.

- `check_docs_vs_code.py` requires an assignment line in `env.template` for every compose
  `${VAR}` (a prose mention no longer counts) and gains a `template` check: a non-`OP_` setting
  that no compose file, script or code reads is rejected. The unread `LOG_LEVEL` and the unread
  `OP_CROPWRIGHT_TAG` documentation are removed.

- Repo cleanup, PR 5b (duplicates): one `now_iso()` (`src/utils/timeutil.py`, UTC, microsecond
  precision) replaces 21 private timestamp helpers with three different bodies; the class-history
  and edit-history entries used `timespec='seconds'` and now carry microseconds like every other
  stored `*_at` string (old entries keep their shorter form; both sort the same lexically). The
  paged read-merge-conditional-bulk retry loop exists once (`occ_bulk_rounds` in
  `src/clients/occ_bulk.py`): `occ_update_bulk`, the region batch writer and the box-embedding
  writer are callbacks over it, and the region batch writer now backs off with jitter between
  retry rounds like the others. `clients.triton_client.get_triton_client` is
  `get_sync_triton_client`. `src/routers/curation_train/`, `curation_images.py` and
  `curation_umap.py` moved under `src/routers/curation/` (`train/`, `images.py`, `umap.py`),
  `src/services/clustering.py` to `src/services/visual_search/clustering.py`; routes and the
  OpenAPI contract are unchanged. `requirements-dev.txt` is gone (no consumer).

- Environment variables are read through one typed module, `src/config/env.py`
  (`env_str`/`env_int`/`env_float`/`env_bool`/`env_path`), and ruff `TID251` bans
  `os.environ`/`os.getenv` in `src/`. Behavior change: a variable that is set but malformed or
  out of range (`OP_DATASET_IMPORT_CHUNK=abc`, `OP_SELECT_MAX_N=0`, a boolean that is not one of
  `1/true/yes/on/0/false/no/off`) now refuses startup, or the request that reads it, with an error
  naming the variable; before, most of these silently fell back to the default and a mistyped
  boolean read as false. A blank value still means "use the default" (so a blank
  `OP_PROJECT_INDEX_PREFIX` is now the default prefix, not an empty one).

- Repo cleanup, PR 7: the oversize export scripts, the trainer and OCR model modules, the
  shell programs (`openprocessor`, `scripts/setup.sh`, `scripts/lib/config.sh`, `export.sh`,
  `export_paddleocr.sh`, `acceptance_run.sh`) and 19 oversize test files are split by concern into
  smaller modules and libraries. No behavior change; `tests/test_validate_models.py` (a live CLI,
  not a test) moved to `scripts/validation/validate_models.py`.

- Frontend hygiene (`frontend/CHANGELOG.md` has the detail): one accessible `Modal` for all dialogs, one
  home for duration, byte and time formatters, one SSE reconnect helper, the deprecated SvelteKit `alias`
  option replaced, dead exports removed with `knip` in CI, the standalone-repository release scripts, compose
  files and hooks under `frontend/` deleted, and `frontend/CLAUDE.md` cut to current rules.

- Tests and scripts are named by behavior, not by the pass that wrote them: the activation probes are
  `tests/curation/activation/` (nine files), the clone probes `tests/projects/test_clone_settings_real_flow.py`
  and friends, `scripts/bench/wave0_*.py` are `scripts/bench/ingest_sweep_*.py` (the published
  `docs/benchmarks/v060_wave0_*.json` keep their names), and the review-id file and test names under
  `tests/curation/` lost their suffixes. Comments and docstrings no longer carry wave, round or
  work-package ids (`scripts/codegen/check_process_ids.py` now enforces that with an empty baseline).

- The region field that keeps the status an item had before a region requeue is now
  `region_status_before_requeue` (was `region_status_legacy`). Values already stored under the old
  name are not read; they only recorded a past requeue.

- Repo guards, the first step of the repo cleanup (`docs/design/repo_cleanup_plan.md`). Hooks:
  pre-commit-hooks 6, gitleaks 8.30, bandit 1.9, shellcheck 0.11, hadolint 2.15 and ruff 0.17
  (the hook id is now `ruff-check`; Dockerfile health checks use the JSON form hadolint wants).
  mypy runs from the project interpreter with the pydantic plugin and `warn_unused_ignores` over
  `src`, `scripts`, `docker` and `export` (the isolated hook environment had no numpy, fastapi or
  pydantic types and missed real errors); bandit now covers `scripts/` and `export/`; ruff
  lints `models/`, enables `PTH123`, `S110` and `S112`, and each `# noqa: CODE` needs a reason.
  New ratchets with shrink-only baselines in `scripts/codegen/baselines/`: file size over all
  first-party code and `CLAUDE.md` (700 and 400 lines), import layering, per-function complexity,
  per-file broad excepts, work-package ids in comments and file names, and unused code (vulture).
  Commit messages are checked as Conventional Commits. The offline suite no longer measures
  coverage by default; CI enforces a coverage floor, a per-test timeout and a CHANGELOG entry for
  backend changes. The version check reads releases that end a sentence and covers
  `SECURITY.md`, `CONTRIBUTING.md` and the docs site; the naming scan no longer lets a directory
  exemption hide a private name; every `${VAR}` in a root compose file is in `env.template`.

- `scripts/curation/ingest_walker.py` is replaced by `scripts/curation/bulk_ingest.py` (`--folder` instead of
  `--root`, no progress file: the run resumes from the server). The parallel directory walk moved to
  `src/services/curation/bulk_ingest/walk.py`.

- The detector engines (`trt`, `trt_end2end`, YOLO26 and dual-head exports) take uint8 pixels and do
  the `/255` in the TensorRT graph, so a detector request carries a quarter of the bytes of the FP32
  tensor it replaces (4.9 MB to 1.2 MB per image). `export/uint8_input.py` puts the cast and divide in
  front of the ONNX after the FP16 bake; the shipped `config.pbtxt` files declare `TYPE_UINT8`. The
  FP32 detector request path and `infer_yolo_batch` (no callers) are removed. Upgrading: rebuild the
  detector engine (`./openprocessor models repair`); a model whose plan and config disagree on the
  input type does not reach READY, so the installer rebuilds it. Promoted trained models (ORT,
  `output0`) and the bake-off engines keep float32 input (#214).

- The PE image encoder takes uint8 pixels and applies `(x / 255 - 0.5) / 0.5` in the TensorRT graph
  (`build_pe_trt.sh` and `build_pe_ort_fallback.sh` run `export/uint8_input.py` after the FP16 bake),
  so a PE request carries a quarter of the bytes of the FP32 tensor it replaces (10.0 MB to 2.5 MB
  per image). `fp32_images_input`, the PE normalize lookup table (`normalize_chw`, `normalize_into`)
  and the `PE_MEAN` / `PE_STD` constants are removed; `pe_preprocess` now stops at resize, center-crop
  and the CHW layout. Rebuild the engine with `./openprocessor models repair`. On the pinned COCO
  set the request bytes to Triton fall 75 percent (14.9 to 3.7 MB per image), API CPU per image 47 to
  49 percent (0.118 to 0.062 CPU-s), and images/s rise 10 to 12 percent (19.1 to 21.0 upload); the
  gates pass against a rebuilt FP32 control, and rebuilding the detector engine alone already moves
  detections past the box gate of the v0.5.0 reference (`docs/PERFORMANCE.md`) (#214).

- `ocr_pipeline` ships two Python instances instead of one, and the installer profile now sets
  its count (`ocr_pipeline_instances`: minimal 1, standard 2, full 4). The Python BLS model runs
  one request per instance, so OCR was capped at about 21 images/s; Wave 0 measured 42 with two
  instances and 80 with four. A warm instance costs about 256 MiB of GPU memory (measured on a
  12 GB card); `GPU_MIB_PER_INSTANCE` in the model config and `python_backend_budget_mib` per
  profile bound the count, and `tests/test_triton_instance_budget.py` enforces it (#240).

- Response serialization no longer uses FastAPI's deprecated `ORJSONResponse` (about 15
  routers, the error handlers and four routes that built it directly). Routes with a response
  model serialize through Pydantic straight to bytes; the curation routes that return a
  hand-built wire dict (review, crops, regions, search and others) render with orjson directly
  (`src/core/wire_json.py`) and skip `jsonable_encoder`, so a 100-item review page serializes in
  about 4 ms instead of about 69 ms and the acceptance log no longer repeats the deprecation
  warning. Response bytes are unchanged; the one contract change is that
  `POST .../datasets/imports/{import_id}/undo` now documents its response schema (#153).

- Ingest on 12-24 MP photos is no longer bound by one event-loop thread per worker. Decode, the
  detector letterbox, PE and whole-frame preprocessing, blur scoring and crop encoding of a large image
  run on a bounded per-worker thread pool (work under 4 MiB of pixels stays in place: a pool hop cost
  more CPU than it saved on small frames), and a request waits at a first-in first-out gate until its
  decoded megabytes fit under `OP_INGEST_INFLIGHT_MB`. On the 500-photo set at 8 images per request
  throughput is 21.5, 27.3, 23.6 and 24.1 images/s at 8, 16, 32 and 64 clients against 5.2, 8.7, 10.8
  and 4.9, and no longer falls past 32 clients (#241).

- API CPU per 640 x 480 frame is down 29 to 33 percent (0.170-0.192 to 0.113-0.136 CPU-s; the 40 percent
  target was not met) with no change to any stored value: vectors reach OpenSearch through
  `ndarray.tolist()` and an orjson serializer (34 to 1 ms per image), PE normalization is a lookup table
  that returns the same float32 bits (25 to 10 ms), the blur score takes exact integer sums of a 16-bit
  Laplacian from RGB (the float64 BGR path took 398 ms on an 18 MP frame), the letterbox tensor is built
  in one lookup pass, the OpenSearch project guard parses only the action lines of a bulk body and
  checks each distinct index once, and the API container keeps freed buffers instead of trimming them
  (`MALLOC_TRIM_THRESHOLD_`, `MALLOC_TOP_PAD_`, `MALLOC_MMAP_THRESHOLD_` in `docker-compose.yml`,
  up to about 128 MB resident per worker) (#211).

- Triton runs with `--log-verbose=0` instead of logging an allocation and a free for every tensor of
  every request (#211).

- The PE image encoder engine is 17 to 25 percent faster (181 to 225 images/s through Triton at batch 16, same
  output: crop cosine median 0.99996, every `precision` parity gate passes). `export/pe_rope_layout.py`,
  the last step of `export/export_pe_image_encoder.py`, permutes the query and key channels of every
  head so the rotary embedding works on contiguous halves instead of interleaved pairs; TensorRT spent 23
  percent of the engine time on the pair arithmetic. No build flag, optimization profile, batching,
  instance count or CUDA-graph setting beat the shipped build. Upgrading: rebuild the engine
  (`./openprocessor models install --only pe`); a plan built earlier keeps working (#227).

- The `embed` reprocess scope (embed-missing, "embed all") embeds 16 images at once and works through
  64 images per chunk instead of one image at a time in chunks of 20, so Triton's dynamic batcher packs
  their crops: 6.3 to 14.1 images per second on 500 images, PE mean batch 3.7 to 13. A client-side
  cross-image coalescer for ingest was measured and not adopted: ingest is already at the engine's rate
  (PE mean batch 27.7 of 32) and the coalescer changed nothing beyond noise (#216).

- Triton runs with `CUDA_DEVICE_ORDER=PCI_BUS_ID`: CUDA's default fastest-first order would otherwise
  put the `gpus: [ 0 ]` models on a faster card with a higher host index instead of the lowest listed
  one (#228).

- The bulk-ingest default concurrency is 16 batches in flight (was 8). One RTX A6000 plateaus at 16 clients
  (29.1 images/s against 27.6 at 8 and 22.0 at 4; two A6000 reach 55.1, against 44.6 before the half-split
  encoder engine); no detector engine variant, Triton instance count,
  queue delay, preferred batch size or API worker count moved images per second by 3 percent or more on a
  GPU-bound card, so those defaults stay (#226, `docs/PERFORMANCE.md`).

- Cluster pass plumbing, output-preserving (#218): the write-back sends its guarded updates 8 requests at
  a time (1,000 documents each, 429 retried with backoff) instead of one 2,000-document request after
  another, the fetch decodes responses with `orjson` and converts a page to a matrix in one call, and
  the pass reports `stage_seconds` (fetch, fit, write_back). Same guarded script, same stored result; the
  clustering methods and the refinement are untouched. At 100k real vectors the IVF pass goes from 311 s
  to 138 s, the write-back from 175 s to 32 s. `scripts/bench/cluster_plumbing_bench.py` measures it;
  `tests/curation/test_cluster_plumbing_golden.py` pins every method's stored output. The geometry stage
  after the pass reads the clustered vectors once, by point-in-time slices, writes only what changed and
  does it 8 requests at a time (10k: 143 s to 11 s, same stored geometry); assign-only reads through
  slices and skips documents that already store the result.

- Ingest decodes each image once: the whole-frame PE square is resized from the frame decoded for the
  detector (Pillow `BILINEAR`, shorter edge to 336, centre crop) instead of a second 1/8-scale OpenCV
  decode, so whole-frame vectors move to a new space (re-embedding and backfills use the same square);
  JPEGs decode through libjpeg-turbo straight into an array (`simplejpeg`, a new dependency: identical
  pixels at about half of Pillow's CPU), and `exif_transpose` no longer copies an upright frame. A
  truncated JPEG is still refused. Upgrading: rebuild the API image for the new dependency (#217).

- Ingest writes are coalesced per API process: the documents of images that finish near each other go to
  OpenSearch as one images bulk, one `mget` and one items bulk of up to 1,000 documents, with 4 flushes in
  flight, 429 backoff and a result per image (a refused document is reported in its own image, and a
  failed flush answers every caller). At the GPU-bound 26 images/s nothing changes end to end; one process
  that used to stop at about 26 images/s now sustains 100 (and 175 to 187 at 200), with 62 percent less
  API CPU per image at 100 and k-NN p95 under the same writes down from 449 to 28 ms at 25. The upsert
  moved to `src/clients/occ_upsert.py` and returns an outcome per document (#248).

- New projects build their vector fields on the Lucene engine with `ef_construction` 128 (was faiss 512):
  the items index is 48 percent smaller on the product stack, filtered recall stays near 1.0, the cosine
  score is unchanged, and the review-default overlap@10 against faiss is 0.992 (gate 0.95) with cluster
  agreement and purity inside run-to-run noise. Existing projects keep their faiss fields; there is no
  migration, re-ingest to move one (#254). Write ceiling at 100,000 real vectors on this mapping: 1,980
  documents/s with 4 writers, 4,426 with 8 (#230).

- The GPU decode (`gpu_image_prep`, #217) is now on by default (`OP_INGEST_GPU_DECODE`),
  with the 3.0 MP size gate unchanged. It follows the hardware: each installer profile carries an
  `ingest_gpu_decode` flag (`full` true, `minimal` and `standard` false, since the GPU decode adds
  about 8.5 GB to the Triton card) that `setup.sh` and the installer write to `.env`, an explicit
  `.env` value wins, and `openprocessor gpu plan` prints whether it is on and why, warning when it
  is on for a card without room. A GPU decode that cannot load leaves the other models and CPU
  ingest working.

- The GPU decode stage of ingest was called the "front end"; it is renamed and nothing else changes:
  `OP_INGEST_GPU_FRONTEND` is now `OP_INGEST_GPU_DECODE` (profile key `ingest_gpu_frontend` is now
  `ingest_gpu_decode`), and the Triton model `image_frontend` is now `gpu_image_prep`. There is no alias:
  an existing deployment renames its `.env` key and its `models/image_frontend` directory.

- Documentation overhaul. `docs-site/docs/` is the single source of truth for user and operator
  docs and `docs/CURATION.md` is a short map into it. New guides cover choosing a path, ingesting
  a large folder, pipeline modes, upgrade and backup, and the Cropwright audit page. The README
  is an overview with a first result. Wrong or stale statements are corrected (source-root
  mounts, GPU profile keys, worker defaults, OpenSearch heap sizing, `bulk_ingest.py` usage
  inside the container). Screenshots are refreshed and added for the new pages, and
  `make docs-screenshots` regenerates them.

- Layering cleanup, the fourth step of the repo cleanup (`docs/design/repo_cleanup_plan.md`): services
  and clients no longer import routers, services no longer import FastAPI, and clients no longer
  import services. The import-direction guard has no baseline now; the one permanent exception, the
  guarded OpenSearch client factory, is listed with its reason in `scripts/codegen/check_layering.py`.
  Wire models moved to `src/schemas` (`curation/`, `bakeoff/`, `embed`, `ingest`, `train_promote`),
  pure rules and field vocabularies to the new `src/domain`, and the auto-label run, the training
  preflight and the promote gates to services (`src/services/curation/auto_label_run.py`,
  `src/services/training/preflight_run.py`, `src/services/training/promote_run.py`), each split
  below complexity 15. A service that refuses a request raises `RequestRejectedError`, answered with
  the status and body the old `HTTPException` carried. No route, status code or response body
  changed. An auto-label job queued before the upgrade names the old function path and fails to
  resolve it: requeue it.

- The frontend's oversize files are split by concern: `api.ts` into per-domain `api_<domain>.ts`
  modules, the review, train, export, clusters, cluster-detail and classes pages into a controller
  plus components, `types.ts`, the slot-config parser, the large vitest files, `e2e/conftest.py`
  (now a `harness/` plugin package) and `frontend/scripts/capture_docs_screenshots.py` (now the
  `docs_screenshots/` package). Behavior is unchanged; details are in `frontend/CHANGELOG.md`.

### Removed

- `POST /vlm/verify_regions`: use `POST /assist/runs` with action `verify` on a `crops` or `boxes` target.

- The hard-coded `make` and `model` VLM outputs: the reply keys, `VlmClassPrediction.make/model`, the combined reply's `make/model`, and the `vlm_item_make` / `vlm_item_model` item fields (never on the wire). A prompt pack declares such facts as `attributes` instead; they are stored in the item's `assist` object by assist runs. Existing values in `vlm_item_make` / `vlm_item_model` stay in old documents and are not read.

- `POST /vlm/label_cluster/{cluster_id}`: use `POST /assist/runs` with a `cluster` target (and `sample.mode: "all"`), or `?cluster_id=` on `auto_label/start` for the whole-cluster job. Cropwright's cluster-page "Run VLM" and the dashboard's "Run VLM on cluster" dialog are replaced by **Assist…** on the cluster page, which uses the assist run.

- The region-profile fields `aspect_min` and `aspect_max` (and `OcrRegion.is_region_shaped`, which was
  their only reader and had no caller): from the profile dataclass, the profile editor schema, the
  license plate example, the docs and the OpenAPI contract. A stored profile that still carries
  either key is rejected by name and skipped with a logged warning when the registry loads, so
  re-save it without them. `OP_REGION_DETECTION_ASPECT_MIN` and `_MAX` no longer exist.

- Dead code, found by the new vulture guard (`scripts/codegen/check_vulture.py`) and the plan's
  list: `src/services/cluster_maintenance.py`, the unused `ImageService`, the unused
  `region_lean` module (and the `paddleocr` requirement only it imported), the unused
  face-ingest, identity and person-assignment service methods and their schemas, unused
  Triton client and pool methods, the `/clusters` `AlbumInfo` model, `crop_blur`/`is_blurry`
  and other helpers only a test called, and the `src.utils` package re-exports (import from the
  submodule). Reviewed dynamic-dispatch cases are in `scripts/codegen/vulture_whitelist.py`
  with a reason each.

- The `scripts/curation/region_worker_main.py` compatibility entry point: start the detection
  worker with `python -m scripts.curation.worker` (the compose file already does).

- `regions.by_human` in `GET /curation/projects/{project}/stats/dataset`: it was the old name of
  `regions.by_human_drew`.

- The retired region statuses `pending` and `pending_verify`: queries, the worker and the queue
  gauges now match only the `RegionStatus` values, which is all any writer has emitted since the
  rename.

- The `check-no-literal-region-fields` hook and `scripts/codegen/check_no_literal_region_fields.py`: the
  naming-leak scan and `tests/test_no_legacy_region_scalars.py` cover the same ground.

### Fixed

- Bulk ingest of large photos was held back by its own admission gate and by file reads on the event loop (see `docs/design/ingest_write_path_investigation.md`). The per-process gate now charges a photo the GPU decode takes its encoded size, not the decoded pixels it never holds in the API (a 16-photo request of 20 MP counted 915 of 1,024 MiB, so a second request on the same worker waited, 41 percent of request time in the 100k 20 MP run). `/ingest/batch` and `/ingest/image` read their files in parallel on a per-process pool (`OP_INGEST_READ_THREADS`, default 8) instead of one after another on the loop thread.

- Ingest no longer fails a JPEG that Pillow reads but libjpeg-turbo's header read refuses (`tjDecompressHeader3(): Could not determine subsampling level`, 2 of 100,000 Open Images files, `decode_failed`): that error alone sends the image to the Pillow decode; a damaged file still fails.

- Dispatcher-started bulk-ingest runs (poll, cron, webhook) never started: the tick ran in a worker thread and both the run and the poll called `asyncio.create_task` there (`ingest_dispatch_failed`, `no running event loop`). The tick now runs on the loop. A run whose spawn fails is marked `failed` instead of staying `queued` (which kept every later start, and the project's delete, answering 409), and `POST /ingest/bulk/{run_id}/cancel` finalizes an orphan (a run `queued` past 10 s with no task, or `interrupted` after a restart) as `cancelled`.

- `DELETE /projects/{p}` (and archive) answering `409 project_busy` right after an ingest finished (#249): the detection worker refreshed its in-flight count only every 15 s, so the last batch read as busy for up to that long after it had landed. The worker now rewrites a project's liveness within a second of its count changing, and the `project_busy` message names each running job and says when a retry is the answer.

- `make pe-build-trt` (`export/build_pe_trt.sh`, #277) no longer ships an FP32 engine silently: a failed or FP32-falling-back FP16 bake, a failed FP16 build or a failed uint8 input step now exits 4 with the cause. `ALLOW_FP32=1` opts in to an FP32 engine knowingly.

- `POST /reprocess` with a filter target and `limit` / `sample` capped only the image scopes; the `region` and `vlm` scopes ran on every match. They now act on the capped, seeded selection, and the dry run counts it.

- CI stability: the offline suite no longer builds its app-lifespan OpenSearch client against the in-cluster
  hostname, which resolved slowly on the runner (10 to 15 s per lookup, several per startup) and made integration
  test setup hit the 400 s timeout, doubling the suite's run time. Tests now default `OPENSEARCH_URL` to a refused
  loopback port. The stubbed e2e harness gains a default 404 for `GET /vlm/endpoints/active`.

- `PUT /ingest/policy` dropped the `clustering` block: saving `clustering.automatic: false` answered 200 with `true` and stored `true`, so detection-only clustering could never be switched off.

- The auto-label VLM stage no longer reports `completed` with `predicted: 0` when it could label
  nothing: it adds `failed` and `unreadable` counts, and fails the job when every selected crop
  failed (an unreachable VLM, or source images the worker cannot read).

- `docs-site` `npm run typecheck` passes: `baseUrl` (deprecated, TS5101) is dropped for `paths` alone,
  and the missing `@types/react-dom` is added (#293).

- Monitoring alerts (#290): the Grafana rules **Triton Model Not Ready** (`nv_model_ready_state`),
  **API High Error Rate** (`http_requests_total`) and **OpenSearch Cluster Unhealthy**
  (`opensearch_cluster_status`) queried series nothing exports and could never fire; the first and last are
  removed (no exporter has the data) and the error rate reads `http_request_duration_seconds_count`.
  **High GPU Temperature** read the missing `nv_gpu_temperature` and now reads DCGM
  `DCGM_FI_DEV_GPU_TEMP`. `tests/test_monitoring_metrics.py` now checks the Grafana rules against the
  recorded exported names, not only the dashboards and Prometheus rules. The alert folder `Visual AI Alerts`
  is renamed `OpenProcessor Alerts` (an existing Grafana keeps the old, now empty, folder until you delete
  it), and the two contact points are renamed `unconfigured-default` and `unconfigured-critical` because
  they post to a localhost address nothing listens on: nobody is notified until you configure a receiver
  (`monitoring/README.md`, `docs-site/docs/operations/monitoring.mdx`).

- A bulk-ingest folder walk that was stopped (a cancelled run, a closed walk) kept listing the rest of the
  tree and waited for a stuck directory listing before returning; it now stops at once.

- Starting a bulk ingest on a folder the API cannot read is refused (`bulk_ingest_invalid_source`, "not
  readable") instead of completing with zero images discovered.

- The auto-label, cluster-refresh and VLM workers no longer log `Unclosed client session` on
  shutdown: each opened a second OpenSearch client for its project registry that nothing closed.
  `script_project_registry` now takes the worker's own client, which the worker already closes.

- Visual-search ingest (#318): a face response with fewer landmark entries than faces no longer
  raises `IndexError` and fails the whole batch. Only the affected image is refused, with the
  reason `face_landmarks_length_mismatch`; `detect_faces`, `recognize_faces` and the single-image face paths
  report the same reason.

- App shutdown (#319): each lifespan shutdown step (background tasks, pools, executors, Triton and
  OpenSearch clients) now runs independently; a failing step is logged as `shutdown_step_failed`
  with its step name and no longer skips the steps after it.

- `make cluster-gpu` renders again on Compose 2.29.7 (#315): the auto-label worker states its
  2 GB memory floor under `deploy.resources.reservations`, which the GPU overlay extends, instead of
  `mem_reservation`, which Compose rejects next to it. A new test renders every compose file
  combination the Makefile and CLI use.

- The `vlm use` interrupt test passes when pytest is started in the background (#304): the child
  inherited an ignored SIGINT, which bash cannot trap; the test now restores the default.

- An outage no longer reads as an empty answer. Project counts (`/projects`, `/projects/{project}/stats`
  `images`, `items`, `pending_detection`, `holdout_items`) are `null` when OpenSearch could not be
  counted, not `0`. Training preflight warns "pending ingest could not be counted" instead of "no
  ingest backlog" and blocks on an unreadable export `manifest.json`. An unreadable class registry
  stops VLM activation and the probe job instead of passing as "no classes". The index bootstrap
  records a project as bootstrapped only when every migration succeeded (a migration that reports
  `acknowledged: false` counts), so the next request retries. The core visual-search OpenSearch client
  (k-NN and OCR search, cluster reads and writes, duplicate checks) raises an error the API answers
  with `503` and `reason: opensearch_unavailable`, not `[]` or `0`. `GET/DELETE /query/image/{id}`
  treat only a missing document or index as "not found". The test-holdout freeze refuses (`503`)
  when it cannot check for an existing holdout, and the residual-parking and false-positive counts of
  a cluster run raise instead of returning `0`. A crashed background job is logged at shutdown and
  the ingest dispatch tick runs off the event loop. About thirty best-effort OpenSearch cleanup
  handlers now catch only OpenSearch errors.

- A job state file that exists but cannot be read counts as a running job in every start guard
  (`FileJob.is_live`, and the auto-label guard), so a second job is not started beside one it cannot
  see (#161).

- The cluster-refresh daemon keeps its per-project growth state (items at the last retrain, the job
  in flight, the previous poll's count) in the project's settings document, so a restart neither
  retrains a project that was just retrained nor starts a retrain in the middle of an ingest (#235).
  An audit-gate `409` from `auto_promote` no longer stops the retrain from being queued (#280).

- An auto-label job still queued after `queue_max_age_seconds` (one hour) fails with "auto_label
  worker not running" and its trigger is withdrawn; the status serves `queue_age_seconds` and
  `queue_max_age_seconds` (#236).

- An unreachable VLM endpoint no longer leaves the VLM worker spinning with a full queue and nothing
  reported. `POST /curation/projects/{project}/vlm/label_batch` answers `503 vlm_unreachable` when no crop
  got an answer (nothing is written, no crop is marked failed); the worker releases its in-flight crops,
  backs off (poll interval, doubling to 60 s; the same for an unreachable API) and resumes by itself when
  the endpoint answers. The stall reason is logged and served in the worker's heartbeat, so the compose
  healthcheck output reads `ok: ... stalled: VLM endpoint unreachable: ...` while the worker stays healthy.

- The VLM worker skips a project that has no class to label as, so its crops are never claimed in flight
  and no longer fill the queue and starve the other projects; it logs the change once per project and
  picks the project up on the next poll after its first class.

- An image that does not decode reports `not a decodable image` (or Pillow's own error for a damaged
  file) instead of `No module named 'pi_heif'` from the Ultralytics `Image.open` patch (#297).

- `scripts/bench/gpu_decode_parity.py` unpacked the decoded frame as a tuple, which the decoder has not
  returned since it became `DecodedImage`; the script now reads `.pil`.

- An oversize upload answers `413` with `{"detail": "File too large. Maximum: <N>MB", "max_file_size_mb": <N>,
  "request_id": ...}` instead of a 500 and a traceback (the exception was raised inside a middleware
  function, where the exception handlers never see it), and `MAX_FILE_SIZE_MB` caps each uploaded file
  rather than the `Content-Length` of the whole multipart request, so a batch of large photos is no longer
  refused for its total. A body larger than the larger of the cap and `OP_UPLOAD_MAX_BYTES_PER_REQUEST`
  is still refused before it is read. `MAX_FILE_SIZE_MB` is documented in `env.template` (#239).

- The MobileCLIP image encoder now builds as an FP16 engine on TensorRT 11.1 instead of falling
  back to FP32. The build stopped at `Could not find any implementation for node
  .../reparam_conv/Conv + PWN(...)`: TensorRT 11.1 has no FP16 kernel for a depthwise conv with a
  channel multiplier, so `bake_fp16_onnx` keeps those four convs in FP32. The engine is 75 MB
  against 147 MB, 1.5x (batch 8) to 2.1x (batch 32) faster per image, cosine similarity to the FP32
  engine at least 0.9998 on 200 COCO images (#224).

- The `curation-vlm-worker` no longer polls every project each cycle and takes a 409
  `vlm_not_configured` from the ones with no VLM (#207, about 2.7 idle cores at 18 projects). Each
  cycle it asks the registry and each project's activation which projects have an active VLM,
  searches and calls only those, and with none active sleeps `--poll-interval` doubling up to 60 s.

- The FP16 bake (`bake_fp16_onnx`) now produces an ONNX that TensorRT 11.1 parses: `Einsum` stays in
  FP32 and mixed FP32/FP16 operands left by explicit `Cast(to=FLOAT)` nodes are reconciled with casts.
  The PE image encoder builds as a real FP16 engine (0.64 GB against 1.27 GB, 5.5 ms against 13.7 ms
  per embedding, ingest 17.4 against 8.9 images/s on the 2,000-image COCO set, cosine similarity to
  FP32 0.9997 mean). Before, the FP16 build failed at ONNX parse and the installer silently shipped
  the FP32 engine.

- The installer no longer reports a precision fallback as a clean success: the FP32 retry warns with
  the model, the FP16 failure reason and the consequence, is recorded in `.install/precision.tsv`,
  marks the model group `degraded` (a re-run retries FP16) and shows under "Degraded precision" in
  `./openprocessor models status` and in the install summary.

- `frontend/scripts/capture_docs_screenshots.py` no longer aborts after the first image when `--out` is
  outside `frontend/` (it printed the path with `relative_to`, which raised `ValueError`).

- The installer's PE image encoder build now puts the uint8 input prefix in front of the FP16-baked
  (and the FP32 fallback) ONNX, as `export/build_pe_trt.sh` does, so a fresh install, repair or
  upgrade no longer leaves `pe_image_encoder` UNAVAILABLE with "unexpected datatype TYPE_FP32 ...
  expecting TYPE_UINT8". `export/check_input_dtype.py` compares the built input datatype to
  `config.pbtxt` and fails the install on a mismatch; the build stamp records `input=uint8`, so an
  engine built before this fix is rebuilt on the next `models install`.

- `./openprocessor models install|repair` in a checkout without `.install/state.json` no longer exits
  silently: it logs that every model group will be built and goes on (#270).

- The committed `yolov11_small_trt_end2end` config declares the FP16 build's `det_scores` datatype, so a
  default export leaves the tree clean; a test compares each committed exporter-written config with its
  renderer. The installer no longer builds the unused standard `yolov11_small_trt` engine, and that
  directory is git-ignored for `make export-models`.

- Cropwright's top bar and `/projects` header no longer widen the page past a 430 px viewport when the
  project has a long display name: the project switcher is capped at 55 percent of the viewport and the
  "Open <project>" link on `/projects` truncates (#274). The 430 px e2e sweep now serves a long display
  name and a long slug, so it fails on that header without the fix.

- Deleting a project now also removes its bulk-ingest runs, ingest sources (definitions and queues) and
  reprocess jobs on the shared jobs volume, which it used to leave behind (found by the live S3 check, #264);
  the dry run lists those directories too.

- An S3 source's queue could hold two rows for one key after a `retry-dead` and a scan (the replaced
  object's old and new etag); the run answered once and recorded one row as `no result returned`.
  The batch sender now matches answers by key and version and settles every row of the object (found by
  the second live S3 check, #264).

## [0.5.0] - 2026-10-09

The monorepo release. The backend and the Cropwright frontend (`frontend/`, formerly a separate
repository) are now built, tested, pinned and released together from this repository, with one
documentation site. It also delivers label confirmation (#119), the one-port gateway (#93), the
detector hint for VLM labeling (#61 item 2), a refreshed dependency set and the file splits of
\#168.

**BREAKING CHANGES.** (1) The compose service `yolo-api` is renamed `api` (#62): every
`docker compose exec|logs|restart yolo-api`, `./openprocessor logs|restart yolo-api`, custom
override file, script and dashboard that names the old service must change, and an existing
install needs `docker compose up -d --remove-orphans` (the CLI, the installer, `make up` and
`scripts/setup.sh` now pass it themselves). (2) The unread `ocr_det_model`, `ocr_det_version`,
`ocr_det_input_size` and `ocr_det_prob_floor` region profile fields are removed (#181): a stored
or submitted profile that still carries one is rejected with `profile_field_unknown`, and
`region_text_engine_version` is now stamped `<rec model>:<version>`. (3) `POST /clusters/auto_promote`
and the auto-label auto-promote stage are gated on the accuracy audit (#119), so the
`curation-cluster-refresh` daemon promotes nothing until the audit clears a class. (4) The
experiment-tracking server and the trainer move to MLflow 3 (an existing `mlflow_data` volume
upgrades in place), and browsing MLflow by a DNS name needs `MLFLOW_ALLOWED_HOSTS`.

### Added

- The Cropwright frontend lives in `frontend/` (#85), merged with its scrubbed history (no squash;
  the `cropwright-v0.1.0` and `cropwright-v0.1.1` tags are kept). It is an opt-in `cropwright`
  compose profile on the stack's own network (UI bind follows `OP_UI_BIND_ADDRESS`, or
  `CROPWRIGHT_BIND_ADDRESS` for it alone), built from `frontend/Dockerfile` by
  `docker-compose.dev.yml`, and its tests read the generated `contracts/` directory through a
  `$contracts` alias instead of a vendored copy. Frontend checks, tests, e2e and the changelog
  rule run from the root workflows, path-filtered to `frontend/**` and `contracts/**`, and
  Dependabot covers `frontend/`. The Cropwright documentation is a section of `docs-site/`.
- Gateway mode (#93): `OP_GATEWAY_SUBPATHS=true` makes Cropwright's nginx serve Grafana,
  Prometheus, OpenSearch Dashboards and MLflow under `/grafana/`, `/prometheus/`, `/dashboards/`
  and `/mlflow/` of its one published port, so the UIs stay on `127.0.0.1`. One switch in
  `docker-compose.yml` starts each UI serving from its sub-path, the API serves path-relative
  `resource_links` and MLflow run links (an explicit `OP_*_URL` still wins and a `0` port still
  hides the link), and nginx upgrades Grafana Live websockets and forwards `Host` and
  `X-Forwarded-*`. With the switch off the four sub-paths answer 404. Set it in `.env`; there is
  no installer flag. The link audit is in the monitoring guide.
- Per-project VLM scope policy (#119): `GET/PUT /vlm/policy` sets which crops the automated VLM
  class writers (the `curation-vlm-worker` and the `auto_label` VLM stage) may label: `scope`
  `all` (the default, unchanged behaviour), `uncertain`, `representatives` or `off`, plus
  `max_crops_per_day` and `sample_frac`. Explicit requests (`/vlm/label_cluster/{id}`, a
  `cluster_id`-scoped run) are never limited. `auto_label/start` and `POST /pipeline/auto_label`
  accept a `vlm_scope` override. The policy is cloned with the project.
- Items keep the detector's own answer (#119): `detector_class_name` (registry-name form),
  `detector_confidence` and, when the label is a registry class, `detector_class_id`, written at
  ingest whatever the `class_resolution` and never by a VLM, classifier or human relabel. Served
  on the item wire; existing indexes get the three fields mapped on the next bootstrap. Items
  ingested before this change have no detector fields (no backfill).
- Review tab `detector_disagreements` (#119): unvalidated items whose VLM class differs from the
  detector's own class, listed by `GET /review/tabs` and `GET /review/{tab}`.
- Accuracy audit (#119): `POST /audit/start` draws a stratified sample (per detector class,
  deterministic) of machine-labelled crops, `GET /audit/queue` lists those still waiting for a
  human, and every human label on a drawn crop stamps `audit_outcome` (`agree`, `detector_wrong`,
  `vlm_wrong`, `both_wrong`). `GET /audit/report` gives per-class detector and VLM precision with
  Wilson 95% intervals, the confusion matrix and an `insufficient_sample` flag.
- Label confirmation in Cropwright (#119): a VLM scope panel on `/settings`; the detector's own
  class and score beside a VLM-sourced label, with the label source worded "VLM suggestion",
  "Human-confirmed" or "Auto-validated"; a Detector Disagreements tab on `/review`; a new `/audit`
  page (draw a sample, per-class precision with intervals, confusion matrix, queue of crops
  waiting for a human); and `/export` states how many crops are validated and that only validated
  crops are exported.
- Detector hint for VLM labeling (#61 item 2): a prompt pack's `detector_hint_min_confidence_pct`
  (int 0-100, 0 = off, the default) adds each item's stored detector class name and confidence to
  the VLM prompt as a one-line hint when the detector confidence is at least that percent. Served
  in the pack schema as `kind: "int"`; a new `pack_field_out_of_range` validation code. Measured
  on a public COCO oracle (gemma-4-e4b, 200 images, 539 scored crops) it raised overall accuracy
  from 0.7755 to 0.8534 and accuracy when answered from 0.8496 to 0.9182 (0.7846 to 0.8478 in a
  second project seeded with validated classes); run-to-run noise is about 0.5 point. Caveat: the
  detector is COCO-trained and the oracle is COCO ground truth, so the gain may be optimistic for
  other domains.

### Changed

- The cluster-refresh daemon no longer runs the full cluster retrain inside an API request every
  200 new crops. It queues the retrain as the background auto-label job (run by the auto-label
  worker) once ingest is quiet, waits at most `--max-deferral-seconds` (default 1800), merges
  repeated requests into one, never starts a second retrain for a project, retries a lost job
  after `--retry-backoff-seconds`, and cancels its job when the project is paused. The method,
  parameters, seed and pool are unchanged, so the cluster assignment is identical (#212).
- The shipped proposal-name denylist also covers the scene and quality words a live COCO oracle
  run produced (#193): `abstract*`, `*_background`, `*_object`, `scene*`, `empty*`, `blank_*`,
  `*_image`, `shadow*`, `outdoors` and similar. The text-free generic pack and
  `examples/prompt_packs/vehicle_wheel.json` carry it too, tested against the COCO class names so
  no glob eats a real class. Strict-glob proposal noise measured 1-3% on the main arms and 4.9%
  on the seeded arm with the hint on.
- **Breaking:** the compose service `yolo-api` is renamed `api` (#62). The Prometheus job and Loki
  service label are `api` too. The container name (`<project>-api`), the `op-api` network alias
  and all data volumes are unchanged. An existing install is upgraded by `./openprocessor upgrade`
  (or `docker compose up -d --remove-orphans`), which replaces the old container; every start
  path (`start`, `make up`, `scripts/setup.sh`, the installer's control-plane-only path) now
  passes `--remove-orphans`, because the old container holds the same name and would otherwise
  make the new one fail to create.
- **Behaviour change:** `POST /clusters/auto_promote` (and the `auto_label` auto-promote stage) is
  gated on the audit (#119): a class is promoted only with enough audited crops and an audited
  detector precision of at least `promote_min_precision` (default 0.95); otherwise `409
  audit_required` or `409 audit_precision_low` lists the classes and nothing is written.
  `force=true` bypasses the gate (logged); a dry run is never gated. `curation-cluster-refresh`
  promotes nothing until the audit clears a class.
- `region_text_engine_version` is stamped `<rec model>:<version>` (was `<det>:<ver>+<rec>:<ver>`)
  after the unread detection fields were removed (see Removed).
- The backend and frontend dependency sets are refreshed (#151 and the Dependabot groups it
  superseded): FastAPI 0.143 and Pydantic 2.14 (contracts regenerated; the route walks use
  `iter_route_contexts` because FastAPI wraps included routers), SvelteKit 3 with
  `@sveltejs/adapter-static` 4 on TypeScript 6 (options now in `sveltekit.options.js`),
  Playwright 1.63, the backend group (#170: opencv-python-headless, pytest 9.1, pytest-playwright,
  playwright), `aiohttp>=3.14.4`, `locust>=2.46.7`, nginx-unprivileged 1.31 for the docs and
  Cropwright images, TypeScript 6.0.3 in `docs-site`, and the GitHub Actions group. Pydantic
  models use `ConfigDict` and `SettingsConfigDict` (#156). `onnx` (needs `nvidia-modelopt[onnx]`
  with `onnx~=1.21`) and `huggingface-hub` 2.x (`tokenizers` requires <2) are deliberately held
  back; Dependabot ignores both with the reason in its config.
- The experiment-tracking server and the trainer client move to MLflow 3.17 together (#120). The
  server image is `ghcr.io/mlflow/mlflow:v3.17.0` and the trainer pins `mlflow>=3.17,<4`. An
  existing `mlflow_data` volume upgrades in place on first start: runs, artifacts and registered
  models from 2.x stay readable. MLflow 3 answers `403 Invalid Host header` to any `Host` outside
  its allowed list, so `docker-compose.yml` now sets that list: the in-network service and
  container names plus the localhost and private-IP defaults. Browsing MLflow by a DNS name needs
  `MLFLOW_ALLOWED_HOSTS` (it replaces the whole list; see `env.template`).
- The segmenter image moves to PyTorch 2.14.1 (`pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime`,
  superseding dependabot #147) and `alpine/git` v2.54.0. The new base is Ubuntu 24.04, so the
  image now runs Python 3.12 (was 3.11), installs with `PIP_BREAK_SYSTEM_PACKAGES=1` and replaces
  the base's `ubuntu` user so `appuser` keeps uid 1000. SAM 3 outputs match the previous image.
  Rebuild the segmenter image to pick this up.
- The release flow builds Cropwright from `frontend/`: it is the sixth built image in
  `scripts/lib/image_keys.sh` (`cropwright`, pushed as `davidamacey/cropwright:<version>`), so
  `make release` pins its digest in `images.lock` with the other images. `cropwright.lock`, the
  `CW_*` variables, the `<project>-cw` second compose project and the staging of Cropwright files
  into the deploy bundle are gone; the `cropwright` tier is a profile of the main compose project
  and its port and bind address go in the install `.env`. `make release-verify` now uses a
  throwaway compose project (it failed whenever a stack was running), and an installer run from a
  release directory verifies itself against that release's `SHA256SUMS`.
- The version is `0.5.0` everywhere the version-consistency test checks, and the Cropwright
  `package.json` and image build argument follow the monorepo version (its standalone numbering,
  0.1.x, ends here).
- No source file under `src/` or `scripts/` is over 700 lines, and the size hook has no
  exemptions (#168, #62): `opensearch.py`, `curation_opensearch.py`, `end2end_export.py`,
  `vlm_labeler.py`, the worker runner, the train router, `jobs.py`, `triton_promote.py`, the
  ingest and search routers, `cascade_detect`, the clustering orchestrator, `visual_search`,
  `face_identity` and `duplicate_detection` are split into cohesive modules or packages. The job
  state helpers moved onto `FileJob`. No route, wire name or behaviour changes.
- The SARIF Trivy scan honours the CRITICAL/HIGH gate (`limit-severities-for-sarif`).

### Removed

- The region profile fields `ocr_det_model`, `ocr_det_version`, `ocr_det_input_size` and
  `ocr_det_prob_floor` (#181): nothing read them since `PaddleOcrRegionDetector` was deleted
  (#174). They leave `DetectionProfile`, the `/region_profiles` body and schema (and the
  `ocr_det_models` `choices_from` value), `examples/region_profiles/license_plate.json`, the
  contracts and Cropwright's fixtures. A stored or submitted profile that still carries one is
  rejected with a message naming it (`profile_field_unknown`); delete the keys from the document.
  `OCR_DET_MODEL` (the `/ocr` endpoint's Triton model) is unchanged.
- Dead code (#174): `PaddleOcrRegionDetector` (the module `cascade_detect/paddle_det.py`),
  `ITEMS_CLUSTER_INDEX` and `assign_cluster_to_crop`, with their imports and stale docstrings.
- The seven mlflow 2.x CVEs are no longer in the Trivy allowlist.
- The standalone `cropwright-docs` service: the docs are a section of the one docs site.

### Fixed

- A clean install left the default detector `yolov11_small_trt_end2end` UNAVAILABLE: the installer seeds an FP32 output config while the TensorRT 11 NMS engine builds with FP16 `det_boxes` and `det_scores`, and the exporter keeps a differing config. A kept config now takes the built engine's output dtypes (found by the 0.5.0 acceptance run).
- VLM scope `representatives` is bounded (#192): a labelled representative moving to its class
  cluster no longer pulls in the next-nearest members. Each cluster's reps are claimed once and
  stored (`vlm_scope_reps`), so total attempts stay within `per_cluster` per original cluster
  across refreshes, restarts and policy edits.
- The `detector_disagreements` review tab lists the least confident VLM answers first (no recorded
  confidence, then `low`, `medium`, `high`) instead of the keyword order high, low, medium; locate
  follows the same order. The "Uncertain only" VLM scope description now matches the selector
  (detector confidence below the limit or not recorded; no cluster-disagreement clause) (#195).
- Config-store writes (prompt packs, region profiles, open-vocabulary sets, VLM endpoints,
  activations) now wait for an index refresh (`refresh=wait_for`), so a clone followed at once by
  a GET no longer answers 404 (#196).
- The dashboard's "Last clustering" card no longer shows "-" for When and Method while clusters
  exist (#197). The served `clusters.last_run_at` and `method` came only from the auto-label
  job's state file, which the cluster-refresh daemon's synchronous `POST /pipeline/auto_label`
  never writes. Every residual-clustering run now records itself (`clustering/last_run.py`) and
  the stats serve that record.
- The VLM worker and the `auto_label` sweep no longer select frozen-holdout or excluded items
  (#119). Before, only a `cluster_id`-scoped run left them out, so the sweep paid VLM calls for
  items the label lock then refused or that were meant to be out of the pipeline.
- No Cropwright page overflows horizontally at 430 px (#184): the project top bar wraps to two
  rows below 768 px, `/review`'s tab strip and queue counter wrap instead of squeezing the tabs,
  and on `/projects` an `sr-only` table header no longer widens the page. This is covered by the
  stubbed e2e suite; it has not been checked against a live backend.
- `scripts/lib/download.sh` and `export_paddleocr.sh` looked for the running container by its bare
  service name (`api`, `triton-server`) while containers are named `<project>-<service>`, so the
  check never hit and the temporary-container branch always ran; both now resolve the service
  through compose with an explicit project (#187).
- Cropwright's nginx answers redirects with relative `Location` headers (`absolute_redirect
  off`); the `/OpenProcessor` redirect used to name the container port 8080.
- `/health` and `/projects/{p}/health` took a constant ~3 s whenever the optional VLM was not
  running (the probe went through the labeling retry loop), so every UI page waited before
  painting. The probe makes one attempt: 3.05 s to 0.02 s on a live stack.
- The documented dev setup installed `faiss-cpu` and `faiss-gpu-cu12` together and broke the
  faiss tests; `CLAUDE.md` and `CONTRIBUTING.md` now use the CI recipe.
- The docs-vs-code and link checkers read untracked local files; they now read tracked files only.
  The `api-contracts-drift` hook ran the system Python and crashed; it now prefers `.venv/bin/python`.
- The Cropwright clusters page clipped its toolbar at narrow widths; the class sidebar now stacks
  above the content below `md`.

### Security

- Gateway mode fails closed: with `OP_GATEWAY_SUBPATHS=true` the monitoring UIs refuse to start
  when published beyond loopback, and Grafana refuses the default or an empty admin password.
  Prometheus and MLflow still have no authentication (`SECURITY.md`).
- Unchanged and stated plainly: the API has no authentication, and Grafana keeps the default
  `admin` password on LAN-only installs (change it before exposing the stack).

## [0.4.1] - 2026-10-04

Patch release on 0.4.0: repaired CI, operator metrics and dashboards, promote as a
background job, label-confirmation quick wins, installer and VLM-switch fixes, a
scripted release acceptance run, real documentation screenshots, and the fixes found
by live verification of all of it on a running stack. Behaviour changes to know about:
`POST .../train/promote/{job_id}` now answers `202` by default (`?wait=true` keeps the
old blocking `200`), and `DELETE .../models/{name}` refuses a project's own ingest
detector without `force=true`. Cropwright 0.1.1 requires this backend.

### Added

- Fourteen operator `op_*` metrics for the Grafana dashboards (#94): per-project
  ingest images and items, queue depth and oldest-item age, embedding state,
  worker heartbeat and up, segmenter hit/miss/error counts and latency, detection
  worker items, VLM tokens and latency, and OpenSearch shards and store bytes per
  project. `op_plan_cost_units_total` is not added: no plan-cost accounting exists.
- The detection, VLM and auto-label workers are now scraped by Prometheus, and
  Alloy ships the worker and segmenter container logs (`job="worker"`).
- Overview, Ingest and API dashboards gain panels for the new series.
- `POST /curation/projects/{project}/train/promote/{job_id}` now returns `202` with a `promote_id` and runs the
  export/load/warm-up as a background job; poll the new
  `GET /train/promote/{job_id}/jobs/{promote_id}` for its phase. `?wait=true` keeps
  the previous synchronous `200` response. A repeat promote of a run with an active
  job returns that job. `GET /train/status/{job_id}` gains a nullable `promote`
  field (#87).
- `POST .../train/promote/{job_id}` accepts `force` as a query parameter as well as
  the body field (additive; the OpenAPI contract gains one optional query
  parameter), and the docs and the 422 `override` text say so (#128).
- Prompt packs take an optional `proposal_denylist` (glob patterns); matching
  new-class proposals such as `blurry_*` or `*_scene` are dropped. The generic
  pack ships a starter list (#61).
- Cluster cards serve `label_agreement` (equal to `label_purity`) so label
  quality is not read from the geometric `purity` (#61).
- `scripts/release/acceptance_run.sh` (`make acceptance`): a scripted end-to-end release
  acceptance run (health, docs, ingest, cluster, VLM label, confirm, holdout, export,
  train, bake-off, promote, inference, delete, metrics, log noise, VLM switch, installer
  lifecycle, teardown) against an isolated install, with a JSON report and a cleanup
  trap that always removes the throwaway project and promoted models (#54).
- Docs: the label confirmation plan and market research and competitive analysis,
  linked from the docs index.
- Docs: replaced the Cropwright "Screenshot pending" placeholders with 24 real captures
  from the public COCO sample projects (#43).
- The installer refuses an explicit `--gpu-plan triton=N` onto a card with under
  16 GB free (the API runs the engine exports on Triton's card) unless `--force`,
  and the automatic plan warns (#111).

### Changed

- **Behaviour change:** `POST .../train/promote/{job_id}` answers `202` unless
  `?wait=true` is sent (see Added). Clients that read the model result from the first
  response must poll the job, or add `?wait=true`.
- `DELETE /curation/projects/{project}/models/{name}` now refuses a project's own ingest
  detector with 409 `detector_in_use` unless `force=true`, so a delete cannot silently break
  ingest (#75).
- Docs: promote serves the model as `<project>__<requested triton_name>` and returns the
  final name as `triton_name` in the result and job status; the `PromoteRequest`
  `triton_name` schema description says so (description-only contract change) (#129).
- Docs: project delete is asynchronous (`202` `deleting`, then `404` a few seconds later),
  a deleted slug is retired and cannot be reused, and `n_unembedded` on `GET .../crops` is
  returned only for `order=diverse` or `core_first` (#130).
- The COCO car manifest pin test no longer skips or claims the manifest is
  missing; the tracked `coco_car_60.json` is always checked (#103).
- Developer guide: a "restart after pulling or updating" note (`make dev-restart`, stale
  modules can raise an `ImportError` until the API restarts) (#75).
- CI: the offline suite installs `opensearch-py[async]` so `AsyncOpenSearch` imports, the
  pre-commit job installs the app dependencies for the OpenAPI contract hook, and the Trivy
  steps honour `scripts/release/trivy-allowlist.txt`; docs-site pins patched `lodash-es`,
  `serialize-javascript` and the `sockjs` uuid (#121).
- CI: the offline-suite requirements now cover every dependency the not-live tests use and pin
  the FastAPI and pydantic versions the committed OpenAPI contract is generated from (#121).
- The installer dry-run test drives the placeholder-lock refusal with a fixture lock, and a new
  test asserts the committed `images.lock` and `cropwright.lock` are fully pinned (#121).
- Version bumped to 0.4.1 (`VERSION`, `pyproject.toml`, compose image tags, installer
  and CLI).

### Fixed

- A CUDA out-of-memory during an export step (TensorRT's `CUDA initialization
  failure with error: 2`) is a permanent `oom` failure with a `--gpu-plan` hint,
  not retried as transient (#111).
- Startup legacy-project repair logs at info only when it repaired rows; a worker
  that re-checks a clean project after the lock is released no longer repeats the
  line per project (#92).
- The queue, embedding-state and OpenSearch shard/store gauges now populate: the
  refresh loop binds each project (and the registry-admin scope for
  `_cat/indices`, by concrete index name) instead of running unbound and being
  refused by the project guard (#123).
- `op_ingest_*` counters carry the real project slug instead of `other` when this
  process's registry snapshot lags; `other` is still only beyond
  `OP_METRICS_MAX_PROJECT_LABELS` (#124).
- `op_ingest_*` and the other `project`-labelled metrics rank only live projects for
  the `OP_METRICS_MAX_PROJECT_LABELS` cap; deleted-project tombstones no longer use
  the cap up and fold every live project into `other` (#124).
- Prompt-pack create, save, clone and validate keep `proposal_denylist`, validate
  it (list of strings, no blank pattern, at most 500 patterns of 200 characters)
  and the pack editor schema lists it as a `list` field (#125).
- `openprocessor vlm use|probe` on an install without `OP_LOCAL_VLM_ENDPOINT`
  explains how to enable the in-compose VLM; documented in the VLM guide and
  `INSTALLATION.md`.
- A `?wait=true` promote no longer stops mid-load when the client or a proxy drops
  the connection; docs say to use the `202` job and polling behind a proxy
  (`wait=true` needs a client timeout of at least 300 s).
- `openprocessor vlm use` credits the running VLM container's own GPU memory when it
  checks free VRAM, so a legitimate switch is no longer refused (#126).
- The `vlm use` pause sentinel records its owner and the GPU arbiter reconcile loop
  leaves a sentinel it did not create alone (a stale one still expires after
  `OP_PAUSE_SENTINEL_TTL_S`, default 1800 s), so workers stay paused during the
  model load (#127).
- Trainer status writes use a unique temporary file per writer, so the heartbeat thread can no
  longer race the terminal status write (fixes a flaky cancel test).

### Security

- The API image no longer ships pip, whose vendored msgpack, setuptools and urllib3
  were flagged by the Trivy image scan (#121).

## [0.4.0] - 2026-10-04

OpenProcessor 0.4.0 is the first release that is a generic, any-domain backend
for computer-vision dataset curation and training, with the fast Triton
inference API underneath. Isolated projects each have their own indexes,
classes, settings and jobs. A stock full-vocabulary detector (80 COCO classes)
or SAM 3 text prompts propose regions, a vision-language model (VLM) suggests
labels that people confirm, datasets can be imported, combined and exported, and
models are trained, compared, promoted to Triton and shared between projects.
A digest-pinned installer manages install, upgrade, rollback and uninstall. The
`contracts/` directory freezes the HTTP wire for any frontend, including the
optional Cropwright 0.1.0 UI that ships staged in the deploy bundle.

### Breaking changes and migration from 0.3.0

- No data migration. The curation wire is new (`/curation/projects/{project}/...`,
  260 operations in `contracts/openapi/curation.json` against 109 routes in 0.3.0):
  existing 0.3.0 `op_*` indexes are not migrated, so re-create projects and re-ingest.
  `./openprocessor upgrade` takes a backup first.
- `default` is an ordinary project (created at first boot, can be archived, never
  deleted). The `OP_*_INDEX`, `OP_ITEMS_INDEX_OVERRIDE`, `OP_REGISTRY_PATH`,
  `OP_EXPORT_ROOT`, `OP_UPLOAD_ROOT` and `OP_BAKEOFF_EVAL_ROOT` variables are gone.
- Class identity is by name: `class_id` is no longer a query parameter on the review,
  search, crops, regions and clusters list routes (use `class_name`, repeatable).
- `OP_INGEST_PRIMARY_CLASS_IDS` is retired and ignored (a warning is logged); use the
  per-project detect filter. Remove it from `.env`.
- `GET /settings` `monitoring_links` is replaced by `resource_links`.
- The single-box region routes (`PUT /crops/{id}/region`, `PUT /crops/batch_region`) and
  the item-level per-box region scalars are removed; use `PUT /crops/{id}/regions`.
  Frontends that still call them need the update (#104).
- Region routes with no active profile, and the seed and ingest-policy errors, answer
  a structured `{error, message}` body instead of a string detail.
- Activation calls: a missing `expected_active` answers 409 `active_conflict` when
  something is already active.

### Known issues

- Accepted Trivy CRITICAL classes, each allowlisted per CVE with a reason in
  `scripts/release/trivy-allowlist.txt` and re-checked every release: libxml2
  `CVE-2026-6653` (Debian trixie, no fixed version); `linux-libc-dev` kernel headers
  (headers only, no kernel runs in a container, no upstream fix); the trainer image's
  `mlflow` 2.x pin (`mlflow>=2.18,<3`, needs a 3.x move of client and server together, #110).
- VLM labels are unvalidated suggestions: they are never trainable or holdout-eligible
  until a human validates them. The continuous VLM worker labels every unlabelled
  embedded crop by default. Pause it per project with
  `POST /curation/projects/{project}/pause`, or stop the `curation-vlm-worker`
  service. A per-project scope policy and accuracy audit are planned for 0.5.0 (#119).
- VLM catalog entries other than the `tested` ones are `Unverified (experimental)` and
  are never auto-selected.
- The first open of a very large cluster can be slow until the background
  `cluster_distance` backfill finishes (#118).
- Export can run out of memory when Triton and the API share a 12 GB card (#111).
- Grafana keeps the default `admin` password on LAN installs.
- Safari can show a stale cached UI bundle after an upgrade; a hard refresh fixes it.
- With Cropwright installed, the `/cropwright/` documentation route answers 502 unless
  its `docs` compose profile is enabled (the installer does not enable it).

### Security

- Grafana keeps the default `admin` password for LAN-only installs. Change it before exposing the stack beyond a trusted LAN (`GF_SECURITY_ADMIN_PASSWORD` is overridable from `.env`).
- Remote VLM endpoints need an explicit acknowledgement because crops leave the host; endpoint secrets live in `./secrets/vlm`, mounted read-only. `SECURITY.md` records the SSRF residual risk (#101 tracks pinning the connection to the validated IP).
- Only the human-facing UIs are published on `OP_UI_BIND_ADDRESS`; OpenSearch, Triton, the VLM and the segmenter stay on `OP_BIND_ADDRESS`.
- The release gate fails on any CRITICAL not on the allowlist, and scanner errors or timeouts are errors, not findings (#107).
- Dependency fixes in the triton image (`anyio>=4.14.2`, starlette).

### Deprecated

- None.

### Verified

- Installer acceptance on 4 Oct 2026: clean install, lifecycle, upgrade/rollback and teardown, plus the installed-stack end-to-end run (ingest, cluster, VLM, export, train, promote, inference, delete).
- Full gate on the release commit: 6,943 tests passed (12 skipped), `pre-commit run --all-files` and `generate_contracts.py --check` clean.
- Measured on the public COCO set (2,000-image subset, one run): 13.39 images/s, 0 failed, 1.37 crops per image (`docs/PERFORMANCE.md`).

### Added

- Every compose service rotates its logs (`json-file`, 10 MB x 5) and has a `mem_reservation` (OpenSearch reserves its heap size).
- Installer warns when `vm.max_map_count` is below 262144, with the fix.
- Optional `docker-compose.docs.yml` overlay serving the documentation site locally (port 4613); new "Memory, disk and storage" page.
- Release gate: the seven `mlflow` 2.x CVEs in the trainer image (fixed only in 3.x) and the seven `linux-libc-dev` kernel-header CVEs (headers only, no upstream fix) are allowlisted per CVE with a reason (#110).
- Cropwright 0.1.0 ships staged inside the deploy bundle: `cropwright.lock` pins release `v0.1.0` (image digest and the sha256 of its `SHA256SUMS`), and `build_deploy_bundle.sh` with `CW_RELEASE_DIR` puts its `docker-compose.yml`, `.env.example` and `SHA256SUMS` in the tarball under `cropwright-release/v0.1.0/`. The installer uses them with no network fetch (the standalone Cropwright repository is private until the 0.5.0 monorepo, #85) and still verifies them against `cropwright.lock`.

- `OP_UI_BIND_ADDRESS` (default: `OP_BIND_ADDRESS`) publishes only the human-facing
  UIs (Grafana, Prometheus, OpenSearch Dashboards, MLflow) on a separate address, so
  LAN browsers can follow resource links without exposing OpenSearch, Triton, the VLM
  or segmenter APIs. `GF_SECURITY_ADMIN_PASSWORD` is now overridable from `.env`.

- Served facts for the thin client. `POST /region_profiles/test` answers `testable` and a
  `reason` sentence (from `region_scope.out_of_scope_reason`, the worker's own
  parent-class predicate, now case-insensitive and proposal-aware instead of the
  route's old exact match). `GET /config/vocabulary` carries a `reprocess` block
  (scopes, filter fields, job statuses, lock reasons with text). Dataset-import jobs carry
  `actions.{can_cancel,can_resume,can_undo}` each `{allowed, reason}`, computed by the
  same blockers `resume` / `undo` enforce.
- Region list rows (`/regions`, `/regions/training_candidates`,
  `/regions/suspected_false_positives`, region clusters) carry a required,
  non-empty `row_key` (`<crop_id>#<region_box_id>` or `<crop_id>#item`),
  unique within a query. `region_box_id` stays null on item-level rows (it is
  the box write key); `crop_id` repeats across the per-box rows of one item by
  design. Every other item list returns one entry per distinct item.
- By-name class resolution is one function
  (`src.utils.class_names.resolve_class_by_name`): an active class always wins
  over a deprecated one with the same name, a deprecated-only match is an
  explicit `deprecated` result (never assigned to), and ties break on exact
  spelling then lowest id. Creating an active class with a deprecated class's
  name is allowed; two active classes can no longer share a name, compared by
  the same normalization (`Car` vs `car`). Used by the registry add/rename/
  restore checks, `ensure_class_by_name`, import mapping suggestions, import
  adopt-existing and detector seeding.
- Served facts so the frontend stops computing or hardcoding them:
  `GET /export/status` gains `can_export` / `blocking_reasons` (same cohort
  query and message the export's 422 uses); `GET /methods` export entries serve
  `dedup_threshold_default` / `_min` / `_max` (export requests now reject a
  `dedup_threshold` outside 0..1) and the `diverse` overlay serves `max_k` /
  `select_max_k`; `GET /settings` serves `resource_links`
  (see Changed); `GET /viz/projection` now answers
  `404 projection_not_built` vs `503 projection_unavailable` (was `200
  {"status": "not_built"}` for both) with a typed 200 body.
- `POST /curation/projects/{project}/classes/seed_from_detector`: create registry classes from the ingest detector's labels by name (dry run by default, idempotent, labels with spaces become slugs).
- `GET /curation/projects/{project}/ingest/config` returns a `detector` block (model, label list with raw name and slug, `assigns_class`) and the project `policy`.
- `embedding_state` on every item (`embedded`, `failed`, `deferred`, `not_selected`; null for older items). An encoder failure at ingest is now marked `failed` and counted (`n_embedded`, `n_not_embedded` per image and in the batch summary) instead of silently storing a vectorless item.
- `unembedded_in_scope` on text search, `n_unembedded` on outlier and diverse orderings, an `embedding` block in dataset stats, `items_embedded` in project counts, `unembedded` in the pipeline snapshots.
- `docs/PERFORMANCE.md` "Ingest cost per image" baseline and `scripts/bench/ingest_cost_probe.py`.
- Baseline tooling (`docs/PERFORMANCE.md` "Baseline protocol"): `scripts/bench/select_baseline_set.py` (seeded, checksummed image-set manifests, COCO license sidecar), `scripts/bench/run_baseline.py` (one-command ingest run with per-stage timing, GPU, bytes and storage report, and `--compare`), and the `op_pipeline_stage_seconds` / `op_pipeline_stage_bytes_total` metrics for decode, crop, JPEG encode, resize, embed and OpenSearch write.
- Per-project ingest policy (`GET/PUT /curation/projects/{project}/ingest/policy`, `POST .../ingest/policy/preview`): a detect filter (classes by name, confidence, box area, N largest per image), an embedding mode (`all` default, `selected`, `lazy`), `detect.class_resolution` (`proposal` or `by_name`) and an optional per-project detector (validated against Triton). Revisioned (409 on a stale write), copied by project clone with the `settings_defaults` axis. Ingest and the SAM 3 runner both follow it; `n_filtered` is reported per image and in batch summaries.
- One shared item filter (`ItemFilter`, one query builder) on crops, review, text search, class and dataset stats, clusters, regions and the new `GET .../detections/summary` (embedding breakdown per detected label plus a `suggested_reprocess` body).
- "Run on selection": `crop_ids` or a `selection` (filter, `limit`, `sample`, `seed`) plus `dry_run` on batch exclude, unexclude, label and move; `item_filter` on YOLO export (recorded in the manifest) and on pipeline start.
- Item-unit embedding in reprocess (`embed: {only_missing, parts}`, `targets.limit/sample/seed`, dry-run counts and an estimated vector size) and an `embed_missing` auto-label stage. Human-drawn or moved region boxes get their vectors through one shared refresh and answer `vector_refresh {embedded, pending}`.
- `docs/CURATION.md` "Ingest policy", "Filter, select, act" and embedding use cases; `docs/PERFORMANCE.md` policy-mode cost rows (computed, not measured).
- Full-image SAM 3 detection (open-vocabulary pass). A project-level prompt set
  (config axis `open_vocab`; routes under `/open_vocab`, with revisions, clone,
  activation and project clone) lists text prompts; SAM 3 runs each on the whole
  image and every hit becomes a normal item (`class_source: open_vocab_proposal`,
  `class_detector: sam3`, `source_prompt`, `open_vocab_set`, `open_vocab_revision`,
  `mask_polygon`). Run it with the new `open_vocab` reprocess scope (dry run with
  a call and minutes estimate; image-level selectors `all_images` and
  `open_vocab_status`), try one unsaved target with `POST /open_vocab/test`, or
  opt in per set with `run_on_ingest` (off by default). Idempotent, under the
  lock rule, with a segmenter outage never reported as "no hit".
- One segmenter gate (registry rules, optional vision-model yes/no, optional
  hit-rate sampling) shared with the crop region stage, with Prometheus
  counters; `VlmLabeler.prompt_visible`.
- `GET /crops` filters `open_vocab_set` and `source_prompt`; item wire fields
  `source_prompt`, `open_vocab_set`, `open_vocab_revision` and `mask_polygon`
  (list rows send the outline as null; `GET /crops/{id}` and `/context` carry it); class-source role `open_vocab`.
- Segmenter client `segment_image` (per-call prompt, score floor and mask
  polygon); `ensure_class_by_name`, the one name-to-id path for classes created
  as a side effect.
- `docker-compose.gpu-clustering.yml` with `make cluster-gpu` / `make cluster-cpu` (#66):
  gives the auto-label worker one GPU (`OP_CLUSTER_GPU_DEVICE`, default 0) for cuML
  clustering and recreates only that worker. The worker image needs `cuml` and `cupy`
  (the probe reports `backend: cpu` without them). Docker cannot strip a device from a
  running container, so there is no restart-free "GPU off" target.
- Combine preview warnings `embedding_model_mismatch` (a source's stored vectors have
  another dimension than the target encoder; they are not copied, the items are deferred
  for re-embedding) and `region_profiles_differ` (#55). The dimension check already had a
  test.
- Docs: "Importing other formats" in `docs/CURATION.md` (conversion recipes; the
  `format_undetected` message points to it), per-project shard cost in
  `docs/opensearch_schema_design.md`.
- Training specs reject a top-level spec field (`include_classes`, ...) placed inside
  `hyperparameters` (422) instead of ignoring it (#64).
- `capacity` (on `GET /curation/projects`, the 409 `shard_budget_exceeded` and the
  `shard_budget_high` warning's new `detail`) names the binding limit (`limit_source`)
  and the total after a create (`shards_after_create`) (#53). A project is six shards
  (six single-primary, no-replica indexes); `active_shards` counts every index in the
  cluster.
- `ocr_error` on `/analyze` and `/analyze/batch` results when OCR failed (#60).
- `ProjectWarning.detail` (structured facts behind a lifecycle warning).
- `python export/export_models.py --overwrite-config`: `--generate-config` now writes
  `config.pbtxt.generated` beside a tracked `config.pbtxt` that differs instead of
  replacing it (#59).
- Open-vocabulary follow-ups: images of the pass run concurrently up to
  `OP_OPEN_VOCAB_CONCURRENCY` (default 4); a reprocess job reports `images_done`
  and `updated_at` after every image; the dry-run estimate uses the measured
  per-call latency instead of a fixed 3 s; a sweeper (`OP_OPEN_VOCAB_SWEEP_S`,
  default 120, 0 = off) finishes ingest-time passes a restart left `pending`.
- A target with a `class_name` writes `class_source: open_vocab_target`: the VLM
  never relabels it and its answer is kept as the name-only suggestion
  `vlm_proposed_class_name`. A discovery hit stays `open_vocab_proposal`.
- Region stage cost control (GH #46): optional per-class hit-rate gate on the
  crop segmenter (region profile fields `gate_hit_rate`, `gate_hit_window`,
  `gate_hit_miss_threshold`, `gate_hit_sample_floor`; off by default, never for an
  item whose class a human owns or validated). A skipped item is written as
  `no_region_box` with the new item field `region_gate_skip` and re-run with the
  reprocess filter `region_gate_skipped`. `GET /region_stage`,
  `POST /region_stage/pause` and `POST /region_stage/resume` (under
  `/curation/projects/{project}`) pause only the region stage of a project
  without losing data and report pending and skipped counts plus the re-run
  request. Worker metrics `op_region_segmenter_calls_total` and
  `op_region_segmenter_seconds_total` (profile, class, hit or miss).

- Contract completeness (every curation response that gained a field in 0.4.0 is typed in
  `contracts/openapi/curation.json`, and `tests/test_contract_typed_responses.py` fails for any
  untyped JSON body not on its justified allowlist):
  - Open-vocabulary enums with served labels: `OpenVocabStatus` (`pending`, `done`,
    `skipped_gate`, `failed`; the reprocess filter `open_vocab_status` now rejects any other
    value), the test hit `drop_reason` (8 values) and the gate `reason` (4 values).
    `GET /open_vocab/schema` serves them as `vocabulary {statuses, drop_reasons, gate_reasons}`
    (`{value, label}` rows).
  - `GET /open_vocab` serves `segmenter {configured, reachable}`; `GET /models/status` always lists
    one segmenter row (`kind: external`; status `not_configured`, `unavailable` or `ready`), also when
    no region profile names a segmenter.
  - `GET /review/tabs` serves `filter_specs` for every filter a tab honours (kinds `enum`,
    `multi_enum`, `class_names`, `bool`, `number`, `integer`, `text`; labelled options for `origin`,
    `embedding_state` and `review_status`; ranges for confidence and size), and `empty_state` carries
    `has_unembedded_items` and `suggested_reprocess` so an empty queue can offer the embed action.
  - Ordered `GET /crops` views (`outliers`, `core_first`, `diverse`) return `suggested_reprocess`
    beside `n_unembedded`.
  - `batch_exclude` and `batch_unexclude` return `updated_ids` (what `batch_label` and `move` already
    returned), and count only the items they changed.
  - `n_embed_failed` per image and in the batch summary, apart from `n_not_embedded` (which also
    counts policy skips).
  - `GET /crops/{id}/context` items carry `mask_polygon`.
  - Response models for search (`unembedded_in_scope`), dataset stats (`embedding`, with the legacy
    `unknown` state a typed, documented key), the region writes (`vector_refresh`), the selection
    writes and their dry runs, `review/{tab}` and its locate route, the auto-label job state and
    `open_vocab/validate`.
  - Typed error bodies `{error, message, ...}`: 409 `no_active_profile` on every region route, seed
    503 `detector_unavailable` and 422 `unknown_detector_names` (`unknown_names`), ingest policy PUT
    422 `detector_not_servable` (`reasons: string[]`), 503 `detector_unavailable` and 409
    `revision_conflict`.
  - `ValidationIssue.field` documents its path format (`targets[2].prompt`,
    `gating.tier3_hit_rate.window`); `ReprocessScopeResult.detail` is typed `int | float | bool | str`.

### Documentation

- Full v0.4.0 documentation pass, accurate to the code: `README.md`, `CLAUDE.md`,
  `INSTALLATION.md`, `docs/CURATION.md`, `docs/ARCHITECTURE.md`,
  `docs/opensearch_schema_design.md`, `docs/design/curation_api_contract.md` (every
  path in `contracts/openapi/curation.json`) and `docs/design/curation_design_rationale.md`.
  They cover isolated projects, the config store and per-project settings, prompt
  packs, region profiles, multi-box regions, keymaps, VLM endpoint selection and the
  `openprocessor vlm` CLI, dataset import, unified `/reprocess`, combine projects,
  test-on-crop routes, the lock rule, class identity by name and the car-to-wheel
  example.
- Docs site: new Guides and About sections (13 guides plus a Vision and goals page),
  rewritten configuration and API reference pages, and refreshed diagram specs.
  Cropwright walkthroughs are marked `Screenshot pending: Cropwright`. The site build
  was not run (no `node_modules` offline).
- New `scripts/docs/check_docs_vs_code.py` (tests: `tests/test_docs_vs_code.py`,
  `tests/test_doc_links.py`) fails when a doc names a route that is not in the
  OpenAPI contract or the app, an `OP_*` variable no code reads, or a link or
  anchor that does not resolve.

### Changed

- OpenSearch heap default is now half of host RAM, 2 GB minimum, 30 GB cap (was RAM/8, 1 to 8 GB); the shard budget follows the heap. A heap set in `.env` is kept.
- Unverified VLM catalog entries are labelled "Unverified (experimental)" in the catalog and installer output; the verified default is unchanged and they are never auto-selected.
- Release decisions recorded as DECIDED in `docs/releases/RELEASE_CHECKLIST.md`: `latest` ships with 0.4.0, control-plane-only stays optional, docs on GitHub Pages plus a local container (#63).

- `GET /settings` `monitoring_links` is replaced by `resource_links`, one typed
  list of `{id, label, url, kind: service|docs, status: configured|not_configured,
  hint, reachable}`: `swagger`, `redoc`, `openapi_json` (path-relative `/docs`,
  `/redoc`, `/openapi.json`) and the service UIs `grafana`, `prometheus`,
  `opensearch_dashboards`, `mlflow`, `triton_metrics`, `dcgm_metrics`. A service
  URL is the explicit `OP_*_URL` verbatim, else `<host the client used>:<service
  port>` (`OP_*_PORT`, from `Host` / `X-Forwarded-Host` / `X-Forwarded-Proto`),
  so LAN clients never get `localhost`. `mlflow_run_url` and `/health`
  `mlflow_public_url` follow the same rule. `reachable` is a cached background
  probe from the server (`null` until probed). `make dev-up` passes the stack's
  ports; `make dev-monitoring-up` adds the monitoring profile.
- `/docs` and `/redoc` are self-hosted (vendored Swagger UI and ReDoc under
  `/docs-assets`, no CDN or web-font request), so they work offline.
- Open-vocabulary dedup compares labels: a hit's label is its class name or its
  prompt, an existing item's label is its class name or the detector's own label.
  A box with no label no longer absorbs a hit, and two discovery prompts no longer
  suppress each other.
- The VLM stage (worker and auto-label sweep) works on embedded items only; one shared clause (`embedding_state.embedded_clause`) now defines "has a vector" for every consumer.
- The quick start, README and `env.template` no longer tell users to set `OP_INGEST_PRIMARY_CLASS_IDS`; the stock detector keeps its full 80-class vocabulary, stored as unlabeled proposals.
- Class identity is by name on every list route: `class_id` is no longer a query parameter of
  `GET /review/{tab}`, `GET /review/{tab}/locate`, `GET /search/text`, `GET /crops`, `GET /regions` and
  `GET /clusters` (use `class_name`, repeatable; `GET /classes/{class_id}/crops` is unchanged). The
  review tab catalog no longer lists `class_id` in `filters`.
- A region route with no active region profile answers 409 `{error: "no_active_profile", message}`
  instead of a plain string detail; the seed and ingest-policy errors above change from a string (or a
  list of reasons) to the same `{error, message, ...}` shape.
- `OP_INGEST_PRIMARY_CLASS_IDS` is retired and ignored (a `retired_env_ignored` warning is logged); use the per-project detect filter instead. Remove it from your `.env`.
- `/review/regions` with the region profile off now answers an empty queue with an explanatory reason instead of stale rows (#51).
- `classifier_class_sources()` always includes the primary detector's `_model` source, so by-name resolved classes count as machine labels.
- Unsharing a project that uses a detector as its own ingest detector is refused like any other active use.
- `PUT /models/{name}/sharing` publishes typed OpenAPI bodies for its 409 (`in_use`
  with `projects[]` and `used_by[]` rows of `{project, profile}`, or `revision_conflict`)
  and 503 `config_store_unavailable` errors; force semantics are unchanged.
- `AppliedRuntime.vlm` is explicit: `null` when a worker never reported a VLM axis, an
  empty `{name, revision}` when it reported none. `profile` and `pack` are unchanged.
- `RegionProfileSchema` docs: a field `type` can be `enum`; its choices are in the
  sibling `enum` (static) or `choices_from` (dynamic source).

### Fixed

- Installer sets `OP_SEGMENTER_URL` for the API when the segmenter tier is installed, so `/models/status` shows `sam3` as running (#113).
- Installer: the API image now ships `config_templates/`, so the `preflight_profile` step works without a source checkout (#105).
- Installer: the `/curation/health` functional probe no longer requires a `registry` key (#106).
- Release gate: Trivy scans use `--scanners vuln`, a configurable `TRIVY_TIMEOUT`, and report scanner errors/timeouts as errors instead of CRITICAL findings (#107).
- Installer: a re-run subtracts the install's own VRAM from the GPU plan, keeps the installed VLM and segmenter placement unless asked, and `--dir` defaults to `.` inside an install dir (#108).
- Installer: fresh installs set `OP_INGEST_PRIMARY_DETECTOR_MODEL` so `/ingest` works.
- `Dockerfile.triton` holds the TensorRT packages before `apt-get upgrade`, making cold builds deterministic (#109).
- `Dockerfile.triton` upgrades `anyio>=4.14.2` next to the starlette fix, clearing CVE-2026-63374 in the triton image (#110).
- Release gate: `CVE-2026-6653` (libxml2, Debian trixie, status `affected`, no fixed version) is allowlisted as an owner-accepted recurring item; re-check each release (#110).
- Trainer status reports the host GPU id (through `OP_TRAIN_GPU_ORDER`) instead of the container-local index (#112).
- Creating an open-vocabulary set named after a shipped template now says so in the 409, and `validate` does too (#114).
- Region-profile and prompt-pack activate re-read the store before 404ing, so a clone made through another API worker is found (#115).
- Auto-label's `vlm` stage reports `skipped` with an explicit `reason` when it selects nothing or `run_vlm` is off (#116).
- ReDoc no longer loads its footer logo from `cdn.redoc.ly`; a test scans the vendored bundles for external fetches (#117).

- The config-store poll no longer logs a 404 WARNING per request for projects that never wrote `meta:config_revision`: optional documents (revision counter, activations, curation settings) are read through one shared reader that treats a miss as absent without a transport error, and an absent revision is remembered for one poll interval (`OP_CONFIG_POLL_S`).
- `resource_links` no longer lists `triton_metrics` and `dcgm_metrics` (and `OP_TRITON_METRICS_*` / `OP_DCGM_*` are gone): they are Prometheus scrape endpoints bound to localhost, not browser UIs; Grafana and Prometheus show their data.
- API `/metrics` now aggregates every uvicorn worker: compose sets `PROMETHEUS_MULTIPROC_DIR` to a tmpfs on `yolo-api`, so the `op_*` and request metrics behind the ingest and API dashboards reflect the whole API instead of one worker.
- Items written before `embedding_state` existed now have `embedded` recorded at startup when they hold a vector, so the item wire, the stats breakdown and the filter agree (`unknown` stays only for truly unknown items).
- `stats/dataset` (and the detections summary) no longer 400 on projects whose `embedding_state` is a dynamic text field: `by_state` is one filtered count per state through the shared state clause, which the `embedding_state` item filter also uses, and `unknown` is the remainder (#88).
- The startup embedded-state backfill and region-class repair run once per project (a non-blocking per-project lock across uvicorn workers), count first, throttle the `update_by_query` (single slice, rate limited) and retry 429 with backoff; one `legacy_project_repair` log line per project (#89).
- A project whose active profile predates region-class registration gets its class on the next start (the config snapshot is loaded before the profile is read), and a region class's `kind` no longer flips with the process answering: it follows the stored `region` group or the active profile name (#90).
- The region test `reason` names the item's proposal name when the item has no class instead of `(none)` (#91).
- Activating a region profile, or the worker applying a stored or env profile, registers the profile's region class (kind region, group region) in the project registry; re-activation is a no-op and deactivation never deletes a class.
- `stats/dataset` and the combine preview read their own writes after ingest: each ingest call (single or batch) refreshes the images and items indexes once at its end, never per item.
- The reprocess embed dry run reports `images_to_embed` from the same targets and work test the applied run uses, so it equals the applied `queued`; images with nothing to write are no longer read or counted as queued.
- Global `DELETE /models/{name}` (GH #86) addresses the exact directory name `/models/status` lists, through one shared resolver also used by load; a project-promoted model answers a typed 409 `project_owned_model` with `owner_project` instead of 404.
- `GET .../stats` serves real counts: `holdout_items` counts the frozen `test_holdout` items (the old field name never matched, so it was always 0), `promoted_models` counts the models the project owns, and `classes` reads the class registry instead of the lagging OpenSearch mirror.
- The API no longer logs every OpenSearch client request at INFO (the per-project `config_revision` poll was about 64% of all lines); the client loggers stay at WARNING and above.
- Project delete soft-deletes the project's MLflow experiment over the tracking server's REST API (`MLFLOW_TRACKING_URI`, now set on the API service) instead of importing a module the API image does not have, and `project.deleted` reports `mlflow_cleanup` (`done`, `skipped_not_configured` or `failed` with a reason).
- `POST /train/start` and `/train/start_campaign` with `force=true` no longer get past an empty validation split: it is a hard `422 empty_val_split` (balance and size warnings stay forceable). The dataset-import guide states that the dataset location is `source.path` (there is no `root` request parameter) and the accepted COCO layout.
- Combine preview: every issue (`source_not_found`, `duplicate_source`, `target_is_source`) carries a human `message`, and `unclassed_items` is counted after dedup so it equals the finished target.
- The served `Any` option (`""`) of an enum filter spec is accepted as unset on every route that serves it: `on_negative_frame=` / `dataset_split=` on `/crops` and `/review/*` no longer 422 (one shared validator).
- `POST /ingest/policy/preview` no longer counts a label given after ingest as embedding a stored vectorless item (`embedded_because_labeled` only covers items that already have a vector), so preview matches what really happens.
- `POST .../cluster/umap/rebuild` no longer 500s on small pools: UMAP components and neighbours are clamped below the item count with random init, and a pool under 32 items is a typed `422 too_few_items` (`min_items`). One size guard (`pool_size`) serves every clustering entry point.
- The route guard and `GET /projects/{project}` read one registry lookup, which confirms a `building`/`deleting` status at the project doc, so a finished combine no longer answers `409 project_building` after the GET reads `active`.
- `GET /review/tabs` filter specs carry `default` (read off the filter models) and `allows_unset`; an enum whose default is null (`on_negative_frame`, `dataset_split`) lists an explicit `{value: "", label: "Any"}` option (omit the parameter when chosen); `region_status` now defaults to `all` on the wire.
- `POST /ingest/policy/preview`: `by_class` names are class names (`traffic light`), and `embedded_because_labeled` separates items that embed only because a human or validated label always embeds.
- `embedding.by_state` counts a pre-`embedding_state` item that has a vector as `embedded`, matching `embedding.embedded`.
- Cloning a template no longer inherits its description, and `cloned_from` has no `@-` when the source has no revision.
- Combine preview `target` serves `projected_images`/`projected_items`/`unclassed_items` (replacing `images`/`items`); unclassed items are copied, so they are now counted.
- Promote warm-up covers batch 1 and `max_batch_size`, so `cold_start_expected_on_first_inference: false` holds for batched requests; single-class promotes write the project's class name into `labels.txt`.
- `422 detector_not_servable` has a short `message` and distinct `reasons`; validation reports, combine previews and import previews serve a unique `id` per issue (`code[:subject]`, `#2` on a repeat); `GET /ingest/config` `detector.labels` skips id gaps, empty and repeated names; every structured error detail carries a `message`.
- `GET /models/status` lists one row per Triton model name; typed error bodies omit fields their code does not carry.

- Activating a config on any axis (prompt pack, region profile, open-vocabulary set, VLM)
  with no `expected_active` answered 409 `active_conflict` even when nothing was active,
  because an explicit off (stored `{name: null}`) never equalled a missing value (#73).
  The one shared compare-and-set now treats never-activated and explicitly-off as the same
  "nothing active" state; it still answers 409 when something is active and
  `expected_active` is missing or differs. The VLM axis used to remember an explicit off
  for this check and no longer does.
- The 409 `active_conflict` message now spells out the `expected_active` shape
  (`{"name": <string or null>, "revision": <integer or null>}`) for every axis, from one
  shared builder; `POST .../region_profiles/deactivate` no longer fails with an unexplained
  conflict.
- The open-vocabulary sweeper took 10 to 12 minutes to recover images an API restart left
  `pending` (fixed 600 s window). The window is now the setting `OP_OPEN_VOCAB_STALE_S`
  (default 240 s, two sweep ticks; floor 30), so recovery takes 4 to 6 minutes (#74).
- `GET .../open_vocab` and `GET .../region_profiles` describe `include_templates` in their
  OpenAPI parameter (templates are listed only with `include_templates=true`).
- Auto-label `embed_missing` stage embedded nothing because its Triton pool was never initialized (#69); any stage reporting `status: error` now ends the job `failed` (naming the stages, result kept) instead of `completed`. The worker writes its heartbeat before the `running` state, so a fresh run is no longer briefly reported as `heartbeat missing`.
- Stored region profiles carrying the retired empty `class_ids` field are read and validated again (dropped on read, one shared function); the pinned-body warning stops and a GET body POSTs into another project (#70). A non-empty `class_ids` is still rejected.
- `GET /search/text` answers 400, not 503, for `conf_min` above `conf_max` (#71).
- `env.template` documents that new projects inherit the env region profile and how to turn it off; `POST /export/yolo` takes no `dry_run` (design plan corrected).
- **The combine job reports completed only after its target is active** (#47). The job
  used to write `completed`/`done` and only then move the target out of `building`, so
  the served next step (`POST /cluster/umap/rebuild`) could 409 `project_building`.
  `run_combine` now awaits one `settle` callback (`lifecycle.finish_building`) before the
  terminal status; a failed settle fails the job.
- `examples/region_profiles/license_plate.json` sets `parent_classes` (`car`, `truck`,
  `bus`, `motorcycle`); empty meant every item (people, food) went to the segmenter
  (#48). `tests/test_example_region_profiles.py` checks every example profile selects
  by class name. The shipped default stays region-off.
- `GET /region_profiles/active` and `/prompt_packs/active` with `source: env` now name
  the env/file default the worker applies (`active.name`, no revision) instead of a
  nameless "off"; only an explicit deactivation, or no env default at all, is nameless.
  The name comes from the resolver the worker uses, so `active` and `applied[]` agree.
- Cross-project "who uses X" listings (`active_in` on `/vlm/endpoints`, model-sharing
  `used_by`/`in_use`, the VLM delete guard) count only projects that exist and are not
  being deleted. A tombstoned project used to count as running `env` and could block
  `DELETE /vlm/endpoints/{name}` with 409 `in_use`.
- k-NN indexes are created with OpenSearch's derived source again (the setting that
  turned it off is removed), cutting every vector from about 25 KB to 8.4 KB on disk
  (3x). The per-box vector scan (box clustering, false-positive centroids) now reads
  `region_box_embeddings.box_id/bbox_norm/embedding` instead of the bare nested path,
  the only form that returned the number `1` instead of a vector. Tests fail if a kNN
  index disables derived source or a search names the bare nested path. Existing
  indexes created with the old setting need recreating (fresh stacks only).
- `POST /models/{name}/unload` goes through the same unload guard as the delete routes
  (403 for the configured detector and the OCR models even with `force`, 409 for core
  models without `force`; it gained the `force` query parameter). It unloaded the OCR
  models unguarded.
- `SegmenterClient.segment()` raises `SegmenterRequestFailed` like `segment_multi` when a
  request fails, and the text-hint sub-crop re-pass leaves the crop pending when the
  segmenter is unavailable. A failed request used to be recorded as `text_hint:miss`.
- Undoing a dataset import whose ledger predates per-box ledgering no longer raises
  `KeyError: 'bbox_norm'`; such a box is kept.
- The detector's input size read from Triton metadata is re-read every 30 s instead of
  cached for the life of the process, so a model re-promoted under the same name at
  another size is picked up without restarting the API workers. The ingest/analyze
  YOLO+CLIP path (`infer_yolo_clip_cpu`, `/analyze`) now letterboxes to that size too
  instead of a hard-coded 640. Paths that pre-letterbox to a fixed 640 (the batched
  `infer_yolo_batch` input in visual search and `cpu_preprocess`) are unchanged.
- The installer script reports the current release version (it printed 0.2.0).
- `POST /prompt_packs/{name}/activate`, `POST /region_profiles/{name}/activate` and
  `GET /region_profiles/active/impact` declare typed responses in the OpenAPI contract.
- `GET /ingest/region_drain` exposes `stall_reason` for a segmenter-only region profile
  too (it reported no dependencies, so the reason stayed null while the segmenter was
  down).
- While OpenSearch is down the client's per-request tracebacks (one per poll per worker)
  become one `opensearch unreachable` warning with doubling backoff up to 60 s.
- Installer and CLI wording: an `images.lock` that still holds a development placeholder
  digest says so (this checkout is not a release; install one or pass `--image-tag`), and
  `openprocessor vlm status` prints the requested model on its `desired:` line (it printed
  the served model's id).
- `class_mapping_invalid` says what is wrong and how to fix it (`nope: class_mapping_invalid
  (this dataset has no class with that name; ...)`) instead of repeating the bare code.
- VLM catalog: `qwen3-vl-4b` (measured about 14 GiB resident, multi-box verified live) is
  `tested` like `gemma-4-e4b`, so a 36 GB card auto-picks it; the catalog test now requires
  every tested row to carry a measured size note instead of exactly one tested row.
- `/detect` and `/detect/batch` letterbox to the input size the model was exported at,
  read from its Triton metadata and cached per model (they always used 640, so a model
  promoted at another size failed with a Triton shape error).
- Default training preflight no longer blocks on the active region profile's class: that
  class (seeded into every project) labels sub-boxes and has no per-item samples, so
  `include_classes: null` now resolves to the item classes only. Nothing seeds a
  domain-specific class by itself; the seeded class always comes from the active profile.
- **Public `DELETE /models/{name}` has the same guard and `force` as the project-scoped
  unload route.** It deleted the primary detector's files without a question. Both routes
  now call one `check_unload` (`src/services/model_unload_guard.py`): the configured
  detector and OCR models are 403 even with `force`, other core pipeline models are 409
  unless `?force=true`, and nothing is deleted when any model of the family is refused.
- `GET /region_profiles/schema` is no longer a placeholder (#39): one typed row per
  profile field (`int`, `float`, `bool`, `string_list`, `int_list`, `float_pair`, `rgb`),
  its group, range, default, choice source, `applies_when` and `advanced` flag, with a
  typed `RegionProfileSchema` response model.
- **Dataset format auto-detection** (#39): `images/` next to `annotations/*.json` (no
  `labels/` directory) is detected as COCO instead of YOLO; a `labels/` directory still
  marks YOLO. The docs no longer say a COCO layout must name its format.
- `POST /reprocess` with `scope: region` and `missing_status` queues, and counts, only
  the items whose class is one of the active profile's parent classes (it used to count
  every item with no region status) (#39).
- `PUT /models/{name}/sharing` fills `used_by` from every other project's live active
  detection profile (read-only, one project at a time, configs index only) instead of
  always `[]`. Unsharing a model another project runs on is `409 in_use` (naming the
  projects) unless `force`; if a project cannot be read it is `503 config_store_unavailable`
  unless `force` (#39).
- **Release version is 0.4.0 everywhere** (#39, #50): `VERSION`, `pyproject.toml`,
  `docs-site/package.json` (and its lockfile), the compose default image tag, the roadmap
  and the installer test double all say 0.4.0. Public releases v0.2.0, v0.2.1 and v0.3.0
  already exist, so the first-generic release is v0.4.0 (the prep had used 0.1.0).
  `tests/test_version_consistency.py` pins them together.
- `make opensearch-reset-indexes` is removed: it called `DELETE /index` and
  `POST /index/create`, which have never been routes. `tests/test_makefile_routes.py`
  checks that every API route a Makefile target calls exists.
- The changelog entry for the removed item keys now says 106 item keys remain
  (`contracts/json/item_wire.json`), not 88.
- **W9 follow-ups** (#38).
  - A malformed `OP_VLM_URL` port (`http://h:abc`) means "no env endpoint" instead of a
    500 from `/vlm/endpoints` and `vlm_configured()`.
  - Probe docs are read page by page (`search_after`) so more than 1000 no longer drop
    off the registry, and a probe doc with no `probe_key` is skipped with a warning.
  - A labeler the cache evicts keeps its HTTP client open while anything still holds it
    (a long auto-label job) and is closed once the last reference is gone, replacing the
    fixed close delay.
  - The endpoint host check (DNS) runs in a worker thread: `assert_may_connect` for the
    VLM routes, the auto-label job and the model-status probe, and the labeler's own
    pre-send re-check no longer resolve on the event loop.
  - `openprocessor vlm use` undoes its pause and `.env` edit on Ctrl-C or SIGTERM, and
    recreates the running API and workers when the model's image cap
    (`OP_VLM_MAX_IMAGES_PER_CALL`) changes, not only on the first alias migration.
- **A settings-document `prompt_pack` key no longer overrides the active pack**
  (#32). `prompt_pack`, `detection_profile` and `vlm` defaults are owned by the config
  store's activation record: `resolve_effective_default` never reads a settings-doc
  key for them, and `GET /settings` drops any leftover one, so a run that omits
  `prompt_pack` always uses the pack `GET /settings` reports.
- **Combine's served next step** is now `POST /cluster/umap/rebuild` under the project
  mount (it was the unscoped core route `POST /clusters/train`, which 404s from a
  project client). Every `next_steps` entry a job report serves is built in
  `src/services/curation/next_steps.py`, and one test resolves each against the
  published OpenAPI.
- `GET /prompt_packs/active`, `GET /region_profiles/active` and their rollback and
  deactivate responses publish the typed `ActiveConfigResponse` schema.
- **W5/W6/W10 review fixes** (`w5_w6_review_2026-10-01`).
  - **`POST /region_profiles/test` prompt override.** `segmenter_text_prompt`
    on the default (active-profile) path is now validated by the same
    `validate_profile` call as the named and draft paths: over 200 characters,
    multiple lines or empty answers 422 `profile_invalid` and nothing reaches
    the segmenter (it used to forward any length).
  - **`crop_ids` is capped** at 64 on `POST /prompt_packs/test`
    (422 `too_many_crop_ids`, checked before any lookup), and
    `region_verify` checks the per-call image capacity before decoding any box.
  - **A malformed segmenter reply** (bad `mask_polygon`, non-numeric `score` or
    box) is a `SegmenterCallError`, so the test route answers 502
    `segmenter_error` instead of a 500.
  - **`on_negative_frame` review filter.** `GET /review/{tab}` and its locate
    twin take `on_negative_frame` (true = only items on an imported
    reviewed-negative frame, false = hide them) on every tab, served as a
    `filter_specs` entry on `GET /review/tabs`; `GET /crops` shares the one
    clause.
  - **Fixture tooling** refuses an image `file_name` that carries a path
    (`build_import_fixture.py`, `fetch_coco_subset.py`); two guards no caller
    needed were removed (`select_negatives` `exclude_ids`, the `status`
    check in `eval_regions_vs_gt.py`).
  - **Tests.** The region-route tests now cover the external-VLM
    acknowledgement refusal, segmenter and VLM `test_busy`, `test_timeout`,
    `vlm_transport_error` and `detector_error`. The wheel E2E asserts the
    provenance stamps, text-free boxes and `detector == 'sam3'`, performs a
    human edit through `PUT /crops/{id}/regions`, and runs `POST
    /train/preflight` on the export. A fixture test checks COCO class names
    against the YAML names independently of the builder.
  - **Pinned manifests.** `scripts/datasets/manifests/coco_car_60.json` and
    `coco_import_88.json` were generated live (88, not 96: val2017 has only 20
    CC BY trucks); `test_pinned_manifest_is_sixty_cc_by_cars` runs against the
    car pin. The plan's `region_set_complete: false` car and the export's
    `skipped_incomplete_sets` manifest key are not in the E2E: neither the
    worker nor the export has a code path for them yet, so there is nothing to
    assert offline.
- **W10 round-3 review fixes** (`w10_p4_review_2026-10-01`).
  - **`data.yaml` tagged scalars.** `names: [!!bool abc]` (KeyError) and
    `[!!timestamp abc]` (AttributeError) escaped `load_bounded_yaml` and made
    `POST /datasets/preview` a 500; any constructor error now raises
    `YAMLError` and answers `data_yaml_invalid`.
  - **Non-finite coordinates.** A NaN or infinite YOLO label value or COCO
    bbox is a per-row scan issue (`label_row_malformed` /
    `coco_bbox_out_of_image`) instead of a box that failed its whole chunk.
  - **Combine** re-checks its claim right before writing `completed`, after
    the long holdout step, so a worker taken over inside it cannot complete
    the job.
  - **Undo reinstate** of a reconcile-removed item uses `create`: a doc that
    reappeared since the check is kept, never overwritten.
  - Tests pinned: the resume heartbeat ticker keeps the claim live across a
    rescan longer than the stale window; `FileJob.update` waits for the
    state lock another process holds.
- **W10 finish and combine confirmation-review fixes** (round 2 of
  `w10_p4_review_2026-10-01`).
  - **Import resume takes the project start lock.** `POST
    /datasets/imports/{id}/resume` claims the job (`queued`) under the same lock
    a start and an undo take, before the dataset rescan, and keeps the claim's
    heartbeat alive during it. Two resumes, or a resume and an undo, can no
    longer both pass the check (two workers; resume overwriting `undoing`);
    the loser gets `409 import_not_resumable` / `import_not_undoable`. A
    resume that fails before its worker runs puts the job back as it was.
  - **One "an import is still the sole owner" test** (`is_human_owned_item` in
    `occ_locks`) for undo of an import-created item and for reconcile: a
    curator holdout freeze (unless the import itself froze it), a human accept
    of the region set (`validated` + `verifier == human`), a human class and a
    human box all keep the item. Both paths used narrower tests and deleted
    such items.
  - **One live worker per combine job.** `resume` refuses while this process
    still holds a live task for the job, even when its heartbeat has gone
    stale. Every worker writes a fresh `claim` into the job state when it
    starts and re-checks it before each chunk and before it finishes: a worker
    that was taken over stops (no chunk mark, no state write, and its caller
    does not settle the target). Across processes the check and the write
    after it are not atomic, so a fenced worker can finish the chunk it is in
    (idempotent writes: repeated work, not duplicates).
  - Tests pinned: a conflicting delete is retried then reported skipped, never
    swallowed; the combine resume source gate asserts its own error code; a
    cancelled combine resumed through `service.resume` runs to completion.
  - **Malformed dataset input.** A `data.yaml` scalar the YAML constructor
    rejects (`2001-13-45`, a 5000-digit integer) answers `data_yaml_invalid`
    instead of a 500; `load_bounded_yaml` now raises only `YAMLError` /
    `YamlTooComplexError`. A COCO or OpenProcessor-export JSON nested past the
    interpreter stack is a clean issue / an absent file, not a
    `RecursionError` (one shared `loads_json`).
  - **Tests: the cross-project leak sweep is deterministic.** `ConfigStore.
    ensure_fresh` skips the config read while a snapshot is under a second
    old, so the number of `configs` operations a route issued (which the sweep
    compares between projects) depended on wall-clock speed. The sweep
    fixture pins the window to zero; nothing it asserts changed. (Red under a
    clock that jumps 0 or 2 s per reading, green with the pin.)
  - **Minors.** The startup upload sweep refuses an upload dir marked for
    another project and survives a `.incoming` file that vanishes mid-scan;
    a job dir is created and marked in one step (`ensure_marked_dir`);
    `FileJob.repair_if_stale` re-checks staleness under a per-job state lock
    (`update` takes it too), so a resume claim that lands between the check
    and the write is no longer overwritten with `interrupted`; the redundant
    liveness test in `check_undoable` is gone.
- **W10 finish and combine review fixes** (review `w10_p4_review_2026-10-01`).
  - **Delete-time lock re-check.** `item_delete.delete_items` is the one delete
    path: it re-reads each document, asks the caller whether it is still
    deletable, and deletes with `if_seq_no`/`if_primary_term` (retrying on a
    version conflict), reporting `skipped` ids. Import undo (items and the
    images it created), reprocess `detect` and reconcile use it, so a human edit
    made after the decision is no longer destroyed. Undo applies its update
    path to a skipped item.
  - **YAML alias bomb.** `data.yaml` is parsed by `safe_yaml.load_bounded_yaml`,
    which rejects every alias and caps nodes (50,000) and depth (32); class
    names and split entries must be scalars. A hostile file is a
    `data_yaml_invalid` issue. Only the dataset-import reader changed; the
    operator scripts under `scripts/curation` still use `yaml.safe_load`.
  - **Stale imports.** `FileJob.repair_if_stale` lazily rewrites a job whose
    heartbeat aged out to `interrupted`; imports (on open and list), the resume
    check, `job_wire`, reprocess jobs and combine jobs use it, so a stale
    `running` import is resumable and undoable.
  - **Undo vs import.** Undo claims the import under the project start lock and
    returns 409 `import_busy` while another import is live (dry runs only check
    that the import is undoable).
  - **Combine resume** takes a per-job claim (a second concurrent resume is
    409), runs the same `resolve_sources` gate as preview and start, and
    refuses with 409 `preview_stale` when a source changed since the preview.
    The duplicate-hash scan and the file copy run off the event loop.
  - **Combine duplicates.** A duplicate image's region boxes are attached to the
    target copy instead of dropped; a box the copy already holds is not added
    twice, and a validated region set is never rewritten (the box becomes a
    standalone region item). The same rule now applies to a first copy.
  - **Archive upload.** Tar and zip directory members count against the member
    cap and nesting is capped at 64; the sweep removes `.incoming` leftovers
    idle for an hour; a re-upload restarts the TTL; two uploads of one archive
    no longer remove each other's extraction; `__MACOSX` no longer hides a
    single root folder. The COCO annotation cap is 128 MiB (was 1 GiB).
  - **Smaller fixes.** Combine resolves a stored image path before judging it
    against the upload root (a `..` could hard-link outside it). Undo clears
    only a holdout flag the import set (the ledger row records `froze_test`).
    A reprocess of `detect` over more than `OP_REPROCESS_SYNC_MAX` images
    together with `region` or `vlm` is a 422 instead of reordering them.
    `is_human_marker` is public; the region requeue uses `region_locked_clause`
    and `region_set_locked`.
  - **Project dir marker.** Import, upload and reprocess-job dirs carry a
    `.project` marker; a dir marked as another project's raises
    `ProjectDirMismatchError`.
  - **Tests** now fail when removed: undo of a human verdict on an untouched
    import box, combine embedding-dimension mismatch (`embeddings_dropped`) and
    unclassed items.
  - Not changed: `images_already_indexed`, the `near_duplicate_pairs_estimate`
    stub, sequential detector calls in `propose`, the read-time export-root
    check in `image_load.stored_path`, and pruning of combine job dirs.
- **W8-cleanup items 3-6 review fixes.**
  - **Breaking (response keys):** every region clustering count names its
    unit. `POST /regions/cluster` job result: `n_regions` -> `n_boxes`,
    `assigned` -> `n_boxes_changed` (boxes whose cluster changed; `0` on a
    re-run over unchanged data) plus `n_items_written`. Refine
    (`POST /regions/clusters/refine/{id}` -> `n_boxes`, `n_boxes_updated`;
    `POST /clusters/refine/{id}` -> `n_items`, `n_items_updated`; was
    `n_members` / `n_updated`, which counted boxes and items respectively
    under the same names). FP centroid build: `n_members` -> `n_boxes` (also in
    the persisted centroid metadata and `GET /regions/fp_centroids/status`);
    auto FP pull: `n_scanned` / `n_moved` -> `n_boxes_scanned` /
    `n_boxes_moved`. `write_box_edits` reports `items_*` / `boxes_changed`, and
    its `unchanged` tally no longer double counts conflict retries.
  - `GET /regions*` pages carry `rows_truncated` (an item matched more boxes
    than `index.max_inner_result_window`, so some of its rows are missing).
  - Cluster-only box writes (partition, refine, FP sub-typing) no longer
    advance `region_revision`, so a recluster no longer 409s an open editor;
    any write that changes a box's state, geometry or text still does.
  - `GET /crops/{id}/region_thumbnail` is `no-cache` with an `ETag` (a moved
    box is no longer shown from a one-hour public cache; an unmoved one is a
    304).
  - A human move or delete of a box (`PUT .../regions`, `PUT
    /crops/batch_regions`) and `requeue --clear-detection` prune that box's
    `region_box_embeddings` entry immediately; a stale (moved-box) entry is
    now dropped by every embedding write too.
  - A whole-set confirm that no box can satisfy answers an actionable 422
    (`no_accepted_box: ... accept ... one by one with PATCH
    /crops/{crop_id}/regions/{box_id}`) instead of the bare code.
  - Live harness: seeded `region_box_embeddings` entries carry `bbox_norm`
    (built with the production `entry_for`), so the live clustering and FP
    scenarios no longer see every vector as stale; the live region tests send
    `region_label_source` (the request models forbid `label_source`) and
    un-mark a false-positive item per box.
  - Docs: dropped the deleted `OP_REGION_FIELD_BBOX_NORM` override and the
    removed `region_text` meta field.
- **W8-cleanup Items 4-6 fixes** (also the open minors from the Items 1-2
  review):
  - `GET /regions`: every box filter (`detector`, `min_score`,
    `max_score`, `text`, `region_cluster_id`, `region_cluster_subid`,
    `box_state`) now applies to the SAME box in one nested clause
    (`m2`; before, each was its own nested query, so `detector=a` AND
    `min_score=0.8` matched an item whose a-box scored 0.5 and whose
    b-box scored 0.9).
  - `region_eval` scores a rejected box whose reason is `sanity_reject:*`
    as `detection_failed`, not `verify_rejected` (`m3`).
  - A refine, FP sub-typing or auto FP pull can no longer overwrite a box
    a human moved, re-stated or locked while the model was fitting: every
    cluster write is an OCC merge over the live box list, re-merged on a
    version conflict (up to 3 attempts) instead of dropped.
  - `GET /crops/{id}/region_thumbnail` requires `?box_id=`
    (`422 box_id_required`, `404 unknown_box_id`); it no longer serves "the"
    item region.
  - `/vlm/verify_regions` verifies every open (proposed/accepted, not
    human-owned) box and writes each verdict onto its own box (it used to
    read one item-level box); a verdict is dropped when its box moved or was
    locked while the VLM call was in flight.
  - `occ_skip_on_conflict_bulk` returns `skipped_ids` next to
    `skipped_due_to_conflict`.
  - `ensure_items_inner_result_window` reads `GET /{index}/_settings` (the
    project guard allowlists that shape only).
- **W8-cleanup Item 3: bugs the PUT-region test migration surfaced in the
  box routes** (`region_box_edits.py`, new; shared by every human box
  writer): a parent-frame box on `PUT /crops/{id}/regions` was projected
  through the item's region box instead of the item crop's own
  `bbox_norm`; a moved box kept the machine's detector/score instead of
  becoming human geometry (and an unmoved one, within float noise, now
  keeps its stored coordinates and provenance); a human "no region
  visible" (`boxes: []`) wrote the pipeline status `no_region_box`
  instead of `no_region_visible`; bbox range/degenerate validation, a
  required `bbox_norm` on a new box and duplicate `box_id` are now 422s;
  a box moved into / out of `false_positive` is parked in / released from
  the FP cluster per box on every writer, and any state change clears a
  stale per-box `rejection_reason` (review minor m5); `POST
  /crops/{id}/region/undo` now bumps `region_revision` (a stale
  `expected_region_revision` across an undo is a 409); the request bodies
  are `extra='forbid'` and carry `region_label_source`.
- **W9 review fixes (VLM model selection).**
  - A probe is stored per `name@revision`: probing a new revision no longer
    erases the running revision's probe (which flipped its JSON mode and
    provenance stamps), and rolling back to the previous revision of the same
    endpoint works. The worker's rebuild marker reads the same key.
  - `POST /vlm/endpoints/validate?probe=true` and `.../{name}/probe` refuse to
    contact (or resolve a key for) an endpoint outside the deployment that has
    no `allow_external`, one denied by `OP_VLM_EXTERNAL_POLICY`, or a body
    with an out-of-range field (a huge `max_images_per_call` built the
    request on the event loop); the probe also clamps the cap itself. A draft
    named `env` with the `env:` key reference is a validation error, not a
    500, and a draft's probe is recorded only for the revision it equals.
  - A credential in `OP_VLM_URL` is dropped when the `env` endpoint is built,
    so no route, log line or labeler sees it (use `OP_VLM_API_KEY`).
  - Profile validation asks the endpoint registry whether a VLM is
    configured, not `OP_VLM_URL`.
  - Every labeler re-checks its endpoint (never-allowed addresses,
    `OP_VLM_EXTERNAL_POLICY`, `allow_external`) when built and before sending,
    at most every 30 s, and fails closed; this covers the worker's long-lived
    labeler and cached ones. The connection itself is still not pinned to the
    checked address (`SECURITY.md`).
  - URL policy: 6to4 (`2002:...`) addresses are judged by the IPv4 address
    they carry, and host names are NFKC-folded (full-width names).
  - Tests: `tests/test_compose_contract.py` is restored to its 41 contract
    tests plus the vlm argv tests (the VLM change had replaced the file);
    new tests cover the per-run acknowledgement and the clone refusal, which
    no test failed without.
  - Docs: "Choosing a VLM" in `docs/CURATION.md`, the VLM routes in
    `docs/design/curation_api_contract.md`, the catalog in `ATTRIBUTION.md`.
- **W10 dataset-import foundation fix pass (post-review).** An
  independent review of the W10 foundation slice below found 4 majors;
  all fixed before any route is wired to `import_dataset()`:
  - **Sparse YOLO `names` dict crossed class indexes** (`yolo.py`): a
    `data.yaml` `names` dict with a gap (e.g. `{0: car, 2: truck}`, a
    class pruned from training) built a dense list by sorted-position, so
    index `1` silently resolved to `truck` instead of being rejected —
    the exact index-crossing bug this wave exists to close. Now parsed
    into `dict[int, str]` and looked up by key; a missing index is a
    clean `label_class_out_of_range` (new info issue
    `data_yaml_names_sparse` flags the gap).
  - **Re-import over an existing item could overwrite a locked (human or
    validated-import) class, keeping `class_source: human`** (`job.py`):
    `import_dataset()` now mgets existing docs first and drops any
    `is_locked_item()` match from the write set, reported as a conflict
    (`DatasetImportReport.conflicts`/`items_locked_skipped`), never
    applied. `import_ids` is appended, not replaced. The region-box
    write path had the same hole (`_region_merger` unconditionally
    overwrote the box list) and is fixed the same way
    (`regions_locked_skipped`).
  - **The class-identity E2E test could not detect index-crossing**
    (`tests/integration/test_class_identity_e2e.py`): every hop compared
    values derived from the same map, so a deliberate car/truck name
    swap still passed. Rewritten to tie each box's specific geometry to
    its specific class name at every hop (import, export through the
    real `GenericYoloExportService`, promote, predict) — verified to
    fail against the reversed-names reproduction.
  - **Lock-rule call sites**: `exclusion.py`'s legacy un-exclude branch
    now checks `_is_human_marker` instead of the broader `is_locked_class`
    (a `test_holdout` item with a machine class was incorrectly restored
    as validated); `_merge_preserving_human` (`occ.py`) now gates the
    `class_source`/`label_source` guards on `is_locked_class`, not a bare
    per-value marker check, so an unvalidated ("suggestion") import is no
    longer incorrectly locked on re-ingest — correcting the "Re-ingest ...
    now respects it" claim below, which previously only preserved
    provenance strings, not the class value; `revert_class_cluster_
    promotions.py` now reports frozen-`test_holdout` skips as their own
    counter instead of silently folding them in.
  - **`scripts/curation/import_labeled_dataset.py`'s default (labeled)
    mode was broken two ways** (posts forbidden fields to
    `/ingest/batch`, and to the deleted `/import_labels/batch`) with its
    own test deleted and no replacement. It now fails loudly and
    immediately when invoked without `--images-only` instead of 422ing
    deep in a request; `--images-only` is unaffected. Fixed every stale
    doc pointing at the removed `/import_labels(/batch)` routes.
  - Narrowed the `auto_promote.py` `class_validated: True` AST-gate
    allowlist (`test_class_label_single_writer.py`) to the specific
    `_merge_promote` function, not the whole file.
- **W10 dataset-import R2 fix pass (second confirmation round).** A
  follow-up review of the fix pass above found the region-box fix
  introduced one new major (R2-M1) plus minors; all fixed:
  - **R2-M1: a first validated import wrote zero region boxes**
    (`job.py`): `_region_merger`'s lock check read `is_locked_class` off
    the parent item's *current* OpenSearch state — which, on a first
    import, is the `class_source: external_label` /
    `class_validated: True` this same import just wrote to the parent
    moments earlier via `class_label_fields`. Under the default
    `label_trust='validated'`, every region box was therefore dropped
    and reported as a false "region boxes locked" conflict against the
    importer's own write (`boxes_written=0` on a fresh dataset).
    `_region_merger` now decides the lock from pre-import state only:
    whether the parent item was already in `_split_locked_items`'s
    `locked_ids` (locked by something other than this import), plus any
    already-locked existing region boxes — never `is_locked_class` on
    the current doc. New regression test
    `test_first_validated_import_writes_region_boxes`
    (`test_job_import.py`) seeds fresh items with no prior human/
    validated state and asserts `boxes_written` is nonzero.
  - **Fixed the wrong-items-index test bug that let R2-M1 slip through**
    (`test_job_import.py`): tests passed a hardcoded
    `items_index='op_curation_items'` string instead of the bound
    project's real `get_curation_config().items_index` — `FakeOpenSearch`
    routes bulk/update writes by comparing against the real config value,
    so a mismatched literal silently misrouted writes. All three existing
    tests plus the new one now use `get_curation_config().images_index` /
    `.items_index`.
  - `import_labeled_dataset.py`'s labeled-import mode: the dead
    `_relabel` method, `label_txt_path` posting branch, disagreement-
    report generation, and their CLI flags (`--relabel-duplicates`,
    `--label-source`, `--no-detect-mismatches`, `--no-verify-labels`,
    `--skip-class-check`) are deleted, not just gated off — the guard
    that fails loudly for non-`--images-only` invocations is the only
    labeled-mode-related code left. The module docstring and `--help`
    text now describe `--images-only` as the only working path instead
    of still documenting the disabled labeled mode as if it worked.
  - `main()` now skips `bind_script_project()` (which contacts
    OpenSearch to resolve the project) when `--images-only` was not
    passed, so the disabled-mode guard fails immediately/cheaply instead
    of after an OpenSearch round-trip.
- **W8-cleanup Items 1-2 confirmation-review fix pass (round 3).** A
  third independent confirmation review of the round-2 N1/N2/N3 fixes
  found one residual: `region_writes.reason_only_box_write`'s N3 fix
  restored the item-level `region_rejection_reason` whenever the item
  had no *rejected* box, instead of when it had no box at all — so a
  reason-only PATCH on an accepted-only `detected` item, an FP-only
  item, or a proposed-only item incorrectly stored the reason, bringing
  back N1's exact symptom. The condition is now `not new_boxes`, the
  same box-less guard `human_status_box_write` uses for M1(a). Also
  updated `human_status_box_write`'s docstring, which still described
  the pre-N1/N2 mirror rules.
- **W8-cleanup Items 1-2 confirmation-review fix pass (round 2).** An
  independent confirmation review of the round-1 fix pass found the M2
  mirror redesign (moving the legacy per-item mirror into
  `region_boxes.boxes_write_fields`) introduced three new regressions;
  all fixed:
  - **N1: a `detected` item with one accepted box and a rejected sibling
    stored a `region_rejection_reason`**, so the labeler rendered a red
    "Rejection" row instead of "needs human confirmation" on ordinary
    multi-box items. `rejection_reason` is now only mirrored when there
    is no accepted-or-false_positive representative on the item.
  - **N2: a higher-scoring false-positive box could outrank an accepted
    box for the mirror.** `_mirror_representative` now always prefers
    the best accepted box, falling back to the best false-positive box
    only when no accepted box exists.
  - **N3: a reason-only PATCH on a box-less item (`no_region_visible`)
    wiped the reason M1(a) had just stored**, because
    `boxes_write_fields([])` always re-derives `rejection_reason=None`
    from an empty box list. Added `region_writes.reason_only_box_write`,
    which restores the item-level reason when there's no rejected box to
    carry it; `regions_edit.py`'s reason-only PATCH branch now routes
    through it instead of writing `F.rejection_reason` directly.
  - **Minor:** documented, at the `no_accepted_box` raise in
    `boxes_with_status`, that a whole-set human reject followed by
    CONFIRM now 422s (pre-W8: 200) — intentional, matching M3's "never
    reopen a human-rejected box" rule; a per-box and whole-set human
    reject share the same reason and can't be told apart.
- **W8-cleanup Items 1-2 review fix pass.** An independent review of the
  items-1-2 port (see `docs/design/openprocessor_internal/
  w8_cleanup_items1_2_review_2026-09-28.md`) found the default regions-tab
  sort silently broken on any real W8-written index plus five majors; all
  fixed:
  - **Blocker: `review_sorts.py`'s `region_score` sort never matched what
    the worker writes.** Nothing in the W8 worker writes `region_score`/
    `region_candidate_score` (only dead code and human single-box paths
    do), so every W8 item tied on `missing: '_last'` and fell back to the
    `crop_id` tiebreak — a 0.95-score item could sort dead last behind a
    0.2-score legacy row. Now sorts on the flat `region_max_score` (every
    box writer maintains it via `boxes_write_fields`, covering a
    rejected-only item's own score too, so no second sort key is needed).
    Removed the `region_score`/`region_candidate_score` fixture
    dual-writes in `test_review_locate.py` / `test_review_regions_rejected_router.py`
    that hid this in production-shaped-looking tests.
  - **Major: a `no_region_visible` reject with a reason dropped the
    reason entirely**, and a reason-only PATCH updated the box but not
    the item-level mirror the labeler reads as authoritative. Both fixed
    in `human_status_box_write`.
  - **Major: the legacy per-item mirror (`bbox_norm`/`score`/`detector`/
    ...) went stale in three ways** — a `verify_rejected` write kept a
    prior confirm's box/score, every writer other than
    `human_status_box_write` (per-box PATCH, `PUT .../regions`,
    `POST regions/batch_box_state`, requeue, the worker) never touched
    it, and it mirrored the first accepted box instead of the
    best-scoring one. Fixed by moving the mirror computation into
    `region_boxes.boxes_write_fields` itself (every box writer routes
    through it), always deriving from the highest-scoring
    accepted-or-false_positive box (never a rejected one — `bbox_norm` is
    an accepted region to every reader) with `rejection_reason` mirrored
    from the highest-scoring rejected box independently.
  - **Major: a whole-set CONFIRM reopened every rejected box**, including
    ones a human rejected per-box or the sanity gate rejected — overriding
    a human's own earlier verdict and turning degenerate sanity-rejected
    geometry into an accepted training box. Now only reopens a box the
    *verifier* rejected (`region_visible_elsewhere` / `verifier_no_verdict`);
    a `detection_failed` item whose only box is sanity-rejected 422s
    again, matching pre-W8.
  - **Major: the `low_conf_correct` training cohort admitted a primary
    box the verifier rejected**, as long as some other accepted box
    existed on the item. Added the same same-box `state == 'accepted'`
    nested filter `detector_blind_spots` already used.
  - **Major: the region-embeddings backfill stopped selecting
    false-positive items**, starving the FP centroid store
    (`build_region_fp_centroids`) of its inputs — the classic
    VLM-rejected/human-marked-FP hard negative was never embedded.
    Selection now matches `state in [accepted, false_positive]` (like
    every other ported W8 reader); the representative crop falls back to
    the highest-scoring FP box when there's no accepted one.
  - **Minor: `/stats/dataset`'s `region_detectors` agg counted boxes, not
    crops** — an item with 2 accepted boxes from the same detector
    counted twice. Added `reverse_nested` so a crop counts once
    regardless of how many of its boxes match.
  - **Guard test gaps:** `tests/test_no_legacy_region_scalars.py` was a
    no-op for `export_single_class_rows.py`'s `f = self.fields` local
    alias, and missed `get_region_fields().<attr>` inline calls and bare
    wire-name string literals. Strengthened to catch all three (still
    excluding a legitimate wire-name collision with a Pydantic model
    field name in `regions_edit.py`).
- **W8-cleanup Items 1-2: seven production files silently read retired
  item-level region scalars instead of `region_boxes`.** The current
  box-list worker only ever writes per-item `region_bbox_norm`/
  `region_score`/`region_detector`/`region_text*`/`region_detected_at`/
  `region_candidate_*` on the pre-W8 `PUT /crops/{id}/region` write chain
  (unchanged this pass); every other reader of those fields was silently
  scoring/filtering/aggregating against permanently-empty data for any
  item processed under the current pipeline. Ported off them, onto
  `region_boxes` nested queries/reads:
  - `scripts/curation/backfill_region_embeddings.py` (selection + crop
    bbox now from an accepted box; picks the highest-score one as the
    interim single-embedding representative — per-box embeddings are
    Item 5, not done this pass).
  - `region_eval.py` (`region_record` → `region_records`, one record per
    box; a box-less item falls back to the item-level `region_status`,
    which the worker still writes). Removed
    `test_unknown_frame_is_refused` / `test_cli_unknown_frame_exits_3`:
    `region_boxes` entries are always source-frame (every writer
    projects before appending), so the frame-refusal scenario they
    exercised is now structurally impossible.
  - `review_queries.py`'s `regions` review tab (has-a-box / rejected-
    candidate / text-search clauses; `region_reason()`'s rejection
    reason now reads the item's rejected box).
  - `regions_fp.py`'s `GET /regions/clusters` cluster-membership filter.
  - `export_single_class_rows.py`'s region-mode row collector (every
    accepted box on an item now becomes its own label line/row entry,
    not just the first — a natural side effect of reading the list).
  - `stats.py`'s `/stats/dataset`: `region_detectors` (now a nested agg),
    `region_boxed`, and `regions_validated_by_human`'s "drew a box"
    clause.
  - `regions.py`'s `GET /regions` browse + `GET
    /regions/training_candidates` (default filter, min/max score,
    detector, text search, all five training-cohort modes, and the
    `region_detected_at` sort — now a nested sort with `mode='max'`).
    `cluster_id`/`cluster_subid`/`cluster_distance` deliberately left
    item-level and unchanged: still actively written by the region-FP
    clustering job (Item 5's per-box clustering wasn't attempted this
    pass, so there is nothing stale to port here).
  - `PATCH /crops/{id}/region_meta` / `POST /regions/batch_status`:
    ported onto `region_boxes.boxes_with_status` (new
    `region_writes.human_status_box_write`) rather than deleted — both
    keep a legitimate whole-item purpose. Reopens a verifier-rejected
    candidate box on a human CONFIRM (the pre-W8 candidate-promotion
    reversal `boxes_with_status` doesn't do on its own) and keeps the
    legacy per-item mirror fields (`bbox_norm`/`score`/`detector`/...)
    `wire.py` still serves additively in sync with the box list instead
    of letting them go stale.
  New `tests/test_no_legacy_region_scalars.py`: a scoped ratchet guard
  (see its module docstring for exactly what it does and does NOT cover)
  against these eight files regressing back to the scalars just removed
  from each.

  (The deletions this entry deferred, and the legacy mirror fields, landed in
  the Items 3-6 entries below.)

### Added

- **W5: test a draft on stored crops.** `POST /prompt_packs/test` and `POST
  /region_profiles/test` run a draft or saved pack / profile / VLM endpoint
  against crops already in the project and return what the worker would
  decide, without writing anything.
  - Pack test: the production VLM labeler runs on the chosen crops through
    the one VLM gate (mode `test`); the response carries the exact request
    text and reply (a capture of the worker's own call, not a copy of its
    prompt code), whether the reply parsed, and per crop the parsed answer and
    the `ItemDoc` the worker would write.
  - Profile test (one crop): the detector leg (Triton) and the segmenter leg
    (with mask polygons), each with every candidate, whether it was selected
    and why it was dropped (floor / NMS / cap), using the worker's own
    selection; an optional `verify` leg sends the selected boxes to the VLM.
    `preview_basis` says whether VLM verdicts or the plain selection decided
    what is accepted in the returned `preview_item`.
  - Guards: read-only (nothing is indexed, updated or enqueued), project
    scoped (a crop id from another project is `crop_not_found`), at most 4
    concurrent segmenter calls and 2 concurrent VLM runs
    (`429 test_busy`), a 60 s bound (`504 test_timeout`), and a crop cap
    (`422 too_many_crops`).
  - New error codes: `crop_not_found`, `test_busy`, `test_timeout`,
    `vlm_transport_error`, `no_box_to_verify`, `too_many_crops`, `pack_invalid`,
    `profile_invalid`, `segmenter_error`, `detector_error`; `ConfigErrorDetail`
    gains `crop_ids`.
  - The segmenter service accepts `return_masks` and returns a simplified
    `mask_polygon` (at most 256 points) per candidate.
  - Not implemented in the profile test: the OCR text-hint leg and the
    `read_text` leg. A profile that reads text previews boxes only; its text
    is left to the worker.
- **W6: the wheel example, offline and live.**
  - `make sample-coco-cars` (60 CC BY COCO car images, pinned by
    `scripts/datasets/manifests/coco_car_60.json`; the manifest itself is
    generated on a host with network access and is not yet committed),
    `examples/bakeoff/vehicle_wheel/profile.json`, and a `max_regions_per_item`
    of 4 on the `vehicle_wheel` region profile example.
  - `tests/integration/test_wheel_example_e2e.py`: create a project through
    `POST /curation/projects`, import the fixture through `/datasets/imports`,
    activate the example profile and pack through the config routes, run the
    region worker, export wheels; asserts the `default` project is never
    written and that class identity holds by name at every hop (fakes only at
    the OpenSearch, Triton, segmenter and VLM boundaries).
  - `scripts/examples/wheel_example_live.py` and a walk-through in
    `docs/CURATION.md` for the live stack (not run in CI).
- **Import fixture tooling** (`make sample-coco-import`).
  `fetch_coco_subset.py` gains `--val-only` and `--negatives N` (frames with
  no box of the chosen classes; their other annotations stay in
  `coco_gt.json`, and crowd boxes are now kept in it, flagged `iscrowd`).
  `scripts/datasets/build_import_fixture.py` writes four layouts of one
  dataset (`yolo/`, `coco/`, `yolo_region/`, `yolo_region_only/`) and a
  `FIXTURE.json` of expected counts and issues, checked against the real
  dataset scanner in tests. The wheel boxes in the region layouts are
  synthetic geometry derived from car boxes, not annotations.
- **Import review and browse.**
  - `GET /review/imported` lists validated labels a dataset import wrote, with
    `import_id` and `dataset_split` filters and a served empty reason
    (`/review/tabs` also serves `empty_state.has_imported_labels`).
  - `GET /crops` gains `import_id` (labels or proposals of that import),
    `dataset_split`, `on_negative_frame` and `proposed_by_import`.
  - `GET /stats/dataset` gains `validated_by_import`, `labeled.by_import` and
    `regions.{by_import,verified_by_import,validated_by_import}`. An import no
    longer counts as the VLM in `regions.verified_by_vlm`, and an imported
    label is no longer in `labeled.other`.
  - The item wire serves `origin_project`, `origin_item_id`, `origin_image_id`,
    `origin_split`, `combine_conflict`, `combine_conflict_origins` and
    `combine_merged_origins`.
  - `eval_regions_vs_gt.py --import-id` scores exactly the frames of a
    dataset import (cohort read from the import's entries route; ground truth
    from the dataset's label files).
- **W8-cleanup Items 5-6: per-box embeddings, clustering and FP, and row
  shapes** (`docs/design/openprocessor_internal/any_domain_plan.md`
  W8.10 / W8.12):
  - `region_box_embeddings` (nested sibling of `region_boxes`):
    `[{box_id, bbox_norm, embedding}]`, one PE vector per accepted or
    `false_positive` box; `bbox_norm` is the geometry the vector was
    computed from, so a box a human moved is recognised as stale and
    re-embedded. Written only by the worker embed stage (after the bulk
    write, keyed to the final box ids) and `scripts/curation/
    backfill_region_embeddings.py` (every missing box; resumable), through
    `write_box_embeddings` (OCC; never touches the box list or revision).
  - Region clustering is over boxes (`clustering/region_box_rows.py`,
    `region_box_clustering.py`, `region_cluster_jobs.py`):
    `cluster_id` / `cluster_subid` / `cluster_distance` live on each box;
    the KMeans partition reads accepted boxes, `build_region_fp_centroids`
    is fed by false-positive boxes only, `auto_assign_fp_from_centroids`
    flips matching boxes to `false_positive` and re-derives the item
    status (a sibling accepted box keeps the item `detected`). The AHC
    core is shared with item refine (`refine_members`). The guard on
    automated writers is one definition (`human_final_clauses`): a
    human-final item (human label source / verifier, or validated) or a
    locked box is never touched. Deviation from the plan: these writes are
    Python OCC mergers over `boxes_write_fields`, not painless scripts, so
    one `derive_status` stays the only status implementation.
  - `ensure_items_region_boxes_fields` (one `_region_boxes_mapping()` behind
    both the index body and the ensure step) and
    `ensure_items_inner_result_window` (raises
    `index.max_inner_result_window` to `limits.max_boxes_per_write`, never
    lowers it).
  - Row shapes (`region_rows.py`, `RegionRowPage`): `GET /regions`,
    `/regions/training_candidates`, `/regions/suspected_false_positives`,
    the representatives of `GET /regions/clusters` and the items of the
    batch routes are rows — the full wire item plus `region_box_id` (`null`
    for an item-level row). A box-selecting request is one row per matching
    box (matched boxes are asked of OpenSearch via nested `inner_hits`);
    `total` counts items, new `total_rows` counts rows. `GET /regions`
    gains the `box_state` filter; cluster cards gain `size` (items),
    `box_count` (boxes), `representatives` and `representative_box_ids`;
    `POST /regions/batch_box_state` returns one row per targeted box.
    The training modes `detector_blind_spots`, `low_conf_correct` and
    `false_positives` are per box; `disagreement` and `human_corrected`
    per item. The suspected-FP route scores and pages boxes.
  - The review `regions` tab gains the `has_rejected_box` option
    (`region_rejected_count >= 1`, whatever the item status); `verify_rejected`
    is relabelled "Items with only rejected boxes".
  - Export: the region stratum key is the first accepted (positive) or
    `false_positive` (hard negative) box's cluster.

- **W9 VLM model selection: a registry of VLM endpoints, a per-project `vlm`
  axis, a local model catalog, and one place every model choice is served.**
  See `docs/design/openprocessor_internal/any_domain_plan.md` W9.
  - **Endpoint registry** (deployment-wide, stored in `op_global_configs`,
    never per project): `GET/POST /curation/vlm/endpoints`,
    `GET /vlm/endpoints/schema`, `POST /vlm/endpoints/validate`,
    `GET/PUT/DELETE /vlm/endpoints/{name}`, `.../revisions[/{revision}]`,
    `POST .../{name}/clone`, `POST .../{name}/probe`. Every save is a new
    immutable revision (numbers are never reused); a probe (synthetic
    images only) records the served model root, context length, image
    cost, image cap and JSON-mode support, and belongs to the revision and
    body it tested. The `env` built-in (`OP_VLM_URL`/`OP_VLM_MODEL`) is listed
    first, read-only.
  - **Activation per project** (`/curation/projects/{project}/vlm/endpoints/
    active`, `.../{name}/activate`, `.../active/rollback`, `.../deactivate`),
    `PUT /settings` `defaults.vlm`, and a per-run `?vlm=`
    (+ `acknowledge_external`) on `/vlm/label_batch`, `/vlm/verify_regions`,
    `/vlm/verify_region_batch`, `/vlm/region_visible_batch`,
    `/vlm/label_cluster/{cluster_id}`, `/pipeline/auto_label` and
    `/pipeline/auto_label/start`. All of them go through ONE gate
    (`enforce_vlm_gate`); `tests/curation/test_vlm_selection_paths.py`
    walks each with an input that must be refused. `/start` pins the
    resolved `(name, revision)` into the job.
  - **Hot switch**: the detection worker follows a project's VLM at its
    quiesce points (queues drained) from one pinned registry store shared by
    every project; an activation, a re-probe or a rollback swaps the
    labeler, a new revision of the active endpoint changes nothing until it
    is activated.
  - **Safety**: URL policy (`vlm_url_policy`) refuses this stack's own
    services, link-local / metadata / unspecified addresses in any notation,
    for the literal host and every resolved address; keys are references
    only (`secret:<slug>` files under `./secrets/vlm`, written by
    `openprocessor vlm key set <slug>`), never stored, served or logged;
    no client to an endpoint follows a redirect; an endpoint outside this
    deployment needs an acknowledgement (`OP_VLM_EXTERNAL_POLICY=deny`
    refuses them outright) that is recorded per `name@revision`.
  - **Pairing** (`vlm_pairing_issues`): context-size estimate per labeler
    call, the server's own image cap, multi-box and text-reading
    verification, JSON mode; it runs on VLM activation, pack activation,
    profile activation, per-run selection, and a combined `PUT /settings`
    pairs with what the request will change (not what it replaces).
  - **Local model catalog** `examples/vlm/catalog.tsv`, read by the
    installer/CLI's bash and by `src/services/labeling/vlm_catalog.py`;
    `GET /curation/vlm/catalog`, `GET /vlm/local`,
    `POST /vlm/local/select` (records the DESIRED model; the API never
    restarts vLLM), `DELETE /vlm/local/select`; and the host CLI
    `openprocessor vlm status|use <id> [--force] [--yes]|apply|probe`
    (fit check, training-lock and pause handling, `.env` rewrite with
    restore on failure, wait for the new model, probe, unpause).
  - `GET /config/vocabulary` serves a `model_choices` table
    (`src/services/curation/model_choices.py`) and its `vlm` block comes
    from the registry; `GET /methods` gains a `vlm` axis with each
    endpoint's status, locality and acknowledgement flags;
    `GET /regions/vocabulary` offers every endpoint's resolved model as a
    verifier.
  - Items gain `vlm_endpoint` and `vlm_model` (which endpoint and resolved
    model answered), stamped per task at call time; `vlm_prompt_pack` is
    now on the item wire.
  - `clone_settings` gains the `vlm_activation` axis (an acknowledgement is
    never copied); global SSE event `vlm.changed`.
  - Compose: the `vlm` service is parameterised by `VLM_*` (defaults
    reproduce the previous command argument for argument);
    `yolo-api`, the detection worker and the auto-label worker mount
    `./secrets/vlm` read-only; `SECURITY.md` records the SSRF residual risk.
- **W10.11 reconcile.** Importing a different dataset version over images an
  earlier import labeled removes the earlier import's items the new version no
  longer has, unless a human or a holdout freeze touched them, a box the
  dataset still has (even one mapped to `skip`) matches them, or the frame has
  no label file. The whole document is kept in the new import's ledger row and
  undoing that import reinstates it. Region boxes written by an earlier import
  are not reconciled. Wire: `items_reconciled_removed` on the import report and
  `items_reinstated` on the undo report (`contracts/openapi/curation.json`).

- **P4 combine projects: `POST /projects/combine` builds a new project from
  1 to 8 existing ones.** `/projects/combine/preview` (writes nothing; returns
  errors, warnings, `suggested_mapping`, counts, duplicate and conflict
  numbers, bytes to link and a `preview_sha`), `/projects/combine` (start,
  `expected_preview_sha`, `202 {job_id, target}`), `/projects/combine/{job_id}`
  and `/cancel`, `/resume`; progress is also published as `combine.progress`.
  The sources are only read (bound read-only); the target is `building` while
  it fills, then `active` (`failed` on an error; deleting it is a complete
  undo). `src/services/projects/combine/` plus
  `dataset_import/project_source.py`, W10's project reader (a source project
  as a `ScanEntry` stream).
  - Class identity: each source class maps to a target class BY NAME with
    W10's `map` / `create` / `skip` / `region` rows and completeness rule
    (`unmapped_class`, `mapping_target_invalid`); the target owns its ids and
    nothing numbered in a source (class ids, class-id history, clusters)
    crosses. `tests/integration/test_class_identity_combine.py` extends the
    identity E2E through combine, export, remap, promote and predict.
  - Dedup by content: byte-identical images (imohash candidate, full sha256
    confirmed) are copied once from the first-listed source; boxes of the
    other copy merge by IoU and target class (human > import > VLM > model;
    ties keep the priority source), and a box with a different class keeps the
    priority label and is flagged `combine_conflict` (new
    `GET /review/*?combine_conflict=true` filter; the `all` tab includes them).
  - Provenance: `import_ids` = the job, `origin_project` / `origin_item_id` /
    `origin_image_id`, `label_source` preserved; upload files are hard-linked
    into the target. Frozen test splits are kept by union
    (`holdout: preserve_union`, with a freeze record) or recomputed (warns).
  - Jobs are file-backed under `OP_COMBINE_JOBS_DIR`, chunked
    (`OP_COMBINE_PAGE_SIZE`), reconciled to `interrupted` on startup and
    resumable from the persisted plan; a live combine marks its source and
    target projects busy.
  - `create_project` gains `origin` and `activate=False`, and a public
    `finish_building`.
- **W10 dataset import: `/datasets/imports` (preview, start, status, cancel,
  list, resume, undo), archive uploads and the OpenProcessor-export reader.**
  A chunked, persisted, resumable importer on the shared jobs volume
  (`dataset_import/{prepare,runner,chunk,store,undo,upload,op_export}.py`):
  - Class identity is the name in the project's registry; every dataset class
    needs a `map`/`create`/`skip`/`region` decision, pinned in `mapping.json`
    and consumed (not re-resolved) on resume. `import_key` (project, source
    hash, name-based mapping, write-affecting options) makes a repeated
    request idempotent (`reused`); one import per project at a time.
  - Labels are written through `class_label_update` / `ItemLabel.imported`; a
    human edit between plan and write still wins (the merger re-checks the
    lock inside the OCC write). A write-ahead ledger keeps `created` vs
    `updated` truthful across a mid-chunk crash; undo restores each class
    snapshot or region `edit_history`, deletes created items (and crops),
    deprecates created classes, and a second undo reports zeros.
  - Negatives, splits, `test` holdout freeze, `processing: propose` (the
    shared `detect_items` path), region class labels with `parents: detect`,
    and backpressure on the region worker (`OP_DATASET_IMPORT_MAX_PENDING`).
  - Uploads: only regular files and directories, member-count / bytes-written
    / compression-ratio caps, content-addressed extraction, 413 on the stream
    cap; every path is checked after symlink resolution.
  - A thin `scripts/curation/import_labeled_dataset.py` client replaces the
    old labeled mode. New env vars are documented in `env.template`.
- **W10 unified `POST /reprocess`** (scopes `detect|region|vlm|embed`)
  replaces the requeue route, `clear_detection` and the retry endpoints;
  larger detect/embed runs are file-backed jobs. `ActivationImpact` gains
  `suggested_reprocess`.
- **W10 export**: negative frames, split pinning and the frozen test-holdout
  record; items and regions carry `locked` / import provenance on the wire.
- **W10 dataset import (earlier slice): the lock rule, class-name mapping.**
  See `docs/design/openprocessor_internal/any_domain_plan.md` W10 for the spec.
  - `src/clients/occ_locks.py` (new): `is_locked_class` / `is_locked_box`
    / `is_locked_item` / `_is_locked_marker` — the lock rule. Replaces
    `is_human_owned_class` (superset semantics: also locks validated
    imported labels and `test_holdout` items). Re-ingest and
    `/vlm/label_batch` now respect it.
  - `src/services/curation/class_label.py` (renamed from
    `human_label.py`): `ItemLabel` (`.human()`/`.imported()`),
    `class_label_fields()`, `class_label_update()` — the single writer
    every human AND dataset-import class-label write goes through
    (`tests/test_class_label_single_writer.py` gates it).
  - New `src/services/curation/dataset_import/` package: `scan.py` /
    `yolo.py` / `coco.py` (format detection + reading), `mapping.py`
    (`suggest_mapping`/`resolve_mapping` — class mapping is always by
    NAME, never by index; exported for P4's combine-projects wave),
    `issues.py` (the served issue catalog).
  - `tests/integration/test_class_identity_e2e.py`: two YOLO fixtures
    with the same class names in different `data.yaml` index orders (one
    with an extra class) import → export (dense remap) → stub-train
    (`class_remap.json`) → promote (`labels.txt`) → predict, asserting
    `(class_id, class_name)` pairing at every hop.
  - `src/services/projects/busy.py`'s `_dataset_import_jobs()` (the P2
    busy-inventory hook) reports a project's live import.

### Changed

- **W9 (wire changes; see the Cropwright delta list).** `region_verifier`,
  `text_engine_version` and the class `detector`/`labeler` provenance now
  record the resolved model of the endpoint that ran (the probe's model
  root), not the process's `OP_VLM_MODEL`. `GET /models/status` VLM rows are
  one per registered endpoint with `kind: "vlm"` (was `external`), named by
  endpoint, with `active` and `active_in` (the bound project only; other
  projects' use is on `GET /vlm/endpoints`). The `vlm` compose service
  starts through a shell entrypoint so one file serves every catalog model.
  `POST /pipeline/auto_label` now also refuses a bad `?vlm=` when no VLM
  stage runs, as `/start` does. `GET /health` and `/curation/health` report
  the active endpoint.
- `DetectedItem` (`item_doc.py`) gains an optional `label: ItemLabel`
  field; `build_item_doc()` applies `class_label_fields(item.label)` on
  top of the detector-class defaults when set (`None` is a no-op for
  every existing caller).
- `confident_class_sources()` (`ingest_class_sources.py`) now includes
  `LABEL_IMPORT_CLASS_SOURCE` (`external_label`).
- Re-ingest keeps a locked item's whole class state (`class_source`,
  `class_validated`, `test_holdout`) -- fixes #31; a pruned `names` map with
  `nc == max + 1` is accepted.

### Removed

- **W5: the render-only behaviour of `POST /prompt_packs/test` and `POST
  /region_profiles/test`.** The old handlers rendered the draft's prompts, or
  its effective legs and validation report, and never touched a crop; the
  routes now run on stored crops (see Added), with new request and response
  models, and the old `PackTest*` models and the profile route's
  `RegionProfileValidateRequest` body are gone from them.
- **W8-cleanup Items 4-6 (breaking, no back-compat): every item-level
  per-box region scalar is gone** — from `RegionFields` (`bbox_norm`,
  `bbox_frame`, `bbox_correct`, `score`, `confidence`, `source`, `detector`,
  `detector_version`, `text*`, `candidate_*`, `embedding`, `cluster_id`,
  `cluster_subid`, `cluster_distance`, `*_legacy` bbox/score), from the
  items mapping, from `boxes_write_fields` (it no longer mirrors the
  representative box onto the item; the item-level `rejection_reason`
  mirror stays, only for an item with no accepted or false-positive box),
  and from the wire: `region_bbox_norm`, `region_bbox_frame`,
  `region_bbox_correct`, `region_score`, `region_confidence`,
  `region_detector`, `region_detector_version`, `region_source`,
  `region_text` / `region_text_raw` / `region_text_confidence` /
  `region_text_source` / `region_text_engine_version` / `region_text_vlm` /
  `region_text_ocr` / `region_text_disagreement` / `region_text_choice` /
  `region_text_vlm_invalid`, `region_candidate_*`, `region_cluster_id` /
  `region_cluster_subid` / `region_cluster_distance`,
  `region_bbox_in_parent`, `region_candidate_bbox_in_parent` and the
  item-level `region_thumbnail_url` (106 item keys now). Nothing in this
  repository reads them: the data is an element of `region_boxes[]`
  (`bbox_in_parent`, `thumbnail_url` per box). The `crop.region_verified`
  event carries `region_count` instead of `region_text`. The worker no longer
  mirrors a candidate onto the item, and its legacy detector fallback is
  gone.
- The legacy repair tools `region_provenance_restore` /
  `scripts/curation/restore_region_provenance.py`, `region_validation_repair`
  / `scripts/curation/repair_region_validation.py` and
  `cascade_detect.region_provenance` (fresh build, nothing to repair);
  `rederive_region_text.py` now re-derives per box.
- The VLM reply keys `region_bbox_correct` / `region_confidence` /
  `region_text` are unchanged: a fixed protocol of the prompt packs
  (`REPLY_*_KEY`).
- `tests/test_no_legacy_region_scalars.py` is now a full-repo guard over
  `src/` and `scripts/` (AST: attribute access on any `RegionFields` value
  including locals, parameters and inline `get_region_fields()`, plus
  wire-name literals), with a two-entry allowlist: the VLM reply keys in
  `region_overlay.py` and the served review-sort id `region_score`.
- **W8-cleanup Item 3 (breaking, no back-compat): the legacy single-box
  routes `PUT /crops/{id}/region` and `PUT /crops/batch_region` are
  deleted outright (no 410), with their whole write chain in
  `region_writes.py` (`region_box_write`, `region_box_doc`,
  `region_confirm_doc`, `same_box`, `candidate_promotion`,
  `human_status_fields`, the `candidate_*` helpers, `fp_cluster_fields`,
  `RegionWriteError`) and the dead pre-W8 worker write builders
  (`verify._region_write_doc` / `_region_reject_doc` /
  `candidate_reject_doc` / `_verify_with_vlm`, `no_verdict.
  cascade_no_verdict` / `no_verdict_reject_doc` and the process-wide
  cascade counter). Box edits go through `PUT /crops/{id}/regions` /
  `PUT /crops/batch_regions` / the per-box routes. `ItemRegionRequest` /
  `ItemBatchRegionRequest` are removed from the OpenAPI contract.
  The one-off same-box-confirm repair tool (`region_provenance_restore.py`
  - `scripts/curation/restore_region_provenance.py`) is deleted with the
  route whose bug it repaired: it only restored detector provenance on
  legacy scalar docs, and a same-box confirm on the box routes now keeps
  provenance (tested below); a fresh build has no such data to repair.
  Coverage migrated, each test proven red against a mutation: same-box
  confirm (provenance kept, stored coordinates kept, within float noise,
  in the parent frame), a moved box is human geometry, accepting a
  false-positive box, the rejected-box reversal (whole-set confirm and
  per-box accept, provenance kept, undoable), parent-frame projection,
  bbox validation, undo.
- **W9: the detection worker's `--vlm-url` flag and the process-wide
  `VlmLabeler` singleton** (`_get_vlm_labeler._insts`). The `env` built-in
  endpoint (`OP_VLM_URL`) is the one remaining environment path; every
  labeler is built by `vlm_factory`.
- **W10 (breaking, no back-compat): `POST /import_labels` and
  `/import_labels/batch`, deleted outright (no 410).** Importing an
  already-labeled dataset is `POST /datasets/imports`. `src/services/curation/
  label_import.py` (the parallel, non-OCC item writer these routes used)
  is deleted entirely, along with `IngestBatchItem.label_txt_path`,
  `IngestBatchRequest.label_source`/`detect_mismatches`, and the
  matching response fields (`labels_imported`, `mismatches`,
  `missed_labels`, `unmatched_detections`, `disagreements`). The
  `labels_confirmed` OpenSearch index/mapping stay (mappings are never
  dropped) as documented legacy — nothing writes it anymore.
- **W4 region-profile CRUD and vocabulary.** Full per-project region-profile
  lifecycle mirroring W3's pack CRUD:
  `src/services/config_store/{profiles,profile_validation}.py`,
  `src/routers/curation/{_region_profile_models,region_profiles,
  config_vocabulary}.py`, `src/services/curation/region_impact.py`.
  Routes: `GET/POST /region_profiles`, `/schema`, `/validate`,
  `/validate_segmenter_prompt`, `/test`, `/{name}`,
  `/{name}/revisions[/{revision}]`, `/{name}/clone` (`from_project`
  read-only, pinned by a test mirroring W3's), `PUT/DELETE /{name}`,
  `/active`, `/active/impact`, `/{name}/activate`, `/active/rollback`,
  `/deactivate`; `GET /config/vocabulary`.
  `src/services/training/promoted_models.py` (moved off
  `routers/curation/models.py` in the W3 pass) backs the new
  `detector_model_not_shared` / `detector_model_other_project` /
  `detector_model_classes_unmapped` sharing checks in
  `profile_validation.py`, using `model_classes.py`'s by-name matching.
  `region_impact.py` aggregates the items index by `region_profile` (+
  revision) plus validated/pending counts for the activation-impact
  response; per glue G2, `ActivationImpact` ships WITHOUT
  `suggested_reprocess` (W10 had not merged when this wave was built --
  whichever of W4/W10 merges second adds the field per the coordinator's
  merge-order call). `regions_requeue.py` / `region_requeue.py` /
  `reprocess.py` are untouched, per G2.
  `pipeline_params.py`'s `DETECTION_PROFILE_REJECTED` reworded off
  `OP_REGION_PROFILE` (E7) to name the config-store activation route.
  Every new route registered in the leak-sweep, with its own
  PREPARE-resets-to-revision-1 hook mirroring W3's.
- **W3 prompt-pack CRUD.** Full per-project prompt-pack lifecycle on top
  of W2's config store: `src/services/config_store/{packs,pack_validation}.py`,
  `src/services/config_store/activation_view.py` (shared active-config
  response builder for packs and, later, region profiles),
  `src/routers/curation/{_prompt_pack_models,prompt_packs}.py`. Routes:
  `GET/POST /prompt_packs`, `/schema`, `/validate`, `/test`, `/{name}`,
  `/{name}/revisions[/{revision}]`, `/{name}/clone` (with the one
  legitimate cross-project read in this wave, `from_project`, bound
  read-only and pinned by a test), `PUT/DELETE /{name}`, `/active`,
  `/{name}/activate`, `/active/rollback`. `REPLY_KEY_CONTRACT` and
  `FORMATTED_PLACEHOLDERS` added to `vlm_prompts.py`; the W8 list-shape
  multi-box pairing check (`pack_multi_region_keys_missing`) is a
  warning everywhere except activation pairing, where it is a
  never-bypassable error. `CLONEABLE_AXES` gained `prompt_packs`
  (every stored pack, current revision only) with a matching
  `_clone_prompt_packs` in `src/services/projects/clone.py`.
- **W4 prep: promoted-model discovery moved to a service module.**
  `src/services/training/promoted_models.py` (`discover_promoted_models`,
  `project_owns_model`) moved out of `src/routers/curation/models.py` so
  service code (region-profile validation) can use it without importing
  a router; `models.py` re-imports both under their old private names.
- **W8 multi-box regions (partial, foundational slice).** Laid the core
  storage primitives for the per-item region-box list
  (`src/services/curation/region_boxes.py`): `RegionBox`, `read_boxes`,
  `boxes_write_fields`, `next_box_id` (never reuses an id after a delete),
  `derive_status` (fixed accepted > false_positive > proposed > rejected >
  empty precedence), `box_query`/`has_any_box_query` nested-query helpers,
  and `BOX_STATES`. Added the new `RegionFields` attributes for the list
  and its item-level summary fields (`region_boxes`, `region_box_embeddings`,
  `region_count`, `region_rejected_count`, `region_max_score`,
  `region_set_complete`, `region_revision`, `region_box_seq`,
  `region_boxes_migrated_at`, `region_legacy_scalars`).
  Added the served per-box `box_states` vocabulary with a semantic `tone`
  field (W8.7 pin) to `GET /regions/statuses`. Added the served,
  operator-tunable write-size abuse guard `region_max_boxes_per_write`
  (env `OP_REGION_MAX_BOXES_PER_WRITE`, default 500), served on
  `region_profile.limits.max_boxes_per_write` (`/health` and
  `/regions/vocabulary`).
  The worker pipeline rewrite (candidate selection, numbered VLM
  overlay, verdict-to-storage) landed in the later "W8 pipeline wiring"
  entry below; removal of the old scalar routes/fields, embeddings, and
  clustering remain open (W8c) — see the handback report.
- **W8a multi-box region human edit routes.** New, additive routes
  alongside the existing single-scalar ones (legacy fields/routes NOT
  removed this pass -- the worker pipeline still writes them
  exclusively; see the handback report):
  - `PUT /crops/{crop_id}/regions` -- sets the full per-item box list,
    sibling-preserving (an element with only `box_id` leaves that box
    untouched); `box_id: null` mints a new box defaulting to `accepted`
    when `state` is omitted (W8 pin 2); `frame: "parent"` projects into
    the source frame server-side (W8 pin 1); optional `region_status`
    applies a whole-set status to the built list in the same write (W8
    pin 3; Enter confirms only `proposed` boxes, never boxes already
    settled); a stale `expected_region_revision` is 409
    `region_conflict` (current revision + box ids + item); over
    `region_profile.limits.max_boxes_per_write` is 422 `too_many_boxes`.
  - `PUT /crops/batch_regions` -- same new-boxes-only semantics across
    many crops (`box_id` must be `null`, else 422 `box_id_in_batch`).
  - `PATCH /crops/{crop_id}/regions/{box_id}` -- per-box `state`/`text`
    patch; every sibling box is left untouched (per-box states persist
    independently).
  - `POST /regions/batch_box_state` -- one state on many `{crop_id,
    box_id}` targets across items (region-gallery triage), never
    touching a target's sibling boxes (contrast `batch_status`, which
    flips every box of each item).
  - `src/services/curation/region_boxes.py` gained `apply_put_boxes`
    (the sibling-preserving merge) and `boxes_with_status` (the W8.7
    whole-set table: `detected` accepts every `proposed` box and 422s
    `no_boxes`/`no_accepted_box` when empty/still-empty-of-accepted;
    `false_positive` flips every box; `verify_rejected` rejects every
    box with `rejection_reason: human`; `no_region_visible` clears the
    list).
  - `serialize_item`/`ItemDoc` now carry `region_boxes` (list) plus the
    item-level summary fields `region_count`, `region_rejected_count`,
    `region_max_score`, `region_set_complete`, `region_revision`,
    additive alongside the existing per-box scalar wire keys.
  - New module `src/routers/curation/regions_boxes_edit.py` (kept
    separate from `regions_edit.py` to stay under the 700-LOC module
    ceiling); added to `tests/curation/test_cross_project_leak.py`'s
    route/body/prepare maps.
  - **Not done** (deferred to W8b/W8c, see the handback report):
    deleting the legacy scalar `RegionFields` attrs/mappings/routes,
    `test_no_legacy_region_scalars.py`, and updating
    `POST /crops/{id}/region/undo` to restore the box list (pin 4) --
    undo still only restores the legacy scalar snapshot today.
- **W8b multi-box region infrastructure (candidate selection, VLM
  overlay, verdict-to-box mapping) — standalone, NOT yet wired into the
  worker's streaming pipeline.** `src/services/detection/
  region_candidates.py` (new): `select_region_candidates()` — floor /
  deterministic tie-break / greedy class-agnostic NMS / cap over a list
  of `RegionCandidate`, the one function every candidate leg (detector,
  segmenter, text-hint re-pass) and `POST /region_profiles/test` will
  use once wired. `src/services/labeling/region_overlay.py` (new):
  `draw_region_overlay` (numbered red-rectangle tags, 1-based, one code
  path for N=1..N), `overlay_description`, `render_region_block`,
  `VlmBoxVerdict`, `box_verdicts`. **D-B (owner decision, 2026-09-26):**
  the pre-W8 flat VLM reply shape is dropped — list shape only (N=1 is a
  list of one); a reply lacking the list key raises
  `MultiRegionKeysMissingError` (`code=pack_multi_region_keys_missing`),
  not a flat-shape fallback. `scripts/curation/worker/verify.py` gains
  `TaskBoxInput` and `verdicts_to_boxes` — maps a combined reply's
  per-box verdicts onto a `list[RegionBox]` (every entry carries its own
  `box_id`, Cropwright C3/Q15), applying the sanity gate per box and the
  no-verdict retry/force-resolve split from the single-box cascade.
  **Superseded by the W8 pipeline-wiring pass below** — these primitives
  are now the live worker's only code path; this bullet is kept for the
  historical record of what W8b added standalone.
  `src/config/region_rejection.py` gains `REJECT_REASON_HUMAN`
  (a human reviewer's per-box rejection is now a labelled catalog
  entry); `src/config/region_state.py` gains `BOX_STATE_ROUTES`, served
  as `box_state_routes` on `GET /regions/statuses`.
- **W8 pipeline wiring: the multi-box primitives now drive the live
  detection worker end to end.** `scripts/curation/worker/runner.py`'s
  streaming stages (`stage_a_consumer`, `stage_a_sam_consumer`,
  `stage_b_combined`) now select N candidates per item
  (`select_region_candidates`, new `DetectionProfile` fields
  `region_nms_iou`/`max_regions_per_item`, the latter renamed from
  `region_max_candidates` and defaulted to 1 by the correctness pass
  below -- multi-box is opt-in per profile, never silently on), render
  one numbered VLM
  overlay per crop (`render_region_block`) instead of a single-box
  prompt, and map the reply's per-box verdicts onto `RegionBox` entries
  (`verdicts_to_boxes`) written via `boxes_write_fields` — every write
  path (`stage_b_combined`, the segmenter high-confidence skip,
  `accept_without_vlm`) now produces `region_boxes`/`region_count`/
  `region_revision`/`region_box_seq`, not the legacy scalar fields.
  `RegionDetector` gained `detect_multi`/`detect_batch_multi` (decode
  every anchor above the confidence floor, not just top-1, capped to
  300 before NMS); `SegmenterClient` gained `segment_multi` (the
  segmenter's HTTP response already returned every candidate; `segment`
  only ever kept the top one). `VlmLabeler.label_combined`/
  `label_combined_batch` take `region_bboxes_norm: list[...]` (was a
  single `region_bbox_norm`) and `VlmCombinedReply.region_boxes:
  list[VlmBoxVerdict]` (was flat `region_bbox_correct`/`region_text`/
  `region_confidence`); `vlm_prompts.py`'s built-in packs
  (`GENERIC_ITEM_PACK`, `GENERIC_REGION_PACK`) and the
  `examples/prompt_packs/vehicle_wheel.json` example were rewritten to
  ask for the nested `region_boxes` shape the parser now requires (a
  real gap from the W8b pass: the prompts still asked for the old flat
  shape while the parser demanded the new one).
  Deleted `scripts/curation/worker/combined.py` and
  `cascade.py::_process_crop` (dead: the streaming pipeline never had a
  legacy two-call cascade fallback; every candidate always went through
  one combined VLM call). Their test coverage was ported onto the real
  pipeline (`tests/curation/test_region_cascade_integrity.py`'s
  `_drive_worker` harness) rather than deleted outright, including a
  full re-port of `tests/curation/test_region_worker.py`'s per-routing-
  row cascade tests; a few rows describing pre-W8 intra-pass fallback
  behaviour (detector/verify reject -> immediately try the secondary
  segmenter in the same pass) were replaced with tests asserting the
  new, correct invariant instead: a combined-verify reject is terminal
  (`verify_rejected`) for that pass, not a same-pass fallback trigger.
  **Not done this pass** (see the handback report): deleting the legacy
  scalar `RegionFields` routes/fields (W8c), per-box embeddings/
  clustering/FP matching, undo-snapshot simplification to box-list-only,
  review-queue/stats/export per-box row shapes, and segmenter service
  `min_score`/candidate-cap config.
  **Correctness note (2026-09-27):** an independent review of this exact
  wiring found a blocker (a `pending_verification` item's stored
  candidate/sibling boxes were read from the wrong source and then
  discarded on write) and 8 majors (stale-revision/box-id reuse under
  concurrent writes, item-level verify/auto-confirm fields silently
  dropped, the region embedding could source a rejected box, multi-box
  silently on by default, a VLM text-echo filter and a text-free-profile
  leak fix each ported incompletely, two more packs still on the flat
  reply shape, and weak N>1 test coverage that let 5 of 6 targeted
  mutations survive the suite). All fixed in the pass documented under
  `### Fixed` below — this bullet's "every write path... now produces"
  claim above was accurate for the happy path only.
- **W8: explicit OpenSearch mapping for `region_boxes` /
  `region_box_embeddings`.** `_items_body()` now maps the W8 nested list
  and its sibling per-box-embedding field explicitly (fixed element-key
  properties, not dynamic-inferred), plus the item-level summary fields.
  No separate `ensure_items_*` step (stacks are re-created).
- **W8: `RegionBoxWire` gains `bbox_in_parent` and `thumbnail_url` per
  box** on the item wire (`region_boxes_to_wire`), so a client can render
  and link a box without a second geometry projection or an extra
  `crop_id` round-trip.
- **W2b: per-project configurable keymap.** `src/config/keymap_actions.json`
  (+ a pydantic model) is the action registry: contexts, groups, defaults,
  `modifiable`, and the wire grammar (combo syntax, locked keys, browser-
  reserved combos, `max_combos_per_action: 3`). Every project stores its
  own override map in its `configs` index; a project with no stored doc
  serves the built-in defaults (`is_default: true`). Routes (all
  project-scoped, no global alias): `GET/PUT {prefix}/keymap`,
  `POST {prefix}/keymap/validate` (dry-run, always 200), `POST
  {prefix}/keymap/reset` (all-or-listed actions). Every write is OCC'd
  (`expected_revision`/`If-Match`). The validator enforces the CW-K §3.1
  codes (unknown action, locked action/key, grammar, too-many-combos,
  browser-reserved, context collision, overlay-must-have-a-key) as 422
  `validation_failed`; a clash with a class hotkey is a separate 409
  `class_hotkey_conflict` with an explicit `unbind_conflicting_class_hotkeys`
  opt-in that clears the conflicting classes' hotkeys in the same write and
  echoes `unbound_class_hotkeys`. `reserved_hotkeys` is now derived from the
  active keymap (`RESERVED_HOTKEY_LETTERS` deleted); `PUT /classes/{id}`
  reports `hotkey_reserved` (422, with the blocking `actions[]`) and
  `hotkey_taken` (409) as typed `ConfigErrorDetail`. `config.changed` gained
  the `keymap` axis (event-only). `CLONEABLE_AXES` gained `keymap`
  (`clone_settings` copies the source's overrides, validated against the
  target's class registry -- a clash is dropped from the copy, never a
  silent unbind). W8's per-box actions
  (`review.region.accept_box`/`reject_box` on `y`/`r`, `box_edit.next_box`
  on `tab`, `box_edit.delete_box`) ship now, served `available: false` on
  a project with no region profile. Exported to
  `contracts/json/keymap_actions.json` via `generate_contracts.py`.
- **`op_global_configs`: the global (non-project-scoped) config store
  (W2 review M3, 2026-09-27).** `src/services/config_store/store.py`
  gains a sibling to the per-project `ConfigStore`: `global_configs_index()`
  (env `OP_GLOBAL_CONFIGS_INDEX`, default `op_global_configs` --
  mirrors `src.services.projects.registry.projects_index()` for
  `op_projects`), `GLOBAL_CONFIGS_INDEX_BODY` + `ensure_global_configs_index()`
  (idempotent create-with-mapping, wired into
  `startup_bootstrap_config_store_safe()` alongside the existing
  per-project index bootstrap), and `get_global_config_store()` -- a
  process singleton cached in its own dict (`_GLOBAL_STORE`, never
  conflated with the per-project `_STORES` cache), reusing
  `src.services.config_store.index`'s existing doc-id/OCC/revision
  primitives unchanged (they were already index-parameterized, not
  project-specific). It never consults
  `src.config.project_context.current_project` -- no project binding is
  required, and calling it while a project happens to be bound has no
  effect on which store it comes back as. This is the foundation W9's
  VLM endpoint registry (a `local_vlm:desired`-style global axis) builds
  on; no CRUD routes exist yet. The project guard needed no code change:
  `op_global_configs` is an unowned index by construction (not
  `op_projects`, not `op_prj_*`-prefixed), so it already passes the
  existing unowned-index rule -- readable/writable unbound, refused for
  a request already bound to a project -- the same shape
  `visual_search_*` already uses and the shape W9's global-router routes
  will run under.
  Tests: `tests/curation/test_global_config_store.py` (new) -- a global
  write is invisible through any project's own `ConfigStore` and vice
  versa (sharing one fake OpenSearch client), the global store requires
  no `bind_project`, it is a singleton regardless of bound state, and
  it's never the same object/index as a project store;
  `tests/projects/test_opensearch_guard.py::test_global_configs_index_is_a_legitimate_unowned_index`
  (new) covers the guard recognition explicitly, alongside the existing
  `op_projects` case. `tests/curation/_fake_config_opensearch.py`'s
  `_FakeIndices` gained `exists`/`create` for the new index-bootstrap
  test.

### Changed

- **W8 (breaking): `region_text` removed from `PATCH
  /crops/{id}/region_meta`.** D decision (owner, 2026-09-26): it was
  always a per-box value riding on an item-level route.
  `ItemRegionMetaRequest` no longer has the field at all
  (`extra='forbid'` 422s a stale client that still sends it, whether or
  not the profile reads text) — per-box text now goes through `PUT
  /crops/{crop_id}/regions` / `PATCH /crops/{crop_id}/regions/{box_id}`
  (W8a), which gained the same text-free-profile guard (422
  `region_text_disabled`) and human-provenance stamp
  (`text_source='human'`, `text_confidence=1.0`,
  `text_choice='human'`) per box that `region_meta` used to apply at the
  item level. No back-compat window.
- **W8 pin 4: `POST /crops/{id}/region/undo` restores the box-list
  snapshot, not just the legacy scalar.** `edit_history.py`'s snapshot
  set gained the per-item box-list fields alongside the pre-W8 per-box
  scalars (additive, not a replacement — the worker still writes only
  the legacy scalars this pass).

### Fixed

- **W3+W4 prompt-pack/region-profile CRUD fix pass, round 7 (independent
  Opus review, 2026-09-28): 1 blocker + 1 major (new, both introduced by
  round 6's `pipeline.py` 3-way split) + 1 minor test-quality gap + 1
  major (pre-existing, mirror of R6-2).** Fixes every finding of the
  round-7 section appended to
  `docs/design/openprocessor_internal/w3_w4_review_2026-09-28.md`:
  - **Blocker (R7-1, the worker's IVF auto-retrain self-trigger crashed
    on every run):** `scripts/curation/auto_label_worker.py`'s
    `_IVF_PIPELINE_PATH` still pointed at `pipeline:pipeline_auto_label`
    — round 6's split made that name the thin PUBLIC route wrapper,
    which has no `progress` parameter, while the worker always calls
    `pipeline_fn(opensearch=, progress=, **args)`. Every IVF centroid
    auto-retrain the idle worker fired ended `status: failed`, so
    centroids never refreshed and the worker re-fired (and re-failed) on
    every idle check. Fixed: point the constant at the internal
    `pipeline:_run_auto_label` instead. Regression:
    `tests/curation/test_r7_fixes.py` binds every pipeline path the
    worker can resolve (the IVF constant and `_run_auto_label`'s own
    `_pipeline_import_path`) against the worker's real call shape.
  - **Major (R7-2, with `prompt_pack` omitted and a legacy settings-doc
    default, the job ran a different pack than it echoed):** R6-1b's
    `(None, None)` re-resolution (dodging the store-active-pack TOCTOU)
    fired for EVERY omitted-pack case, including a legacy
    `settings.defaults.prompt_pack` override or a plain env/file
    default — neither of which has any staleness to dodge. The job's
    `summary`/echoed `prompt_pack` kept reporting the settings-doc name
    while the VLM labeler silently ran `active_prompt_pack()` (the
    env/file default) instead. Per-item `vlm_prompt_pack` stamps stayed
    correct (they read `labeler._pack` directly); only the job-level
    summary and operator expectation were wrong. Fixed: new
    `omitted_pack_is_store_active()` (`pipeline_params.py`) scopes the
    omitted signal to "the echoed name really is the config store's own
    active pack" — both `/start` and the direct-call branch in
    `_run_auto_label` now gate `prompt_pack_omitted` through it before
    passing it to `labeler_resolution_args`. Regression:
    `tests/curation/test_r7_fixes.py` (legacy-settings-doc-default case
    at both call sites, plus the store-active TOCTOU case still holds).
  - **Minor (R7-3, the production line applying R6-1b's `labeler_
    resolution_args` inside the job had no test driving the real
    execution path):** the landed R6-1b tests checked that `/start` sets
    the flag and that the helper maps it in isolation, but nothing drove
    the actual VLM stage through it — a re-implementation of the
    selection logic in `test_r6_worker_process_cold_store` stayed green
    even with the production call site reverted. Regression:
    `tests/curation/test_r7_fixes.py` runs `/start`'s real trigger args
    through `_run_auto_label(..., run_vlm=True)` for both the
    active-pack-switch and direct-call shapes, spying on the actual
    labeler instance obtained, plus a unit-level spy confirming the
    direct-call branch invokes `omitted_pack_is_store_active` at all.
  - **Major (R7-4, pre-existing, mirror of R6-2: clone copies the
    profile but not an env/file pack, and the target's fallback pack was
    never gated):** R6-2 fixed clone skipping PROFILE validation when
    the source has no real stored profile. This round's reviewer found
    the mirror: when the PROFILE axis is cloned but the source's PACK is
    an env/file default (`revision=None`, never written to the store —
    `_clone_activations` skips it), the gate's `pending_sibling` for the
    cloned profile was still the SOURCE's pack body, not the TARGET's
    actual post-clone fallback pack — so a valid source pairing (e.g. a
    full multi-box pack + a 3-region profile) could pass the gate while
    the target actually goes live with ITS OWN stripped pack under that
    same cloned 3-region profile, a pairing nobody checked. Fixed:
    `clone_activation_gate.py` gained `pack_will_be_cloned`, mirroring
    `profile_will_be_cloned`'s exact condition; when the pack won't be
    cloned, the profile-cloned branch validates against
    `resolve_prompt_pack()` bound to the target instead of the source
    body. Also closes Item 4's over-rejection Nit: the pack-only branch
    now returns early when the pack itself won't be cloned either (was
    previously always validating a pack body that would never land).
    Regression: `tests/projects/test_r7_clone_pack_mirror.py`.
  - Nits: `pipeline_public.py`'s OpenAPI `description` restored to
    describe the public contract (it had regressed to describing
    internals after the round-6 split); the internal notes moved to a
    comment. CHANGELOG's round-5 R5-2 entry corrected (it said the fix
    keyed off `prompt_pack is None`; the landed fix actually used the
    dedicated `prompt_pack_resolved` signal). Round-5's m-c/m-d gaps,
    previously undocumented, now noted under the round-5 entry below.
  - Landed as permanent tests: `tests/curation/test_r7_fixes.py`,
    `tests/projects/test_r7_clone_pack_mirror.py`.
- **W3+W4 prompt-pack/region-profile CRUD fix pass, round 6 (independent
  Opus review, 2026-09-28): 1 blocker (two halves) + 1 major + 4
  test-quality fixes.** Fixes every finding of the round-6 section
  appended to
  `docs/design/openprocessor_internal/w3_w4_review_2026-09-28.md`:
  - **Blocker (R6-1, both halves required together):** `/start` jobs run
    in the `auto_label_worker` container, a SEPARATE process from the
    API that received `/start` — round 4/5's fixes were validated only
    in-process, where the config-store snapshot is naturally warm/shared,
    which masked this entirely.
    - **(a) Cold store in the worker:** nothing on the job path ever
      refreshed that process's config-store snapshot, so a pinned
      `(name, revision)` resolved at `/start` time 404'd
      (`ValueError: unknown prompt pack`) the moment `_run_auto_label`
      (the renamed internal implementation, split from the public route
      below) called `_get_vlm_labeler` — for every VLM auto-label run on
      a stored pack, including an explicit `@rev` pin (broken since
      round 4's fix, not just this round). Fixed with a
      `get_config_store().ensure_fresh(opensearch)` at the top of
      `_run_auto_label`, scoped to `prompt_pack_resolved=True` (a
      `/start`-originated job trigger) — the synchronous public route
      runs entirely in-process and doesn't need it; adding it
      unconditionally there was proven, by a genuine
      `test_cross_project_leak.py` regression, to add a real (if
      TTL-gated) extra OpenSearch call with no correctness benefit.
    - **(b) The omitted-pack case still served an un-activated draft
      once the store is warm:** the job's `(active_name, None)`
      placeholder for an omitted `prompt_pack` only redirects to the
      pinned body while `active_name` is STILL the active pack —
      reactivating a different pack between `/start` and the VLM stage
      actually running (a window spanning the whole pre-VLM pipeline,
      not a tight race) makes it silently serve the old name's
      un-activated CURRENT doc (round-1 B1, reachable again once (a) is
      fixed). Fixed with a new `prompt_pack_omitted` signal, computed
      from the raw query param before resolution and threaded through
      the job trigger separately from the echoed `(prompt_pack,
      prompt_pack_revision)` (kept for `summary`/job-status display);
      `labeler_resolution_args()` (`pipeline_params.py`, directly
      unit-tested) resolves the VLM labeler against `(None, None)` —
      always "whatever is active right now" — whenever this is set,
      instead of the echoed name.
    - Regression: `test_r6_worker_process_cold_store` (both the omitted
      and explicit-`@rev`-pin shapes, cold-store simulated via
      `reset_config_stores()` between `/start` and the job) and
      `test_r6_omitted_job_after_active_switch_serves_draft`
      (in-process, an activation change during the run).
    - `pipeline.py`'s `POST /pipeline/auto_label` and
      `POST /pipeline/auto_label/start` routes split into
      `pipeline_public.py` / `pipeline_start.py` (700-LOC ratchet,
      needed once this fix's code landed) — `pipeline.py` keeps only the
      internal `_run_auto_label` implementation, re-exporting
      `pipeline_auto_label` for existing direct-call test sites.
  - **Major (R6-2, the clone pack axis was ungated in the target's own
    context):** R5-3's gate skipped ALL cross-axis validation whenever
    the source's `detection_profile` activation wasn't itself going to
    be cloned (`off`, or an env/registry profile with no stored
    revision) — `_clone_activations`'s own skip condition requires a
    NON-`None` activation revision (env/registry ids never carry one);
    the gate's condition didn't check that, so it also (wrongly) treated
    "a body merely resolved for validation" as "will be cloned." In both
    trigger cases, the target falls back to its OWN existing/default
    profile, and nothing validated the cloned PACK against that. Fixed:
    `check_activation_pair_in_target_context` now matches
    `_clone_activations`'s exact "will this axis be copied" condition,
    and when the profile axis won't be copied, runs the pack's
    cross-axis-only checks (`check_multi_region_keys`, `_check_text_mode`
    — deliberately NOT the full `for_activation` gate, which would also
    re-run intrinsic completeness checks against pre-existing source
    packs never validated end-to-end, the same scoping reasoning R5-3
    itself used) against the target's real post-clone profile
    (`_resolve_profile(None)`, bound to the target project context this
    function already runs in). Regression: `test_r6_clone_pack_only_gap`
    (both trigger variants).
  - **Test-quality fixes** (all previously vacuous — mutation-proven to
    stay green when the fix they claimed to guard was reverted):
    1. The walk-all-writers test's combined-PUT entry now asserts 422
       specifically and that the bad pairing never went live, instead of
       accepting either 409 or 422 for ANY reason.
    2. The landed R5-3 clone test now patches Triton READY (matching
       `test_r6_clone_cause.py`'s pattern) and asserts the exact error
       code set, so it can no longer pass because Triton was simply
       unreachable rather than because the ownership check fired.
    3. Landed guards for 3 previously-untested fixes: the pack-side
       `pending_sibling` override (`{pack, off}` over-rejection,
       `test_r6_combined_stripped_with_profile_off_is_accepted`), m-a's
       rollback `ensure_fresh`
       (`test_r6_rollback_refreshes_snapshot_before_gating`), and the
       `GET /active` source-label fix for a deleted-but-still-activated
       pack (`test_r6_active_label_stored_for_deleted_but_still_
       activated_pack`).
    4. `prompt_pack_resolved`/`prompt_pack_revision` are no longer
       reachable from an HTTP request at all (previously hidden
       `Query(include_in_schema=False)` params directly on the combined
       route, settable via `?prompt_pack_resolved=true` to skip the
       unknown-pack 422) — real Python-only params on `_run_auto_label`
       now, set only by `/start`'s resolved pin and the worker's direct
       call; the public `pipeline_auto_label` route always forces them
       off.
  - Landed as permanent tests: `tests/curation/test_r6_probes.py`,
    `tests/projects/test_r6_clone_cause.py`; `tests/curation/
    test_r5_probes.py` and `tests/projects/test_r5_clone_probes.py`
    updated in place for items 1 and 2 above.
- **W3+W4 prompt-pack/region-profile CRUD fix pass, round 5 (independent
  Opus review, 2026-09-28): 2 blockers + 1 major + 1 structural test +
  3 minors.** Fixes every finding of the round-5 section appended to
  `docs/design/openprocessor_internal/w3_w4_review_2026-09-28.md`:
  - **Blocker (R5-1, introduced by round 4's own m1 fix — combined
    pack+profile `PUT /settings` checked each axis against the OTHER's
    OLD stored value, not its PENDING one):** `run_activation_gate` gained
    an optional `pending_sibling` override; `PUT /settings` now resolves
    BOTH axes' target bodies first (`_resolve_config_store_axis`, the
    gate-free half of the old `_prepare_config_store_axis`), then gates
    each axis using the OTHER axis's PENDING target from the SAME
    request (`_pending_sibling_for_gate`) when both are set in one call.
    Before this fix, a single `PUT /settings` could pair a multi-box-
    stripped pack with a multi-region profile even though `/activate`
    (with `force`) still correctly 422s that exact pairing standalone.
    Regression: `test_r5_two_axis_put_cannot_pair_stripped_pack_with_
    multi_profile` (both key orders).
  - **Blocker (R5-2, round-4's own R4-3 fix missed the no-pack-specified
    default path — the common/Cropwright case):** `pipeline_auto_label`
    now re-resolves on the dedicated `prompt_pack_resolved` signal (`/start`
    sets it `True` unconditionally, for every shape of its request), not
    `prompt_pack_revision is None`. `/start`'s truly-omitted-pack path resolves to `(active_
    name, None)` at request time — `revision=None` there means "follow
    the active pack's PINNED body dynamically" (`get_prompt_pack`'s
    active-name redirect, B1 round-2), not "unresolved." Keying the job's
    re-resolution off the revision re-entered the N7 "bare name -> latest
    saved revision" branch on that already-resolved name, silently
    running an un-activated draft — the original round-1 B1 bug, reachable
    again via the default path since the job no longer crashes.
    Regression: `test_r5_start_job_runs_what_the_request_resolved[-1]`
    (the omitted-query case; the two explicit-pack cases were already
    covered by R4-3's own tests).
  - **Major (R5-3, project clone never routed through the gate at all):**
    `run_activation_gate` gained an optional `body` override (skips the
    name-based `build_record` lookup, validates a caller-supplied body
    instead) so a caller can validate one project's body bound to a
    DIFFERENT project's context. `_validate_clone` now re-resolves the
    source's active `detection_profile` body and runs the gate bound to
    the TARGET (its own class registry, Triton state, `project_slug`)
    before any write, using the source's active pack as
    `pending_sibling` when the pack axis is cloned alongside it. Scoped
    to `detection_profile` (the axis with today's actual target-specific
    condition, `detector_model_not_shared`) rather than also re-running
    full `prompt_pack` `for_activation` validation, which would reject
    pre-existing source packs on unrelated completeness checks with no
    reported gap behind it. Regression:
    `test_r5_clone_activates_source_private_detector_in_target`.
  - **Structural test (asked for in round 4, still missing per round 5):**
    `test_r5_walk_every_activation_writer_rejects_gate_failing_pair`
    enumerates every real activation-writing call site — direct activate
    ×2, settings-bridge ×2 axes + the combined-request case, rollback ×2,
    and clone — against the SAME gate-failing pack+profile pair, so a
    future caller that skips the gate on any of these paths turns it red.
    Confirms `detection_profile` rollback rejects the pair too (round 5
    found it worked but had no landed test — see the m4 correction
    below).
  - **Minor (m-b, rollback to a deleted pack/profile resurrected it as
    active, and `GET /active` mislabeled its `source` as `'env'`):** the
    gate validates the immutable `<kind>:<name>@<rev>` revision-copy doc,
    which survives a `DELETE` of the CURRENT doc, so a target deleted
    while it was `previous` used to come back active. `rollback_axis` now
    refuses (`LookupError('previous_deleted')` -> 409 `previous_deleted`,
    new `ConfigErrorDetail` code) when the target's revision was
    genuinely stored (M6: env/file ids never carry a revision) but is no
    longer in the store's current names. `activation_view.py`'s `source`
    field fix (a non-`None` revision alone now implies `'stored'`) is
    kept as defense in depth for any activation state the rejection
    doesn't cover. Regression: `test_r5_rollback_to_deleted_pack`.
  - **Minor (m-a, rollback never refreshed its snapshot before gating):**
    `rollback_axis` now calls `store.ensure_fresh(client)` before reading
    the cross-axis gate inputs or the deleted-target check above.
  - **Known limitation (m-c, residual): a two-axis `PUT /settings` can
    still half-write if the SECOND axis's *apply* hits an
    `ActiveConflictError` after the first axis's already committed.**
    The gate (R5-1) now runs both axes' checks against each other's
    pending target before either write, so a genuinely invalid pairing
    is rejected up front — this is only the narrower window where the
    second axis's OWN OCC check fails after that. Documented, not fixed:
    apply both axes under one shared OCC token to close it fully.
  - **Known limitation (m-d, inherent): concurrent single-axis
    activations on different axes can each pass against the other's old
    (not pending) state.** OCC here is per axis, so a `prompt_pack`
    activation racing a `detection_profile` activation (each via its own
    direct `/activate` route, not the combined `PUT /settings` R5-1
    covers) can land a pairing neither request's own gate check saw
    together. This needs a genuine race to trigger, so it's rated minor.
    Documented, not fixed: either axis's write condition would need to
    include the other axis's activation `etag`.
  - **Minor (CHANGELOG over-claims from round 4):** corrected — see the
    round-4 entry above, now flagging that clone was not routed through
    the gate and that only `prompt_pack` rollback had a landed test.
  - Landed as permanent tests: `tests/curation/test_r5_probes.py`,
    `tests/projects/test_r5_clone_probes.py`.
- **W3+W4 prompt-pack/region-profile CRUD fix pass, round 4 (independent
  Opus review, 2026-09-28): 1 blocker + 2 majors + 5 minors.** Fixes every
  finding of the round-4 section appended to
  `docs/design/openprocessor_internal/w3_w4_review_2026-09-28.md`:
  - **Blocker (R4-1, rollback bypassed the activation gate — the 4th
    round of "fixed the probed caller, missed a sibling"):** consolidated
    the `for_activation` gate into ONE shared function,
    `run_activation_gate` (new `src/services/config_store/
    activation_gate.py`), and routed every DIRECT activation writer
    through it: `POST /prompt_packs/{name}/activate`, `POST
    /region_profiles/{name}/activate`, `PUT /settings` (the round-3 N1
    fix, now delegating to the shared function instead of its own copy),
    and — the previously ungated path — `POST /prompt_packs/active/
    rollback` / `POST /region_profiles/active/rollback` (wired into the
    shared `rollback_axis` in `activation_apply.py`, so both axes'
    rollback get it in one place). Rollback runs the gate with no
    `force`, mirroring the settings bridge. A rollback target naming a
    revision that is no longer the STORED CURRENT one (e.g. superseded by
    a later, never-activated PUT) is still resolvable: the gate accepts
    an optional OpenSearch client and falls back to the immutable
    `<kind>:<name>@<rev>` revision-copy doc when the in-memory snapshot
    only has the current revision. One test,
    `test_r4_rollback_bypasses_multibox_gate`, plus the settings-bridge
    N1 probes, now walk activate/settings/rollback with a gate-failing
    revision — **round-5 review found this was still incomplete: project
    clone (a separate activation writer, `_clone_activations` ->
    `index.activate`) was never routed through the gate, and only the
    `prompt_pack` axis of rollback had a landed test, not
    `detection_profile`. Both closed in the round-5 fix pass below.**
  - **Major (R4-2, `expected_active` shape bug, same class as round-3's
    N3a but in `settings.py`):** `_activate_config_store_axis` (now split
    into `_prepare_config_store_axis`/`_apply_config_store_axis`, see
    m1 below) folded an explicit deactivation (`'off'`) into Python
    `None` when building `expected_active` — but `index.activate`'s OCC
    only treats `None` as "no doc has ever been written"; an explicit
    deactivation stores a real `{'name': None, 'revision': None}` doc.
    Every `PUT /settings` after one deactivation 409'd `active_conflict`
    on both axes. Fixed to map `'off'` to the real doc shape.
  - **Major (R4-3, predates this branch; `/pipeline/auto_label/start`
    jobs crashed, and the pin was discarded):** `pipeline_auto_label`
    (`routers/curation/pipeline.py`) now accepts a hidden
    `prompt_pack_revision` param — `/start`'s background job trigger was
    already putting it in the job args, and the function had no such
    parameter, so every `/start` job raised `TypeError`. When the caller
    supplies it (i.e. `/start` already resolved-and-pinned), the function
    uses it as-is instead of re-running `resolve_run_prompt_pack` on the
    bare name, which (after N7) would silently re-pin to the LATEST
    saved revision instead of the one the request actually pinned.
  - **Minor (m1, two-axis `PUT /settings` half-applies):** resolving +
    gating both config-store axes now happens BEFORE either is activated
    (`_prepare_config_store_axis` / `_apply_config_store_axis` split), so
    a second axis's 422 can no longer leave the first axis's activation
    committed.
  - **Minor (m2, N3 name-collision check read a stale/cached target
    store):** the activations-axis "target already has a stored config
    under this name" check in `clone.py` now reads the specific doc
    straight from the client instead of the 1s-TTL `ConfigStore`
    snapshot, closing (most of) the narrow cross-worker race window.
  - **Minor (m3, the landed N4 test was vacuous):**
    `test_r3_rollback_transient_error_status` now asserts on the STORED
    `activation:*` doc (`get_activation`) instead of `GET /active`'s
    in-process snapshot, which was stale in both the pre-fix and
    post-fix worlds and so passed either way.
  - **Minor (m4, missing test coverage):** landed
    `test_r4_n1_profile_settings_gate` (profile axis of the settings-
    bridge gate), `test_r4_n5_profile_pinned_copy_missing` (profile side
    of the pinned-copy fail-open fix), and
    `test_r4_settings_reactivate_after_off` (on→off→on through
    `PUT /settings`, both axes).
  - **Minor (m5, test hygiene):** fixed stale "Round-3" docstrings on the
    now-permanent round-3 probe files; gave
    `test_r3_r1_far_past_revision` real assertions (both a
    revision-that-once-existed-but-is-no-longer-current/active AND a
    never-saved revision now assert the specific 422 wording, instead of
    only printing the outcome); tightened
    `test_r3_existing_target_previously_deactivated` to require success
    (not "success or a clean 409"); made `_apply_clone`'s
    `target_activations` parameter required (no more silent
    "assume the target is empty" default a future caller could
    reintroduce N3a through).
  - Landed as permanent tests: `tests/curation/test_r4_probes.py`,
    `tests/projects/test_r4_clone_probes.py`.
- **W3+W4 prompt-pack/region-profile CRUD fix pass, round 3 (independent
  Opus review, 2026-09-28): 1 blocker + 2 majors + 4 minors + 1 nit.**
  Fixes every finding of the round-3 section appended to
  `docs/design/openprocessor_internal/w3_w4_review_2026-09-28.md`:
  - **Blocker (`PUT /curation/settings` bypassed activation validation):**
    `_activate_config_store_axis` (`routers/curation/settings.py`) now
    runs the same `for_activation` `validate_pack`/`validate_profile`
    gate `POST /{name}/activate` runs, before activating a
    `defaults.prompt_pack`/`defaults.detection_profile` value — a
    multi-box-stripped revision that `/activate` correctly 422s (even
    with `force`) can no longer go live through the Cropwright
    default-pack dropdown's settings route instead. No `force` support on
    this bridge — any blocking error always 422s.
  - **Major (wrong provenance stamp on a per-run draft pin):**
    `get_prompt_pack(name, revision=N)` now tags the resolved
    `PromptPack` instance with the exact revision it served;
    `prompt_pack_stamp` prefers that tag over re-deriving from the
    store's *active* ref, so a per-run `name@<draft rev>` pin (never
    activated) stamps VLM writes with the draft's own revision, not
    whatever happens to be currently active. Also fixes the same-shaped
    bug for a per-run bare `name` (no `@rev`), which now correctly
    resolves to the *latest* saved revision per any_domain_plan.md §3.7
    instead of the active one (`resolve_run_prompt_pack` pins the current
    stored revision explicitly for that case) — the "default/omitted"
    path (no `prompt_pack` param at all) is unchanged and still serves
    the active pinned body.
  - **Major (`clone_settings_into` half-writes before a 409):**
    `_validate_clone`'s `activations` axis check now (a) captures the
    target's REAL existing activation doc (including a
    previously-deactivated `{'name': None, 'revision': None}` one) and
    threads it through as `_clone_activations`'s `expected_active`
    instead of assuming an empty target, and (b) refuses up front when
    the target already has a STORED (even never-activated) pack/profile
    sharing the source's active name for either axis — both cases the
    old `existing.get('name')`-only check missed, which used to write
    settings/keymap/pack/activation docs before a spurious 409.
  - **Minor (500 after a committed activation):** `activate_axis`
    (`store.py`) and a new shared `rollback_axis` (replacing
    `rollback_pack`/`rollback_profile`'s own write-then-resolve calls
    into `index.rollback`) now resolve the pinned body BEFORE writing the
    activation doc, so a transient error on that read aborts cleanly with
    nothing committed instead of surfacing a 500 after the write already
    landed.
  - **Minor (pinned-copy 404/decode failure fails open):**
    `active_prompt_pack()` / `get_active_region_profile()` no longer fall
    back to the unvalidated current doc when the ref names a revision and
    the pinned copy is missing or malformed — only when the current doc
    genuinely IS that same revision. Otherwise falls back to the env/file
    default and logs an error, closing the other half of round-2's B1
    fix.
  - **Minor (circular import in the `vlm_prompts`/`vlm_prompt_resolution`
    split):** `vlm_prompt_resolution.py`'s module-level import of
    `PromptPack`/`BUILT_IN_PACKS`/`_BUILT_IN_NAMES` is now `TYPE_CHECKING`
    plus per-call-site lazy imports, so importing it before `vlm_prompts`
    in a cold interpreter no longer raises `ImportError`.
  - **Nit (misleading 422 message):** the per-run `name@<far-past
    revision>` 422 no longer says "unknown revision" (the revision can
    genuinely exist in history) — it now says the revision isn't
    resolvable in this process, and names the actual scope: the current
    saved revision or the currently-activated revision only, not a full
    historical lookup.
  - Landed as permanent tests: `tests/curation/test_r3_activation_probes.py`,
    `tests/projects/test_r3_clone_probes.py`.
- **W3+W4 prompt-pack/region-profile CRUD fix pass (independent Opus
  review, 2026-09-28): 2 blockers + 5 majors + isolation gaps.** Fixes
  every finding of
  `docs/design/openprocessor_internal/w3_w4_review_2026-09-28.md`:
  - **Blocker 1 (activation revision pin ignored):** `ConfigSnapshot`
    gained `active_pack_body`/`active_profile_body` (`store.py`), resolved
    at activation/rollback time from the immutable `<kind>:<name>@<rev>`
    revision copy, not the current-by-name doc. `active_prompt_pack()`
    (`vlm_prompts.py`) and `get_active_region_profile()`
    (`profile_registry.py`) now serve that pinned body. A `PUT` on the
    active pack/profile still writes a new revision (per
    any_domain_plan.md §4.4) but no longer changes what's running until a
    separate `/activate` call re-validates it — closing the path where a
    PUT could silently bypass the "never-bypassable" multi-box check.
  - **Blocker 2 (default clone 409s after partial writes):** `_clone_activations`
    (`services/projects/clone.py`) now reuses the revision
    `_clone_prompt_packs`/`_clone_regions` already wrote for the same
    name instead of re-`save_config`-ing with `expected_revision=None`,
    so the default (all-axes) clone from a source with an active stored
    pack no longer 409s `target_not_empty` partway through.
  - **Major (name validation bypassed by PUT/clone):** PUT now 404s an
    unknown name (creation is POST's job) and runs `_check_name`; clone
    validates `new_name` the same way, both for packs and region profiles.
  - **Major (template pack activation lies):** `POST /prompt_packs/{name}/activate`
    now 403s a template, mirroring the region-profile route's existing guard.
  - **Major (`ActivationImpact.items_total` capped at 10k, untested):**
    `region_impact.py` sets `track_total_hits: True`;
    `tests/curation/test_region_impact.py` pins every field's arithmetic
    against a seeded fake response (previously no test asserted any
    number).
  - **Major (`from_project` clone 500s on a stale-target name collision):**
    both clone routes now refresh the target's own store after the
    source's read-only bind exits, and map `RevisionConflictError` to 409
    `name_conflict` instead of a bare 500.
  - **Isolation gaps:** `test_cross_project_leak.py`'s marker set now
    includes `f'{slug}-model'` (the pattern `_stored_prompt_pack`/
    `_stored_region_profile` already seed), so a config-store *content*
    leak into a list response is now detectable; a new
    `test_from_project_clone_reads_source_index_only_under_the_real_guard`
    drives `from_project` through the real guarded transport for both
    clone routes, pinning that the source `configs` index is only ever
    read, never written.
  - **Refactor:** the duplicated from-project clone-source resolution in
    both routers is now one shared `services/config_store/clone_shared.py`.
    `src/routers/curation/models.py`'s compat re-import of
    `discover_promoted_models`/`project_owns_model` under old private
    names is gone (no-shims rule) — `_core_models()` moved down into
    `services/training/promoted_models.py` so the service no longer
    depends back on the router it was extracted from; all call sites
    updated. Removed dead code: `packs.RESERVED_NAME_ERROR`,
    `pack_source`/`profile_source`, the `get_activation` re-export from
    `packs.__all__`, the `del check_multi_region_keys` breadcrumb, and
    `region_profiles.py`'s duplicate `store2`.
  - **Deferred (documented, not fixed this pass):** `GET
    /region_profiles/schema` is left as an explicit `TODO` (still a
    placeholder — every field types as `'string'`/`'advanced'`/`enum:
    None`) rather than implemented, since it's out of scope for a
    blockers/majors fix pass; activating a stored pack/profile by an
    explicit past `revision` number remains unreachable (`build_record`
    returns `None` for a non-current revision) — request field kept,
    not wired; deleting a pack/profile that is only an activation's
    `previous` (not the current active) is still allowed.
- **W3+W4 prompt-pack/region-profile CRUD fix pass, round 2 (independent
  Opus review, 2026-09-28): the round-1 fix pass above left B1 and B2
  only partly fixed.** Fixes every round-2 finding of
  `docs/design/openprocessor_internal/w3_w4_review_2026-09-28.md`:
  - **Blocker 1 remaining (activation pin bypassed by other callers):**
    round 1 pinned `active_prompt_pack()`/`get_active_region_profile()`,
    but the API's own VLM write routes (`/vlm/label_batch` and 3
    siblings, via `_get_vlm_labeler(await _default_pack_name(...))`) and
    the pipeline's omitted-`prompt_pack` default still resolved the
    active pack BY NAME, serving the un-activated current doc under the
    activated revision's stamp — the original bug via a new call site.
    `get_prompt_pack()` (`vlm_prompts.py`, resolution logic split into
    the new `vlm_prompt_resolution.py` to stay under the 700-LOC ratchet)
    now redirects a by-name lookup of the store's currently active pack
    to the same pinned body `active_prompt_pack()` serves, and resolves
    an explicit `name@<rev>` against the pinned-active revision's copy
    too when it isn't the current one (fixes the R1 regression below in
    the same change). A transient pinned-revision fetch failure in
    `_resolve_active_body` (`store.py`) no longer falls open to the
    unvalidated current doc: only a genuine 404 means "nothing to pin"
    now — any other exception propagates so `refresh()` marks the
    snapshot `stale` and keeps the last known-good pinned body.
  - **Blocker 2 (clone partial-write 409 + activation-skip regression):**
    the round-1 fix only passed its own test because that test called
    `_apply_clone` directly, skipping `_validate_clone`'s store warm-up —
    in the real `clone_settings`/`clone_settings_into` flow the target
    store's 1s cache TTL hid `_clone_prompt_packs`'s just-written pack
    from `_clone_activations`'s `already_cloned` check, so a clone
    finishing inside that window (the typical case) still 409'd
    `target_not_empty` after settings/classes/keymap/packs had already
    landed. `_clone_prompt_packs` now returns what it wrote
    (`{name: StoredConfig}`) and `_clone_activations` takes that as an
    explicit argument instead of re-reading the target store's cache —
    never needs to see what was just written, so the race is gone
    entirely (no sleep needed to make the real flow pass). The round-1
    fix also activated the source's *current* pack body instead of its
    *activated* one when a sibling axis had already written that name,
    undoing W2 Minor 2 and opening a clone-shaped activation-gate bypass;
    `_clone_activations` now always activates the source's fetched
    ACTIVATED body, reusing the sibling axis's write only when it's
    byte-identical, else saving the activated body as an additional
    revision so the target lands in the same current-vs-activated split
    state as the source.
  - **Regression (R1, introduced by this round's own B1 fix):**
    `resolve_run_prompt_pack` (`pipeline_params.py`) now validates
    `name@<rev>` at request time via `get_prompt_pack` (422 for a
    genuinely unknown revision) instead of accepting any syntactically
    valid pin and only failing the background job later — fixes
    `?prompt_pack=name@<the-still-active-but-superseded-revision>`
    (exactly B1's motivating case) 202-then-job-failing.
  - **M1b (missing safety-net test for the read-only clone-source
    guard):** confirmed live-correct but untested — removing
    `read_only=True` from any of the four `bind_project(source,
    read_only=True)` binds in `clone.py` or the one in
    `clone_shared.py`'s `read_source_record` left the whole suite green.
    New `tests/projects/test_source_read_only_write_guard.py` plants a
    real write attempt (via the guard's own `check_request`) inside each
    of the five source binds and asserts `ProjectReadOnly` stops it;
    manually confirmed each test goes red when its corresponding
    `read_only=True` is removed.
  - Round-1's probe tests (`test_p*`/`test_c*`) are landed as permanent
    regression tests: `tests/curation/test_w34_round2_activation_regression.py`,
    `tests/projects/test_w34_round2_clone_regression.py`.
- **W8 pipeline-wiring correctness fixes (independent Opus review,
  2026-09-27): 1 blocker + 8 majors.** Fixes every finding of
  `docs/design/openprocessor_internal/w8_pipeline_review_2026-09-27.md`
  against the W8 pipeline-wiring pass above.
  - **B1 (blocker, data loss):** `pending_verification` re-verification
    now reads its candidate from the item's stored `region_boxes` list
    (whichever boxes are `state=='proposed'`, keeping their `box_id`),
    never the legacy single scalar. The write path merges the resolved
    verdict boxes back into the CURRENT stored list (`region_boxes.
    merge_boxes_for_write`) instead of replacing it outright, so an
    untouched sibling box (already accepted/rejected, or a second
    proposed box) is never silently discarded (`_ItemTask.pending_merge`,
    opt-in only for this path — every fresh-detection write keeps its
    pre-existing replace behaviour, unchanged).
  - **M1 (stale revision/box-id reuse):** the box-list write
    (`region_boxes`, `region_count`, `region_revision`, `region_box_seq`,
    ids) is now computed inside `bulk_writer._merge`, against the live
    doc `occ_skip_on_conflict_bulk` re-reads immediately before the
    write, never the task's own fetch-time snapshot. Fresh candidates
    get a placeholder id (`region_boxes.new_box_placeholder`) at
    selection time and a real one only at write time
    (`region_boxes.finalize_box_ids`, minted against the CURRENT
    `region_box_seq`), so a concurrent write's ids can never collide and
    the revision only ever increments forward.
  - **M2 (item-level verify fields dropped):** `region_verified`/
    `region_verifier`/`region_verifier_version`/`region_verified_at`/
    `region_validated`/`region_auto_confirmed` are written again on
    every box-list write (`verify.item_verification_fields`).
    `region_auto_confirmed`'s box-aware rule: at least one accepted box,
    and every accepted box independently passes the pre-W8 2-of-2
    auto-confirm policy (`verify.boxes_auto_confirmed`). The skip-verify
    and no-VLM-configured paths stay `verified=False`/
    `auto_confirmed=False`, matching pre-W8 behaviour.
    **Correctness note (2026-09-28 re-review confirmation):** the fields
    were genuinely restored, but `verified`'s reconstructed rule
    (`reply is not None`) was wrong -- true even for a VLM rejection or
    a not-visible answer, contradicting the pre-W8 write and the
    existing `test_region_status_invariants.py` invariant. Corrected in
    the fix pass below (R-M4): `verified` now requires at least one
    ACCEPTED box.
  - **M3 (embedding from a rejected box):** the region-embedding source
    (`_ItemTask.candidate_in_crop`) now syncs to the first ACCEPTED box
    (`runner._sync_accepted_candidate`), never `candidates[0]` (the
    top-scored candidate, which the VLM may have rejected while
    accepting a lower-scored sibling).
    **Correctness note (2026-09-28 re-review confirmation):** the
    selection logic itself was correct, but moving the box-list's status
    write into `bulk_writer._merge` (M1's fix, same commit) removed
    `F.status` from `t.update_doc` before `region_embed_stage.
    _eligible_tasks` and `bulk_writer._publish_region_events` ever read
    it, so this fix had NO OBSERVABLE EFFECT: no region embedding and no
    `crop.region_verified` event were produced for ANY worker output,
    including the single-box case that worked before this whole pass.
    The gate didn't catch it because the embed stage is disabled by
    default in `_drive_worker` and the M3 test spied on
    `_sync_accepted_candidate` instead of asserting the real written
    output. Fixed below (R-M1), with a real end-to-end test replacing
    the spy.
  - **M4 (multi-box silently on by default):** `DetectionProfile.
    region_max_candidates` renamed to `max_regions_per_item`
    (any_domain_plan.md W8.4/W8.9's name), default changed 3 -> 1.
    Multi-box is now opt-in per profile.
  - **M5 (echo-suppression filter dropped):** `region_overlay.
    box_verdicts`/`_clean_text_reply` gained an `echoes` parameter (the
    reply's picked class name, `make`, `model`, and their join);
    `vlm_labeler._combined_reply_from_entry` computes and passes it,
    restoring the pre-W8 flat parser's `_clean_combined_region_text`
    suppression on the new per-box path. Also restored the full 7-value
    sentinel set (`unreadable`/`-` were missing from the W8 rewrite's
    4-value set).
  - **M6 (text-free leak, rejected boxes):** the prior pass's
    `_box_with_resolved_text` leak fix only ran on accepted boxes. New
    `region_text_stage.resolve_rejected_box_text` runs on every
    rejected/no-verdict box too (both the ordinary reject path and the
    no-verdict-cap-reached path): drops the raw VLM text entirely on a
    text-free profile, and holds it to the same `region_text_rules` an
    accepted box's reading is held to on a text-reading profile.
  - **M7 (flat-shape prompt bug, 2 more files):** `data/
    prompt_pack.example.json` and `docker/test/fake_vlm.py` rewritten to
    the nested `region_boxes` shape (the built-in packs and
    `examples/prompt_packs/vehicle_wheel.json` were already fixed by the
    prior pass).
  - **M8 (weak N>1 test coverage):** `_drive_worker`'s `primary`/
    `segmenter` params now accept a list of raw candidates (not just 0 or
    1), and new tests drive 2-3 candidates through the detector leg, the
    segmenter leg, and the combined VLM stage, asserting per-box outcomes
    (state, score, id, text) distinctly — confirmed to catch the review's
    "cap forced to 1" and "skip-verify guard removed" mutations by
    reproducing them against the new tests.
  - **Flaky test fix:** `test_region_no_verdict_cap.py::
    test_real_verdict_before_the_cap_writes_normally_and_clears_the_count`'s
    harness (`_drive_worker`'s `_stopper`) used a FIXED 500 x 10ms poll
    budget (5s) regardless of actual wall-clock elapsed; under load
    `asyncio.sleep(0.01)` can itself take longer than 10ms, so a
    multi-retry scenario (6 combined-VLM round trips across 2 write
    cycles) could run out of budget one retry short of the cap and stop
    the worker early (~1/12 standalone failure rate, reproduced). Changed
    to a deadline-based wait (18s, still well under the outer 30s
    timeout) — 0/12 failures after the fix; this was a harness
    time-budget issue, not a pipeline logic bug (the B1/M1 fixes above
    were unrelated, separately reproduced and fixed bugs found while
    investigating).
  New tests: `tests/curation/test_region_pending_verification_b1.py`,
  `tests/curation/test_region_write_occ_m1.py`,
  `tests/curation/test_region_multi_box_pipeline.py`; extended
  `test_region_auto_confirm.py`, `test_text_free_worker.py`,
  `test_region_cascade_integrity.py`, `test_vlm_prompts.py`,
  `test_verdicts_to_boxes.py`, `test_detection_profile.py`.
- **W8 pipeline-wiring fix pass 3 (re-review confirmation, 2026-09-28):
  1 blocker + 3 majors introduced/left open by the previous fix pass.**
  Fixes every new finding of the "Re-review 2026-09-27, fix-pass
  confirmation" section appended to
  `docs/design/openprocessor_internal/w8_pipeline_review_2026-09-27.md`.
  - **R-B1 (blocker, livelock):** in merge mode (Path 1 re-verifying a
    stored `proposed` box), a `region_visible=False` combined-VLM reply
    now resolves each re-verified candidate to a `rejected` box (keeping
    its id, reason `region_visible_elsewhere`) via `derive_status` over
    the full merged list, instead of writing an empty box list.
    Previously `merge_boxes_for_write(stored, [])` never touched the
    stored box's id, so it stayed `proposed` forever: every poll made
    another VLM call and bumped the revision, unbounded --
    `docker/test/fake_vlm.py` defaults `region_visible` to `false`, so
    this would have hit immediately in the dev/E2E stack. Fresh-detection
    writes (no stored box to lose) are unchanged: still an empty list,
    terminal `no_region_visible`.
  - **R-M1 (major regression, silent):** restored a PROVISIONAL
    `F.status` directly onto `t.update_doc` in `runner._box_list_doc`
    and `region_text_stage.accept_without_vlm` (computed the same way
    `derive_status` would from this task's own boxes, so it can only
    ever under-report eligibility, never over-report it) so
    `region_embed_stage._eligible_tasks` -- which runs BEFORE
    `bulk_writer._merge` -- can see it again. `bulk_writer._merge` now
    also corrects `task.update_doc[F.status]` to the REAL merged status
    once it's known, so `_publish_region_events` (which runs AFTER the
    merge) reads the accurate value. Region embeddings and
    `crop.region_verified` events are written/published again for every
    worker output, not just the ones this pass happened to also touch.
  - **R-M2 (major regression):** `region_text_stage.accept_without_vlm`
    now reuses `cand.box_id` (the stored box's own id, set when the
    candidate came from a stored `proposed` box) instead of always
    minting `new_box_placeholder(0)`. The no-VLM Path-1 accept used to
    leave the human's stored box `proposed` forever AND mint a brand-new
    duplicate `accepted` box for the same geometry.
  - **R-M3 (M1 residual):** `region_boxes.merge_boxes_for_write` gained
    an optional `baseline` parameter (the task's fetch-time
    `stored_boxes` snapshot); `bulk_writer._merge` now passes it. A box a
    human moved or deleted DURING its own VLM re-verification call is
    detected per-box (baseline vs. the live re-read doc) and the human's
    newer state wins -- a move is no longer silently reverted to the
    stale geometry the VLM verified against, and a delete is no longer
    resurrected by the pass's now-stale verdict.
  - **R-M4 (M2 semantics):** `verified` is `reply is not None AND at
    least one box accepted`, never `reply is not None` alone -- a VLM
    rejection or a not-visible answer is a real reply but never a
    confirmed region. Restores the pre-W8 semantics and the
    `test_region_status_invariants.py` invariant this contradicted.
  - **Nit:** corrected the `_stopper` deadline-fix comment
    (`test_region_cascade_integrity.py`) -- it described the flake's
    cause backwards (a slower `asyncio.sleep(0.01)` makes a fixed
    500-iteration budget take MORE wall time, not less); the real cause
    is plain wall-clock variance against a fixed ~5s budget under xdist
    CPU contention.
  New tests: `tests/curation/test_region_not_visible_terminal_r_b1.py`,
  `tests/curation/test_region_no_vlm_reuses_box_id_r_m2.py`,
  `tests/curation/test_region_merge_concurrent_edit_m1.py`; rewrote
  `test_region_multi_box_pipeline.py`'s M3 embedding test to drive the
  real embed stage + event publisher end-to-end (asserting the written
  `F.embedding` and the published event) instead of spying on
  `_sync_accepted_candidate`; extended `test_region_rejected_candidate.py`
  and `test_region_no_verdict_cap.py` with `verified is False` assertions
  on rejected writes. **Not fixed this pass, confirmed pre-existing and
  left for W8c** (per the review's r1): a requeue from a terminal status
  to `pending_detection`/`pending_verification` still runs in "replace"
  mode against any stored boxes, including human-sourced ones -- the
  requeue boundary itself, plus the legacy-scalar readers listed in the
  original W8 pipeline review, remain W8c scope.
- **W8c pass 1 (r1 requeue fix, per-route box-state validation,
  segmenter `min_score`/128-candidate config).** Partial pass -- the
  legacy scalar field/route deletion and the per-box embeddings/
  clustering/FP-matching work this wave was scoped for are NOT done
  this pass; see the handback report for the exact remaining list.
  - **Requeue query ported off the deleted-in-spirit legacy scalars.**
    `region_requeue.requeue_query` filtered on item-level `F.detector` /
    `F.rejection_reason` / `F.bbox_norm`, none of which a W8 worker
    write ever populates -- so requeueing a W8-written cohort by
    detector/reason, or to `pending_verification`, silently matched
    nothing. Now a nested `region_boxes` query
    (`region_boxes.box_query`/`has_any_box_query`); `requeue_breakdown`'s
    aggregation is a nested agg over the same path (counts BOXES, not
    items, for the by-detector/by-reason breakdown only -- `total`
    still counts items).
  - **r1 wipe-on-replace fix, both ends (CORRECTED below -- see "W8c
    slice 1 fix pass"; this bullet's "never a human's" claim only ever
    covered a human-CREATED box, `source == 'human'`, not a human's
    per-box accept/reject VERDICT on a machine-created box, which this
    pass's own edit routes leave no trace of -- that gap, M3, is closed
    by the later pass, not this one).** `region_requeue.apply_requeue`
    with `clear_detection=True` drops only this pass's MACHINE-sourced
    boxes from `region_boxes` (`source != 'human'`). Separately (and
    required regardless of the requeue tool, since a fresh-detection pass
    can also follow a raw/direct status edit): every fresh-detection path
    in the streaming worker (`runner.py` Path 2/Path 3 and the text-hint
    re-pass they can fall into) now sets `_ItemTask.pending_merge = True`,
    so its own candidates MERGE onto whatever is live at write time
    (`region_boxes.merge_boxes_for_write`, the same primitive Path 1's
    B1 fix already uses) instead of replacing the box list wholesale --
    a no-op for the common case (no stored boxes at all). **This
    "merge" semantic for a fresh detection was itself wrong (M1) and is
    replaced by the later pass below.** Red-then-green on
    `tests/curation/test_region_write_occ_m1.py` (a concurrently
    human-added box now survives a fresh-detection write instead of
    being silently discarded) and a new
    `query_fakes.py` `nested` query/aggregation double (query + agg;
    additive, every existing test unaffected).
  - **Per-route box `state` validation (prior-pass gap).**
    `BOX_STATE_ROUTES` (`src/config/region_state.py`) was served on `GET
    .../regions/statuses` but never enforced on write. New
    `region_boxes.validate_box_state(route, state)`, wired into all four
    W8a box-write routes (`PUT /crops/{id}/regions`, `PUT
    /crops/batch_regions`, `PATCH /crops/{id}/regions/{box_id}`, `POST
    /regions/batch_box_state`) -- an unrecognized `state` is now a 422
    instead of being written verbatim into `region_boxes`.
  - **Segmenter `min_score` + the 128-candidate ceiling
    (`docker/segmenter/`).** Verified against the upstream source (no
    `docker run`; the `sam3` package isn't installed in this
    environment, so this is a read of the public
    `facebookresearch/sam3` GitHub source, not a live probe):
    `Sam3Processor.__init__(..., confidence_threshold=0.5)` is SAM 3's
    only score threshold, read as a plain instance attribute by both the
    upstream `_forward_grounding` and this repo's mask-disabled patch;
    `build_sam3_image_model`'s decoder defaults to `num_queries=200`, so
    a 128-candidate top-K ceiling never asks for more than the model can
    produce. `SegmentRequest`/`BatchSegmentRequest` gain `min_score:
    float | None` (sent to the server; `None` = the processor default);
    `max_candidates`'s `le` rises from 32 to 128
    (`sam3_backend.MAX_CANDIDATES_CAP`). `ProcessorPool.acquire(
    min_score=...)` sets the leased processor's `confidence_threshold`
    for just that call and restores the prior value on release (even on
    error), so no per-instance state leaks between callers. `GET
    /health` now serves `max_candidates` and `default_min_score`. Scope
    note: this is the segmenter-server half of `any_domain_plan.md`
    W8.4 only -- the client-side half (`DetectionProfile.
    segmenter_min_score`, `SegmenterClient` sending `min_score`,
    `region_candidates.py`, the detector-leg port) is separate, larger
    W8.4 scope and is NOT done this pass.
  New/extended tests: `tests/curation/test_region_requeue.py` (rewritten
  onto a `region_boxes`-shaped corpus), `tests/curation/query_fakes.py`
  (`nested` query/agg support), `tests/curation/test_region_write_occ_m1.py`,
  `tests/curation/test_region_no_verdict_cap.py` (one scenario's manual
  requeue helper updated to clear `region_boxes`, matching what the real
  `apply_requeue(clear_detection=True)` now does), `tests/curation/
  test_regions_boxes_edit.py` (4 new per-route invalid-`state` tests),
  `tests/curation/test_segmenter_service.py` (2 new: `min_score`
  filters-and-restores, `max_candidates` at/over the new cap).
- **W8c slice 1 fix pass (independent Opus review response, 2026-09-28):
  reverify-vs-fresh-detection semantics, requeue-to-pending_verification,
  human-touch protection scope, empty-batch validation, requeue breakdown
  reconciliation.** Fixes every finding in
  `docs/design/openprocessor_internal/w8c_slice1_review_2026-09-28.md`
  (1 blocker, 3 majors, 1 minor, 1 nit).
  - **B1 (blocker) + M1: `pending_merge` was overloaded across two
    unrelated meanings.** The prior pass's `_ItemTask.pending_merge = True`
    on every fresh-detection task (see the corrected bullet above) was
    also read by `runner.py`'s `region_visible=False` combined-verify
    branch to mean "this is Path 1's re-verify" -- so a FRESH item (no
    stored boxes) that got a not-visible VLM reply was misrouted into the
    re-verify branch and wrote a phantom `rejected` box with the
    misleading reason `region_visible_elsewhere` instead of the correct
    empty `no_region_visible`. The dev/test stack's `fake_vlm` defaults to
    `region_visible=False`, so this was not an edge case. Separately (M1),
    "merge" was the wrong semantic for a fresh detection in the first
    place: a fresh detection is a new answer to "where are the regions?",
    but merging let a stale MACHINE box from a prior pass (left behind by
    the documented default `clear_detection=False` requeue) accumulate
    forever and keep overriding the new pass's own derived status (e.g. a
    requeued `detection_failed` item that now finds nothing landed in
    `verify_rejected` from the stale box instead of `no_region_box`).
    Fix: a new `_ItemTask.reverify: bool = False` (`state.py`), set ONLY
    at Path 1 (`runner.py`, next to `pending_merge = True`), and read at
    the not-visible branch instead of `pending_merge`. `bulk_writer._merge`
    now branches three ways: `reverify` -> `merge_boxes_for_write`
    (unchanged Path 1 behavior); `pending_merge` (fresh detection) -> keep
    only stored boxes `region_boxes.is_human_owned` recognizes and REPLACE
    every machine-sourced one with this pass's own findings; neither ->
    plain replace (unchanged for every other write path, e.g.
    `accept_without_vlm`'s sanity-reject branch). Red-then-green: reverted
    `runner.py`'s `if t.reverify:` back to `if t.pending_merge:` turns
    `test_region_fresh_detection_replaces_machine_b1_m1.py`'s B1 test red;
    reverted `bulk_writer._merge`'s `pending_merge` branch back to
    `merge_boxes_for_write` turns 3 of that file's 4 tests red.
  - **M2: the ported `pending_verification` requeue query selected items
    with nothing to re-verify.** A `REQUEUEABLE_STATUSES` item's box(es)
    are always `rejected` (never `proposed` -- `derive_status` would
    already report `pending_verification` if one were), so the worker's
    Path 1 guard (`proposed_stored or t.detector_region_in_source is not
    None`) always failed for a requeued item and it silently ran a fresh
    detection pass instead -- the documented operator action ("Re-verify
    boxes the previous verify prompt rejected") did something else
    entirely. Fix: `apply_requeue`, for `target=pending_verification`,
    now rewrites each non-human `rejected` box to `state='proposed',
    rejection_reason=None` before flipping the item's status; an item
    left with no `proposed` box after that (its only box(es) are
    human-owned, or it has none at all) is skipped rather than moved to a
    mismatched `pending_verification` with nothing to re-verify. The
    false claim at `runner.py` ("reaching this line already proved
    `region_status` is a pending_detection alias") is corrected and now
    logs `region_pending_verification_fallthrough` if that invariant is
    ever violated (stale/pre-fix data, a direct write). Red-then-green:
    `tests/curation/test_region_requeue.py` (3 tests) and a new
    `tests/curation/test_region_requeue_then_worker_m2.py` (requeue, then
    drive the real streaming worker end-to-end and confirm Path 1 runs,
    not a fresh detection) all go red against the un-fixed query/merge.
  - **M3: `clear_detection` (and the fresh-detection replace above) only
    protected human-CREATED boxes, not a human's accept/reject VERDICT on
    a machine-created box.** The W8a per-box edit routes (`PATCH
    /crops/{id}/regions/{box_id}`, `POST /regions/batch_box_state`, and a
    `PUT .../regions` patch of an existing box) change `state` but left
    `source`/`detector` exactly as the machine wrote them, so
    `source == 'human'` alone never recognized the human's action.
    Fix: those three write paths now also stamp
    `rejection_reason=REJECT_REASON_HUMAN` when the human sets `state=
    'rejected'` (matching `boxes_with_status`'s whole-set path); new
    `region_boxes.is_human_owned(box)` (`source == 'human' or
    rejection_reason == REJECT_REASON_HUMAN or text_source == 'human'`)
    is now the shared criterion both `apply_requeue`'s `clear_detection`
    box-drop and `bulk_writer._merge`'s fresh-detection replace use,
    replacing the narrower `source == 'human'` check both had. The
    CHANGELOG wording above is corrected accordingly -- "never a human's"
    was only ever true for a human-created box.
  - **m4: an empty batch skipped validation on two routes.**
    `batch_set_crop_regions` (`PUT /crops/batch_regions`) and
    `batch_set_region_box_state` (`POST /regions/batch_box_state`) both
    returned 200 for an empty `crop_ids`/`targets` list before their
    `_check_box_states`/`validate_box_state` call ever ran, so a bogus
    `state` alongside an empty target list was silently accepted. Fix:
    validation now runs unconditionally, before the empty-input early
    return (which still short-circuits to a 0-updated no-op once
    validation passes).
  - **Nit: the requeue breakdown's numbers didn't reconcile with its own
    item total, and a boxless cohort rendered an empty breakdown.** A
    nested aggregation has no element to bucket a zero-box item under (not
    even `NONE_BUCKET`), so a cohort of entirely `no_region_box`/
    `no_region_visible`/unseeded items showed nothing where the
    pre-nested-query version showed an explicit `(none)` bucket -- a real
    regression, now fixed with a new `no_box` field (a sibling, non-nested
    `filter` aggregation counting ITEMS, so `total - no_box` is exactly
    the item count with at least one box). The by-detector/by-reason
    buckets still count BOXES and can still exceed `total - no_box` for a
    genuinely multi-box item with boxes in different buckets -- documented
    in `requeue_breakdown`'s docstring as inherent to box-level bucketing
    (an exact per-bucket item count would need `reverse_nested`, not worth
    the complexity for a dry-run report), not a bug. The CLI's dry-run
    header is relabeled "items selected" (was "regions selected", which
    read as boxes given the per-detector/reason lines directly below it).
  New/changed tests: `tests/curation/test_region_fresh_detection_replaces_
  machine_b1_m1.py` (new -- B1, M1 stale-machine-replace, and the combined
  human+machine case), `tests/curation/test_region_requeue_then_worker_m2.py`
  (new), `tests/curation/test_region_requeue.py` (3 new + 1 extended +
  `no_box`/relabel assertions), `tests/curation/test_region_boxes.py`
  (`is_human_owned` unit tests + an `apply_put_boxes` reject-stamp test),
  `tests/curation/test_regions_boxes_edit.py` (6 new: 2 empty-batch
  validation, 2 empty-batch no-op, 2 human-reject-reason stamping),
  `tests/curation/test_region_write_occ_m1.py` (seeded box now carries
  `source='human'`, matching what a real concurrent PUT stamps -- the
  fresh-detection fix now keys survival off that, not off being merely
  unrecognized as machine-owned).
- **W2b-finish: independent re-verification of the Opus review fix pass
  (2026-09-27), plus merging in W2's reviewed config-store hot reload.**
  Merged `main` (W2 config store hot reload, `op_global_configs`, P3F
  finish passes 2-4, P3 review fixes) into `cutover/keymap`; confirmed
  `scripts/curation/worker/{runtime.py,runner.py}` now match `main`
  exactly (no diff), so this branch inherits W2's real per-project
  hot-reload worker unchanged. Then independently reproduced every one
  of `w2b_review_2026-09-27.md`'s own probes against commit `f418a357`
  ("W2b Opus review fixes -- B1/B2/B3 blockers + majors") instead of
  trusting its commit message -- B1 (atomic unbind-then-save
  rollback), B2 (all-or-nothing keymap clone), B3
  (`get_active_region_profile()`-backed `available`), M1 (reserved-
  hotkey `actions[]` from the project's own overrides), M2 (canonical
  combo grammar, rejects `shift+ctrl+z`/`ctrl+ctrl+z`/`alt+meta+x`), M3
  (`keymap_class_hotkey_conflict` as a real `ValidationIssue`, folded
  into `POST /keymap/validate`'s `ok`), M4 (validate uses PUT's replace
  semantics), M5 (`If-Match: "keymap:N"` accepted), M6 (`save_keymap_doc`
  calls the real atomic `bump_config_revision`, no parallel bump path)
  and M7 (`test_put_keymap_422_on_collision` implemented, not a `pass`
  stub; `keymap_combo_invalid`/`keymap_focus_key`/
  `keymap_class_hotkey_conflict` all have real validator tests; the
  alpha/beta keymap and class-hotkey isolation probes are permanent
  `leak_env` tests) were all genuinely fixed, not just claimed. Found
  and fixed two real gaps the merge with `main` surfaced that the
  original fix pass's narrower test run never caught:
  - `tests/projects/conftest.py`'s `FakeLifecycleOpenSearch.update()`
    (used by the project-lifecycle/clone unit tests, a different fake
    from `tests/curation/_fake_config_opensearch.py`'s
    `FakeConfigOpenSearch`) had never been taught M6's painless-script
    `bump_config_revision` shape, so any `create_project(...,
    clone_settings_from=...)` that clones the `keymap` axis raised
    `TypeError('unexpected keyword argument retry_on_conflict')`. Taught
    it the same real create-vs-bump distinction the other fake already
    had (see M6's own guidance: the fix belongs in the fakes, not a
    parallel production path). Red-then-green:
    `test_create_with_bad_clone_source_burns_no_slug_and_leaves_no_indexes`
    failed with that `TypeError` before this fix.
  - `tests/projects/test_clone_settings.py`'s
    `test_clone_keymap_axis_copies_overrides_and_reports_class_conflicts`
    asserted the pre-B2 partial-copy behavior (drop only the
    conflicting action, copy the rest) -- stale since B2's fix (landed
    in the same `f418a357` commit) made the axis all-or-nothing.
    Renamed to `test_clone_keymap_axis_all_or_nothing_reports_class_conflicts`,
    fixed its assertion, and added a sibling
    `test_clone_keymap_axis_copies_overrides_when_no_conflicts` for the
    clean-copy case its old docstring described but never actually
    exercised post-B2.
  - Resolved the `main` merge's textual conflicts (`CHANGELOG.md` --
    both sides' distinct entries kept; `contracts/openapi/curation.json`
    and `_config_common_models.py`'s shared `ErrorCode` Literal --
    both sides' new codes kept; `projects.py`'s `clone_settings_route`
    -- now both publishes `project.updated` (`main`) and returns
    `keymap_clone_conflicts` (this branch); `test_cross_project_leak.py`
    -- kept `main`'s more correct fake `_update` handler, which
    distinguishes a fresh upsert from an existing doc's script-driven
    increment matching real OpenSearch upsert semantics, over this
    branch's own less-correct version; `test_project_lifecycle_routes.py`
    -- kept both branches' new tests).
- **Review focus-item #5: create-time keymap clone conflicts are now a
  `ProjectWarning`, not just a log line.** `create_project`'s
  `clone_settings_from` clone could silently drop a keymap override on
  a class-hotkey conflict, logging
  `project_create_keymap_clone_conflicts` but leaving the 201 response's
  `warnings` empty (`ProjectLifecycleResponse.keymap_clone_conflicts` is
  the standalone `POST clone_settings` route's field, always `[]` on
  create). `create_project` now appends one `ProjectWarning` (code
  `keymap_clone_conflict`) per conflicting action to the `(record,
  warnings)` pair every caller already unpacks. Red-then-green:
  `test_create_project_surfaces_keymap_clone_conflicts_as_warnings`
  (new) failed with an empty `warnings` list before this change.
- **W2-finish review fix-on-fix pass (2026-09-27), including a
  fix-on-fix confirmation re-review.** Addresses the independent review
  of the W2-finish pass (`w2_finish_review_2026-09-27.md`), which came
  back MERGE AFTER FIXES on commits `8f472157`/`707e7ee7` (MJ1, MJ2, m1,
  m2, m3 below), and the follow-up re-review at `bbc82fe8` (range
  `707e7ee7..bbc82fe8`), which confirmed all five of those closed and
  found one new major left over from MJ1 (MJ3, below) before returning
  MERGE:
  - **MJ1** (major): the config-store poll task never actually started
    in production. `startup_bootstrap_config_store_safe()`
    (`src/services/config_store/store.py`) used to also call
    `get_config_store(mode='live')` + `store.refresh(client)` to "warm
    the bound project's store" -- but `src.main`'s lifespan runs
    unbound by design, so that call always raised `ProjectNotBound`,
    which the function's own broad `except` swallowed, silently
    returning `None` (no poll task) on every real deployment. Dropped
    the unreachable warm-up; `ensure_global_configs_index` still runs
    first, and the function now returns
    `_poll_all_active_projects(...)`'s task directly -- its own first
    tick binds and refreshes every active project. Red-then-green:
    `test_startup_bootstrap_config_store_safe_starts_poll_task_unbound`
    (new, `tests/curation/test_config_store.py`) reproduced the
    reviewer's exact probe (`assert task is not None` failed with
    `config_store_bootstrap_skipped` logged) against the unfixed code.
  - **MJ3** (major, found in the re-review of this same pass; fix-on-fix):
    MJ1's fix still ran `ensure_global_configs_index` inline before
    `create_task`, inside a broad `except` that returned `None` on any
    failure there -- an unreachable OpenSearch at startup, or a lost
    index-create race surfacing as `resource_already_exists_exception`
    before `indices.exists` sees the winner's index. Both are realistic
    on a cold stack start (production `yolo-api` has no
    `opensearch: service_healthy` gate ahead of its 32 workers), and
    nothing ever retried, so that worker had no poll task for its entire
    lifetime -- M4 stayed inert there, contrary to what MJ1's own
    docstring claimed ("`_poll_all_active_projects`'s own first tick
    still runs once OpenSearch recovers"). Fixed by mirroring
    `src.services.projects.bootstrap.startup_bootstrap_project_registry_safe`'s
    retry-then-poll shape: `startup_bootstrap_config_store_safe()` now
    always returns a real task -- it tries the index-ensure once inline,
    and on any failure hands off to a task that retries with backoff
    (1s, doubling to a 30s cap) until it succeeds, then runs
    `_poll_all_active_projects` forever. Corrected the function's
    docstring to state this plainly instead of asserting a recovery path
    that didn't exist. Red-then-green:
    `test_startup_bootstrap_config_store_safe_retries_until_opensearch_reachable`
    (new, `tests/curation/test_config_store.py`) makes `indices.exists`
    raise a connection error on the first 3 calls, then succeed --
    failed with `assert task is not None` against the unfixed code
    (`None`, no task), passed once the retry-then-poll wrapper landed.
  - **MJ2** (major): the new unprefixed `op_global_configs` index broke
    the live verify harness's `verify_`-prefix safety guard
    (`tests/live/conftest.py`'s `harness_safety_guard`). The code
    already read the index name from `OP_GLOBAL_CONFIGS_INDEX`
    (`global_configs_index()`, `store.py`) rather than hardcoding it, so
    this was purely a compose-file gap: `docker/test/compose.yml` now
    sets `OP_GLOBAL_CONFIGS_INDEX=verify_global_configs` alongside the
    existing `OP_PROJECTS_INDEX=verify_projects`, and
    `tests/live/conftest.py`'s `INDEXES` map gained a `global_configs`
    entry (a hardcoded `verify_global_configs` literal, so its own
    static `verify_`-prefix check always passes and does not itself
    verify the compose file and the map agree -- the real protection is
    the harness's live stray-index scan against `_cat/indices`, which
    does check the two agree).
  - **m1** (minor): the guard test for `op_global_configs` isolation
    (`tests/projects/test_opensearch_guard.py::test_global_configs_index_is_a_legitimate_unowned_index`)
    now builds its URLs from the real `global_configs_index()` resolver
    instead of a hardcoded `'op_global_configs'` literal, so it would
    catch the index resolving into a project's own namespace. Verified:
    mutating `global_configs_index()`'s default to
    `op_prj_default__configs` now turns this test red (it previously
    stayed green against the hardcoded literal).
  - **m3** (minor): minor 5's four `vlm_called = True` call sites had no
    test coverage beyond the bulk-writer gate test -- removing all of
    them left the full suite's pass/fail outcome unchanged except for
    that one test. Added `tests/curation/test_vlm_called_call_sites.py`
    with one test per path (the cascade verify path via
    `verify.py::_verify_with_vlm`, the combined single-crop path via
    `combined.py::_try_combined_class_region`, the Stage A visibility
    batch and the Stage B combined batch, both in `runner.py`) plus one
    negative test (the high-confidence secondary-segmenter auto-skip
    path must NOT set `vlm_called`). Red-then-green: removing the four
    production `vlm_called = True` assignments turned the four positive
    tests red while the negative test and the pre-existing gate test
    stayed green, confirming the new tests close the gap the reviewer
    found.
  - **m2** (minor, documented not fixed -- W9's call): reading the
    global store while a project is bound silently degrades to an
    empty, stale snapshot (the project guard refuses the I/O; `refresh`
    treats that like any other failure). Added a docstring note on
    `get_global_config_store()` making this explicit, per the review's
    guidance that the actual read-while-bound rule is W9's decision, not
    this pass's.
- **W2-finish minors pass (2026-09-27).** Closes 4 of the W2 review's 7
  minors the prior fix pass left open or didn't fully close (`w2_review_2026-09-27.md`):
  - **Minor 2** (G1 copied the current body, not the activated
    revision): `_clone_activations` (`src/services/projects/clone.py`)
    now reads `config_doc_id(kind, name, activation['revision'])` --
    the immutable revision copy that was actually active -- instead of
    `config_doc_id(kind, name)` (whatever the source has saved since,
    which diverges once a pack/profile is saved again after being
    activated). Red-then-green:
    `test_clone_activations_copies_the_activated_revision_not_the_current_body`
    (new) failed with the stale body (`{'v': 2}` instead of `{'v': 1}`)
    against the unfixed code.
  - **Minor 3** (the `except (NotFoundError, KeyError)` test-double
    accommodation in `clone.py`): re-assessed and fixed, reversing the
    prior pass's "too risky" call. `tests/projects/conftest.py`'s
    `FakeLifecycleOpenSearch.get()` now raises `NotFoundError` on a
    missing doc like the real client (and like
    `tests/curation/_fake_config_opensearch.py`'s `FakeConfigOpenSearch`
    already did) instead of returning a `{'found': False}` body --
    contained, because every production caller of `client.get()` in
    `registry.py`/`bootstrap.py` already handles BOTH shapes
    defensively (checked by running the full `tests/projects/` suite,
    367 passed, after the fake change alone). `clone.py`'s three
    `except (NotFoundError, KeyError)` sites are now real-404-only:
    two collapse entirely (`get_activation` already maps a 404 to
    `None` itself, so nothing there could still raise), the third
    (a raw `client.get()` for the activated revision copy) keeps
    `except NotFoundError`, dropping `KeyError`. Verified by the full
    `tests/projects/` suite (367 passed) and `tests/projects/test_clone_activations.py`
    (5 passed) after the change.
  - **Minor 4** (`GET /settings` hid `detection_profile: off`):
    `_config_store_axis_defaults` (`src/routers/curation/settings.py`)
    now reports `'off'` explicitly instead of skipping the axis --
    "never activated" (absent from `defaults`) and "explicitly turned
    off" (`'off'`) are distinct per the store's own `AxisRef` docstring.
    Applies to both config-store axes uniformly (`prompt_pack`'s `null`
    deactivation surfaces as `'off'` too, not just `detection_profile`'s).
    Red-then-green:
    `test_put_detection_profile_off_and_on`/`test_put_prompt_pack_null_deactivates`
    (updated) failed against the unfixed code (`'detection_profile' not in
    defaults` / `'prompt_pack' not in defaults` no longer held once the
    assertions were flipped to expect `'off'`).
  - **Minor 5** (the worker stamped `vlm_prompt_pack` on every region
    write, even when no VLM call contributed to it): `_ItemTask`
    (`scripts/curation/worker/state.py`) gains `vlm_called: bool = False`,
    set at every point a VLM call actually ran for that task this pass
    (`verify.py::_verify_with_vlm`, `combined.py`'s combined-cohort call,
    and `runner.py`'s two batched VLM stages -- call-site-only diffs per
    non-negotiable 8). `bulk_writer.py`'s `_merge` now gates the
    `vlm_prompt_pack` stamp on the per-task `task.vlm_called`, not just
    the per-batch resolved pack -- a deployment with no VLM configured,
    or a write path that skipped the VLM (e.g. the high-confidence
    secondary-segmenter auto-skip), no longer claims a VLM ran.
    Red-then-green: `test_bulk_write_stamps_region_profile_and_pack`
    (existing) failed with `KeyError: 'vlm_prompt_pack'` once the gate
    landed, until updated to set `task.vlm_called = True`; new
    `test_bulk_write_does_not_stamp_pack_when_no_vlm_call_happened`
    covers the previously-missing case.
  - **Minor 6** (`registry_reclassify.py`'s docstring/code mismatch):
    the docstring said the default pack is "the active pack"; the code
    called `resolve_prompt_pack` (env/file default only, never
    store-aware). Now calls `active_prompt_pack`, matching the
    docstring and W2's B4 fix elsewhere. Red-then-green:
    `test_default_pack_resolves_through_the_store_not_the_env_file_default`
    (new) failed (`active_prompt_pack` never consulted) against the
    unfixed code.
  - **Minor 7** (the leak sweep's `_FakeTransport` couldn't run the
    painless `bump_config_revision` script, so it had no real coverage
    of the config-store write path): re-assessed and fixed.
    `tests/curation/test_cross_project_leak.py`'s `route_bodies()` now
    puts a config-store axis (`prompt_pack: GENERIC_ITEM_PACK.name`) in
    `PUT /settings`'s body instead of an empty `defaults`, and
    `_FakeTransport`'s `_update` action now models the real
    create-with-upsert-vs-script-bump distinction (mirroring
    `_fake_config_opensearch.py`'s `FakeConfigOpenSearch.update`).
    Red-then-green: `test_every_scoped_route_stays_inside_the_bound_project`
    failed with `500 ... KeyError` for both project orderings against
    the unfixed fake, once the route body change alone landed.
  - **Not addressed, left as documented (minor 1):** `name@rev` pinning
    is still a no-op -- explicitly deferred to W3 in the original W2
    commit message; out of scope for this pass per the brief.
- **W2 review fix pass (2026-09-27).** Addresses the independent W2
  review's 5 blockers and 7 majors (`w2_review_2026-09-27.md`):
  - **B1** the real worker never held a runtime per project. The
    producer loop now iterates `project_registry.active_projects()`
    every cycle, binding each in turn (`_sync_project_runtime`) so each
    project's `ConfigStore` and `RegionRuntime` are built/refreshed
    under that project's own context. `ProjectNotBound` is never
    suppressed -- store creation only ever happens inside a real
    `bind_project(record)`. Every per-item stage (`stage_a_consumer`,
    `stage_a_vlm_visible`, `stage_a_sam_consumer`, `stage_b_combined`)
    now resolves `rt = _rt_for(t)` (raises
    `RegionProfileNotConfiguredError`, caught by the stage's own
    exception handler as a drop-and-retry, for a project with no
    runtime yet) instead of reading process-wide `detector`/`segmenter`/
    `ocr_recognizer`/`vlm`/`profile`/`pack`/`text_rules` closure
    variables. `RegionDetector`/`PaddleOcrTextRecognizer`/
    `SegmenterClient`/`VlmLabeler` are passed into `build_runtime` as
    parameters (never imported fresh), so a real
    `test_two_project_worker_alpha_activation_swaps_alpha_only` test
    drives `worker.run()` with two real projects end to end and
    confirms alpha's detector-construction count increases on an
    alpha-only activation while beta's stays put.
  - **B2** pinned mode could never swap past the first cycle
    (`refresh()` only staged `pending_snapshot`; the check compared
    `store.current`, which pin_active() alone moves). `maybe_hot_reload`
    now reads `pending_snapshot or current`, and `quiesce_and_swap`
    pins strictly between the drain and the build.
  - **B3** the store silently ended up in `live` mode in a `--project`
    deployment (an earlier default-mode `get_config_store()` call
    stuck). The store is now always created pinned inside
    `_sync_project_runtime`, the first thing to touch it for a given
    project. The writer's `out_q.task_done()` no longer fires at
    dequeue time -- it fires once per item inside `_flush()`, only
    after that item's write actually completed, so `quiesce_and_swap`'s
    drain (`out_q.join()`) is now a real guarantee that every
    old-runtime item is durably written (and stamped with the store
    state that was current when it was flushed) before the swap
    proceeds.
  - **B4** a pack activation rebuilt with the env/file pack
    (`resolve_prompt_pack`) instead of the activated one. Both the
    initial build and every swap now resolve via `active_prompt_pack`.
    `profile_revision`/`pack_revision` are computed from the resolved
    object's own name matching the activation ref (`_revision_for`), so
    a fallback to the env default never inherits a stale revision.
  - **B5** the snapshot could pair a fresh revision (read via realtime
    `GET`) with a stale near-real-time `_search`. `_load_snapshot` and
    `_next_revision` now force `indices.refresh(index)` before
    searching. `tests/curation/_fake_config_opensearch.py` gained
    `NearRealTimeConfigOpenSearch`, a fake that actually models the lag,
    reproducing the reviewer's probe #8 as a real red-then-green test.
  - **M1** `runtime:detection_worker:<host>` docs are now written (once
    per project, throttled to 60s, immediately on the first sync of a
    project) via `upsert_project_runtime_doc`.
  - **M4** the API's background poll loop (`_poll_all_active_projects`)
    now fans out over every active project's own store each tick,
    not just the one bound at lifespan startup.
  - **M5** `clone_settings`'s `activations` axis now refuses a target
    that already has its own active pack/profile up front
    (`target_not_empty`, before any write), and additionally maps a
    `RevisionConflictError`/`ActiveConflictError` from the write itself
    to a structured 409 as defense in depth.
  - **M6** the settings bridge now resolves a stored pack/profile's own
    current revision before activating it (never `None` for a real
    stored config), and `_axis_ref` no longer coerces a genuinely-`None`
    revision (an env/file id) to `0` -- two processes reading the same
    activation now agree on its revision.
  - **M7** `text_hint_on` (plus `vlm_available`, `item_text_enabled`,
    `item_text_min_conf`) moved onto `RegionRuntime`, computed fresh in
    `build_runtime` from the runtime's OWN profile/segmenter -- a swap
    to a profile with different text-hint settings no longer keeps the
    old gate.
  - **Cropwright W3 UI (C2/Q5).** `ActiveConfigResponse` gained
    `source` (`'stored' | 'env' | 'off'`), `activated_at` and
    `applied: list[AppliedRuntime]` per any_domain_plan.md §7.2/§7.3
    (`AppliedRuntime` is new). No route serves this yet (W3/W4 land the
    CRUD routes); this is the shared model Cropwright's contract already
    expects. Contracts regenerated.
  - **Not done, recorded as remaining work (M3): since closed.** At the
    time of this pass, the `op_global_configs` global store (for W9
    endpoints / `local_vlm:desired`) did not exist yet and
    `ConfigStore`/`get_config_store` were project-scoped only. Built by
    W2 review M3 (2026-09-27) -- see the `op_global_configs` entry under
    Added, above.
  - **Minors not addressed: four of five since closed.** At the time of
    this pass: `name@rev` pinning was still a no-op; `GET /settings`
    hid `detection_profile: off`; the worker stamped `vlm_prompt_pack`
    even when no VLM ran; `registry_reclassify.py` had a docstring/
    behavior mismatch; and `_clone_activations`'s
    `except (NotFoundError, KeyError)` test-double accommodation was
    unchanged. The W2-finish minors pass (above) closed all of these
    except the first: Minor 4 (`detection_profile: off`), Minor 5
    (`vlm_prompt_pack` gating), Minor 6 (`registry_reclassify.py`
    docstring) and Minor 3 (the `except` accommodation, reversing this
    pass's "too risky" call). **Still open, deferred to W3 by design:**
    `name@rev` pinning remains a no-op.
- **Docs site: one-line installer.** New `getting-started/installer` page
  (tiers, `--unattended`, verifying `SHA256SUMS` with integrity-not-
  authenticity wording, the Cropwright LAN default and `--local-only`,
  OpenSearch heap sizing, upgrade / rollback / uninstall, exit codes).
  `quick-start` now leads with the installer, with install-from-source below;
  `deployment/security` covers LAN access.
- **Installer docs.** README Quick Start is now the one-line installer
  (tiers, `--unattended`, verifying `SHA256SUMS`, the LAN/Cropwright
  network decision), with "Install from source" below it. `INSTALLATION.md`
  documents every installer flag and consent variable, upgrade / repair /
  rollback / uninstall, offline `--release-dir` bundles, OpenSearch heap
  sizing and troubleshooting by exit code. `SECURITY.md` states that release
  checksums prove integrity, not authenticity. Static tests pin the network
  wording and that every `--help` flag is documented.

### Changed

- **OpenSearch heap is sized from host RAM in one place.** New
  `scripts/lib/opensearch_heap.sh` (`opensearch_heap_for_host`: RAM/8,
  clamped to 1-8 GB; `opensearch_shard_budget`) is used by both
  `setup-openprocessor.sh` and `scripts/lib/config.sh`. `config.sh` no
  longer takes the heap from the GPU profile, keeps an `OPENSEARCH_HEAP`
  the user already set on a forced regeneration, and its compose override
  interpolates `${OPENSEARCH_HEAP}` instead of a baked value. The
  installer summary prints the heap and the soft shard budget (heap GB x
  `OP_SHARDS_PER_HEAP_GB`, new advanced knob, default 20).

### Fixed

- **P3F finish pass 4 (2026-09-27).** Closes the pass-3 confirmation
  re-review's two remaining small items (F1, F2) plus a nit (n-f):
  - **F1 (the important one -- a genuine data-loss bug under the real
    production topology)**: pass 3's `delete._FINISH_IN_PROGRESS` guard
    is per-WORKER-PROCESS only, and `yolo-api` runs `--workers=32`. A
    retried DELETE that lands on a different worker (31 times out of 32
    in production) had its own, empty copy of that guard and could not
    see that a finish for the same slug was already running elsewhere.
    The review's cross-worker probe showed the exact failure: finish A
    timed out on its drain wait and rolled the record back to `active`,
    while finish B -- on the simulated second worker, unaware of A --
    went on to unload the project's models and delete all 7 of its
    indexes anyway, refusing only at the very last step (the tombstone
    write), by which point the data was already gone. Fix:
    `delete_project_finish` now claims exclusive ownership of the finish
    with a real cross-process primitive, right after the drain succeeds
    and before the first irreversible step (model unload) --
    `_refetch_for_write(expect_status='deleting')` followed by an
    OCC-guarded `write_record`. A peer finish that already moved the
    record off `deleting` (e.g. a sibling's rollback) makes this claim
    raise 409 `invalid_transition` before anything destructive runs; two
    finishes whose claim reads race each other resolve via ordinary
    OpenSearch document-version OCC (`RevisionConflictError` -> 409
    `revision_conflict`). This works across all 32 worker processes
    because it is backed by OpenSearch's own document versioning, not an
    in-memory set any one process can see. The now-inaccurate
    "process-wide" wording describing the pass-3 guard (`delete.py`,
    `_FINISH_IN_PROGRESS`'s docstring, and this file's own pass-3 entry
    above) is corrected to say what it actually protects: one worker
    process, not the deployment.
  - **F2 (known gap, documented + best-effort cleanup)**: a losing
    resurrection attempt -- a create that loses the MA1
    `expect_status='building'` race on its final `active`/`failed` write
    because a concurrent stale-`building` DELETE won and tombstoned the
    slug first -- can leave up to 7 freshly created
    `op_prj_<slug>__*` indexes unreachable under a now-retired slug
    (needs a create running past `_BUILDING_STALE_SECONDS`, 120s, with a
    DELETE landing inside that exact window; rare, and it costs only
    shards, never a correctness bug). This was previously silent.
    `create_project` now logs `project_create_orphaned_after_delete`
    with the exact orphaned index names whenever this fires, and
    best-effort deletes them itself (any failure to do so is logged and
    swallowed -- this is cleanup, not a correctness path) since the
    retired slug can never own them again anyway.
  - **Nit (m5 job.json label parsing)**: `_train_job_label` (`busy.py`)
    guards against a `job.json` that is valid JSON but not an object
    (e.g. a bare list) -- it used to call `.get(...)` unconditionally and
    raise `AttributeError`, failing the busy preflight (and with it
    delete/archive) for a hand-edited or corrupted `job.json`. Now
    treated the same as missing/unreadable: falls back to the job id.

- **P3F finish pass 3 (2026-09-27).** Closes the "MERGE AFTER FIXES"
  re-review's two majors and its m-a path-escape gap:
  - **MA1**: a status-transition write now re-validates the status it
    still owns, not just the storage-level OCC token. `_refetch_for_write`
    takes an `expect_status` argument and raises 409 `invalid_transition`
    if a fresh re-read is no longer in that status -- applied to create's
    `active`/`failed` writes (`expect_status='building'`) and
    `delete_project_finish`'s drain-timeout rollback and tombstone
    (`expect_status='deleting'`). Without this, a re-read taken
    immediately before a write always has a trivially-current seq/term
    (nothing else was writing at that exact instant), so OCC alone never
    caught a slow create's late `active` write resurrecting a slug a
    stale-building delete had already tombstoned. `delete_project` itself
    now reads the record ONCE (`_get_mutable_record`) and runs every
    precondition check plus the write against that same read's seq/term,
    instead of checking against a possibly-stale registry snapshot and
    then re-reading fresh only at write time. A new `delete._FINISH_IN_PROGRESS`
    guard (plus a router-level `_BACKGROUND_DELETE_TASKS` keyed by slug)
    also ensures only one `delete_project_finish` genuinely runs to
    completion per slug at a time -- **within one worker process**. As
    pass 4 below found, this guard is per-worker-process only and does
    NOT protect across `yolo-api`'s `--workers=32`; the real cross-process
    fix landed in pass 4.
  - **MA2**: `delete_project_finish`'s model-unload step (and
    `dry_run_delete`'s `promoted_models` report) now enumerate EVERY
    model a project owns (`_owned_models`, keyed on
    `promote.json.project`), not just the `shared=True` subset
    (`_shared_model_users`, now used only for the `in_use` refusal). A
    project's own models -- private ones included, the common case --
    are always unloaded on a normal delete; `force` only bypasses the
    `in_use` 409 for the shared subset, never whether unload runs.
  - **m-a**: the delete path-escape guard (m1, previous pass) covered
    only `train_jobs_dir`/`autolabel_dir`. The other 6 of the project's
    8 dirs still accepted `path == shared_root` itself (a corrupted
    resources record pointing at the multi-project root could wipe every
    sibling project's dir tree). One guard
    (`_require_project_scoped_path`) now covers all 8, each requiring a
    strict `<shared_root>/<slug>`-rooted path, always raising
    `path_escape`. Path validation (`_validate_delete_paths`) also now
    runs as a preflight in `delete_project_finish`, before the drain
    wait and the irreversible index delete -- previously it ran only
    inside dir removal, itself after indexes were already gone, so a
    `path_escape` left the record wedged `deleting` forever.
  - **m5 (partial, from the prior pass)**: a train job's `JobRef.label`
    is now its submitted `mlflow_run_name` (read from the companion
    `<job_id>.job.json`) when one was set, falling back to the internal
    job id only when it wasn't -- documented explicitly rather than
    always silently treating the job id as a human label.

- **P3F finish pass 2 (2026-09-27).** Closes every item the P3 re-review
  still marked open (verdict FIX-FIRST):
  - **M4 retry**: a re-issued `DELETE ?confirm=<slug>` on a record already
    `deleting` (a prior finish attempt's index or model-unload step
    failed) now answers 202 and re-triggers the finish, instead of 409
    `invalid_transition`.
  - **N1**: a `building` record left by a mid-create failure no longer
    wedges forever. `create_project` catches a failure in its own initial
    `write_record` (distinguishing a genuine storage-level slug conflict,
    propagated untouched, from its own `bump_revision` failing after the
    doc landed, which now flips the record to `failed`). A delete-side
    escape hatch also allows deleting a `building` record whose
    `updated_at` is stale (>120s); a fresh one still 409s.
  - **B2(a) residual**: `create_project` now calls `registry.refresh_strict()`
    (raises) right after the `building` write, and verifies every one of
    its own indexes actually exists before ever writing `active` --
    `_ensure_indexes` is itself fail-open, so refresh_strict alone did
    not close the gap that let a live create return `active` with zero
    real indexes.
  - **M5 step 4**: `delete_project_finish` now unloads the project's own
    promoted, shared models via P2's `unload_triton_model` primitive
    (after the drain wait, before index deletion); `dry_run_delete`
    reports them in `promoted_models` instead of a hardcoded `[]`.
  - **B2(b)**: the `FakeLifecycleOpenSearch`/`_noop_ensure_indexes` test
    stub across `tests/projects/*` now really creates the bound
    project's indexes (`fake_ensure_indexes`), so `create_project`'s
    index-verification check has real state to check, and a genuine
    `indices.create` failure (simulated) is proven to still end the
    create `failed`.
  - **Minors**: m1 (the delete-path directory guard for
    `train_jobs_dir`/`autolabel_dir` was checked against a root derived
    from the same path, which could never refuse anything -- now guards
    against the real shared root with a `path_escape` refusal), m2 (every
    status-transition write rebuilds its doc from a fresh read, not a
    stale closure snapshot, so a concurrent write landing during a
    delete's up-to-60s drain wait is no longer silently discarded), m5
    (`JobRef.started_at` is now a real timestamp or `null`, never an
    always-`''` filler), m7 (the 10s capacity cache is now busted on
    every create/delete), m8 (heap sum excludes non-data nodes; the warn
    message no longer rounds 0.5 GB down to "0 GB"), m10 (dry-run index
    counts report `null`, not `0`, when uncountable). m4 (cross-document
    races on `_last_active_check`) and m12 (`GET /projects`'s per-project
    `validated_count` N+1) are documented as deferred, not fixed --
    both need infra (distributed locking; a cross-index aggregation the
    test fakes don't model) this pass does not add.
- **P3 review fix pass (2026-09-27).** Addresses the independent P3 review's
  blocker and majors:
  - M1: `POST /projects` create is now storage-OCC-safe (`op_type='create'`);
    a concurrent create of the same slug 409s `slug_taken` for the loser
    instead of silently overwriting.
  - M7 / m9: every clone-on-create refusal (unknown axis, clone into itself,
    a source that is not `active`/`archived`) now runs *before* the first
    write, so a refused clone burns no slug, creates no indexes and leaves
    no `failed` record. Clone-into-itself is a clean 422 `combine_invalid`,
    not a 500 `SameFileError`. New error code: `clone_source_not_ready`.
  - M2: a read-only bind (archived project, or a stale registry) now
    refuses every non-safe HTTP method at bind time (409 `project_archived`
    / `project_read_only`) before the route handler runs, covering
    file-backed writes the OpenSearch guard never saw.
  - M6: `tests/curation/test_cross_project_leak.py`'s `leak_env` now seeds
    the shared `op_projects` registry doc, so the leak sweep's lifecycle
    mutations (PATCH/archive/unarchive/clone_settings) exercise a real
    write behind the real guard instead of 404ing before ever reaching it;
    added a create-then-real-delete pass asserting other projects' data is
    untouched.
  - Fixed the test suite's process-wide default project registry stub
    (`tests/conftest.py`) so it is never reported `stale` by M2's new
    read-only gate -- it is a deliberately frozen, authoritative-for-tests
    snapshot, not an instance that fell behind.

### Added

- **W2 finish pass (config store worker wiring, glue G1).**
  `scripts/curation/worker/runtime.py` gains a real `build_runtime`
  (extracted, testable Triton/segmenter/OCR/VLM construction),
  `RuntimeHolder` (one `RegionRuntime` per project slug -- activating a
  profile in one project never touches another's holder entry, backed
  by the config store's existing per-slug `ConfigStore` isolation), and
  `quiesce_and_swap` (drains the given queues, then rebuilds). The
  detection worker's bulk writer (`scripts/curation/worker/bulk_writer.py`)
  now stamps `RegionFields.profile`/`profile_revision` and
  `vlm_prompt_pack` on every region write -- the 4th (worker-side) stamp
  site, alongside the three route-level ones. `CLONEABLE_AXES` gains
  `activations`: cloning a project now optionally copies the source's
  active prompt-pack/region-profile config body and activation into the
  target (`src/services/projects/clone.py::_clone_activations`).
  `tests/curation/test_worker_hot_reload.py` (new) covers
  `RuntimeHolder`/`config_wants_swap` project isolation, `build_runtime`,
  `quiesce_and_swap`, and the write-path stamping (including a
  store-activated profile's revision vs. an env-registered profile's
  `None`); `tests/projects/test_clone_activations.py` (new) covers the
  clone axis. `test_folded_roles_by_id_only.py`,
  `test_configs_mapping_union.py` (including the "6 distinct indexes"
  glue-G1 check) and `test_axis_ids.py` were already present on this
  branch and verified green.
  **Producer-loop wiring (follow-up).** `build_runtime` now takes its
  four heavy-IO constructors (`region_detector_cls`, `ocr_recognizer_cls`,
  `segmenter_cls`, `vlm_cls`) as parameters instead of importing them
  fresh, so `runner.py` passes its own module-level names
  (`RegionDetector`, `PaddleOcrTextRecognizer`) and the
  `region_worker_main` shim's (`_wkr.SegmenterClient`, `_wkr.VlmLabeler`)
  -- the exact names `test_region_worker.py`/`test_region_text_worker.py`
  monkeypatch, so a rebuild honours the patch on every call, not just
  the first. `RuntimeHolder` now tracks synced `AxisRef` pairs
  (`get_synced_refs`/`set_synced_refs`) separately from a runtime's own
  always-populated `profile_ref`/`pack_ref`, and a new
  `maybe_hot_reload(...)` is the producer loop's per-cycle check: it
  refreshes the project's store and only drains + rebuilds when the
  store's served `(active_profile, active_pack)` pair actually differs
  from what was last synced -- never on object identity, never every
  cycle. `runner.py`'s producer loop calls it once per fetch cycle,
  reassigning the `profile`/`pack`/`detector`/`segmenter`/
  `ocr_recognizer`/`text_rules`/`vlm`/`item_text_enabled` closure locals
  via `nonlocal` when it returns a runtime. `test_worker_hot_reload.py`
  gained `test_build_runtime_uses_the_passed_in_constructors_not_fresh_imports`
  and `test_maybe_hot_reload_never_swaps_when_activation_is_unchanged`
  (asserts a constructor's call count stays at 1 across three
  no-activation-change cycles). All 62 targeted worker tests
  (`test_region_worker.py`, `test_region_text_worker.py`, and five other
  worker suites) pass with the wiring live -- no monkeypatch bypass, no
  per-cycle swap spam.
- **P3 finish pass, Cropwright backend asks (2026-09-27).** `GET
  {prefix}/models/status` now serves `owned: bool` (this route's own
  ownership check, never inferred client-side from `project`) and
  `sharing_revision: int | None` (only for an owned entry -- the value
  `PUT .../sharing` needs as `expected_revision`) on every entry; a
  foreign shared entry is served `unloadable: false`. `GET {prefix}/pause`
  now also reports `paused_by: list[str]` (`'project'` / `'gpu_training'`)
  and `reason: str | None` for the global GPU/training claim
  (`gpu_arbiter.read_training_lock`); `ProjectSummary.paused` lets `GET
  /projects` render a per-row paused chip with no extra reads.
  Pause/resume now publish `project.paused` / `project.resumed` on the
  global event stream (BA-P2-1, BA-P2-2, BA-P2-4, BA-P2-5, BA-P2-7).
- **P3 finish pass, final merge.** Merged `cutover/projects-workers`
  (through `fix(projects): refresh detection-worker liveness on a
  timer`) into `cutover/projects-lifecycle`: the detection-worker
  fairness scan now re-reads its liveness file on a timer instead of
  once at process start, plus a per-project worker-runtime regression
  test. No conflicts; `cutover/projects-foundation` had not moved past
  what was already merged. Full suite (4287 passed, 5 skipped),
  pre-commit, and contract generation all verified green post-merge.
- **P3F finish pass (projects lifecycle).** `delete`/`archive`'s busy
  check now runs through `src.services.projects.busy.running_jobs`
  (§5.4's real per-project job inventory) instead of a bespoke file
  scan; the 409 `project_busy` body carries typed `JobRef` objects
  (`kind`, `kind_label`, `id`, `label`, `started_at` -- Cropwright rev-3
  delta 11), not raw ids. `ConfigErrorDetail.jobs` is now
  `list[JobRefWire] | None`.
- Delete's §5.5 shared-promoted-model guard: a project that owns a
  model opted into cross-project sharing (`promote.json.shared`) is
  refused (409 `in_use`) unless `force=true`, which proceeds and logs
  `project_delete_forced_past_shared_models` distinctly. **Known gap**:
  the *dependent project* list this returns is the project's own shared
  model names, not consumer slugs -- there is no reverse index of
  "which project actually uses model X" yet (needs the not-yet-landed
  W4 profile-CRUD wave; see the `TODO(W4/profile_validation)` already in
  `_models_sharing.py`).
- `registry.write_record` raises `RevisionConflictError` on a losing
  OCC race (`if_seq_no`/`if_primary_term` stale); `lifecycle.write_record`
  translates that into the API's 409 `revision_conflict`, so a second
  concurrent writer never silently clobbers the first.
- `ProjectRegistry.stale`: true right after the most recent
  `ensure_fresh()` failed. The request binder (`_project_deps.py`) now
  binds read-only whenever the registry is stale, not just when the
  cached status is `archived` (P1R minor 10: a project flipped to
  `deleting` while OpenSearch is flaky must not bind writable off a
  stale snapshot).
- `src/services/projects/clone.py`: `clone_settings`/`clone_settings_into`
  split out of `lifecycle.py` (700-LOC ratchet); re-exported from
  `lifecycle` for existing callers.
- `ensure_region_class()` now also runs at the end of `create_project`,
  and inside `clone.py`'s `_apply_clone` whenever `'classes'` was not
  one of the cloned axes -- `bootstrap.py`'s startup seed only ever
  covered projects that existed when the process booted, so a project
  created (or cloned without its classes) afterward had an empty
  registry until the next restart.
- Confirmed already-correct and covered with new regression tests:
  delete's 202/background-completing shape (delta 10), and the
  registry's `search_after` pagination past OpenSearch's 1000-hit
  default result window (P1R minor 4).
- `GET /curation/projects/{project}/models/status?include_other_projects=true`
  also lists other projects' promoted models whose owner shared them
  (§5.5 #3). Every Triton entry now carries `project` (owner slug, null
  for base models), `shared` and `class_mapping: {mapped_count,
  unmapped}` (null for a model with no class list); external entries
  carry `project: null, shared: false, class_mapping: null`.
- `GET /curation/projects/{project}/models/{name}/class_mapping`: the full
  name mapping of a model onto the bound project's registry (`model`,
  `model_project`, `project`, `entries[{model_id, model_name, class_id,
  class_name, match}]`, `unmapped`, `not_covered`, `labels.match`), 404
  `model_not_found` for another project's unshared model (Cropwright
  delta 8).
- **Cross-project model sharing (§5.5, owner D1).** New
  `src/services/training/model_classes.py`: `model_classes()` reads a
  model's own classes from `promote.json.classes` (model order), else
  `labels.txt`; `model_class_mapping()` matches a model's classes onto
  the *consuming* project's registry by name (exact, then
  case-insensitive) -- runs for every model, own-project included, so a
  class renamed since training shows up as unmapped there too. Never a
  raw model id crosses a project boundary.
- `PUT /curation/projects/{project}/models/{name}/sharing` -- owner-only
  opt-in/opt-out (404 for a non-owner), optimistic concurrency via
  `promote.json.sharing_revision` (409 `revision_conflict`). The
  used_by/in_use cross-project detector-usage scan is a documented
  `TODO` (needs W4's per-project `DetectionProfile` read, not merged
  here); unsharing is never refused yet.
- `POST /curation/projects/{project}/pause`, `POST .../resume`, `GET
  .../pause` -- the write side of the `pipeline_paused.flag` file
  sentinel the multi-project workers already read.
- `src/services/projects/busy.py`'s `_detection_worker_inflight` reads
  the real per-project `runtime_detection_worker_<host>.json` liveness
  files `fairness.py` writes, instead of a `[]` stub.
- `triton_promote.py`'s `promote()` now writes `promote.json.classes`
  (== `labels.txt`, model order), `shared` (preserved across a
  re-promote) and `class_remap_source`.

### Fixed

- Bake-off queue docs (`docs/CURATION.md`, `env.template`, `bakeoff.py`,
  `bakeoff_runner._pending_job_files`) described
  `$OP_STATE_DIR/bakeoff_jobs` / `OP_BAKEOFF_JOBS_DIR` as the router's
  queue. Every project, `default` included, queues in
  `$OP_STATE_DIR/projects/<slug>/bakeoff_jobs`; the evaluator must watch
  `$OP_STATE_DIR/bakeoff_jobs` on the API's state-dir path to find them.
- `PUT .../models/{name}/sharing` answers its 404s through `api_error`
  (`{"detail": {"error": "model_not_found", "message", "project", ...}}`)
  instead of a bare string detail.
- `PUT .../models/{name}/sharing`'s revision check is atomic: the
  read-compare-write of `promote.json` holds a per-model `flock`
  (`job_lock.exclusive_file_lock`, new blocking sibling of
  `exclusive_start_lock`) and writes via temp file + rename
  (`src/services/training/promote_json.py`). Two concurrent PUTs on the
  same `expected_revision` now give one 200 and one 409
  `revision_conflict` instead of two 200s. A re-promote takes the same
  lock and keeps `sharing_revision` (it used to drop it back to 1).
- `src/services/projects/busy.py`'s `running_jobs()` now reports running
  probe, item-scores, selection and viz jobs (each module's own
  `state.json` + heartbeat busy rule, read for the given project), so a
  P3 delete/archive busy check cannot pass while one runs. A detection
  worker liveness file older than the worker heartbeat window
  (`worker_liveness.DEFAULT_MAX_AGE_S`) no longer counts as busy forever.
- `/train/preflight`, `/train/start` and `/train/start_campaign` refuse a
  `dataset_export_dir` outside the bound project's `export_root` with 422
  `{"detail": {"error": "export_outside_project", ...}}`, before any check
  reads the export; `force=true` does not bypass it. Previously another
  project's manifest, registry and label counts were read back into the
  report, and `start?force=true` queued the job.
- Merged the finished `cutover/projects-foundation` (P1) twice (once
  before, once after its final review-resolution pass): resolved P1's
  worker-script conflicts in P2's favour (already multi-project) and
  P1's guard/registry/context APIs in P1's favour, per R-6.
- Adapted to P1's `default` refactor (an ordinary registered project,
  `resources_for_new`-built, no env-derived special case):
  `gpu_arbiter.py`'s train-jobs-dir/bakeoff-jobs-dir resolution, the
  many job/status/manifest/heartbeat test fixtures that assumed an
  unnested default jobs dir, and `_project_owns_model`'s one deliberate
  exception (`default`'s `model_prefix` stays empty, unlike every other
  project, so pre-projects/core-pipeline models keep resolving as
  default's own).
- `scripts/curation/worker/runner.py`'s multi-project registry
  discovery opened a second, unmockable `AsyncOpenSearch` straight from
  `--opensearch`, so every region-worker end-to-end test silently
  discovered zero projects and processed nothing; now reuses the
  already-built (patchable) client.
- `GpuArbiterConfig.bakeoff_jobs_dir`'s `default_factory` read the
  *bound* project's config, which raises `ProjectNotBound` at API
  startup (before any request binds one) and silently killed the
  reconcile-loop task; reads `default`'s own resources directly instead.
- Adapted P1's cross-project leak sweep's autolabel fixture to P2's
  actual (already per-project-function, no module constants)
  `autolabel/job.py`, and registered `preflight_scan._scan_cache` with
  the sweep's process-cache-clearing fixture.
- P2 review fixes (`projects_p2_review_2026-09-27.md`): the GPU arbiter's
  `bakeoff_active()` now sees a bake-off queued in any project (it only
  watched `default`'s dir and restarted the GPU services under another
  project's running bake-off); the API reads `.trainer_capabilities.json`
  from the trainer's watch root, not the bound project's nested jobs dir
  (where nothing writes it); `_project_owns_model` refuses a model whose
  `promote.json` names another project, so `default` cannot inherit a
  project's models when it drops out of the registry snapshot. The route
  sweep no longer exempts 14 routes from its isolation checks.

### Changed

- **Merged the three projects-lifecycle branches (checkpoint 1: merges +
  adapt only).** `cutover/projects-foundation` (P1, default-is-an-
  ordinary-project + no unscoped alias) and `cutover/projects-workers`
  (P2, multi-project workers/busy.py/fairness runner) merged into
  `cutover/projects-lifecycle` (P3, project lifecycle API). Re-added
  `registry.get_record_with_seq`/`write_record` (P1 dropped them with
  `default_project_record`; P3's lifecycle.py still needs OCC-guarded
  writes, now delegating `bump_revision` to `bootstrap.py`'s OCC
  version). `lifecycle._get_mutable_record` no longer synthesizes a
  default record from env -- a missing registry doc is a genuine 404.
  `_project_owns_model` (model unload/status) no longer assumes
  `default`'s `model_prefix` is `''`; it's `'default__'` like any
  project's, so an unprefixed name (core pipeline models, pre-project
  promotes) is owned by `default` specifically rather than by every
  project. Registered P3's five lifecycle mutations (archive/unarchive/
  clone_settings/PATCH/DELETE) in the cross-project leak sweep's
  request-body and unbound-by-design tables.
- **Triton model names are env-overridable settings, not literals**
  (`TritonModelConfig` in `src/config/settings.py`): `FACE_DETECT_MODEL`,
  `ARCFACE_MODEL`, `CLIP_IMAGE_MODEL`, `CLIP_TEXT_MODEL`, `OCR_DET_MODEL`,
  `OCR_REC_MODEL` now read from `os.environ` like `YOLO_MODEL` already
  did, plus two new fields, `OCR_PIPELINE_MODEL` and `PE_IMAGE_MODEL`/
  `PE_TEXT_MODEL`. `triton_client.py`, `fast_face_client.py`,
  `pe_encoder.py` and `scripts/curation/bakeoff/sample.py` now read these
  instead of hardcoding the model name. Documented (commented, advanced)
  in `env.template`.
- **One probe-architecture registry.** `PROBE_ARCHITECTURES` (renamed
  from the private `_PROBE_ARCHITECTURES`) in
  `src/services/curation/probe_models.py` is now the single source of
  truth, imported by `scripts/curation/run_probe.py`,
  `src/services/curation/probe_predictions.py`,
  `src/services/curation/probe_job.py` and `src/routers/curation/probe.py`
  instead of each redeclaring its own copy of the tuple.
  `start_probe_job` now rejects an unknown `architecture` immediately
  (`ValueError`, `422` at `POST /probe/run`) instead of only failing deep
  inside the background task.

### Removed

- `opensearch_heap` from the GPU profiles (`config_templates/profiles/*.json`)
  and `PROFILE_HEAP` from `scripts/lib/gpu.sh`: the heap is a host-RAM
  fact, not a GPU fact.
- **COCO special-case in class-name resolution.** `class_names.py`'s
  `_STOCK_COCO_MODEL_NAMES` fallback (borrowing COCO's vocabulary for the
  stock YOLO11 detector names if `labels.txt` was ever missing) is gone —
  both stock detectors already ship their own `labels.txt`, so this was
  dead safety net that violated the class-identity invariant (names come
  from the model's own labels, never another model's).

### Changed

- **Project lifecycle finish pass (P3 binding inputs).**
  - `DELETE /curation/projects/{project}` documents typed responses:
    200 `DeleteDryRunResponse` (dry run) and 202
    `ProjectLifecycleResponse` (accepted). `ProjectsResponse.capacity` is
    the typed `ProjectCapacityWire` (was an untyped object).
  - Every projects-route error is the typed `ApiErrorResponse`
    (`{detail: ConfigErrorDetail}`), now in the OpenAPI contract;
    `ConfigErrorDetail.capacity` is `ProjectCapacityWire`, so a 409
    `shard_budget_exceeded` carries the full capacity block on the wire.
  - `ProjectSummary` serves `archivable` (status `active`) and
    `unarchivable` (status `archived`). Archive and unarchive refuse any
    other status with 409 `invalid_transition` (new error code;
    `detail.project_status` / `detail.action` name what was refused), and
    `clone_settings` refuses a non-active target the same way.
  - `POST /projects/{project}/clone_settings` checks status, revision,
    axes, source and target emptiness before writing anything and bumps
    the revision only after the copy; a refused clone never changes the
    revision (it used to bump it first, via PATCH).
  - `counts.validated` (items with `class_validated: true`) is computed
    on every route that serves project counts (list, get, lifecycle
    envelopes, `/stats`) and is `null` on all of them when it cannot be
    counted. `/stats` used to count a `label_validated` field no writer
    sets and served 0 on failure.
  - Deleting `default`: the dry run answers 200 with
    `blocking: ["project_protected"]`; a real delete is 409
    `project_protected` with or without `confirm`/`force` (it used to be
    422 `confirm_mismatch` without `confirm`).
  - The last-active-project rule is one helper used by the delete dry
    run and the real archive/delete guards: only other `active` projects
    count (the dry run used to count archived ones, the guards counted
    building/failed/deleting ones).
  - A malformed project slug in any `/curation/projects/{project}...`
    path is 404 `project_not_found`, not a 422 validation error.

### Fixed

- **Installer review round-3 follow-ups (s1-s5).**
  - The install summary no longer claims "every port is bound to
    127.0.0.1" when Cropwright is on the LAN; it names Cropwright as the
    exception.
  - A specific non-loopback `--bind <ip>` now narrows Cropwright to that
    interface instead of leaving it on `0.0.0.0` (`--local-only` still wins).
  - `build_deploy_bundle.sh` stages Cropwright's release files into
    `<out>/cropwright/<tag>/` when given `CW_RELEASE_DIR` (checked against
    `cropwright.lock`), so a `--release-dir` install of the cropwright tier
    is offline. Without them the installer now says it is fetching Cropwright
    from the network instead of doing so silently.
  - An `images.lock` line whose repo differs from the one
    `scripts/lib/image_keys.sh` names for that key is refused (exit 7, nothing
    pulled). This is a consistency check against a release-script mistake,
    not an authenticity check.
  - `--rollback` restores the newest backup of a *different* version, so a
    same-version re-run after an upgrade no longer makes rollback land on the
    version already installed.
- **Trainer capabilities are read from the trainer volume root.** The
  trainer writes `.trainer_capabilities.json` once at `OP_TRAIN_JOBS_DIR`
  (it serves every project), but preflight's `trainer_gpus` check and the
  heartbeat-based reachability probe read it from the bound project's
  `train_jobs_dir` (`.../projects/<slug>/`), so every project saw "no
  capabilities file" and GPU-scoping could never block. Both now read
  `src.config.projects.trainer_jobs_root()`.
- **Bake-offs are per project end to end.** The GPU arbiter only watched a
  flat `<state_dir>/bakeoff_jobs` (`GpuArbiterConfig.bakeoff_jobs_dir`)
  while the router enqueues into each project's own
  `projects/<slug>/bakeoff_jobs`, so a queued bake-off never kept GPU
  containers stopped. `bakeoff_active()` now scans every project's queue
  (`gpu_arbiter.all_bakeoff_jobs_dirs()`); `GpuArbiterConfig.bakeoff_jobs_dir`
  and the `OP_BAKEOFF_JOBS_DIR` / `OP_BAKEOFF_OUT_DIR` settings are
  removed. Results live in `<project bakeoff_jobs_dir>/out` for every
  project (`default` included), and `prune_training_runs.py` prunes only
  the bound project's results instead of every project pruning the one
  shared `bakeoff_out` dir. The post-export prune pins exports from the
  project's own training/bake-off job dirs, not flat env roots no job is
  written to, so a queued training run's export is never pruned.
- **`SegmenterClient.source_name` has no default.** The constructor no
  longer defaults to `source_name='sam3'`; every caller (the worker
  runner, tests) passes the active profile's `segmenter_name` explicitly,
  so a non-default segmenter name can never be silently mislabeled as
  `sam3` in stored candidate provenance.

### Added

- **Projects foundation (P1).**
  `src/config/projects.py` (`ProjectRecord`/`ProjectResources`,
  `resources_for_new`/`new_project_record`, slug validation),
  `src/config/project_context.py` (`ContextVar`-based `BoundProject`,
  `current_project()`/`bind_project()`/`set_bound_project()`,
  `bind_process_project()` for script entry points,
  `run_in_executor_bound()`, `project_jobs_dir()`, `project_env()`), and
  `src/services/projects/` (`registry.py`: the `op_projects` index
  snapshot, revision-gated `ensure_fresh()`/`poll_loop()`, exactly the
  stored records; `bootstrap.py`: idempotent `default` project create; `guard.py`: transport-level
  OpenSearch project guard — `CrossProjectAccess`/`ProjectNotBound`/
  `ProjectReadOnly`, `make_curation_opensearch()` and
  `make_script_opensearch()` as the only client factories;
  `capacity.py`: read-only shard/heap capacity check, no fixed project
  cap; `script_binding.py`: `--project` for scripts).
- **Every curation route is scoped under
  `/curation/projects/{project}/...`** (`src/routers/curation/_mounting.py`),
  binding the project for the request. There is no unscoped alias: an
  unscoped curation path is a 404. The only routes outside a project are
  `GET /curation/projects[/{project}]`, `GET /curation/health` and
  `GET /curation/events`. Served URLs (thumbnails, region thumbnails,
  training artifacts) are always the scoped form.
- **Global `GET /curation/health` and `GET /curation/events`** for
  project-less screens: deployment facts only, and only `project: null`
  events (`project.*` and `combine.*` with `target`). The scoped
  `{prefix}/health` keeps its shape plus `project`.
- `GET /curation/projects` serves `labels.status` and
  `limits.retired_slugs`; `GET /curation/projects/{project}` serves the
  project's counts and a typed `error`; `ProjectLifecycleResponse`
  (`{project, warnings}`) is the envelope P3's lifecycle routes answer.
- Isolation errors map to structured responses: `CrossProjectAccess` /
  `ProjectNotBound` → 500 `internal_isolation_error`, `ProjectReadOnly` →
  409 `project_read_only`.

- **Multi-project workers (P2).** One detection worker, VLM worker,
  auto-label worker and cluster-refresh daemon serve every active project:
  each cycle they list the active projects, skip paused ones, and bind
  each project only around its own work; `--project SLUG` narrows a
  worker to one project. The detection worker splits each fetch by
  deficit round-robin (equal quota, rotating start, leftover capacity to
  projects that filled theirs), caps each project's in-flight items at
  `ceil(pipeline capacity / active projects)`, backs idle projects off
  from 5 s to 60 s, keeps each batched VLM call to one project, classifies
  against the item's own project registry, and flushes one `_bulk` per
  project. The auto-label worker runs one job at a time across projects,
  oldest trigger first, and checks each project's IVF centroids for a
  retrain on its own interval.
- Per-project pipeline pause: `<project_state_dir>/pipeline_paused.flag`
  stops the workers' fetches for that project only (no route yet). The
  detection worker writes `runtime_detection_worker_<host>.json`
  (`inflight`, `applied`, `paused`) into each project's state dir.
- `prune_exports.py` and `prune_training_runs.py` prune every active and
  archived project under its own binding.

### Changed

- **BREAKING: `default` is an ordinary project.** It is created at first
  boot with the standard naming: indexes `op_prj_default__<role>`, class
  registry/exports/bake-off eval sets under
  `$OP_PROJECTS_DATA_ROOT/default/`, uploads and job state under
  `.../projects/default/`. It can be archived, never deleted. The
  `OP_*_INDEX` env vars, `OP_ITEMS_INDEX_OVERRIDE`, `OP_REGISTRY_PATH`,
  `OP_EXPORT_ROOT`, `OP_UPLOAD_ROOT` and `OP_BAKEOFF_EVAL_ROOT` are gone;
  existing `op_*` indexes are not migrated (re-create and re-ingest).
- **Unbound project-scoped config fails closed.** Reading a project-scoped
  `CurationConfig` field with no project bound raises `ProjectNotBound`
  instead of silently using `default`. Requests bind through their route;
  the API lifespan runs unbound and binds each active project in turn
  only for startup steps that touch project data; every
  `scripts/curation` entry point binds `--project` (default
  `$OP_CURATION_PROJECT`, else `default`) for its whole process, resolved through
  the registry so the stored status applies.
- Index names, the class registry, the index bootstrap flag, the UMAP
  reducer/projection state files, the eval-dataset roots, and the scores /
  probe / selection / projection job dirs resolve per bound project
  (`items_index()` and friends replace the frozen `CURATION_*_INDEX` /
  `ITEMS_INDEX` constants). `default` is now an ordinary project
  (`op_prj_default__*`), created with `resources_for_new('default')`;
  the env-derived special case is gone.
- The event hub stamps every event with the bound `project` and refuses
  an unbound publish or one naming another project; a scoped stream
  delivers only its own project's events, the global stream only
  `project: null` ones (`project.*`, `combine.*`).
- **The OpenSearch project guard fails closed by construction.** It
  allowlists the request shapes the codebase sends and requires every
  index they name (URL, multi-doc line, query body) to belong to the
  bound project; index-less searches, wildcards, `_all`, aliases,
  `_reindex`, `_sql`, unknown `op_prj_` names and cross-index bodies are
  refused. It is installed when the shared client is built.
- The IVF residual centroid store lives in each project's state dir
  (it was one global store shared by every project), the pipeline SSE
  stats cache is kept per project, and the auto-label trigger/state/
  heartbeat/cancel files resolve under the bound project's `autolabel_dir`.
- The pipeline SSE stream polls its own project's auto-label `state.json`
  (1 s) instead of waiting on a process-wide event that nothing signalled.
- Workers read OpenSearch only through the guarded client, against the
  bound project's indexes; `OP_ITEMS_INDEX_OVERRIDE` is gone.

### Removed

- `src/services/curation/autolabel/cli.py` (nothing launched it) and the
  unstarted auto-label `state.json` watcher.

### Added

- **Text-free region mode.** A region profile with `text_reader: "none"`
  stores region boxes and no region text: the region OCR reader never
  runs, a VLM reading is dropped, and `PATCH /crops/{id}/region_meta`
  answers 422 `{"error": "region_text_disabled"}` for a `region_text`
  edit. `GET /regions/vocabulary` then serves `text_rules: null` and
  `text_choices: []`, and the region-profile summary (also on `/health`)
  gains `reads_text` and `text_hint_enabled`. The `regions` review tab
  drops its `text` filter for such a profile, and the text-repair tools
  (`rederive_region_text.py`) exit cleanly with nothing to do.
- **Optional OCR text hint.** New profile fields `text_hint_enabled`
  (default `true`) and `text_hint_require_letters_and_digits` (default
  `false`). The text-hint re-pass after a segmenter miss runs only when it
  is enabled, an `ocr_pipeline_model` is set and the segmenter leg is on;
  otherwise the chain ends at `<segmenter>:miss`. The `OCR text hint`
  actor and the `segmenter_text_hint` region source are only listed in
  the vocabulary when the hint can run.
- **`parent_classes` region-profile field.** Restricts the region stage
  to items whose `class_name` or `proposal_name` matches (case-insensitive;
  empty = every item). Ingest seeds only matching items and the detection
  worker skips non-matching ones already pending.
- **Built-in text-free prompt pack `generic_region_v1`**, plus a public
  car -> wheel example: `examples/region_profiles/vehicle_wheel.json`
  (segmenter-only, text-free) and `examples/prompt_packs/vehicle_wheel.json`.
- **`GET /classes` exposes `merged_into`.** A class merged via `POST
  /classes/merge` has always tracked its `merged_into` target internally
  (`RegistryClassEntry.merged_into`), but the wire model never served it,
  so the frontend had no way to render "-> merged into X" without a
  second `GET /classes/{id}` round trip.
- **Fresh-start gaps batch B: compose and install portability.**
  - `yolo-api` and `curation-detection-worker` both mount a source-image root
    at the same container path (`${OP_SOURCE_ROOT_HOST:-./data/source}:/data/source:ro`,
    `OP_SOURCE_ROOT=/data/source`) and `./examples:/app/examples:ro`, so
    `OP_REGION_PROFILE_PATH=/app/examples/region_profiles/license_plate.json`
    (the env.template example) actually resolves in both containers.
  - `pe_image_encoder` is now in `triton-server`'s default `--load-model`
    list (CURATION.md already called it required, not optional). `make
    export-all`/`./scripts/setup.sh`'s automated export flow now builds it
    (weights download, image-tower ONNX, TensorRT with an ONNX Runtime
    fallback, text-tower ONNX) before Triton's first start — it needs this
    like every other listed model, since Triton's explicit
    `model-control-mode` exits at startup if a listed model fails to load.
  - New optional `vlm` compose profile (`docker compose --profile vlm up -d`):
    a pinned-tag vLLM service serving Gemma 4 E4B, configurable via
    `VLM_IMAGE`/`VLM_MODEL`/`VLM_SERVED_MODEL_NAME`/`VLM_DTYPE`/
    `VLM_MAX_MODEL_LEN`/`VLM_GPU_MEMORY_UTILIZATION`/`VLM_LIMIT_MM_IMAGES`/
    `VLM_GPU_ID`/`VLM_PORT`. `yolo-api` and `curation-vlm-worker` both carry
    `extra_hosts: ["host.docker.internal:host-gateway"]` so the
    `OP_VLM_URL=http://host.docker.internal:<port>/v1` (external VLM) example
    resolves on Linux, not just Docker Desktop.
  - New optional `docker-compose.gpu-arbiter.yml` overlay: mounts
    `/var/run/docker.sock` into `yolo-api` so `OP_GPU_ARBITER_CONTAINERS`
    coordination actually works, documented as an explicit opt-in with its
    security tradeoff spelled out. Without it, the arbiter now logs exactly
    one `arbiter_docker_unavailable` warning per outage (was: one per
    call) when it fails open.
  - `yolo-api` carries a network alias `op-api` so Cropwright's default
    `API_UPSTREAM=http://op-api:8000` resolves without an override; see
    `docs/CURATION.md` "Wiring up Cropwright" and the README's Cropwright
    paragraph for the exact env vars and docker network name.
  - `curation-trainer`'s `OP_TRAIN_GPU_ORDER` and `device_ids` are both
    interpolated from the same `OP_TRAIN_GPU_ORDER` env var (was hardcoded
    to `0` in `environment:`); a multi-GPU order still needs a compose
    override for `device_ids` (documented inline).
  - `scripts/setup.sh` gained `--force` (never overwrites an existing `.env`
    otherwise) and `--curation` (prints the curation-subsystem next steps:
    PE export, class registry, VLM, segmenter, `--profile`); its smoke tests
    and `unload_models_for_export`/`check_triton_container` now read the
    deployment's actual configured ports/compose-service state instead of
    hardcoded `4600`/`4603`/`4607` and a hardcoded `triton-server` container
    name.
  - `tests/test_full_system.py` reads `API_PORT`/`TRITON_HTTP_PORT`/
    `OPENSEARCH_PORT` from the environment; README's Testing section gained
    a Docker-only path (`docker compose exec yolo-api pytest tests/ -q`).
  - `tests/test_compose_contract.py` gained invariants pinning all of the
    above (no fixed project name, no hardcoded host ports, source root +
    examples mounted on both services, `pe_image_encoder` in the default
    load list).
- **S-2: heartbeat-based curation worker healthchecks.** The four
  curation background workers (detection, VLM, auto-label,
  cluster-refresh) now write a heartbeat file on their main loop —
  including while idle — checked by
  `python src/services/curation/worker_liveness.py check <name>
  --max-age 120`, replacing `pgrep -f <module>` (which can't see a
  deadlocked-but-still-running event loop). `yolo-api` gained its own
  `/health`-based healthcheck so `curation-vlm-worker` /
  `curation-cluster-refresh`'s `depends_on` can gate on
  `condition: service_healthy` instead of merely "container started."
  New `OP_HEARTBEAT_DIR` env var (container-local, no mount needed).
- **S-3: cross-process event bus.** `GET /events` SSE subscribers on any
  of `yolo-api`'s 8 uvicorn worker processes now see every published
  event, not just the ones published on the same process. Backed by a
  shared, bounded, rotated JSONL log
  (`{OP_STATE_DIR}/events/events.jsonl`) every process tails; new
  `OP_EVENT_BUS` (`file` default, `process` restores the old
  in-process-only behavior) and `OP_EVENT_LOG_MAX_BYTES` env vars.
  `curation-detection-worker` now sets `OP_EVENT_API_URL` so its
  `crop.region_verified` events reach every subscriber, not one
  arbitrarily-chosen worker; `bulk_writer.py`'s event-publish URL also
  falls back to `OP_API_BASE_URL`/`OP_API` when `OP_EVENT_API_URL` is
  unset. `GET /events/stats` now also reports `bus` and `log_path`.
- **Class deprecate/restore.** `POST /classes/{class_id}/deprecate` flips
  `deprecated` on a class nothing references (idempotent; refuses on a
  still-referenced class); `POST /classes/{class_id}/restore` undoes it
  (`404` unknown id, `409` if a non-deprecated class already uses the
  name) — a lighter-weight alternative to `POST /classes/merge` for a
  class that was never actually used.
- **Deployment-supplied training presets.** `OP_TRAIN_PRESETS_PATH` (a
  JSON list of the same shape as the built-in presets) appends
  deployment-specific `class_subset_presets` entries, served by
  `GET /train/presets` alongside the generic built-ins (`all`, and
  `all_except_region` / `region_only` when the active region profile
  sets `region_class_name`).
- **A background probe-inference job API**: `POST /probe/run` (resolves
  a finished training job's checkpoint, `409` if not `finished` or no
  checkpoint on disk; claims a GPU through the same arbiter
  `POST /train/start` uses), `GET /probe/status`, `POST /probe/cancel`
  — wraps `run_probe_inference` so a probe backfill runs as a tracked
  background job instead of blocking the request; one job at a time.
- **Review queues explain an empty result instead of just serving zero
  rows.** `GET /review/{tab}` computes `empty_reason` from live index
  state (for example, `"no probe predictions — run a probe"`,
  `"item scores never computed"`, `"no unclassified proposals"`, else
  `"no items match"`); `GET /review/tabs` gained
  `empty_state: {has_probe_predictions, has_item_scores}` so a client
  can word any tab's empty state without a per-tab round trip.
- **A naming-leak pre-commit guard** (`scripts/codegen/check_naming_leaks.py`,
  wired into `.pre-commit-config.yaml`): three `git grep` scans over the
  whole tracked tree catch a reintroduced company name, retired
  vendor/domain vocabulary, or private class-registry vocabulary before
  it ships, filtered through a reviewed, per-line allowlist
  (`scripts/codegen/naming_leak_allowlist.txt`) so a deliberate example
  or historical/negative-test mention doesn't need re-justifying on
  every commit.
- **Per-class model comparison.** Every export with a labelled test split is
  an eval dataset (`GET /bakeoff/eval_datasets`, class counts and
  test-split hashes computed from the files); finished training runs are
  contenders directly (`GET /bakeoff/trained_models?dataset_id=` with
  same-export / same-frozen-test / train-test overlap). The harness scores
  per class and overall (COCO mAP50, mAP50-95, micro P/R/F1), maps each
  model's classes onto the dataset's (run class remap, registry ids, names
  or an explicit map) and reports uncovered classes and unmapped
  predictions; rows rank on the classes every model covers.
- **Test-split identity and build identity in run lineage.** Export
  manifests record `frozen_test_sha` (which frames) and `test_label_sha`
  (which boxes); training job specs and run manifests record `dataset_sha`,
  `frozen_test_sha`, `test_label_sha` and `dataset_version_tag` separately,
  plus `code_versions.api_sha`, `trainer_sha` and `trainer_image_id`.
  `OP_BUILD_SHA` is baked into the API, trainer and evaluator images at
  build time (`build.args`, OCI revision label; `make build` passes it); a
  runtime value still overrides it.
- **VLM class-attempt fields** `vlm_class_attempted_at` (date) and
  `vlm_class_empty_reason` (keyword: `no_answer` / `no_match` /
  `invalid_index` / `unparseable`; `null` when the attempt answered) on items
  (mapped, migrated on boot, class-guarded) and on the item wire. The `all`
  review tab surfaces items whose last attempt was empty; the VLM worker and
  the auto-label sweep skip them for 24 h. Every VLM class write (label
  batch, auto-label sweep, the region worker's combined call) now records a
  full, restorable `class_id_history` snapshot, including writes onto a
  proposal with no class yet and `class_source`-only writes.
- `scripts/curation/repair_empty_vlm_answers.py` (dry-run default,
  `--apply`, OCC): restores items stamped `vlm_unmatched` for an empty VLM
  answer to the class source they had before (VLM, ingest proposal or
  classifier, recovered from the untouched class provenance; class history
  as fallback) and records the empty attempt.
- **Served detector/segmenter/VLM vocabulary**:
  `GET {prefix}/regions/vocabulary`
  serves `{detectors, region_sources, chain_actors}` (each entry `{id,
  label, role, filterable}`) built from the active `DetectionProfile` /
  ingest profiles / `OP_VLM_MODEL` — never a hardcoded model id — so the
  frontend stops keying a label/palette map on private ids
  (`lpr_nanov11_640`, `sam3`, `gemma-4-e4b`). `GET {prefix}/review/tabs`
  serves `{id, label, description}` for every review tab.
- `scripts/curation/backfill_region_embeddings.py` (dry-run default) and a
  shared region-embedding encode helper, so region false-positive clustering
  has embeddings to work with.
- `POST /curation/review/new_class_proposals/resolve` — bulk-resolves
  every pending `vlm_new_class_pending` item proposing a term in one call
  (map to an existing class or create one, `?dry_run=` to preview),
  instead of relabeling only the summary endpoint's capped
  `sample_crop_ids` one page at a time. Explicitly mapped
  `vlm_verify_completed_at` (`date`) on the items index — it was being
  written and range-queried but left to dynamic mapping.
- `GET /curation/train/gpus` — served training GPU picker (values, human
  labels, stop advisories, and the resolved default), so the frontend no
  longer hardcodes GPU ids/labels. `OP_GPU_ARBITER_CONTAINERS` entries may
  now carry a GPU scope (`name@2`, `name@0/2`); `OP_GPU_LABELS` and
  `OP_TRAIN_DEFAULT_GPUS` configure the option labels and default value.
- Curation operator tools: `run_probe.py` (probe-inference backfill),
  `reclassify_after_registry_growth.py`, `requeue_regions.py` (incl.
  `--missing-status` backfill), `seed_class_registry.py` (registry from ONNX
  `names`, `--check`), `cluster_raw_labels.py`, `ingest_upload.py` +
  `POST /curation/ingest/upload` (byte ingest with content dedup;
  persists content-addressed uploads server-side under
  `OP_UPLOAD_ROOT`), `GET /curation/ingest/config` (served upload/batch
  limits and accepted extensions so a client stops hardcoding them),
  `import_labeled_dataset.py` (incl. `--images-only`) and
  `eval_regions_vs_gt.py` (region cascade vs ground truth: recall, precision,
  IoU, background false-positive gate).
- `BakeoffProfile` + `GET /bakeoff/profiles` (with `default`/`default_profile`),
  optional `profile` on bake-off runs, a ported quantize leg.
- Ingest writes class provenance on every item, publishes `crop.created` SSE
  events, writes the backbone embedding from the secondary detector's feature
  map, and seeds `pending_detection` region status so the cascade picks new items up.
- `GpuArbiterConfig.from_env` (`OP_GPU_ALLOWED_IDS`, `OP_GPU_ARBITER_*`),
  `OP_VLM_MAX_IMAGES_PER_CALL`, `OP_SOURCE_PATH_ALIASES`, `OP_PROMPT_PACK_PATHS`
  (several selectable prompt packs), `OP_INGEST_PRIMARY_CLASS_IDS`.
- Per-run `?prompt_pack=` on auto_label (422 on unknown id, echoed in job args).
- `vlm_proposed_class_id` / `vlm_proposed_class_name` on every item;
  `GET /curation/class_sources`; `GET /curation/classes/{id}`; `GET /crops`
  `limit`/`sort`/`conf_min`/`conf_max`/`k`; `/export/datasets` `kind`/`profile_name`.
- Generated TypeScript `RegionStatus` contract (`contracts/ts/regionStatus.ts`)
  with a `--check` pre-commit drift hook.
- **Segmenter container (`docker/segmenter/`)**: a reference
  implementation of the detection cascade's segmenter leg — a FastAPI
  service wrapping Meta's SAM 3 that answers `POST
  /sam3/segment_plate` (alias `POST /segment`) and
  `/segment/batch` with candidate boxes in the submitted image's
  normalized frame. `text_prompt` is required per request with no
  server-side default, so the service carries no domain of its own.
  Ships behind its own `segmenter` compose profile (it needs a GPU and
  a HuggingFace token); the leg remains optional — an empty `SAM3_URL`
  still makes it a clean no-op. See
  [`docker/segmenter/README.md`](docker/segmenter/README.md).
- **Trainer container** (`docker/trainer/`, compose service
  `curation-trainer` behind the new `training` profile). Until now the
  API implemented only the control-plane half of the training file
  protocol and the repo shipped nothing that could answer it — a
  `/curation/train/start` had no counterparty outside the test harness's
  shell-script fake. The image watches `/jobs/` for `job.json`, runs
  each through Ultralytics, and writes `status.json` heartbeats,
  `run.log`, `best.pt` + `best.onnx`, and a `manifest.json` lineage
  envelope. Includes the subset/class-remap dataset rewrite,
  Albumentations stage-1 augmentation, cooperative cancel, CUDA-OOM
  batch backoff, multi-GPU AutoBatch, campaign auto-skip/auto-promote,
  and an optional side-by-side comparison against a served Triton
  model. Nothing domain-specific is baked in: dataset, class subset,
  hyperparameters, augmentation preset, orientation-sensitive class
  names and incumbent model all arrive via `job.json` or `OP_*` env.
- **`curation-mlflow`** compose service (port 4609) for optional
  experiment tracking of those runs.

### Changed

- **`docker-compose.yml` is now pull-only and deploy-safe** (one-line
  installer plan, Wave 0). It no longer has any `build:` block or any
  bind mount of `./src`, `./scripts`, `./export`, `./tests`,
  `./benchmarks`, `./test_images`, `./VERSION` or `./examples` — dropping
  it into an empty directory with no git checkout and running
  `docker compose pull && up -d` no longer gets Docker silently creating
  empty host directories that shadow the image's `/app/src`,
  `/app/export`, etc. Every `build:` block and every one of those source
  mounts moved to a new opt-in overlay, **`docker-compose.dev.yml`**,
  which restores today's checkout hot-reload workflow unchanged. `make`
  (via the `COMPOSE` variable), `scripts/setup.sh` and
  `scripts/openprocessor.sh` all detect a checkout (`src/main.py` next to
  the compose file) and add the dev overlay automatically — **no action
  needed for existing checkout users of `make`/`./scripts/setup.sh`.** A
  bare `docker compose` invocation now needs
  `-f docker-compose.yml -f docker-compose.dev.yml` explicitly to build
  from source or hot-reload; `docker compose up -d` alone now only pulls.
- **`Dockerfile` bakes in `export/`, `examples/` and a model-repo seed**
  (`/opt/openprocessor/model_repo_seed`, from the tracked `models/`
  config tree) so the deploy-safe compose file above doesn't need to
  bind-mount any of them. `docker/evaluator/Dockerfile` gains the same
  `examples/` copy (read by the opt-in bake-off baseline path).
- **Published ports default to loopback-only.** Every `ports:` entry in
  `docker-compose.yml` is now
  `"${OP_BIND_ADDRESS:-127.0.0.1}:<host-port>:<container-port>"`. The API
  has no auth and OpenSearch security is off by default, so this is a
  behavior change for anyone who was relying on the old bare
  `${PORT}:<container-port>` binding on `0.0.0.0` — set
  `OP_BIND_ADDRESS=0.0.0.0` (and put a reverse proxy with auth in front;
  see `SECURITY.md`) to restore the old exposure.
- **Custom images are pinned per-service and never fall back to `latest`.**
  `triton-server`, `yolo-api` (and its curation workers), the evaluator,
  segmenter and trainer images each gained their own override var
  (`OP_TRITON_IMAGE`, `OP_API_IMAGE`, `OP_EVALUATOR_IMAGE`,
  `OP_SEGMENTER_IMAGE`, `OP_TRAINER_IMAGE`), falling back to
  `${OP_IMAGE_REPO:-davidamacey}/<image>:${OP_IMAGE_TAG:-<VERSION>}` — the
  fallback tag now tracks the `VERSION` file instead of `latest`
  (`test_compose_default_tag_matches_version` pins this).
- **`env.template` gained a consolidated "Curation quick-config" block**
  (the handful of vars every curation tier actually needs to get
  running) plus `OP_BIND_ADDRESS` and the new per-service `OP_*_IMAGE`
  vars. `docs/CURATION.md`'s environment-variables section now links to
  that block instead of repeating scattered paragraphs.
- **Letters-and-digits text-hint rule is opt-in.** A text-hint candidate no
  longer has to mix letters and digits unless the profile sets
  `text_hint_require_letters_and_digits: true`
  (`examples/region_profiles/license_plate.json` does).
- **`examples/region_profiles/license_plate.json` is segmenter-only**
  (`detector_model: ""`) and sets its text-hint flags explicitly.
- Segmenter candidates carry the profile's `segmenter_name` as their
  source instead of a hardcoded `sam3`. New geometry rejects are recorded
  as `parent_bbox_unpack_failed` / `parent_bbox_degenerate` (were
  `vehicle_bbox_*`). `VlmLabeler.label_vehicle_batch` is renamed
  `label_item_batch`.
- The GPU arbiter now decides which containers to stop by **GPU scope**, not
  claim size: a single-GPU training claim that intersects a scoped
  container's GPU set stops that container (it no longer takes a multi-GPU
  claim to free a GPU that hosts a large sibling service). Unscoped
  containers keep the original "stopped only on a multi-GPU claim" behavior.
  `TrainJobSpec.cuda_visible_devices` / `TrainCampaignSpec.cuda_visible_devices`
  now default to the smallest `OP_GPU_ALLOWED_IDS` entry (or
  `OP_TRAIN_DEFAULT_GPUS` if set) instead of a hardcoded `'0'`, so a
  restricted allowlist that excludes GPU 0 no longer rejects the default spec.

### Fixed

- **Three Grafana/Prometheus monitoring panels/alerts queried metrics
  this Triton version never exports, so they were always empty and could
  never fire.** `monitoring/dashboards/triton-unified-dashboard.json`'s
  "Model Ready" panel and `monitoring/alerts/triton-alerts.yml`'s
  `ModelNotReady` alert both queried `nv_model_ready_state`, which
  Triton's `/metrics` doesn't export (confirmed against a live server's
  actual exposition) — removed; there is no honest Triton or
  DCGM/nvidia-exporter equivalent for per-model readiness (it's a
  Triton-internal concept, not a GPU one), so use `GET
  /v2/repository/index` or `/curation/health` instead. The "GPU
  Temperature" panel queried `nv_gpu_temperature` (also never exported)
  — switched to `DCGM_FI_DEV_GPU_TEMP` from the already-scraped
  `dcgm-exporter` service. Also found and fixed while auditing this: the
  "Model Track Latency Comparison" panel's P95/P99 lines used
  `histogram_quantile(...,
  nv_inference_request_duration_us_bucket)`, but
  `nv_inference_request_duration_us` is a plain counter, not a histogram
  (Triton exposes no `_bucket` series for it) — dropped, keeping only the
  Avg line. New `tests/test_monitoring_metrics.py` pins every
  dashboard/alert metric name against a fixture of metrics actually
  exported by this stack's pinned Triton/dcgm-exporter/node-exporter
  images (confirmed red against the old queries, green against the fix).
- **Alloy's log-collection filters never matched this compose's own
  containers.** `container_name` in `docker-compose.yml` has always been
  `${COMPOSE_PROJECT_NAME:-openprocessor}-triton` /
  `${COMPOSE_PROJECT_NAME:-openprocessor}-api`, never a bare
  `triton-server` or `yolo-api`/`pytorch-api` container, so
  `monitoring/alloy-config.alloy`'s old `/triton-server.*` and
  `/(yolo-api|pytorch-api).*` `discovery.relabel` regexes never matched
  under any `COMPOSE_PROJECT_NAME` — Loki only ever received a different
  stack's logs (or nothing) from the monitoring profile. Both regexes now
  match on the `-triton` / `-api` container-name suffix instead, which is
  independent of the project name. New `tests/test_monitoring_config.py`
  pins the fix (and confirms it fails red against the old patterns).
- **An empty `detector_model` no longer calls Triton.** It used to run
  inference against model `''` on every item, log `region_infer_failed`
  and append a `':miss'` trace tag with an empty actor; the detector leg
  is now skipped entirely.
- **Segmenter never became reachable on a stock install (F-75).** The
  `segmenter` service's `env_file: .env` loaded the host-port variable
  `SEGMENTER_PORT` (env.template default `4611`) straight into the
  container, and `docker/segmenter/main.py` read that same name as its
  uvicorn listen port -- so the container bound to `4611` while the port
  mapping, healthcheck and `OP_SEGMENTER_URL` all still targeted `8000`.
  The in-container variable is renamed `SEGMENTER_LISTEN_PORT` (default
  `8000`, also set explicitly under `environment:` so it beats
  `env_file`), and a new compose-contract test
  (`test_no_service_reads_a_host_port_var_as_its_own_container_config`)
  guards every other `env_file`-loading service against the same class of
  bug. An audit of the remaining host-port vars (`API_PORT`,
  `TRITON_*_PORT`, `PROMETHEUS_PORT`, `GRAFANA_PORT`, `LOKI_PORT`,
  `DCGM_PORT`, `OPENSEARCH_PORT`, `OPENSEARCH_DASHBOARDS_PORT`,
  `MLFLOW_PORT`, `VLM_PORT`) found no other container reading its own
  host-port var name. **Requires rebuilding the segmenter image.**
- **Region-dependency health check never saw a healthy segmenter (V-1
  follow-up).** `check_region_dependencies` looked up the profile's
  segmenter (e.g. `sam3`) in Triton's repository index, but SAM 3 runs as
  the separate HTTP segmenter service (`OP_SEGMENTER_URL`), not in
  Triton, so `stall_reason` never cleared even with a healthy segmenter.
  Triton-served detectors still go through the Triton repository index;
  the segmenter dependency now does a `GET {OP_SEGMENTER_URL}/health`
  with a short timeout, requiring `loaded: true`.
- **Training couldn't start on a stock install (F-72 regression).**
  `OP_GPU_ARBITER_TRAINER_CONTAINER` defaulting to
  `${COMPOSE_PROJECT_NAME}-trainer` (see the F-72 entry below) meant
  `/train/preflight`'s trainer probe now always ran -- but the stock
  `yolo-api` container has no docker socket/SDK, so the probe
  unconditionally reported `block` ("docker SDK/socket unavailable"),
  422ing `/train/start` even with a perfectly healthy trainer. The probe
  (moved to `src/services/training/trainer_reachability.py`) now reads
  the trainer's own heartbeat file (`.trainer_capabilities.json`, which
  the trainer's watch loop refreshes every ~30s) as its primary signal --
  no docker socket needed. A fresh heartbeat is `ok`; a missing or stale
  one is `warn`, never `block`. The docker SDK/socket path (only present
  behind the `docker-compose.gpu-arbiter.yml` overlay) is now a purely
  optional, confirming extra: it's only consulted when the heartbeat
  itself is missing/stale, and only then may it upgrade the warning to a
  definitive `block`.
- **API image builds again.** `perception_models` is installed with `--no-deps`
  at a pinned commit (its requirements exact-pin `timm==1.0.15`, which
  conflicts with `open-clip-torch>=3.2`'s `timm>=1.0.17`); the PE encoder's
  real runtime deps (`einops`, `regex`) are declared in `requirements.txt`.
- **Triton serves a partial model set.** `triton-server` now runs with
  `--exit-on-error=false --strict-readiness=false`, so one missing or failed
  engine (the minimal setup profile skips OCR; setup continues past a failed
  export) leaves only that model unloaded instead of stopping the server.
  The minimal profile's export now also builds the PE-Core image encoder that
  curation ingest needs. `TRITON_GPU_ID` (default `0`) selects Triton's GPU.
- **`vlm` profile image pinned by digest** to the vLLM Gemma 4 build this
  stack is tested against (`vllm/vllm-openai:gemma4-cu130@sha256:0d1525...`);
  the earlier `v0.11.0` default predates Gemma 4.
- Run lineage recorded the frozen test-split hash as `lineage.dataset_sha`
  and nothing for multi-class exports; `code_versions.api_sha` /
  `trainer_image` were always null (read from the trainer's own env, which
  nothing set); the trainer's MLflow dataset tags read keys the job spec
  does not have and were always empty.
- The GPU arbiter did not see queued bake-offs on the default config
  (`bakeoff_jobs_dir` was unset while the router wrote to
  `<state_dir>/bakeoff_jobs`), and the router claimed hardcoded GPUs
  `0,1` and continued when containers could not be stopped: a GPU-resident
  container could be restarted under a running bake-off. The arbiter now
  defaults to the router's dir, and enqueueing answers 409 (job removed)
  when it cannot stop them.
- The bake-off evaluator could not read exports (no mount); compose now
  mounts `./data` read-only on `curation-evaluator`.
- **Most VLM class answers were read as empty and recorded as `vlm_unmatched`**
  (live: 2,927 of 3,102 `vlm_unmatched` items had `vlm_raw_class=''`). The
  class calls sent no JSON-object `response_format`, so against a vLLM server
  with a reasoning parser the answer landed in the reasoning channel and
  `content` was empty or a lone `]`. Class calls now request JSON-object mode
  (with a `{"results": [...]}` envelope) and fall back to the reasoning
  channel; the combined reply accepts a class name / `"3=name"` / numeric
  string instead of rejecting the whole entry. An empty class answer (empty,
  `null`, `-1`, out-of-range, unparseable) no longer becomes `vlm_unmatched`:
  the item's class fields are left untouched and the attempt is recorded;
  `vlm_unmatched` is kept for a real, non-empty label (with `vlm_raw_class`).
  A VLM call that never completed writes nothing.
- Freshly ingested items never reached `/review/all`, the VLM worker or the
  pipeline VLM sweep (queues gated on a nonexistent `embedding` field).
- Region/label fields fell to dynamic `text` mapping on fresh indexes, breaking
  aggregations; every field is now explicitly mapped and queries no longer
  target `.keyword` subfields.
- A generic proposer's class ids were looked up in the domain class registry.
- Labels imported in the same `/ingest/batch` call were silently dropped.
- Secondary-detector NMS no longer depends on an external YOLOv5 checkout
  (native implementation following YOLOv5's documented semantics).
- Fresh `/jobs` volumes are writable by the app user; the evaluator image builds again.
- Bake-off quantize jobs silently scored nothing (missing module).
- `crop.region_verified` events carry `region_status`; `/export/datasets` lists
  single-class exports; server-built URLs and scripts follow `OP_API_PREFIX`.
- Removed host-specific paths and a LAN hostname from public source and docs.
- A subset-trained run now propagates its `class_remap.json` into the
  checkpoint's `weights/` directory *and* the run manifest, and reports
  `class_remap_copy_failed` on the job status when it cannot. This is
  the trainer half of the promote fix already present on the API side
  (`resolve_class_remap`): without it, promoting a subset run silently
  wrote a `labels.txt` from the full class registry, mislabeling every
  class the served model emits.
- The curation VLM worker never processed anything (bare-script import
  failure swallowed); it now runs as a module and exits loudly on an
  unhandled task exception.
- Training runs failed at the final step because MLflow's artifact root was
  a local path the trainer couldn't write; artifacts now proxy through the
  tracking server (`--serve-artifacts`), and the trainer's MLflow client is
  pinned to the server's major version.
- Promoted Triton models could land outside the mounted model repository;
  the repo path/URL are resolved from env at promoter construction, and
  promoted models are reloaded on API startup after a Triton restart.
- Auto-promote validated classifier labels via class clusters (purity 1.0 by
  construction); it now only considers candidate clusters, skips excluded
  items, and reports a correct dry-run count. Operator repair script:
  `scripts/curation/revert_class_cluster_promotions.py`.
- Region false-positive distances were squared L2 read as plain L2, loosening
  every FP-clustering threshold; region k-means centroids are re-normalized.
- The GPU-arbiter pause sentinel writer and readers used different paths.
- `id_normalize` pulled excluded items back into their class cluster.
- The GPU arbiter fell back to a sentinel-only pause when it could not stop a
  container sharing the claimed GPU; `/train/start` and
  `/train/start_campaign` now refuse with 409 and preflight blocks
  (`gpu_arbiter` check). The `docker` SDK is now a dependency.
- cuML kNN graph self-loops dropped (parity with sklearn).

- `POST /crops/move` into a candidate cluster wrote the cluster id as a
  validated class id; it now only sets placement (a human-owned class is
  cleared, nothing is validated), and unassigned or unregistered targets
  get 400. Export manifests record rows dropped for unregistered class ids
  (`dropped_unregistered_class_ids`), and preflight warns on them.
- `POST /crops/batch_unexclude` returns an unvalidated item to the
  candidate cluster it was excluded from while that cluster still has
  members, instead of leaving it outside every cluster until a recluster.

### Changed (BREAKING)

- **Compose/install portability (fresh-start gaps batch B).** `docker-compose.yml`
  no longer hardcodes `name: openprocessor` or any `container_name:` — both are
  now interpolated from `COMPOSE_PROJECT_NAME` (default `openprocessor`, so an
  existing single-stack deployment behaves identically). **Migration hint:**
  if you script against container names directly (e.g. `docker exec yolo-api
  ...`, `docker logs triton-server`), switch to `docker compose exec
  yolo-api ...` / `docker compose logs triton-server` — those already resolve
  by service name regardless of the interpolated container name, and keep
  working the same way after this change. Every host port
  (`API_PORT`, `TRITON_HTTP_PORT`, `TRITON_GRPC_PORT`, `TRITON_METRICS_PORT`,
  `PROMETHEUS_PORT`, `GRAFANA_PORT`, `LOKI_PORT`, `OPENSEARCH_PORT`,
  `OPENSEARCH_DASHBOARDS_PORT`, plus new `MLFLOW_PORT`, `DCGM_PORT`,
  `SEGMENTER_PORT`, `VLM_PORT`) is now interpolated from `.env`/the shell
  instead of hardcoded, so a second isolated stack on the same host only
  needs a `.env` with a different `COMPOSE_PROJECT_NAME` and remapped ports.
  `env.template`'s `TRITON_HTTP`/`TRITON_GRPC`/`TRITON_METRICS` were renamed to
  `TRITON_HTTP_PORT`/`TRITON_GRPC_PORT`/`TRITON_METRICS_PORT` to match the
  Makefile's existing names — update any script/CI reading the old names.
  `Makefile`'s port variables now use `?=` and load `.env` (`-include .env`),
  so both `.env` and `make API_PORT=... TRITON_HTTP_PORT=... <target>` work.
- **One generic curation wire vocabulary.** Every region field is `region_<attr>`
  on the wire, fixed regardless of `OP_REGION_FIELD_*` storage overrides;
  `plate_thumbnail_url` → `region_thumbnail_url`; `gemma_*` → `vlm_*` and `v6_*` →
  `classifier_*` across item fields, `class_source` values, the `vlm_low_conf`
  review tab, auto_label params, `/health` and `/stats/dataset` (`plates` →
  `regions`); `coco_proposal_name` → `proposal_name`; ingest `n_plates` →
  `n_regions`. Region write bodies use `region_*` keys and reject unknown keys.
  Every item-returning endpoint (`/crops`, `/crops/{id}`, `/review/{tab}`,
  `/regions`, training candidates, `/search/text`) returns the same serialized
  item. Full old→new table: `docs/design/curation_api_contract.md` (B3).
- **Region detection is off by default, and no profile ships built in.**
  `src/services/detection/reference_profiles.py` is removed; the
  license-plate example profile is a data file,
  `examples/region_profiles/license_plate.json`, loaded via
  `OP_REGION_PROFILE_PATH=<path>`. `OP_REGION_PROFILE=<name>` now only
  resolves a profile a deployment's own startup code registered.
  `DetectionProfile` gains `region_class_name`, `display_name` and
  `display_name_singular` fields, served on `GET {prefix}/regions/vocabulary`.
- **`OP_DETECTION_*` is retired**; ingest detectors use `OP_INGEST_PRIMARY_*` and
  `OP_INGEST_SECONDARY_*` (leftover `OP_DETECTION_*` vars fail with a rename
  message). The secondary detector is now actually wired into ingest.
- **The ingest primary is a proposer by default** (`OP_INGEST_PRIMARY_ASSIGNS_CLASS=false`):
  its detections are unlabeled `<name>_proposal` items carrying the model's own
  label (`OP_INGEST_PRIMARY_LABELS_PATH`); the secondary assigns the class.
- **`detection_profile` is read-only**: `?detection_profile=` on
  `POST /pipeline/auto_label[/start]` and `PUT /settings` for that axis return
  422. `GET /methods` entries carry `settable: bool`.
- The detector bake-off harness is domain-neutral by default (`generic`
  `BakeoffProfile`; `--backend triton` requires a model); plate baselines moved
  to the `license_plate` example profile; paper-only scripts (a dedup-threshold
  sweep and a LaTeX-number generator that hardcoded a private model id and a
  live-deployment URL) removed from the public tree.
- **Model comparison (bake-off) API v2, generic and multi-class** (clean break,
  no compatibility fields; shapes in `docs/design/curation_api_contract.md`). Every
  `/curation/bakeoff/*` route is typed and result files carry
  `schema_version: 2` (older result files answer 409).
  `POST /bakeoff/run` takes `datasets: [{id}]` (`export:<path>`,
  `external:<group>/<name>`, or `run:<job_id>`) and `models[]` discriminated
  on `source` (`run` / `baseline` / `custom`), plus
  `quantize: {run_id, formats, n_calib, calib_split, throughput}`; removed:
  `dataset`, `datasets[].path/name`, `verify_frozen`, free-form model specs
  (`backend`/`profile`/`gt_class_id`/`gt_class_name`/`pred_class_id`/
  `lpdnet_variant`/`primary_classes`), `quantize.coreml`. Responses: eval
  datasets use `source` + `group` (no `n_test`/`frozen_sha`/`kind`);
  `trained_models` serves `trainer_map50` / `trainer_map50_split` (were
  `map50` / `map50_split`); comparison rows put metrics under `overall` /
  `common` with `per_class` and `coverage`; `results` takes `?dataset_id=`;
  matrix `best` values are lists of tied winners; job state adds `queued`.
- **`BakeoffProfile` loses `target_class_id` / `target_class_name`**: a
  profile scores every class in the eval split (`class_filter` narrows by
  name). `OP_BAKEOFF_PROFILE_TARGET_CLASS_ID` / `_NAME` are retired (startup
  fails with a pointer to `OP_BAKEOFF_PROFILE_CLASS_FILTER`). The
  license-plate profile, baselines, converters and the `lpdnet` /
  `open-image-models` backends moved to `examples/bakeoff/license_plate/`
  and load only by profile path; `GET /bakeoff/profiles` no longer lists
  example profiles and the default baseline registry is empty.
- The trainer's opt-in auto-quantize posts `POST /curation/bakeoff/run`
  (via `OP_API_BASE_URL` + `OP_API_PREFIX`) instead of writing a job file;
  `campaign.py` no longer reads `OP_BAKEOFF_JOBS_DIR` / `OP_BAKEOFF_OUT_DIR`.
- **Stored-data renames** (re-ingest required):
  - Items index kNN field `v6_embedding` → `backbone_embedding`
    (`CurationConfig.BACKBONE_EMBEDDING_FIELD`).
  - Images + items ingest-source field `hdd_source` → `source`; `GET
    /crops`'s `?hdd_source=` query param is removed (use the existing
    `?source=`).
  - Stored `region_source` / `candidate_source` provenance values:
    `sam3` → `segmenter`, `sam3_text_hint` → `segmenter_text_hint`, `lpr` →
    `detector`, `lpr_existing` → `detector_existing`.
  - `class_id_history[].writer` value `sam_worker` → `region_worker`.
  - `GET /curation/ingest/sam_drain` → `GET /curation/ingest/region_drain`;
    its response and `GET /stats/dataset`'s `in_progress.*` drop the legacy
    `pending`/`pending_verify` rollup keys (re-ingested data can never carry
    those short names).
  - Export manifest `dataset_kind` no longer accepts the alias
    `lpr_single_class`; only `single_class` is recognized.
  - No hardcoded model-id defaults: `OP_VLM_MODEL` has no default (was
    `gemma-4-e4b`) and `VlmLabeler` construction fails loudly when a VLM
    URL is configured without one; the reference license-plate profile's
    `detector_model` is the neutral example id `license_plate_detector`
    (was the proprietary Triton id `lpr_nanov11_640`).
  - `DELETE /curation/models/{name}`'s unload guard drops its hardcoded
    `lpr_` name prefix; a model is protected only via the active
    `DetectionProfile`'s configured model ids or the fixed `paddleocr_`
    prefix.
  - `OPENWEBUI_BASE_URL` / `OPENWEBUI_MODEL` / `OPENWEBUI_API_KEY` /
    `VLM_URL` / `GEMMA_URL` are retired; only `OP_VLM_URL` / `OP_VLM_MODEL`
    / `OP_VLM_API_KEY` are read now.
- **Wire surface renames**: `GET /curation/methods`'
  operationId is `get_methods_curation_methods_get` (was a
  company-initialed operation id); its `flags` keys drop the same
  company-initialed prefix (`scores_enabled`, `scores_shadow`,
  `select_diverse_enabled`, `viz_projection_enabled`,
  `semantic_search_enabled`); the
  `coco_blind_spots` review tab id and its default-sort id are renamed
  to `classifier_blind_spots` / `classifier_blind_spots_default`.
- **Env vars, clean break, no aliases.** A
  startup guard (`src/config/retired_env.py`, called from `src/main.py`'s
  lifespan and both worker `main()` entry points) now fails loudly,
  naming the replacement, if any of these are still set:

  | Old | New |
  |---|---|
  | `VLM_URL`, `GEMMA_URL`, `OPENWEBUI_BASE_URL` | `OP_VLM_URL` |
  | `OPENWEBUI_MODEL` | `OP_VLM_MODEL` |
  | `OPENWEBUI_API_KEY` | `OP_VLM_API_KEY` |
  | `VLM_IMAGES_PER_CALL`, `GEMMA_IMAGES_PER_CALL` | `OP_VLM_OPEN_IMAGES_PER_CALL` |
  | `VLM_HTTPX_MAX_CONNECTIONS`, `GEMMA_HTTPX_MAX_CONNECTIONS` | `OP_VLM_HTTPX_MAX_CONNECTIONS` |
  | `VLM_HTTPX_KEEPALIVE`, `GEMMA_HTTPX_KEEPALIVE` | `OP_VLM_HTTPX_KEEPALIVE` |
  | `SAM3_URL` | `OP_SEGMENTER_URL` |
  | `SAM3_URLS` | `OP_SEGMENTER_URLS` |
  | `SAM3_HTTPX_MAX_CONNECTIONS` | `OP_SEGMENTER_HTTPX_MAX_CONNECTIONS` |
  | `SAM3_HTTPX_KEEPALIVE` | `OP_SEGMENTER_HTTPX_KEEPALIVE` |
  | `SAM3_SKIP_VLM_VERIFY_SCORE`, `SAM3_SKIP_GEMMA_VERIFY_SCORE` | `OP_SEGMENTER_SKIP_VERIFY_SCORE` |
  | `SAM_WORKER_VLM_CONCURRENCY`, `SAM_WORKER_GEMMA_CONCURRENCY` | `OP_REGION_WORKER_VLM_CONCURRENCY` |
  | `SAM_WORKER_VLM_VISIBLE_CONCURRENCY`, `SAM_WORKER_GEMMA_VISIBLE_CONCURRENCY` | `OP_REGION_WORKER_VLM_VISIBLE_CONCURRENCY` |
  | `SAM_WORKER_METRICS_PORT` | `OP_REGION_WORKER_METRICS_PORT` |
  | `OP_REGION_DETECTION_SAM_TEXT_PROMPT` | `OP_REGION_DETECTION_SEGMENTER_TEXT_PROMPT` |
  | `GEMMA_CROP_CACHE_DIR` | `OP_CROP_CACHE_DIR` |

  Also: the region worker's `--gemma-url` CLI flag is now `--vlm-url`;
  the segmenter service's `/sam3/segment_plate` and
  `/sam3/segment_plate_batch` path aliases are removed (`POST /segment`
  and `POST /segment/batch` are the only paths now; the shipped client
  posts to `/segment`).
- **Prometheus metric name cleanup.** Every metric
  constant and name in `src/services/curation/metrics.py` moved off the
  legacy metric prefix onto `OP_*`/`op_*`, and
  domain/vendor-named metrics were renamed alongside the prefix swap
  (for example, the combined/separate VLM call counters, the
  segmenter-leg duration and circuit-breaker metrics, and the
  region-detector stage duration). Metrics that carried no domain name
  (`occ_retry_count`, `worker_skip_human_won`, `shm_crop_cache_*`,
  `source_image_*`, `thumbnail_cache_*`, …) kept their name and only
  gained the `op_` prefix.
- **Structured log events use a `curation_` prefix** instead of the
  retired company-initialed one, across the OpenSearch client, ingest,
  index bootstrap, and job/status logging.
- **Training run status fields renamed**: `TrainJobStatus`'s
  `best_metric` / `last_metric` pair is replaced by two distinct rows,
  `last_epoch_metric` (the true last training epoch's metrics) and
  `best_checkpoint_metric` (the best checkpoint's own re-validation
  metrics) — see `docs/design/curation_api_contract.md`'s "Training run
  status" section for why two fields are needed. `Job.migrate_status`
  drops the retired keys from any pre-rename `status.json` on read
  rather than migrating their values, since the two were never the same
  measurement.

### Removed

- `DETECTION_YOLOV5_FORK`; the bake-off CoreML leg and `OP_COREML_HOST`
  (`quantize.coreml` returns 400).
- **Regions never overwrite human data on a re-verify or a no-VLM accept** (#57). A
  re-verified stored box keeps its cluster placement, detector provenance and human-typed
  text (the verdict changes only state, verdict keys and rejection reason); a human or
  detector-less box adds no `human:*` entry to the detector chain; a pass whose verdict
  a human box edit invalidated writes nothing (no `region_verified`, verifier or
  embedding); the no-VLM accept resolves every proposed box instead of the first; a
  whole-set reject by a non-human `region_label_source` no longer takes the human reason
  lock. The requeue detector and reason filters must hold on the same box, and
  `skipped` counts every selected item left untouched.
- OCR failures are errors (#60): `/ocr/predict` is 422 for an unusable image and 502 when
  inference fails (it used to answer 200 `status: error`); the `error` body field is gone.
- An explicit `POST /models/{name}/unload` of a promoted model survives the periodic reload
  and a restart (`unloaded.marker`); a load, a promote or `POST /train/reload_promoted`
  clears it. A promote now runs one warm-up inference after the load (#60).
- `/health` and `/ready` `resources.gpu` is `resources.process_cuda_allocated_mb` and
  `process_cuda_reserved_mb`: it was this API process's CUDA allocation, not GPU use (#60).
- `OP_GLOBAL_CONFIGS_INDEX` inside the project index namespace, or equal to the registry
  index, fails startup (#58). A keymap clone with any class-hotkey conflict skips the whole
  keymap (the docs and warning said the action was dropped) and publishes `config_revision`
  with `keymap_revision`. Deleting a project that shares a model is refused naming the
  projects whose active profile uses it (`projects[]`, `used_by[]`), 503 when a project
  cannot be read.
- Segmenter and VLM 5xx errors no longer put the internal service URL in the 502 reason;
  `eval_regions_vs_gt.py --import-id` refuses an entry whose `rel_path` leaves the dataset
  root; `tests/test_full_system.py` deletes indexes only with `OP_TEST_ALLOW_INDEX_DELETE=1`
  and a safe `OP_TEST_INDEX_PREFIX` (#59).

## [0.3.0] - 2026-09-21

### Added

- **Curation subsystem (EXPERIMENTAL)**: a generic active-learning
  curation and labeling stack — class registry, item
  browse/label/move/exclude, clustering (AHC refinement +
  auto-promote), VLM-assisted region labeling/verification,
  review/active-learning queues, YOLO dataset export, and a
  training-job control API — mounted under `CurationConfig.api_prefix`
  (default `/curation`, 109 routes across 25 route groups as of this
  release). Configured through four dataclasses (`CurationConfig`,
  `RegionFields`, `DetectionProfile`, `RegionStatus`) rather than
  forked code. Ships opt-in behind the `curation` Docker Compose
  profile and disabled by default — see
  [`docs/CURATION.md`](docs/CURATION.md) for the user guide,
  `docs/design/curation_design_rationale.md` for the design rationale,
  and `docs/design/curation_api_contract.md` for the HTTP wire
  contract.
- **Curation ingest endpoints**: `POST /curation/ingest/image`,
  `/ingest/batch`, and `/import_labels(/batch)` — duplicate detection,
  a quality gate, crop-cache population, bulk OpenSearch indexing, and
  YOLO-format label import. Includes `scripts/curation/ingest_walker.py`
  for resumable bulk directory ingest.
- **Curation runtime companions**: `curation-detection-worker`,
  `curation-vlm-worker`, `curation-auto-label-worker`,
  `curation-cluster-refresh`, and an on-demand `curation-evaluator`
  bake-off container, all behind `docker compose --profile curation`.
  The detection cascade's segmenter leg is optional — a deployment may
  omit a segmenter entirely.
- **Class-selectable labeling assist**: the VLM prompt pack is
  deployment-supplied and loadable from a JSON file
  (`OP_PROMPT_PACK_PATH`); `GET /curation/methods` advertises the
  active detection profile and prompt pack, and dataset-export
  capability by kind.
- **Shared curation deployment settings**: `GET,PUT /curation/settings`
  — a durable, backend-stored shared default per strategy axis
  (cluster method, sort order, detection profile, prompt pack),
  replacing per-browser client defaults that reset on every reload.
- **Live write-path verification harness**: an isolated, disposable
  Compose stack (`docker/test/compose.yml`, project `op-live-verify`)
  plus a deterministic seed script
  (`scripts/curation/seed_live_harness.py`) and a `tests/live` suite
  (`-m live`) that exercises curation write endpoints against a real
  OpenSearch, a real file-based training protocol, and a fake
  OpenAI-compatible VLM/trainer — the first time any curation write
  endpoint has been run against a live stack rather than mocked
  clients. See `docker/test/README.md`.
- `.github/workflows/ci.yml` — runs the full pytest suite and
  `pre-commit run --all-files` on every PR and push to `main`.
  `requirements-test.txt` provides a CPU-installable dependency subset
  for the CI runner.
- `SECURITY.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, GitHub issue
  templates, a pull-request template, `CODEOWNERS`, and `dependabot.yml`.
- `docs/CURATION.md` — the previously-missing curation user guide.

### Fixed

- **Export/training artifact chain**: `class_registry.json` is now
  actually written by dataset export (it was declared but never
  produced), with a dense `export_id_map` so `include_classes`
  filtering on export is no longer inert. Export now does a
  stratified, group-aware split with image copy/resize, replacing an
  unstratified hash split that wrote labels but no pixels.
- **Persistence hardening**: orphaned running-job state is reconciled
  on API startup, and export-task tracking survives a restart instead
  of being lost.
- Restored CORS middleware and several `OP_*` env-var override paths
  (feature flags, crop-cache directory, region-field overrides) that
  had silently diverged between routers and services during the port.
- Removed private absolute host-path defaults from the bake-off
  harness.
- Renamed the reference deployment's company-initialed environment-variable
  prefix to `OP_*` (23 vars) and its matching Prometheus metric-name
  prefix to `op_*`, closing the last reference-deployment naming
  residue in the config surface.
- **Region wire-contract leak**: `GET /curation/crops/{id}`
  returned the raw OpenSearch `_source` (`RegionFields` storage keys,
  `region_*` by default) instead of the frozen `ItemDoc` wire contract;
  `PATCH /crops/{id}/region_meta`'s `updated_fields` echoed
  the same internal keys instead of the request's wire names; and
  `GET /review/{tab}` built its response dict using storage keys as
  literal JSON keys. All three now correctly emit `plate_*`. `ItemDoc`
  gained 11 previously-missing round-trip fields
  (`plate_status`/`plate_text`/`plate_detector`/`plate_verified`/etc)
  that `PATCH .../plate_meta` wrote but no `GET` ever returned. Found
  via a live cross-repo integration test against the Cropwright
  labeler frontend.
- **Shared settings could not be cleared**: `PUT /curation/settings`
  required every submitted value to be a currently-advertised strategy
  id, so once an axis was pinned there was no way back to "each
  endpoint uses its own tuned default" — a `null` value now clears
  that axis's override.

### Removed

- `docs/security/` and `docker/hardened/deepstream/` — an internal
  DeepStream CVE-hardening investigation unrelated to this product
  (the Triton half of that work is kept — see
  `docs/security/triton_cve_hardening.md` and
  `docker/hardened/triton/`).

### Changed

- **License: re-badged MIT → AGPL-3.0-or-later.** This project vendors
  an AGPL-3.0 Ultralytics fork (`src/ultralytics_patches/`); the whole
  repository is now correctly badged to match that copyleft obligation
  instead of the previous (incorrect) MIT badge. See `LICENSE`,
  `README.md`, `ATTRIBUTION.md`, and `pyproject.toml`.
- Test suite hardened: restored dropped OCC-invariant and
  write-guard tests, added coverage for previously-zero-coverage
  detection/clustering leaves, measured `scripts/` for coverage, and
  enforced a coverage floor.

## [0.2.1] - 2026-07-04

### Fixed

- Fresh-install path (`scripts/setup.sh`) on Triton 26.06: trtexec moved
  to `/usr/bin` and its `--fp16` flag was removed in TensorRT 11 — the
  PaddleOCR engine step now works out of the box.
- End2end `config.pbtxt` is written from the built engine's actual output
  dtypes (EfficientNMS_TRT precision varies across TRT releases/builds).
- Health checks in `setup.sh` accept the `/health` -> `/ready` status
  contract.
- CI: valid action pins (trivy-action v0.36.0, checkout v5,
  codeql-action v4) and a scan timeout suited to the image size.
- Endpoint suite: dual-family checks skip gracefully when the optional
  YOLO26 engine is not exported.

## [0.2.0] - 2026-07-04

### Added

- **YOLO26 support served alongside YOLO11** in the same Triton + API
  instance: native NMS-free export (`export/export_yolo26.py`), a
  detection-adapter registry that resolves each model's output contract
  from Triton metadata, `YOLO_MODEL` env for the default detector, and
  per-request selection via the existing `model_name` parameter.
- Dual export toolchains in one image: the proven YOLO11 EfficientNMS
  path keeps its exact pin (`ultralytics==8.3.253`) in an isolated
  `/opt/venv-y11`; `export_models.py` re-execs into it transparently.
- `/live` and `/ready` health endpoints with real per-dependency probes
  (Triton gRPC `is_server_live`, OpenSearch HTTP); `/health` is now an
  alias of `/ready`.
- Prometheus `/metrics` endpoint with an `http_request_duration_seconds`
  histogram labeled by route template.
- dcgm-exporter service + GPU Metrics Grafana dashboard (all host GPUs).
- `make scan` targets and a GitHub Actions Trivy workflow (filesystem +
  API image, SARIF upload, weekly cron).
- Integration test suites: 20 GPU-free pytest tests and a live endpoint
  suite (25 checks) including dynamic YOLO26 load/unload
  (`tests/test_endpoints.sh dual`).
- `docs/MIGRATION_TRITON_26.md` upgrade guide.

### Changed

- **BREAKING: Triton upgraded to 26.06 (CUDA 13.3, TensorRT 11.1)** —
  every existing TensorRT engine must be re-exported; see the migration
  guide. A build-time assertion keeps the server TRT and the
  `tensorrt-cu13` pip pin in lockstep.
- TensorRT 11 is strongly-typed: FP16 is baked into the ONNX at export
  (NVIDIA ModelOpt AutoCast / onnxconverter-common for EfficientNMS
  graphs). Text detection (`paddleocr_det`) defaults to FP32 for
  threshold robustness.
- Monitoring stack pinned (prometheus v3.12.0, grafana 13.1.0, loki
  3.6.12 non-root, node-exporter v1.10.2); Promtail (EOL 2026-03-02)
  replaced by Grafana Alloy v1.17.1.
- OpenSearch upgraded to 3.6.0 (3.0–3.2 carry known HIGH CVEs).
- Triton container runs as the non-root `triton-server` user; both built
  images apply apt security upgrades and scan clean of fixable
  HIGH/CRITICAL CVEs (Nsight Systems CLI removed from the runtime image).
- Triton batching: 25 ms max queue delay; instance counts are a 12 GB
  baseline with scale-up guidance in each `config.pbtxt`.
- gRPC message caps raised to 512 MB for large raw detector heads.
- `/detect` always applies its confidence filter (NMS-free engines emit
  all top-K candidates).
- Request-id context moved to `src.core.logging` (importable by worker
  processes); structlog `foreign_pre_chain` formatter bug fixed.

### Fixed

- `cluster_distance` sort no longer 400s on documents missing the field
  or on freshly created indices.
- Container HEALTHCHECK targets `/live` so a degraded downstream
  dependency cannot cascade restarts through `depends_on`.

## [Pre-release 0.1.0] - 2026-03-19

Initial private release: YOLO11 detection, SCRFD + ArcFace face
recognition, MobileCLIP embeddings, PP-OCRv5 OCR, OpenSearch visual
search, Triton 25.10 TensorRT serving, monitoring stack.
