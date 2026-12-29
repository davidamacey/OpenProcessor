# Design documents

Index of the design docs and plans in `docs/design/`. The research notes have their own index in
[`docs/research/README.md`](../research/README.md). Status values: **implemented** (reference doc, code
matches), **open** (not started), **partially done** (evidence in the doc), **in progress**. Work is
announced and tracked in GitHub issues; the repository file is the canonical, versioned copy of each plan.

Plan lifecycle: a plan file is deleted once its work is done, in the same PR that closes its batch,
after the lasting knowledge moves to the reference docs ([`v070_rebuild/reference/decision_register.md`](v070_rebuild/reference/decision_register.md),
"Plan lifecycle"). Only `curation_api_contract.md`, `curation_design_rationale.md` and
`engineering_standards.md` stay as living reference.

## Features: in 0.8.0 and after

The one list of what 0.8.0 ships and what comes after it. The public roadmap page is generated from this table
(`scripts/docs/build_roadmap.py`; `--check` runs with the docs check), so edit a row here, then regenerate.
Status is one of `shipped in 0.8.0`, `next`, `later`, `research` or `parked (failed its bar)`. A future feature
gets a row here, not a new issue; an issue number is listed only where the issue already exists.

| Feature | Status | Theme | Plan | Issue |
|---|---|---|---|---|
| One native engine for photos, with TensorRT engines built on your card | shipped in 0.8.0 | One native engine | [plan](v080_rust/09_tensorrt_executor_plan.md) | n/a |
| FP16 precision for every model family that passes its accuracy bar | shipped in 0.8.0 | One native engine | [plan](v080_rust/09_tensorrt_executor_plan.md) | n/a |
| A Models screen with an on/off switch and the card memory of every model | shipped in 0.8.0 | One native engine | [plan](v080_rust/32_release_completion_plan.md) | n/a |
| Served accuracy of each model shown on the Models page | shipped in 0.8.0 | One native engine | no plan yet | n/a |
| Your own YOLO detector: upload or promote it, and use it on photos in projects and the library | shipped in 0.8.0 | One native engine | [plan](v080_rust/22_plugin_detectors_plan.md) | n/a |
| Original YOLOv5 and other Ultralytics checkpoints | shipped in 0.8.0 | One native engine | no plan yet | n/a |
| Per-model detection thresholds and suppression settings | shipped in 0.8.0 | One native engine | no plan yet | n/a |
| Stage choice per project, per request and per video file | shipped in 0.8.0 | One native engine | [plan](v080_rust/10_selectable_pipeline_plan.md) | n/a |
| Video tasks chosen per library, re-analysis, and stills kept for labeling | shipped in 0.8.0 | One native engine | [plan](v080_rust/13_video_stage_choice_plan.md) | n/a |
| Plate readings in photos and video, and a page for one vehicle | shipped in 0.8.0 | One native engine | [plan](v080_rust/15_plates_vehicles_privacy_plan.md) | n/a |
| Poses as items with key points | shipped in 0.8.0 | One native engine | no plan yet | n/a |
| Segmenter prompts as a stage of photos and video stills | shipped in 0.8.0 | One native engine | no plan yet | n/a |
| Face filters in a labeling project | shipped in 0.8.0 | One native engine | [plan](v080_rust/17_culling_and_photo_quality_plan.md) | n/a |
| Short machine captions in the photo info | shipped in 0.8.0 | One native engine | no plan yet | n/a |
| Full camera RAW decode | shipped in 0.8.0 | One native engine | [plan](v080_rust/08_raw_and_formats_plan.md) | n/a |
| Server settings in the app and one environment reference | shipped in 0.8.0 | One native engine | [plan](v080_rust/25_env_minimal_plan.md) | n/a |
| Home and scale deployment layouts | shipped in 0.8.0 | One native engine | [plan](v080_rust/07_deployment_layouts_plan.md) | n/a |
| Move a local store into a bucket | shipped in 0.8.0 | Storage and scale | no plan yet | n/a |
| Auto-label loop review queues, measured rates and review screen | shipped in 0.8.0 | The labeling loop learns from the reviewer | [plan](auto_label_loop_plan.md) | #512 |
| Cluster-sampled VLM auto-labeling loop | shipped in 0.8.0 | The labeling loop learns from the reviewer | [plan](auto_label_loop_plan.md) | n/a |
| Selectable VLM and segmenter assist | shipped in 0.8.0 | The labeling loop learns from the reviewer | [plan](selectable_assist_plan.md) | n/a |
| Generic detector, store every detection, choose what to embed | shipped in 0.8.0 | The labeling loop learns from the reviewer | [plan](generic_detector_and_selective_embedding_plan.md) | n/a |
| Each library chooses its image encoder | shipped in 0.8.0 | One native engine | [plan](per_library_encoder_plan.md) | n/a |
| Phone uploads answered at once and analyzed as job work | shipped in 0.8.0 | Processing on the Mac and the phone | [plan](phone_async_ingest_plan.md) | n/a |
| The small GPU profile on a 12 GB card | shipped in 0.8.0 | One native engine | [plan](v080_rust/32_release_completion_plan.md) | #510 |
| A live check of a catalog VLM on the release images | shipped in 0.8.0 | The labeling loop learns from the reviewer | no plan yet | #498 |
| Audit evidence: pager memory and a deterministic fairness test | shipped in 0.8.0 | One native engine | no plan yet | #513 |
| Config revisions record who saved them | shipped in 0.8.0 | One native engine | no plan yet | #497 |
| Model sharing names its consumer projects | shipped in 0.8.0 | One native engine | no plan yet | #490 |
| Request-driven processing plans | shipped in 0.8.0 | One native engine | [plan](v080_rust/10_selectable_pipeline_plan.md) | #509 |
| Car wheel example: label, train, promote, compare | shipped in 0.8.0 | One native engine | no plan yet | #84 |
| S3-compatible object storage | shipped in 0.8.0 | Storage and scale | no plan yet | #483 |
| Faster detector training through the data feed | next | The labeling loop learns from the reviewer | [plan](training_data_feed_plan.md) | n/a |
| Video gate against DeepStream, then removal of the DeepStream path | next | The labeling loop learns from the reviewer | [plan](v080_rust/05_video_and_detector_speed_plan.md) | n/a |
| Default video tracker decision | next | The labeling loop learns from the reviewer | [plan](v080_rust/14_tracker_reid_plan.md) | n/a |
| Following a vehicle across photos and video | next | The labeling loop learns from the reviewer | no plan yet | n/a |
| Make a memory from selected photos or an album | later | One native engine | [plan](memory_from_selection_plan.md) | #534 |
| Mac desktop app with on-device processing | later | Processing on the Mac and the phone | [plan](mac_desktop_processing_plan.md) | n/a |
| Phone on-device processing | later | Processing on the Mac and the phone | [plan](phone_on_device_hints_plan.md) | n/a |
| iPhone and Android apps | later | Processing on the Mac and the phone | no plan yet | n/a |
| Storage layout and cleanup of the development machine | later | Storage and scale | [plan](storage_layout_plan.md) | n/a |
| Public benchmark ladders up to one million images | later | Storage and scale | no plan yet | #506 |
| Soak tests and the full published benchmark | later | Storage and scale | [plan](v080_rust/32_release_completion_plan.md) | n/a |
| More model families to train | later | One native engine | no plan yet | #514 |
| A second segmenter backend | later | One native engine | no plan yet | #367 |
| Uploading models other than YOLO detectors | later | One native engine | [plan](v080_rust/32_release_completion_plan.md) | n/a |
| The segmenter loads on first use and unloads when idle | later | One native engine | [plan](v080_rust/32_release_completion_plan.md) | n/a |
| One engine for both PE image encoders, and an FP16 text tower | later | One native engine | [plan](v080_rust/32_release_completion_plan.md) | n/a |
| The old default detector left out of a fresh install | later | One native engine | [plan](v080_rust/32_release_completion_plan.md) | n/a |
| Faster upgrades and builds: weight streaming, side-by-side image builds | later | One native engine | [plan](v080_rust/32_release_completion_plan.md) | n/a |
| A faster photo and video engine: the speed review, its baseline and the change waves | later | One native engine | [plan](v080_rust/33_engine_speed_plan.md) | n/a |
| Every model family on both executors: the YOLO26 tasks end to end, the kernel work after plan 12, batching | later | One native engine | [plan](v080_rust/34_engine_families_and_kernels_plan.md) | n/a |
| The image engine for other apps: named clients and queue classes, typed methods over gRPC, a Python client, the engine installed alone | shipped in 0.8.0 | One native engine | [plan](v080_rust/38_shared_service_in_080_cards.md) | n/a |
| The engine as a shared model server: a task contract for other apps, named clients and queue classes, load and eviction in the engine, more than one engine | later | One native engine | [plan](v080_rust/35_shared_engine_service_plan.md), [heavy-wave runbook](v080_rust/36_stage_b_runbook.md), [phase 0 cards](v080_rust/37_shared_service_phase0_cards.md), [contract draft](v080_rust/37a_op_vision_v1_draft.md), [cards of the slice in 0.8.0](v080_rust/38_shared_service_in_080_cards.md) | n/a |
| Uploads written to disk as they arrive | later | Storage and scale | [plan](v080_rust/32_release_completion_plan.md) | n/a |
| Kernel runs on newer GPU generations | later | One native engine | no plan yet | n/a |
| Weighted box fusion for the face tile merge | later | One native engine | [plan](v080_rust/12_native_fusion_plan.md) | n/a |
| Contact-sheet judge layout calibration | research | The labeling loop learns from the reviewer | [plan](cluster_search_makemodel_plan.md) | #406 |
| Attribute signals for clustering | research | The labeling loop learns from the reviewer | [plan](cluster_search_makemodel_plan.md) | #400 |
| Detector-class roots for the auto-label loop | research | The labeling loop learns from the reviewer | no plan yet | #398 |
| Embedding model swap with a dual-field migration | research | One native engine | no plan yet | #365 |
| Scene discovery and photogrammetry from a photo library | research | Storage and scale | no plan yet | #348 |
| A second text-embedding model for similarity and text search | research | One native engine | no plan yet | #347 |
| Clustering research program and real-world dataset tests | research | The labeling loop learns from the reviewer | [plan](cluster_search_makemodel_plan.md) | #346 |

## v0.7.0 rebuild plans (shipped): `v070_rebuild/`

The plans for the v0.7.0 backend rebuild, in [`v070_rebuild/`](v070_rebuild/00_master_plan.md). v0.7.0 is
released, so the plan files of finished work were deleted at the release (read one with
`git show ea32187cf:docs/design/<file>`); what stays is listed at the top of
[`v070_rebuild/00_master_plan.md`](v070_rebuild/00_master_plan.md): the schema and job designs, the research
designs, the speed, storage, label-and-train, native engine and Rust port plans, and `reference/` (decisions,
owner questions, traceability, reviews, standards, environment, risks).

## v0.8.0 native Rust media backend: `v080_rust/`

The plan of record for v0.8.0's engine work (images and video decoded once on the GPU, every model on our
own Rust kernels, no Triton, TensorRT or DeepStream in the target). Start at
[`v080_rust/00_plan.md`](v080_rust/00_plan.md) (goal and bars, crate map, per-model decisions, media paths,
phases and gates, GPU windows, owner questions); [`01_lane_cards.md`](v080_rust/01_lane_cards.md) holds one
card per lane and [`02_sources.md`](v080_rust/02_sources.md) the evidence and the results record;
[`05_video_and_detector_speed_plan.md`](v080_rust/05_video_and_detector_speed_plan.md) plans the video and
detector speed work, the video gate and the three-stack benchmark;
[`06_video_gpu_pipeline_plan.md`](v080_rust/06_video_gpu_pipeline_plan.md) designs the video GPU pipeline and
[`06a_video_lanes_and_order.md`](v080_rust/06a_video_lanes_and_order.md) orders its lanes, superseding plan 05's
video speed steps where they overlap; [`06b_video_stages_design.md`](v080_rust/06b_video_stages_design.md) designs
lane D1's staged per-video pipeline; [`17_culling_and_photo_quality_plan.md`](v080_rust/17_culling_and_photo_quality_plan.md)
plans culling and photo quality (eyes closed and smile, jump to the face, compare, why blurry, RAW+JPEG stacks, camera
clocks, tags in exported copies, the undo list, box quality in projects);
[`17a_landmarker_op_inventory.md`](v080_rust/17a_landmarker_op_inventory.md) maps every op of its face landmarker
graphs to the `gpu_nn` blocks and carries the card for the one missing step, a transpose;
[`19_library_gpu_memory_plan.md`](v080_rust/19_library_gpu_memory_plan.md) sizes and loads a library-only install by what it
runs (profile `library`, on-demand models, memory budgets per profile);
[`20_test_integrity_plan.md`](v080_rust/20_test_integrity_plan.md) audits the test suites (dead, skipped, never-run
and vacuous tests), plans their fixes and the gates that stop them coming back, and the pass-3 round script;
[`15b_ocr_always_searchable_addendum.md`](v080_rust/15b_ocr_always_searchable_addendum.md) makes copy text
whole-photo text that is always kept and searchable; [`16_video_speed_lanes.md`](v080_rust/16_video_speed_lanes.md)
takes stock of the video frame path and cards the open speed lanes;
[`21_release_finish_plan.md`](v080_rust/21_release_finish_plan.md) is the master plan of the last round of 0.8.0
(every open item traced, owner questions, waves, the full test round, close-out and benchmarks), with
[`22_plugin_detectors_plan.md`](v080_rust/22_plugin_detectors_plan.md) (your own YOLO detector as a pipeline stage),
[`23_feature_lane_cards.md`](v080_rust/23_feature_lane_cards.md) (the feature lanes) and
[`24_repo_quality_plan.md`](v080_rust/24_repo_quality_plan.md) (database queries, baselines, whole-repo hooks, docs,
the little details); [`25_env_minimal_plan.md`](v080_rust/25_env_minimal_plan.md) cuts the env file to the settings
needed to start and moves product choices into the app;
[`26_code_and_layout_audit.md`](v080_rust/26_code_and_layout_audit.md) audits the code and the repo layout after the
cleanup round (dead and test-only code, rules written twice, setup steps and docs that name removed parts, the
compose, requirements and weights folders) and cards the fix lanes;
[`27_test_suite_efficiency_plan.md`](v080_rust/27_test_suite_efficiency_plan.md) measures where the offline and the
database test tiers spend their time (installer runs, an app built per test, tree scans, seeds built once per module)
and cards the lanes that make both tiers fast without losing a test, with a bound for the seed cache;
[`28_installer_process_count_plan.md`](v080_rust/28_installer_process_count_plan.md) counts the processes one
installer run starts and cards the two lanes that replace the external commands of its loops by bash built-ins;
[`29_ocr_range_profiles_plan.md`](v080_rust/29_ocr_range_profiles_plan.md) puts the OCR networks back on TensorRT
under `auto` with one range optimisation profile per network and contexts made per shape on first use.
[`31_round_and_install_speed_plan.md`](v080_rust/31_round_and_install_speed_plan.md) measures where the release
round and an install spend their time and ranks the changes that remove the idle and repeated work.
[`32_release_completion_plan.md`](v080_rust/32_release_completion_plan.md) finishes 0.8.0 with the items moved into
the release (docs and README, the 12 GB card, the Triton rename, the leak check, the speed runs) on one schedule
and one full round. This folder replaces four earlier Rust plans, deleted on 8 Dec 2026 (readable at `efdbd4835`).
[`38_shared_service_in_080_cards.md`](v080_rust/38_shared_service_in_080_cards.md) cards the part of the
shared engine service that is in 0.8.0 (sign-in, the task methods, the client package, the engine alone).
[`39_ai_masks_plan.md`](v080_rust/39_ai_masks_plan.md) plans masks from clicks, boxes and words, on a picture and
over a range of a video, served by the engine through the segmenter: the contract, the choice of model, the cards.

## Reference docs

| Doc | Status | Issue | What it is |
|---|---|---|---|
| [curation_api_contract.md](curation_api_contract.md) | implemented (reference) | n/a | Semantics of the `/curation` HTTP API: ordering, locking, error codes, concurrency tokens, which route for which job |
| [curation_design_rationale.md](curation_design_rationale.md) | implemented (reference) | n/a | Why the curation subsystem is built the way it is, and the known tracked gaps |
| [engineering_standards.md](engineering_standards.md) | implemented (reference) | n/a | Portable standards and lessons from the repo cleanup and the cluster research: config that worked, every guard with its baseline and proof recipe, the ordered port checklist for a sister repo, pitfalls hit, before/after numbers |

## Implemented plans kept as reference (as-built design)

| Doc | Status | Issue | What it is |
|---|---|---|---|
| [generic_detector_and_selective_embedding_plan.md](generic_detector_and_selective_embedding_plan.md) | implemented (reference; delete guard done; arbitrary-filter clustering parked) | #52 | Default detector, store every detection, per-project embedding policy |
| [auto_label_loop_plan.md](auto_label_loop_plan.md) | implemented (reference; S0 not run, pause control, events and token budgets in N16, v0.8.0) | #286 | Cluster-sampled VLM auto-labeling loop over assist runs: pinned partition, exact sampled-agreement gate, propagate or split and recurse, budgets, resume, audit, rollback |
| [cq3_label_operations.md](cq3_label_operations.md) | implemented (reference) | #404, #419 | Server-side label operations: op record, undo by operation, per-item restore that keeps later edits and never touches the holdout |
| [selectable_assist_plan.md](selectable_assist_plan.md) | implemented (reference) | n/a | Selectable VLM and segmenter assist per run, cluster, selection, box and crop; the "Deviations" section is the as-built record |
| [per_library_encoder_plan.md](per_library_encoder_plan.md) | implemented | n/a | Each library picks PE or MobileCLIP |
| [copy_text_ocr_v2_plan.md](copy_text_ocr_v2_plan.md) | implemented | n/a | Copy text (PP-OCRv6) v2 |

## Older plans: status on 14 Dec 2026

Checked against the code at `int/v080` `b426208575`; each file's own `Status:` line says the same in more detail. A
plan is deleted when its work is done and its lasting knowledge is in a reference doc; the ones below stay because
code, tests or other docs still cite them (the "Kept because" column).

| Doc | Status | Issue | Kept because |
|---|---|---|---|
| [code_cleanup_plan.md](code_cleanup_plan.md) | mostly done; open code items listed in its header | n/a | plan 21 wave 2 reads the open list |
| [db_test_speed_plan.md](db_test_speed_plan.md) | partly built (seed cache, seed server, scheduling, recipes); L8, L9, L10 open | n/a | `CLAUDE.md`, `CONTRIBUTING.md` and test fixtures cite it |
| [round_speed_plan.md](round_speed_plan.md) | plan only; nothing built | n/a | cards RS0 to RS8 (a 2 hour release round, health runs of the live and GPU tiers after each merge batch) are its work |
| [deployment_profiles_plan.md](deployment_profiles_plan.md) | mostly built; lanes 11, 12, 16 and the owner steps open | n/a | lanes 11, 12, 16 are still its work |
| [storage_layout_plan.md](storage_layout_plan.md) | open; a dev-machine plan the owner runs | n/a | steps 2 to 10 are not done |
| [release_acceptance_plan.md](release_acceptance_plan.md) | scripted (`scripts/release/acceptance_run.sh`); the 0.8.0 run is open | #54 | the method the script implements |
| [cluster_search_makemodel_plan.md](cluster_search_makemodel_plan.md) | open (parked research; W2, the W3 privacy part and W4 shipped; v0.8.0 and later) | #341 to #346, #347, #353, #354, #356, #372, #379 | parked research tracked by #346 |
| [colour_naming_v2_plan.md](colour_naming_v2_plan.md) | built; the blind judge pass on fresh photos is open | n/a | `src/domain/colours.py` cites it |
| [plate_reading_plan.md](plate_reading_plan.md) | built and merged; continued in `v080_rust/15_plates_vehicles_privacy_plan.md` | n/a | plans 15, 15b, 17 and the rename plan cite it |
| [phone_approve_connect_plan.md](phone_approve_connect_plan.md) | built and merged | n/a | code docstrings cite it |
| [phone_async_ingest_plan.md](phone_async_ingest_plan.md) | built and merged; wave run and owner phone check open | n/a | tests and code cite it |
| [large_photo_decode_plan.md](large_photo_decode_plan.md) | built and merged; its stack check waits for the test round | n/a | the owed check |
| [changed_file_same_photo_plan.md](changed_file_same_photo_plan.md) | built and merged; the repair `--apply` on the owner's library waits for his word | n/a | `CLAUDE.md` cites it |
| [class_rename_resolution_plan.md](class_rename_resolution_plan.md) | plan, reviewed ([review](class_rename_resolution_plan_review.md)); not built. A renamed class keeps its labels: former names per class, the id hint proved by the name | n/a | nothing yet |
| [gpu_decode_plan.md](gpu_decode_plan.md) | research record of the decode-once technique; sections 9 and 10 describe the retired Triton path | #217 | kept by the owner (OQ9): sections 5 and 6 exist nowhere else |

## Plans for after 0.8.0

The 0.8.0 scope is frozen; none of these is built in 0.8.0. Each is deleted when its work merges.

| Doc | Status | Issue | What it is |
|---|---|---|---|
| [phone_on_device_hints_plan.md](phone_on_device_hints_plan.md) | plan only, after 0.8.0 | n/a | Phone background processing with Apple and Google on-device models |
| [mac_desktop_processing_plan.md](mac_desktop_processing_plan.md) | plan only, separate later release | n/a | Mac desktop app with Apple on-device processing, after the phone plan |
| [memory_from_selection_plan.md](memory_from_selection_plan.md) | planned, after 0.8.0; nothing built | #534 | Make a memory now from selected photos or an album |
| [training_data_feed_plan.md](training_data_feed_plan.md) | proposed, after 0.8.0 | n/a | Faster detector training through the data feed |

## Issues without a plan doc

See [`v070_rebuild/reference/github_actions.md`](v070_rebuild/reference/github_actions.md) section 7 (the issue map).

## Research notes

Measured snapshots and external-reference research, including the notes moved from this folder
(`ingest_write_path_investigation.md`, `storage_sizing_and_ingest_baselines.md`,
`v060_vector_db_evaluation_plan.md`, `v060_serving_backend_trade_study.md`): see
[`docs/research/README.md`](../research/README.md).
