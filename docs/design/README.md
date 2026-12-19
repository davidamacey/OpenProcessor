# Design documents

Index of the design docs and plans in `docs/design/`. The research notes have their own index in
[`docs/research/README.md`](../research/README.md). Status values: **implemented** (reference doc, code
matches), **open** (not started), **partially done** (evidence in the doc), **in progress**. Work is
announced and tracked in GitHub issues; the repository file is the canonical, versioned copy of each plan.

Plan lifecycle: a plan file is deleted once its work is done, in the same PR that closes its batch,
after the lasting knowledge moves to the reference docs ([`v070_rebuild/reference/decision_register.md`](v070_rebuild/reference/decision_register.md),
"Plan lifecycle"). Only `curation_api_contract.md`, `curation_design_rationale.md` and
`engineering_standards.md` stay as living reference.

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
