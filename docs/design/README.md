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
the little details). This folder replaces four earlier Rust plans, deleted on 8 Dec 2026 (readable at `efdbd4835`).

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

## Open plans that program batches read as their design input

Each is removed in the PR of the batch named (removal waves R-2 and R-3 of `v070_rebuild/reference/prior_plans_reconciliation.md`).

| Doc | Status | Issue | What it is |
|---|---|---|---|
| [triton_pipeline_optimization_plan.md](triton_pipeline_optimization_plan.md) | partially done (Waves 0, 1, 5, 7 shipped; the rest in `v070_rebuild/06_b5_overview.md`-`07d`, v0.7.0 B5; Waves 8 and 10 are v0.8.0); remove after B5d | #40 | Decode once, stay on GPU, Triton pipeline optimization with before/after numbers; design detail and accuracy gates |
| [gpu_decode_plan.md](gpu_decode_plan.md) | implemented (follow-ups in `v070_rebuild/06b_b5_decode_once.md`, v0.7.0 B5b); remove after B5b | #217 | GPU decode once and a GPU-resident ingest: dataflow map, decode and resize costs, decoder coverage, parity, size gate, build record in section 13 |
| [sp_gpu_prep_concurrency.md](sp_gpu_prep_concurrency.md) | partially done (C1 shipped in #392; C2-C5 in `v070_rebuild/06b_b5_decode_once.md`, v0.7.0 B5b); remove after B5b | #392, #40, #337, #219, #42 | Why `gpu_image_prep` slows under concurrency: diagnosis, byte-budget admission, fewer syncs, concurrency shape |
| [release_acceptance_plan.md](release_acceptance_plan.md) | open (method for R-final, `v070_rebuild/07_release_acceptance.md`; the run is mostly scripted in `acceptance_run.sh`); remove at R-final RP-9 | #54 | The scripted clean-install-to-uninstall run that gates each release |
| [cluster_search_makemodel_plan.md](cluster_search_makemodel_plan.md) | open (parked research; W2, the W3 privacy part and W4 shipped; v0.8.0 and later) | #341 to #346, #347, #353, #354, #356, #372, #379 | Clustering and semantic search for faces, objects, whole images and items; fine-grained make/model workflow; attribute signals and plate plate text; measurement standard |
| [deployment_profiles_plan.md](deployment_profiles_plan.md) | open (planned 5 Dec 2026; owner decisions of 5 Dec at its top, ten open questions in its section 14); remove when its lane 15 merges | n/a | Homelab footprints (`tiny`, `small`: about 10 containers, one GPU, merged Celery workers, idle model unload), the AWS cloud box and one-click listings, the Helm chart with KEDA scaling per queue; measured footprint of today's install, acceptance bars, lanes in order |
| [storage_layout_plan.md](storage_layout_plan.md) | open (planned 5 Dec 2026; owner decisions in its section 6); remove at its step 10 | n/a | Dev-machine storage: one home per artifact type (install, model cache, datasets, envs, Rust output), content-verified duplicate list and hard-link dedupe, Rust target hygiene with a gate script, old local image tags, the quiet-window move of the shared install |

## Plans for after 0.8.0

The 0.8.0 scope is frozen; none of these is built in 0.8.0. Each is deleted when its work merges.

| Doc | Status | Issue | What it is |
|---|---|---|---|
| [phone_on_device_hints_plan.md](phone_on_device_hints_plan.md) | plan only, after 0.8.0 | n/a | Phone background processing with Apple and Google on-device models |
| [mac_desktop_processing_plan.md](mac_desktop_processing_plan.md) | plan only, separate later release | n/a | Mac desktop app with Apple on-device processing, after the phone plan |
| [memory_from_selection_plan.md](memory_from_selection_plan.md) | planned, after 0.8.0 | #534 | Make a memory now from selected photos or an album |
| [training_data_feed_plan.md](training_data_feed_plan.md) | proposed, after 0.8.0 | n/a | Faster detector training through the data feed |

## Issues without a plan doc

See [`v070_rebuild/reference/github_actions.md`](v070_rebuild/reference/github_actions.md) section 7 (the issue map).

## Research notes

Measured snapshots and external-reference research, including the notes moved from this folder
(`ingest_write_path_investigation.md`, `storage_sizing_and_ingest_baselines.md`,
`v060_vector_db_evaluation_plan.md`, `v060_serving_backend_trade_study.md`): see
[`docs/research/README.md`](../research/README.md).
