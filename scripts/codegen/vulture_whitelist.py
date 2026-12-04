"""Reviewed false positives for ``check_vulture.py``.

vulture cannot see a name that a framework, a table of strings or a serialiser reaches.
Each name below is read as an attribute of ``_`` (vulture counts the read as a use) and
carries the reason on its line. Add a name only after checking that nothing in the scanned
trees calls it; dead code is deleted instead.
"""

from types import SimpleNamespace


_ = SimpleNamespace()

# Framework hooks and protocols (called by name from outside this repo)
_.do_GET  # http.server.BaseHTTPRequestHandler dispatches do_<VERB> by name
_.do_POST  # http.server.BaseHTTPRequestHandler dispatches do_<VERB> by name
_.log_message  # http.server.BaseHTTPRequestHandler hook, overridden to silence request logs
_.isatty  # file-like protocol: logging and tqdm probe stream.isatty()
_.model_post_init  # pydantic v2 hook, called by the model constructor
_.exc_text  # logging.LogRecord attribute the formatter reads; reset so a repeat is not re-rendered
_.atexit  # weakref.finalize attribute, read by the weakref module
_.postprocess  # ultralytics Predictor method replaced on the instance; the framework calls it
_.intra_op_num_threads  # onnxruntime SessionOptions attribute, read by the runtime
_.catIds  # pycocotools COCOeval.params attribute, read by the evaluator
_.connect_unix_socket  # httpcore AsyncNetworkBackend protocol method, called by the connection pool
_.downgrade  # Alembic calls a revision module's downgrade() by name
_.down_revision  # Alembic reads the revision module attributes by name
_.branch_labels  # Alembic reads the revision module attributes by name
_.depends_on  # Alembic reads the revision module attributes by name
_.get_col_spec  # SQLAlchemy UserDefinedType hook, called by the DDL compiler
_.get_next  # onnxruntime CalibrationDataReader protocol, called by the quantizer
_.rewind  # onnxruntime CalibrationDataReader protocol, called by the quantizer
_.TritonPythonModel  # Triton's Python backend instantiates the class of this name in a model's model.py

# Looked up by string
_.preset_none  # docker/trainer/augment.py resolves preset_<id> through globals() for each catalog id
_.preset_balanced_default  # docker/trainer/augment.py resolves preset_<id> through globals() for each catalog id
_.preset_outdoor_scene  # docker/trainer/augment.py resolves preset_<id> through globals() for each catalog id
_.preset_heavy_tilt  # docker/trainer/augment.py resolves preset_<id> through globals() for each catalog id
_.preset_low_light  # docker/trainer/augment.py resolves preset_<id> through globals() for each catalog id
_.preset_text_targets  # docker/trainer/augment.py resolves preset_<id> through globals() for each catalog id
_.preset_text_targets_aggressive  # docker/trainer/augment.py resolves preset_<id> through globals() for each catalog id
_.FaissFlatAdapter  # scripts/bench/vectordb/run.py imports adapters by module and class name from a table
_.LanceAdapter  # scripts/bench/vectordb/run.py imports adapters by module and class name from a table
_.MilvusAdapter  # scripts/bench/vectordb/run.py imports adapters by module and class name from a table
_.OpenSearchAdapter  # scripts/bench/vectordb/run.py imports adapters by module and class name from a table
_.PgvectorAdapter  # scripts/bench/vectordb/run.py imports adapters by module and class name from a table
_.QdrantAdapter  # scripts/bench/vectordb/run.py imports adapters by module and class name from a table
_.VchordAdapter  # scripts/bench/vectordb/run.py imports adapters by module and class name from a table
_.write_abs  # public writer API used by examples/bakeoff/*/converters.py, which are outside the scanned trees

# Wire and job-file fields (dataclass or pydantic fields written in code, serialised by asdict or model_dump under the same name)
_.error_detail  # serialised to the wire or the job file by asdict/model_dump
_.skipped_known  # serialised to the wire or the job file by asdict/model_dump
_.holdout_frozen  # serialised to the wire or the job file by asdict/model_dump
_.items_created  # serialised to the wire or the job file by asdict/model_dump
_.items_noop  # serialised to the wire or the job file by asdict/model_dump
_.items_reconciled_removed  # serialised to the wire or the job file by asdict/model_dump
_.items_updated  # serialised to the wire or the job file by asdict/model_dump
_.label_conflicts_locked  # serialised to the wire or the job file by asdict/model_dump
_.parents_detected  # serialised to the wire or the job file by asdict/model_dump
_.proposals_created  # serialised to the wire or the job file by asdict/model_dump
_.proposals_merged  # serialised to the wire or the job file by asdict/model_dump
_.images_deleted  # serialised to the wire or the job file by asdict/model_dump
_.images_kept  # serialised to the wire or the job file by asdict/model_dump
_.items_kept_human_edited  # serialised to the wire or the job file by asdict/model_dump
_.items_reinstated  # serialised to the wire or the job file by asdict/model_dump
_.computed_groups  # serialised to the wire or the job file by asdict/model_dump
_.pinned_groups  # serialised to the wire or the job file by asdict/model_dump
_.pinned_overridden_by_holdout  # serialised to the wire or the job file by asdict/model_dump
_.pinned_split_conflicts  # serialised to the wire or the job file by asdict/model_dump
_.updated_count  # serialised to the wire or the job file by asdict/model_dump
_.registry_snapshot_path  # serialised to the wire or the job file by asdict/model_dump
_.ocr_error  # serialised to the wire or the job file by asdict/model_dump

# non-test reason to exist (state reset, a contract table the plan requires), so it stays.
_._reset_registry_for_tests  # src/services/detection/profile_registry.py; called by tests/conftest.py and the profile-registry tests to clear the registry
_.set_project_registry  # src/services/projects/registry.py; called by tests/conftest.py and the project tests to install the registry they need
_.CHOICE_SOURCES  # src/routers/curation/config_vocabulary.py; read by tests/curation/test_config_vocabulary.py (contract check against the vocabulary)
_.ALL_STEPS  # src/services/curation/next_steps.py; enumerated by tests/curation/test_next_steps_paths.py so a new builder must be covered
_.QUEUE_PROFILE  # src/config/queue.py (plan 03a 1B-2); read by tests/config/test_queue_settings.py and test_job_kind_fields.py (consumers-from-compose check)
_.TABLE_USE  # src/db/table_use.py (plan 02d section 0.1); read by tests/db/test_research_schema_matches_plan.py (a new table must state its writer and reader)

# Planned callers that do not exist yet; each names the plan that owns the caller.
_.PlanReport  # src/schemas/processing_plan.py; response model of the plan-aware routes, docs/design/processing_plans_plan.md phase P2
_.ProcessingPlan  # src/schemas/processing_plan.py; request model of the plan-aware routes, docs/design/processing_plans_plan.md phase P2
_.to_request  # ProcessingPlan.to_request; the route that parses the plan, docs/design/processing_plans_plan.md phase P2
_.cascade_tables  # src/services/erasure/catalogue.py; wired by storage steps 2 to 4; entry removed by that lane
_.NOT_ERASED  # src/services/erasure/catalogue.py; wired by storage steps 2 to 4; entry removed by that lane
_.DOCUMENT_REFERENCES  # src/services/erasure/catalogue.py; wired by storage steps 2 to 4; entry removed by that lane
_.RANK_NEUTRAL_TABLES  # src/db/repos/results.py; read by tests/storage/test_apply_offline.py: with RANK_CHANGING_TABLES it must cover every result table, so a new table cannot go unclassified

# Registered or read by a framework through a name, a decorator or a protocol
_._on_worker_init  # src/tasks/app.py; connected to Celery's worker_init signal by decorator
_._on_beat_init  # src/tasks/app.py; connected to Celery's beat_init signal by decorator
_._on_worker_process_shutdown  # src/tasks/app.py; connected to Celery's worker_process_shutdown signal by decorator
_.SystemActorTask  # src/tasks/runtime/scoped.py; Celery's task_cls, named by its dotted path in build_app (src/tasks/runtime/gpu_app.py)
_.basic_auth  # scripts/flower/flowerconfig.py; an option Flower reads by name from its --conf file
_._send_wakes  # src/services/events/publish.py; a SQLAlchemy after_commit listener registered by decorator
_._drop_wakes  # src/services/events/publish.py; a SQLAlchemy after_rollback listener registered by decorator
_.StreamingResponse  # src/app/factory.py; named only in the string cast cast('StreamingResponse', response) (ruff TC006 requires the quotes)
_.list_all  # src/routers/curation/research_configs.py; route handler (GET /{kind}) registered by decorator inside the config-kind factory
_.put_one  # src/routers/curation/research_configs.py; route handler (PUT /{kind}/{name}) registered by decorator inside the factory
_.delete_one  # src/routers/curation/research_configs.py; route handler (DELETE /{kind}/{name}) registered by decorator inside the factory
_.get_schema  # src/routers/curation/research_configs.py; route handler (GET /{kind}/schema) registered by decorator inside the factory
_.__getattr__  # type: ignore[attr-defined]  # src/clients/__init__.py; PEP 562 module attribute hook
_.ServerLive  # docker/test/fake_triton.py; called by gRPC by Triton's method name
_.ServerReady  # docker/test/fake_triton.py; called by gRPC by Triton's method name
_.ModelReady  # docker/test/fake_triton.py; called by gRPC by Triton's method name
_.RepositoryModelLoad  # docker/test/fake_triton.py; called by gRPC by Triton's method name
_.ModelInfer  # docker/test/fake_triton.py; called by gRPC by Triton's method name
_.__qualname__  # src/tasks/runtime/register.py; assigned so Celery names the task by it
_.trust_env  # src/services/library/calendar/caldav.py; a requests.Session attribute the session reads: the system's proxy variables are ignored for a CalDAV server
_.max_redirects  # src/services/library/calendar/caldav.py; a requests.Session attribute the session reads: caps the redirects it follows itself
_.registry_sha  # src/services/training/jobs.py; stored in training_runs.spec, read by name in docker/trainer/job_manifest.py

# Called by tests only, or generated: still without a production caller
_.moved_placement  # src/domain/fold.py: the cluster a moved item counts under (M21); called only by tests/domain/test_fold_properties.py until the cluster-move reader lands
_.without_replays  # src/domain/claims.py: drops the drafts a stored log already holds (replay safety); called only by tests/domain until a writer uses it
_.import_item  # src/domain/claim_builders_import.py: the import item claim; called only by tests/domain until the import writers (storage step 4) use it
_.profile_lanes  # scripts/codegen/frame_engine_lane_budget.py: the installer profile lane arithmetic the recorded lane_budget.json and tests/test_frame_engine_profile_sizes.py are held to; its generator was deleted with the Python engine (lane A1, chapter 1)
_.sized_megapixels  # scripts/codegen/frame_engine_lane_budget.py: the sizing arithmetic the recorded lane_budget.json is held to; its generator was deleted with the Python engine (lane A1, chapter 1)

_.exc_type  # src/utils/stage_timing.py: a parameter of the context-manager protocol (__exit__)
_._compile_explain  # src/db/queries/totals.py: the SQLAlchemy @compiles hook of the Explain construct; SQLAlchemy calls it by registration
_.disagreement_reason  # src/services/curation/review_reasons.py, why an item sits in the disagreements queue: no production caller yet (tests/curation only); the queue wiring that calls it is not built, so keep it or delete it with that decision
_.items_restored  # serialised to the wire or the job file by asdict/model_dump
_.items_deleted  # serialised to the wire or the job file by asdict/model_dump
_.class_labels_removed  # serialised to the wire or the job file by asdict/model_dump
_.boxes_removed  # serialised to the wire or the job file by asdict/model_dump
_.boxes_kept_human_edited  # serialised to the wire or the job file by asdict/model_dump
_.holdout_flags_cleared  # serialised to the wire or the job file by asdict/model_dump

_.bind_index_inventory_read  # src/services/projects/guard_policy.py, the one `_cat/indices` exemption: its only caller was the storage gauges S9d-a removed; it and its guard tests go with the search guard in S9a / S9d-b (chapter 2)
_.MetadataErrorDetail  # src/schemas/curation/library_metadata.py: frozen wire model of the metadata error body; no route raises it yet (audit 23 Nov), so it is listed rather than dropped from the frozen wire
_.crop_rect  # src/domain/image_geometry.py: the reference arithmetic the Rust crop-rect cases and the GPU crop encoder tests are checked against (tests/curation/test_crop_is_stored_box.py, tests/test_image_geometry.py); its production caller was the deleted parity harness (lane S9a)

_.skip_unless_seeded  # scripts/dev/gate_pytest.py: loaded by path by the live conftests (tests/live/_gate.py, frontend/e2e/live/conftest.py); a gate helper, not imported
_.skip_or_fail  # scripts/dev/gate_pytest.py: same, the tier-wide precondition of frontend/e2e/live/conftest.py
_.is_trained  # src/services/curation/item_scores/uniqueness.py: set on a faiss index, which reads it so add() skips k-means

_.Events  # wire model of src/schemas/curation/library_create.py: first caller lane L-C1 (chapter 5); entry removed by that lane
_.EventsQuery  # wire model of src/schemas/curation/library_create.py: first caller lane L-C1 (chapter 5); entry removed by that lane
_.EventsRebuildRequest  # wire model of src/schemas/curation/library_create.py: first caller lane L-C1 (chapter 5); entry removed by that lane
_.LibrarySettings  # wire model of src/schemas/curation/library_create.py: first caller lane L-C1 (chapter 5); entry removed by that lane
_.LibrarySettingsPatch  # wire model of src/schemas/curation/library_create.py: first caller lane L-C1 (chapter 5); entry removed by that lane
_.CalendarAccounts  # wire model of src/schemas/curation/library_calendar.py: first caller lane L-C2a (chapter 5); entry removed by that lane
_.CalendarDisconnect  # wire model of src/schemas/curation/library_calendar.py: first caller lane L-C2a (chapter 5); entry removed by that lane
_.CalendarDisconnectQuery  # wire model of src/schemas/curation/library_calendar.py: first caller lane L-C2a (chapter 5); entry removed by that lane
_.CalendarSources  # wire model of src/schemas/curation/library_calendar.py: first caller lane L-C2a (chapter 5); entry removed by that lane
_.CalendarSourcesPatch  # wire model of src/schemas/curation/library_calendar.py: first caller lane L-C2a (chapter 5); entry removed by that lane
_.CalendarEvents  # wire model of src/schemas/curation/library_calendar.py: first caller lane L-C2a (chapter 5); entry removed by that lane
_.CalendarEventsQuery  # wire model of src/schemas/curation/library_calendar.py: first caller lane L-C2a (chapter 5); entry removed by that lane
_.GoogleStartRequest  # wire model of src/schemas/curation/library_calendar.py: first caller lane L-C2a (chapter 5); entry removed by that lane
_.GoogleCompleteRequest  # wire model of src/schemas/curation/library_calendar.py: first caller lane L-C2a (chapter 5); entry removed by that lane
_.OAuthStart  # wire model of src/schemas/curation/library_calendar.py: first caller lane L-C2a (chapter 5); entry removed by that lane
_.Holidays  # wire model of src/schemas/curation/library_calendar.py: first caller lane L-C2b (chapter 5); entry removed by that lane
_.HolidaysQuery  # wire model of src/schemas/curation/library_calendar.py: first caller lane L-C2b (chapter 5); entry removed by that lane
_.IcsUrlRequest  # wire model of src/schemas/curation/library_calendar.py: first caller lane L-C2b (chapter 5); entry removed by that lane
_.CalendarMatches  # wire model of src/schemas/curation/library_calendar.py: first caller lane L-C2b (chapter 5); entry removed by that lane
_.CalendarMatchesQuery  # wire model of src/schemas/curation/library_calendar.py: first caller lane L-C2b (chapter 5); entry removed by that lane
_.CalendarMatchResult  # wire model of src/schemas/curation/library_calendar.py: first caller lane L-C2b (chapter 5); entry removed by that lane
_.CaldavRequest  # wire model of src/schemas/curation/library_calendar.py: first caller lane L-C6 (chapter 5); entry removed by that lane
_.MemoryFromPromptRequest  # wire model of src/schemas/curation/library_create.py: first caller lane L-C3c (chapter 5); entry removed by that lane
_.Featured  # wire model of src/schemas/curation/library_create.py: first caller lane L-C3c (chapter 5); entry removed by that lane
_.MemoryTimeline  # wire model of src/schemas/curation/library_timeline.py: first caller lane L-C4a (chapter 5); entry removed by that lane
_.MemoryTimelineWrite  # wire model of src/schemas/curation/library_timeline.py: first caller lane L-C4a (chapter 5); entry removed by that lane
_.MusicSuggested  # wire model of src/schemas/curation/library_create.py: first caller lane L-C4b (chapter 5); entry removed by that lane
_.MusicTrackUpload  # wire model of src/schemas/curation/library_create.py: first caller lane L-C4b (chapter 5); entry removed by that lane
_.MusicTracks  # wire model of src/schemas/curation/library_create.py: first caller lane L-C4b (chapter 5); entry removed by that lane
_.Render  # wire model of src/schemas/curation/library_create.py: first caller lane L-C4b (chapter 5); entry removed by that lane
_.RenderRequest  # wire model of src/schemas/curation/library_create.py: first caller lane L-C4b (chapter 5); entry removed by that lane
_.RenderStaleDetail  # wire model of src/schemas/curation/library_create.py: first caller lane L-C4b (chapter 5); entry removed by that lane
_.RenderStarted  # wire model of src/schemas/curation/library_create.py: first caller lane L-C4b (chapter 5); entry removed by that lane
_.MeaningPage  # wire model of src/schemas/curation/library_create.py: first caller lane L-C7a (chapter 5); entry removed by that lane
_.MeaningPhotosQuery  # wire model of src/schemas/curation/library_create.py: first caller lane L-C7a (chapter 5); entry removed by that lane
_.MeaningStatus  # wire model of src/schemas/curation/library_create.py: first caller lane L-C7a (chapter 5); entry removed by that lane
_.MeaningsQuery  # wire model of src/schemas/curation/library_create.py: first caller lane L-C7a (chapter 5); entry removed by that lane
_.PhotoMeanings  # wire model of src/schemas/curation/library_create.py: first caller lane L-C7a (chapter 5); entry removed by that lane
_.PhotoMeaningsQuery  # wire model of src/schemas/curation/library_create.py: first caller lane L-C7a (chapter 5); entry removed by that lane
_.MeaningsBuildRequest  # wire model of src/schemas/curation/library_create.py: first caller lane L-C7b (chapter 5); entry removed by that lane
_.IdentityTextGroups  # src/schemas/curation/library_identity_text.py, the answer of GET identity_text/groups: first caller lane PT1 (chapter 5); entry removed by that lane
_.IdentityTextPolicy  # src/schemas/curation/library_identity_text.py, the answer of GET and PUT identity_text/policy: first caller lane PT3a (chapter 5); entry removed by that lane
_.IdentityTextPolicyUpdate  # src/schemas/curation/library_identity_text.py, the body of PUT identity_text/policy: first caller lane PT3a (chapter 5); entry removed by that lane
_.IdentityTextErrorDetail  # src/schemas/curation/library_identity_text.py, the detail of the policy route refusals (409, 422): first caller lane PT3a (chapter 5); entry removed by that lane
_.RegionTextRereadRequest  # src/schemas/curation/library_identity_text.py, the body of POST region_text/reread: first caller lane PT2 (chapter 5); entry removed by that lane
_.RegionTextVoteRequest  # src/schemas/curation/library_identity_text.py, the body of POST region_text/vote: first caller lane PT2 (chapter 5); entry removed by that lane
_.RegionTextRuns  # src/schemas/curation/library_identity_text.py, the answer of GET region_text/runs: first caller lane PT2 (chapter 5); entry removed by that lane
_.ExclusionRules  # src/schemas/curation/library_curate.py: wire model of the curate routes: first caller lane L-B1 (chapter 5); entry removed by that lane
_.ExclusionCreated  # src/schemas/curation/library_curate.py: wire model of the curate routes: first caller lane L-B1 (chapter 5); entry removed by that lane
_.ExclusionRuleCreate  # src/schemas/curation/library_curate.py: wire model of the curate routes: first caller lane L-B1 (chapter 5); entry removed by that lane
_.ExclusionRulePatch  # src/schemas/curation/library_curate.py: wire model of the curate routes: first caller lane L-B1 (chapter 5); entry removed by that lane
_.ExclusionPreview  # src/schemas/curation/library_curate.py: wire model of the curate routes: first caller lane L-B1 (chapter 5); entry removed by that lane
_.ExclusionCoverage  # src/schemas/curation/library_curate.py: wire model of the curate routes: first caller lane L-B1 (chapter 5); entry removed by that lane
_.ExclusionResetRequest  # src/schemas/curation/library_curate.py: wire model of the curate routes: first caller lane L-B1 (chapter 5); entry removed by that lane
_.ExclusionResetResponse  # src/schemas/curation/library_curate.py: wire model of the curate routes: first caller lane L-B1 (chapter 5); entry removed by that lane
_.ExclusionCandidates  # src/schemas/curation/library_curate.py: wire model of the curate routes: first caller lane L-B2 (chapter 5); entry removed by that lane
_.ExclusionDecisionRequest  # src/schemas/curation/library_curate.py: wire model of the curate routes: first caller lane L-B2 (chapter 5); entry removed by that lane
_.Stacks  # src/schemas/curation/library_curate.py: wire model of the curate routes: first caller lane L-B3 (chapter 5); entry removed by that lane
_.StacksQuery  # src/schemas/curation/library_curate.py: wire model of the curate routes: first caller lane L-B3 (chapter 5); entry removed by that lane
_.Stack  # src/schemas/curation/library_curate.py: wire model of the curate routes: first caller lane L-B3 (chapter 5); entry removed by that lane
_.StackTopRequest  # src/schemas/curation/library_curate.py: wire model of the curate routes: first caller lane L-B3 (chapter 5); entry removed by that lane
_.StackKeepTopRequest  # src/schemas/curation/library_curate.py: wire model of the curate routes: first caller lane L-B3 (chapter 5); entry removed by that lane
_.StackMakeRequest  # src/schemas/curation/library_curate.py: wire model of the curate routes: first caller lane L-B3 (chapter 5); entry removed by that lane
_.CullingProfile  # src/schemas/curation/library_curate.py: wire model of the curate routes: first caller lane L-B3 (chapter 5); entry removed by that lane
_.CullingProfilePut  # src/schemas/curation/library_curate.py: wire model of the curate routes: first caller lane L-B3 (chapter 5); entry removed by that lane
_.CullingSuggestionsQuery  # src/schemas/curation/library_curate.py: wire model of the curate routes: first caller lane L-B3 (chapter 5); entry removed by that lane
_.CullingSuggestions  # src/schemas/curation/library_curate.py: wire model of the curate routes: first caller lane L-B3 (chapter 5); entry removed by that lane
_.CullingApplyRequest  # src/schemas/curation/library_curate.py: wire model of the curate routes: first caller lane L-B3 (chapter 5); entry removed by that lane
_.exclusion_forced  # src/domain/claim_builders_library_advanced.py: claim builder of a person's decision on an excluded photo: first caller lane L-B2 (chapter 5); entry removed by that lane
_.exclusion_released  # src/domain/claim_builders_library_advanced.py: claim builder of a person's decision on an excluded photo: first caller lane L-B2 (chapter 5); entry removed by that lane
_.stack_pick_set  # src/domain/claim_builders_library_advanced.py: claim builder of a stack's chosen top: first caller lane L-B3 (chapter 5); entry removed by that lane
_.music_credit  # src/domain/memory_timeline.py: the end card line of a track: first caller lane L-C4b (chapter 5, the music lane builds the music seed); entry removed by that lane
_.fits_preset  # src/domain/framing.py: the blurred-fill test the renderer reads: first caller lane L-C4b (chapter 5); entry removed by that lane
_.utility_photo_keys  # src/db/repos/meaning_reads.py: the utility members among given photos: first caller lane L-B3 (chapter 5); entry removed by that lane
_.utility_photo_page  # src/db/repos/meaning_reads.py: a page of utility photos for the culling suggestions: first caller lane L-B3 (chapter 5); entry removed by that lane
_.meanings_on  # src/services/library/meanings/status.py: whether meanings are on, the argument of utility_clause: first caller lanes L-B3, L-C3a (chapter 5); entry removed by the first of them
_.remove_inside  # src/clients/storage/scratch.py: removes a scratch file or folder, refuses a path outside the scratch root: first caller lane BK6a (chapter 6); entry removed by that lane
_.Cleanup  # src/schemas/curation/library_tidy.py: wire model of a chapter 9 route: first caller lane L-CU (chapter 9); entry removed by that lane
_.DuplicateFiles  # src/schemas/curation/library_tidy.py: wire model of a chapter 9 route: first caller lane L-CU (chapter 9); entry removed by that lane
_.CleanupMergeRequest  # src/schemas/curation/library_tidy.py: wire model of a chapter 9 route: first caller lane L-CU (chapter 9); entry removed by that lane
_.Quarantine  # src/schemas/curation/library_tidy.py: wire model of a chapter 9 route: first caller lane L-QR (chapter 9); entry removed by that lane
_.QuarantineRestoreRequest  # src/schemas/curation/library_tidy.py: wire model of a chapter 9 route: first caller lane L-QR (chapter 9); entry removed by that lane
_.ZipExport  # src/schemas/curation/library_tidy.py: wire model of a chapter 9 route: first caller lane L-ZX (chapter 9); entry removed by that lane
_.ZipExportRequest  # src/schemas/curation/library_tidy.py: wire model of a chapter 9 route: first caller lane L-ZX (chapter 9); entry removed by that lane
_.StorageTree  # src/schemas/curation/library_tidy.py: wire model of a chapter 9 route: first caller lane L-ST (chapter 9); entry removed by that lane
_.ImportBatchRequest  # src/schemas/curation/library_tidy.py: wire model of a chapter 9 route: first caller lane L-IM (chapter 9); entry removed by that lane
_.ImportBatchResult  # src/schemas/curation/library_tidy.py: wire model of a chapter 9 route: first caller lane L-IM (chapter 9); entry removed by that lane
_.Imports  # src/schemas/curation/library_tidy.py: wire model of a chapter 9 route: first caller lane L-IM (chapter 9); entry removed by that lane
_.HealthReport  # src/schemas/curation/library_running.py: wire model of a chapter 9 route: first caller lane L-HR (chapter 9); entry removed by that lane
_.Queues  # src/schemas/curation/library_running.py: wire model of a chapter 9 route: first caller lane L-JB (chapter 9); entry removed by that lane
_.StageRunRequest  # src/schemas/curation/library_running.py: wire model of a chapter 9 route: first caller lane L-JB (chapter 9); entry removed by that lane
_.PhotoTextLines  # src/schemas/curation/library_organise.py: wire model of a chapter 9 route: first caller lane L-CT (chapter 9); entry removed by that lane
_.PhotoFaceDrawRequest  # src/schemas/curation/library_people.py: wire model of a chapter 9 route: first caller lane L-DF (chapter 9); entry removed by that lane
_.PhotoFaceDrawn  # src/schemas/curation/library_people.py: wire model of a chapter 9 route: first caller lane L-DF (chapter 9); entry removed by that lane
_.ColourChoices  # src/schemas/curation/library_search.py: wire model of a chapter 9 route: first caller lane L-COL (chapter 9); entry removed by that lane
_.named_modules  # src/domain/outbound.py: the registry's module list, read by tests/domain/test_outbound_registry.py (vulture scans without tests)
_.CLIENT_CALLS  # src/domain/outbound.py: the client calls the registry test looks for, read by tests/domain/test_outbound_registry.py
_.AskRequest  # src/schemas/curation/library_understand.py: wire model of a chapter 10 route: first caller lane L-Q2 (chapter 10); entry removed by that lane
_.AskAnswer  # src/schemas/curation/library_understand.py: wire model of a chapter 10 route: first caller lane L-Q2 (chapter 10); entry removed by that lane
_.LookUpAnswer  # src/schemas/curation/library_understand.py: wire model of a chapter 10 route: first caller lane L-J2 (chapter 10); entry removed by that lane
_.ADMIN_CHECK_ROUTE  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-AU (chapter 13); entry removed by that lane
_.PUBLIC_ROUTES  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-AU (chapter 13); entry removed by that lane
_.CLASS_SCOPES  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-AU (chapter 13); entry removed by that lane
_.ROUTE_CLASSES  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-AU (chapter 13); entry removed by that lane
_.SESSION_ABSOLUTE  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-AU (chapter 13); entry removed by that lane
_.SESSION_COOKIE  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-AU (chapter 13); entry removed by that lane
_.SESSION_IDLE  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-AU (chapter 13); entry removed by that lane
_.SESSION_REVOKED_REASONS  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-AU (chapter 13); entry removed by that lane
_.SESSION_STATES  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-AU (chapter 13); entry removed by that lane
_.SETUP_LINK_TTL  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-AU (chapter 13); entry removed by that lane
_.STEP_UP_WINDOW  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-AU (chapter 13); entry removed by that lane
_.LAST_SEEN_WRITE_EVERY  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-AU (chapter 13); entry removed by that lane
_.FLOW_TTL  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-AU (chapter 13); entry removed by that lane
_.HASH_CONCURRENCY  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-AU (chapter 13); entry removed by that lane
_.HASH_WAIT_SECONDS  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-AU (chapter 13); entry removed by that lane
_.RATE_LIMITS  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-AU (chapter 13); entry removed by that lane
_.RATE_LIMIT_KEY_PREFIX  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-AU (chapter 13); entry removed by that lane
_.AUDIT_KINDS  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-AU (chapter 13); entry removed by that lane
_.AUDIT_OUTCOMES  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-AU (chapter 13); entry removed by that lane
_.AUDIT_RETENTION  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-AU (chapter 13); entry removed by that lane
_.AUTH_METHODS  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-AU (chapter 13); entry removed by that lane
_.SIGN_IN_METHODS  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-AU (chapter 13); entry removed by that lane
_.USER_STATES  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-AU (chapter 13); entry removed by that lane
_.ADMIN_SCOPE  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-KEY (chapter 13); entry removed by that lane
_.API_KEY_PREFIX  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-KEY (chapter 13); entry removed by that lane
_.API_KEY_PREFIX_LENGTH  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-KEY (chapter 13); entry removed by that lane
_.PERSON_KEY_SCOPES  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-KEY (chapter 13); entry removed by that lane
_.JOB_KEY_MAX_TTL  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-KEY (chapter 13); entry removed by that lane
_.ELEVATION_MAX  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-LK (chapter 13); entry removed by that lane
_.DELETE_GRACE  # src/domain/access.py: the chapter 13 catalogue: first caller lane L-ADM (chapter 13); entry removed by that lane
_.AuthStatus  # src/schemas/curation/accounts.py: wire model of a chapter 13 route: first caller lane L-AU (chapter 13); entry removed by that lane
_.LoginRequest  # src/schemas/curation/accounts.py: wire model of a chapter 13 route: first caller lane L-AU (chapter 13); entry removed by that lane
_.SessionInfo  # src/schemas/curation/accounts.py: wire model of a chapter 13 route: first caller lane L-AU (chapter 13); entry removed by that lane
_.ReauthRequest  # src/schemas/curation/accounts.py: wire model of a chapter 13 route: first caller lane L-AU (chapter 13); entry removed by that lane
_.LogoutAnswer  # src/schemas/curation/accounts.py: wire model of a chapter 13 route: first caller lane L-AU (chapter 13); entry removed by that lane
_.SetupInfo  # src/schemas/curation/accounts.py: wire model of a chapter 13 route: first caller lane L-AU (chapter 13); entry removed by that lane
_.SetupPasswordRequest  # src/schemas/curation/accounts.py: wire model of a chapter 13 route: first caller lane L-AU (chapter 13); entry removed by that lane
_.PasskeyOptions  # src/schemas/curation/accounts.py: wire model of a chapter 13 route: first caller lane L-PK (chapter 13); entry removed by that lane
_.PasskeyPage  # src/schemas/curation/accounts.py: wire model of a chapter 13 route: first caller lane L-PK (chapter 13); entry removed by that lane
_.PasskeyPatch  # src/schemas/curation/accounts.py: wire model of a chapter 13 route: first caller lane L-PK (chapter 13); entry removed by that lane
_.PasskeyVerifyRequest  # src/schemas/curation/accounts.py: wire model of a chapter 13 route: first caller lane L-PK (chapter 13); entry removed by that lane
_.AccountPatch  # src/schemas/curation/accounts.py: wire model of a chapter 13 route: first caller lane L-ADM (chapter 13); entry removed by that lane
_.AccountView  # src/schemas/curation/accounts.py: wire model of a chapter 13 route: first caller lane L-ADM (chapter 13); entry removed by that lane
_.PasswordChange  # src/schemas/curation/accounts.py: wire model of a chapter 13 route: first caller lane L-ADM (chapter 13); entry removed by that lane
_.SessionPage  # src/schemas/curation/accounts.py: wire model of a chapter 13 route: first caller lane L-ADM (chapter 13); entry removed by that lane
_.AuditPage  # src/schemas/curation/accounts.py: wire model of a chapter 13 route: first caller lane L-ADM (chapter 13); entry removed by that lane
_.AuditQuery  # src/schemas/curation/accounts.py: wire model of a chapter 13 route: first caller lane L-ADM (chapter 13); entry removed by that lane
_.ApiKeyCreate  # src/schemas/curation/accounts.py: wire model of a chapter 13 route: first caller lane L-KEY (chapter 13); entry removed by that lane
_.ApiKeyCreated  # src/schemas/curation/accounts.py: wire model of a chapter 13 route: first caller lane L-KEY (chapter 13); entry removed by that lane
_.ApiKeyPage  # src/schemas/curation/accounts.py: wire model of a chapter 13 route: first caller lane L-KEY (chapter 13); entry removed by that lane
_.ElevationView  # src/schemas/curation/accounts.py: wire model of a chapter 13 route: first caller lane L-LK (chapter 13); entry removed by that lane
_.PinSet  # src/schemas/curation/accounts.py: wire model of a chapter 13 route: first caller lane L-LK (chapter 13); entry removed by that lane
_.PinUnlock  # src/schemas/curation/accounts.py: wire model of a chapter 13 route: first caller lane L-LK (chapter 13); entry removed by that lane
_.UsageView  # src/schemas/curation/accounts.py: wire model of a chapter 13 route: first caller lane L-QT (chapter 13); entry removed by that lane
_.AdminUserCreate  # src/schemas/curation/admin_accounts.py: wire model of a chapter 13 route: first caller lane L-ADM (chapter 13); entry removed by that lane
_.AdminUserCreated  # src/schemas/curation/admin_accounts.py: wire model of a chapter 13 route: first caller lane L-ADM (chapter 13); entry removed by that lane
_.AdminUserPage  # src/schemas/curation/admin_accounts.py: wire model of a chapter 13 route: first caller lane L-ADM (chapter 13); entry removed by that lane
_.AdminUserPatch  # src/schemas/curation/admin_accounts.py: wire model of a chapter 13 route: first caller lane L-ADM (chapter 13); entry removed by that lane
_.AdminUsersQuery  # src/schemas/curation/admin_accounts.py: wire model of a chapter 13 route: first caller lane L-ADM (chapter 13); entry removed by that lane
_.SetupLinkAnswer  # src/schemas/curation/admin_accounts.py: wire model of a chapter 13 route: first caller lane L-ADM (chapter 13); entry removed by that lane
_.SourceRootGrant  # src/schemas/curation/admin_accounts.py: wire model of a chapter 13 route: first caller lane L-MEM (chapter 13); entry removed by that lane
_.SourceRootOptions  # src/schemas/curation/admin_accounts.py: wire model of a chapter 13 route: first caller lane L-MEM (chapter 13); entry removed by that lane
_.LockedMoveAnswer  # src/schemas/curation/library_locked.py: wire model of a chapter 13 route: first caller lane L-LK (chapter 13); entry removed by that lane
_.LockedMoveRequest  # src/schemas/curation/library_locked.py: wire model of a chapter 13 route: first caller lane L-LK (chapter 13); entry removed by that lane
_.LockedPage  # src/schemas/curation/library_locked.py: wire model of a chapter 13 route: first caller lane L-LK (chapter 13); entry removed by that lane
_.AUTH_METHOD_LABELS  # src/domain/account_words.py: served words of chapter 13: first caller lane L-AU (chapter 13); entry removed by that lane
_.SESSION_REVOKED_LABELS  # src/domain/account_words.py: served words of chapter 13: first caller lane L-ADM (chapter 13); entry removed by that lane
_.ROLE_LABELS  # src/domain/account_words.py: served words of chapter 13: first caller lane L-AU (chapter 13); entry removed by that lane
_.KEY_STATE_LABELS  # src/domain/account_words.py: served words of chapter 13: first caller lane L-KEY (chapter 13); entry removed by that lane
_.PIN_WORDS  # src/domain/account_words.py: served words of chapter 13: first caller lane L-LK (chapter 13); entry removed by that lane
_.allowed_origins  # src/config/accounts.py: the origin rule of CORS and CSRF: first caller lane L-AU (chapter 13); entry removed by that lane
_.oidc_client_secret  # src/config/accounts.py: the provider secret from its file: first caller lane L-OIDC (chapter 13); entry removed by that lane
_.oidc_enabled  # src/config/accounts.py: single sign-on switch: first caller lane L-AU (chapter 13); entry removed by that lane
_.require_admin  # src/core/auth.py: dependency of admin routes: first caller lane L-ADM (chapter 13); entry removed by that lane
_.require_scope  # src/core/auth.py: dependency of scoped routes: first caller lane L-ADM (chapter 13); entry removed by that lane
_.auth_flow  # src/services/curation/bulk_ingest/sender.py: httpx.Auth hook the HTTP client calls by name
_.RESTORE_JOBS  # src/domain/backup_policy.py: pg_restore -j: first caller lane L-VF (chapter 11); entry removed by that lane
_.DRAIN_S  # src/domain/backup_policy.py: the swap's wait for requests in flight: first caller lane L-RS (chapter 11); entry removed by that lane
_.QUIESCE_S  # src/domain/backup_policy.py: the swap's wait for running jobs: first caller lane L-RS (chapter 11); entry removed by that lane
_.EXECUTOR_STALL_S  # src/domain/backup_policy.py: the stall before the executor is sent again: first caller lane L-RS (chapter 11); entry removed by that lane
_.TARGET_NAME_PATTERN  # src/domain/backup_policy.py: the backup_targets name check: first caller lane B11 (chapter 11); entry removed by that lane
_.DEFAULT_INCLUDE_SOURCES  # src/domain/backup_policy.py: the backup_targets default: first caller lane B11 (chapter 11); entry removed by that lane
_.DEFAULT_CHECK_NEXT_GROUP  # src/domain/backup_policy.py: the backup_targets default: first caller lane B11 (chapter 11); entry removed by that lane
_.DEFAULT_CHECK_GROUPS  # src/domain/backup_policy.py: the backup_targets default: first caller lane B11 (chapter 11); entry removed by that lane
_.RepositoryDamagedError  # src/clients/restic.py: raised by check: first caller lane L-VF (chapter 11); entry removed by that lane
_.SourceUnreadableError  # src/clients/restic.py: raised by forget: first caller lane L-SC (chapter 11); entry removed by that lane
_.Reconciled  # src/services/backup/reconcile.py: the answer of reconcile: first caller lane L-SC (chapter 11); entry removed by that lane
_.drop_database  # src/db/repos/backup_databases.py: drops a scratch database: first caller lane L-VF's verify commit (chapter 11); entry removed by that commit
_.list_databases  # src/db/repos/backup_databases.py: scratch databases a killed verify left: first caller lane L-VF's verify commit (chapter 11); entry removed by that commit
_.originals_after  # src/db/repos/backup_databases.py: pages the originals' keys of the copy: first caller lane L-VF's verify commit (chapter 11); entry removed by that commit
_.read_spec  # src/db/repos/backup_databases.py: the live database's owner and collation: first caller lane L-VF's verify commit (chapter 11); entry removed by that commit
_.count_tables  # src/services/backup/dump_restore.py: exact counts of a restored copy: first caller lane L-VF's verify commit (chapter 11); entry removed by that commit
_.dump_to_scratch  # src/services/backup/dump_restore.py: the dump out of the repository: first caller lane L-VF's verify commit (chapter 11); entry removed by that commit
_.restore_into  # src/services/backup/dump_restore.py: loads a dump into a new database: first caller lane L-VF's verify commit (chapter 11); entry removed by that commit
_.scratch_server  # src/services/backup/dump_restore.py: the scratch server's settings: first caller lane L-VF's verify commit (chapter 11); entry removed by that commit
_.RestoreRequest  # src/schemas/curation/backup.py: wire model of a chapter 11 route: first caller lane L-RS (chapter 11); entry removed by that lane
_.RepositoryDamagedError  # src/clients/restic.py: raised by check: first caller lane L-VF (chapter 11); entry removed by that lane
_.SourceUnreadableError  # src/clients/restic.py: raised by forget: first caller lane L-SC (chapter 11); entry removed by that lane
_.enter  # src/services/backup/maintenance_writer.py: starts maintenance for a restore: first caller lane L-RS (chapter 11); entry removed by that lane
_.advance  # src/services/backup/maintenance_writer.py: moves the restore's step and level: first caller lane L-RS (chapter 11); entry removed by that lane
_.leave  # src/services/backup/maintenance_writer.py: ends maintenance after a restore: first caller lane L-RS (chapter 11); entry removed by that lane
_.PrintSourceKind  # src/schemas/curation/library_prints.py: wire model of a chapter 12 route: first caller lane L-PD (chapter 12); entry removed by that lane
_.to_mm  # src/domain/print_geometry.py: inches to millimetres: first caller lane L-LO2 (chapter 12); entry removed by that lane
_.bleed_box  # src/domain/print_geometry.py: the bleed box of a page: first caller lane L-PX (chapter 12); entry removed by that lane
_.trim_box  # src/domain/print_geometry.py: the trim box of a page: first caller lane L-PX (chapter 12); entry removed by that lane
_.documents_holding  # src/db/repos/print_documents.py: the documents that hold a set of photos (P4): first caller lane L-PX (chapter 12); entry removed by that lane
_.format_duration  # src/domain/video_words.py: a length as clock words: first caller lane L-VI1a (chapter 14); entry removed by that lane
_.ANALYSIS_STATE_WORDS  # src/domain/video_words.py: the sentence of each analysis state: first caller lane L-VI2 (chapter 14); entry removed by that lane
_.REFUSAL_WORDS  # src/domain/video_words.py: the sentence of each analysis refusal: first caller lane L-VI2 (chapter 14); entry removed by that lane
_.MOMENT_WHY_WORDS  # src/domain/video_words.py: the sentence of each moment reason: first caller lane L-VSR (chapter 14); entry removed by that lane
_.CAPTION_SOURCE_WORDS  # src/domain/video_words.py: the words of each caption source: first caller lane L-VCAP (chapter 14); entry removed by that lane
_.CLIP_SOURCE_WORDS  # src/domain/video_words.py: the words of each clip source: first caller lane L-VTR (chapter 14); entry removed by that lane
_.CLIP_STATE_WORDS  # src/domain/video_words.py: the sentence of each clip state: first caller lane L-VTR (chapter 14); entry removed by that lane
_.MEDIA_KIND_WORDS  # src/domain/video_words.py: the words of each media kind: first caller lane L-VI1a (chapter 14); entry removed by that lane
_.VideoMoments  # src/schemas/curation/library_video_analysis.py: wire model of the moments route: first caller lane L-VSR (chapter 14); entry removed by that lane
_.VideoPeople  # src/schemas/curation/library_video_analysis.py: wire model of the people route: first caller lane L-VFT (chapter 14); entry removed by that lane
_.VideoTrimEdit  # src/schemas/curation/library_video_analysis.py: wire model of the trim request: first caller lane L-VTR (chapter 14); entry removed by that lane
_.VideoClipRequest  # src/schemas/curation/library_video_analysis.py: wire model of the clip request: first caller lane L-VTR (chapter 14); entry removed by that lane
_.VideoClipState  # src/schemas/curation/library_video_analysis.py: wire model of the clip state: first caller lane L-VTR (chapter 14); entry removed by that lane
_.MotionPlayback  # src/schemas/curation/library_video.py: wire model of the Live Photo clip plan route: first caller lane L-MO (chapter 14); entry removed by that lane
_.SAMPLE_EVERY_S  # src/domain/video_analysis.py: sampling interval of the engine request: first caller lane L-VI2 (chapter 14); entry removed by that lane
_.MAX_FRAMES_PER_VIDEO  # src/domain/video_analysis.py: most sampled frames per video: first caller lane L-VI2 (chapter 14); entry removed by that lane
_.STORYBOARD_EVERY_S  # src/domain/video_analysis.py: seconds between storyboard tiles: first caller lane L-TP (chapter 14); entry removed by that lane
_.STORYBOARD_MAX_TILES  # src/domain/video_analysis.py: most storyboard tiles per video: first caller lane L-TP (chapter 14); entry removed by that lane
_.STORYBOARD_TILE_WIDTH_PX  # src/domain/video_analysis.py: width of a storyboard tile: first caller lane L-TP (chapter 14); entry removed by that lane
_.STORYBOARD_SHEET_TILES  # src/domain/video_analysis.py: tiles in one storyboard sheet: first caller lane L-TP (chapter 14); entry removed by that lane
_.WINDOW_MAX_FRAMES  # src/domain/video_analysis.py: most sampled frames in one analysis window: first caller lane L-VI2 (chapter 14); entry removed by that lane
_.CORRUPT_WINDOW_SHARE  # src/domain/video_analysis.py: share of damaged frames that refuses a window: first caller lane L-VI2 (chapter 14); entry removed by that lane
_.FACE_CROPS_PER_FRAME  # src/domain/video_analysis.py: most face crops kept per sampled frame: first caller lane L-VI2 (chapter 14); entry removed by that lane
_.FACE_CROP_WIDTH_PX  # src/domain/video_analysis.py: width of a face crop of a video face: first caller lane L-VI2 (chapter 14); entry removed by that lane
_.AlbumShare  # src/schemas/curation/sharing.py: wire model of a chapter 15 route: first caller lane L-AL (chapter 15); entry removed by that lane
_.GrantCreate  # src/schemas/curation/sharing.py: wire model of a chapter 15 route: first caller lane L-AL (chapter 15); entry removed by that lane
_.GrantEdit  # src/schemas/curation/sharing.py: wire model of a chapter 15 route: first caller lane L-AL (chapter 15); entry removed by that lane
_.ShareChoices  # src/schemas/curation/sharing.py: wire model of a chapter 15 route: first caller lane L-AL (chapter 15); entry removed by that lane
_.SharedWithMe  # src/schemas/curation/sharing_reads.py: wire model of a chapter 15 route: first caller lane L-AL (chapter 15); entry removed by that lane
_.SharedAlbumEdit  # src/schemas/curation/sharing_reads.py: wire model of a chapter 15 route: first caller lane L-AL (chapter 15); entry removed by that lane
_.SharedOrder  # src/schemas/curation/sharing_reads.py: wire model of a chapter 15 route: first caller lane L-AL (chapter 15); entry removed by that lane
_.SharedRemove  # src/schemas/curation/sharing_reads.py: wire model of a chapter 15 route: first caller lane L-AL (chapter 15); entry removed by that lane
_.SharedPhotoDetail  # src/schemas/curation/sharing_reads.py: wire model of a chapter 15 route: first caller lane L-AL (chapter 15); entry removed by that lane
_.SharedPhotos  # src/schemas/curation/sharing_reads.py: wire model of a chapter 15 route: first caller lane L-AL (chapter 15); entry removed by that lane
_.CommentCreate  # src/schemas/curation/sharing_reads.py: wire model of a chapter 15 route: first caller lane L-AC (chapter 15); entry removed by that lane
_.LikeCreate  # src/schemas/curation/sharing_reads.py: wire model of a chapter 15 route: first caller lane L-AC (chapter 15); entry removed by that lane
_.ShareActivity  # src/schemas/curation/sharing_reads.py: wire model of a chapter 15 route: first caller lane L-AC (chapter 15); entry removed by that lane
_.GuestName  # src/schemas/curation/sharing.py: wire model of a chapter 15 route: first caller lane L-SL (chapter 15); entry removed by that lane
_.LinkCreate  # src/schemas/curation/sharing.py: wire model of a chapter 15 route: first caller lane L-SL (chapter 15); entry removed by that lane
_.LinkEdit  # src/schemas/curation/sharing.py: wire model of a chapter 15 route: first caller lane L-SL (chapter 15); entry removed by that lane
_.LinkGate  # src/schemas/curation/sharing.py: wire model of a chapter 15 route: first caller lane L-SL (chapter 15); entry removed by that lane
_.LinkOpen  # src/schemas/curation/sharing.py: wire model of a chapter 15 route: first caller lane L-SL (chapter 15); entry removed by that lane
_.LinkPassword  # src/schemas/curation/sharing.py: wire model of a chapter 15 route: first caller lane L-SL (chapter 15); entry removed by that lane
_.LinkView  # src/schemas/curation/sharing_reads.py: wire model of a chapter 15 route: first caller lane L-SL (chapter 15); entry removed by that lane
_.ShareLinkCreated  # src/schemas/curation/sharing.py: wire model of a chapter 15 route: first caller lane L-SL (chapter 15); entry removed by that lane
_.ShareLinks  # src/schemas/curation/sharing.py: wire model of a chapter 15 route: first caller lane L-SL (chapter 15); entry removed by that lane
_.ShareZip  # src/schemas/curation/sharing_reads.py: wire model of a chapter 15 route: first caller lane L-SL (chapter 15); entry removed by that lane
_.LinkUploads  # src/schemas/curation/sharing.py: wire model of a chapter 15 route: first caller lane L-GU (chapter 15); entry removed by that lane
_.NotificationPrefs  # src/schemas/curation/sharing_account.py: wire model of a chapter 15 route: first caller lane L-EM (chapter 15); entry removed by that lane
_.NotificationPrefsPut  # src/schemas/curation/sharing_account.py: wire model of a chapter 15 route: first caller lane L-EM (chapter 15); entry removed by that lane
_.UnsubscribeView  # src/schemas/curation/sharing_account.py: wire model of a chapter 15 route: first caller lane L-EM (chapter 15); entry removed by that lane
_.PartnerCreate  # src/schemas/curation/sharing.py: wire model of a chapter 15 route: first caller lane L-PA (chapter 15); entry removed by that lane
_.PartnerEdit  # src/schemas/curation/sharing.py: wire model of a chapter 15 route: first caller lane L-PA (chapter 15); entry removed by that lane
_.PartnerShares  # src/schemas/curation/sharing.py: wire model of a chapter 15 route: first caller lane L-PA (chapter 15); entry removed by that lane
_.SharedPartners  # src/schemas/curation/sharing_reads.py: wire model of a chapter 15 route: first caller lane L-PA (chapter 15); entry removed by that lane
_.RemoteAccess  # src/schemas/curation/sharing_account.py: wire model of a chapter 15 route: first caller lane L-EX (chapter 15); entry removed by that lane
_.SharedCopy  # src/schemas/curation/sharing_reads.py: wire model of a chapter 15 route: first caller lane L-CP (chapter 15); entry removed by that lane
_.DETAILS_WORDS  # src/domain/share_words.py: the details choices' words: first caller lane L-AL (chapter 15); entry removed by that lane
_.ROLE_WORDS  # src/domain/share_words.py: the roles' words: first caller lane L-AL (chapter 15); entry removed by that lane
_.EXPIRY_DAYS  # src/domain/share_words.py: the expiry choices: first caller lane L-SL (chapter 15); entry removed by that lane
_.expiry_label  # src/domain/share_words.py: the expiry choices' words: first caller lane L-SL (chapter 15); entry removed by that lane
_.DEFAULT_EXPIRY_DAYS  # src/domain/share_words.py: the link form's default expiry: first caller lane L-SL (chapter 15); entry removed by that lane
_.UPLOAD_FILES_DEFAULT  # src/domain/share_words.py: the link's upload default: first caller lane L-GU (chapter 15); entry removed by that lane
_.UPLOAD_BYTES_DEFAULT  # src/domain/share_words.py: the link's upload default: first caller lane L-GU (chapter 15); entry removed by that lane
_.SHARE_ZIP_KEEP_HOURS  # src/domain/share_words.py: how long a share zip is kept: first caller lane L-SL (chapter 15); entry removed by that lane
_.SESSION_DAYS  # src/domain/share_words.py: the longest a link session lasts: first caller lane L-SG (chapter 15); entry removed by that lane
_.SyncStreamRequest  # src/schemas/curation/phone.py: wire model of a chapter 16 route: first caller lane L-SF (chapter 16); entry removed by that lane
_.SyncAckRequest  # src/schemas/curation/phone.py: wire model of a chapter 16 route: first caller lane L-SF (chapter 16); entry removed by that lane
_.SyncResetRequest  # src/schemas/curation/phone.py: wire model of a chapter 16 route: first caller lane L-SF (chapter 16); entry removed by that lane
_.PhoneConfig  # src/schemas/curation/phone.py: wire model of a chapter 16 route: first caller lane L-DV (chapter 16); entry removed by that lane
_.PhoneConnect  # src/schemas/curation/phone.py: wire model of a chapter 16 route: first caller lane L-DV (chapter 16); entry removed by that lane
_.DeviceReport  # src/schemas/curation/phone.py: wire model of a chapter 16 route: first caller lane L-DV (chapter 16); entry removed by that lane
_.PhoneDevices  # src/schemas/curation/phone.py: wire model of a chapter 16 route: first caller lane L-DV (chapter 16); entry removed by that lane
_.BackupCheckRequest  # src/schemas/curation/phone.py: wire model of a chapter 16 route: first caller lane L-DV (chapter 16); entry removed by that lane
_.BackupCheckAnswer  # src/schemas/curation/phone.py: wire model of a chapter 16 route: first caller lane L-DV (chapter 16); entry removed by that lane
_.VerifyRequest  # src/schemas/curation/phone.py: wire model of a chapter 16 route: first caller lane L-DV (chapter 16); entry removed by that lane
_.VerifyAnswer  # src/schemas/curation/phone.py: wire model of a chapter 16 route: first caller lane L-DV (chapter 16); entry removed by that lane
_.DeviceConnectRequest  # src/schemas/curation/phone.py: wire model of a chapter 16 route: first caller lane L-DC (chapter 16); entry removed by that lane
_.DeviceConnectAnswer  # src/schemas/curation/phone.py: wire model of a chapter 16 route: first caller lane L-DC (chapter 16); entry removed by that lane
_.DeviceTokenRequest  # src/schemas/curation/phone.py: wire model of a chapter 16 route: first caller lane L-DC (chapter 16); entry removed by that lane
_.not_seen_words  # src/domain/phone_words.py: the served words of a phone not seen for days: first caller lane L-DV (chapter 16); entry removed by that lane
_.trigger_tables  # src/db/phone_marks.py: the marked tables, read by the guard test tests/phone/test_marks_cover_view_tables.py (vulture scans without tests)
_.READ_TIME_ONLY  # src/db/phone_marks.py: the reasoned read-time tables, read by the guard test tests/phone/test_marks_cover_view_tables.py
_.HintBatch  # src/schemas/curation/phone.py: wire model of a chapter 17 route: first caller lane L-HN (chapter 17); entry removed by that lane
_.HintBatchAnswer  # src/schemas/curation/phone.py: wire model of a chapter 17 route: first caller lane L-HN (chapter 17); entry removed by that lane
_.TitleRequests  # src/schemas/curation/phone_titles.py: wire model of a chapter 17 route: first caller lane L-HN (chapter 17); entry removed by that lane
_.TitleDraftBatch  # src/schemas/curation/phone_titles.py: wire model of a chapter 17 route: first caller lane L-HN (chapter 17); entry removed by that lane
_.TitleDraftAnswer  # src/schemas/curation/phone_titles.py: wire model of a chapter 17 route: first caller lane L-HN (chapter 17); entry removed by that lane
_.NotificationOutbox  # src/db/models/sharing.py: a table of chapter 15 (0038_sharing): first caller lane L-EM (chapter 15); entry removed by that lane
_.PersonShareOptout  # src/db/models/sharing.py: a table of chapter 15 (0038_sharing): first caller lane L-SP (chapter 15); entry removed by that lane
_.ShareContribution  # src/db/models/sharing.py: a table of chapter 15 (0038_sharing): first caller lane L-GU (chapter 15); entry removed by that lane
_.ShareGrantExit  # src/db/models/sharing.py: a table of chapter 15 (0038_sharing): first caller lane L-AL (chapter 15); entry removed by that lane
_.ShareLinkPhoto  # src/db/models/sharing.py: a table of chapter 15 (0038_sharing): first caller lane L-SL (chapter 15); entry removed by that lane
_.set_link_cookie  # src/core/auth.py: the one builder of a link visitor's cookie: first caller lane L-SL (chapter 15); entry removed by that lane
_.clear_link_cookie  # src/core/auth.py: the one remover of a link visitor's cookie: first caller lane L-SL (chapter 15); entry removed by that lane
_.link_by_key  # src/services/sharing/credentials.py: the open route's lookup of a link by its key: first caller lane L-SL (chapter 15); entry removed by that lane
_.end_all  # src/services/sharing/link_sessions.py: a revoke, a password change and a rotated key end a link's sessions: first caller lane L-SL (chapter 15); entry removed by that lane
_.AlbumScopeDep  # src/routers/curation/sharing/scopes.py: the annotation of a handler under an album share: first caller lane L-AL (chapter 15); entry removed by that lane
_.LinkScopeDep  # src/routers/curation/sharing/scopes.py: the annotation of a handler under a link: first caller lane L-SV (chapter 15); entry removed by that lane
_.PartnerScopeDep  # src/routers/curation/sharing/scopes.py: the annotation of a handler under a partner share: first caller lane L-PA (chapter 15); entry removed by that lane
_.activity_sentence  # src/domain/share_words.py: the line an album's activity shows for a like or photos added: first caller lane L-AC (chapter 15); entry removed by that lane
_.not_shared  # src/services/sharing/views.py: what an album share leaves out, for the owner's dialog: first caller lane L-AL (chapter 15); entry removed by that lane
_.partner_months  # src/services/sharing/views.py: a partner's shared photos by month: first caller lane L-PA (chapter 15); entry removed by that lane
_.shared_album  # src/services/sharing/views.py: an album shared with a person, with its count and cover under the share rule: first caller lane L-AL (chapter 15); entry removed by that lane
_.send_picture  # src/routers/curation/sharing/_pictures.py: the picture routes of an album, a link and a partner share: first caller lanes L-AL, L-SL, L-PA (chapter 15); entry removed by the first of them
_.send_download  # src/routers/curation/sharing/_pictures.py: the download routes of an album, a link and a partner share: first caller lanes L-AL, L-SL, L-PA (chapter 15); entry removed by the first of them
_.set_no_store  # src/routers/curation/sharing/_pictures.py: every share JSON route answers no-store: first caller lane L-AL (chapter 15); entry removed by that lane
_.groups_of  # src/services/sharing/groups.py: the groups a person belongs to, read by lane L-AL (chapter 15) for group grants; entry removed by that lane
_.enqueue  # src/services/sharing/email/outbox.py: first caller lanes L-AL, L-AC, L-PA, L-GU (chapter 15); entry removed by the first of them
_.photos_added_key  # src/services/sharing/email/outbox.py: first caller lane L-GU (chapter 15); entry removed by that lane
_.digest_due  # src/services/sharing/email/outbox.py: first caller lane L-GU (chapter 15); entry removed by that lane
_.delete_direct_grant  # src/db/repos/album_shares.py: leaving an album share by a direct grant: first caller lane L-AL (chapter 15), src/services/sharing/albums.py in its next commit; entry removed by that commit
_.delete_grant  # src/db/repos/album_shares.py: ending one grant: first caller lane L-AL (chapter 15), src/services/sharing/albums.py in its next commit; entry removed by that commit
_.delete_share  # src/db/repos/album_shares.py: stopping the sharing of an album: first caller lane L-AL (chapter 15), src/services/sharing/albums.py in its next commit; entry removed by that commit
_.ensure_share  # src/db/repos/album_shares.py: the share row of an album: first caller lane L-AL (chapter 15), src/services/sharing/albums.py in its next commit; entry removed by that commit
_.forget_contributions  # src/db/repos/album_shares.py: who added a photo that left the album: first caller lane L-AL (chapter 15), src/services/sharing/albums.py in its next commit; entry removed by that commit
_.grant_of_share  # src/db/repos/album_shares.py: one grant of a share: first caller lane L-AL (chapter 15), src/services/sharing/albums.py in its next commit; entry removed by that commit
_.grants_of_share  # src/db/repos/album_shares.py: the grants of a share: first caller lane L-AL (chapter 15), src/services/sharing/albums.py in its next commit; entry removed by that commit
_.holds_group_grant  # src/db/repos/album_shares.py: whether a person reaches a share through a group: first caller lane L-AL (chapter 15), src/services/sharing/albums.py in its next commit; entry removed by that commit
_.put_exit  # src/db/repos/album_shares.py: leaving an album share held through a group: first caller lane L-AL (chapter 15), src/services/sharing/albums.py in its next commit; entry removed by that commit
_.put_grant  # src/db/repos/album_shares.py: giving a person or a group a role: first caller lane L-AL (chapter 15), src/services/sharing/albums.py in its next commit; entry removed by that commit
_.removable_photos  # src/db/repos/album_shares.py: the photos a person may take out of an album: first caller lane L-AL (chapter 15), src/services/sharing/albums.py in its next commit; entry removed by that commit
_.set_grant_role  # src/db/repos/album_shares.py: changing a grant's role: first caller lane L-AL (chapter 15), src/services/sharing/albums.py in its next commit; entry removed by that commit
_.update_settings  # src/db/repos/album_shares.py: the settings of an album share: first caller lane L-AL (chapter 15), src/services/sharing/albums.py in its next commit; entry removed by that commit
