"""Reviewed false positives for ``check_vulture.py``.

vulture cannot see a name that a framework, a table of strings or a serialiser reaches.
Each name below is read as an attribute of ``_`` (vulture counts the read as a use) and
carries the reason on its line. Add a name only after checking that nothing in the scanned
trees calls it; dead code is deleted instead.
"""

from types import SimpleNamespace
from typing import Any


_: Any = SimpleNamespace()  # Any: mypy rejects reading a dunder such as __getattr__ off a namespace

# Framework hooks and protocols (called by name from outside this repo)
_.do_GET  # http.server.BaseHTTPRequestHandler dispatches do_<VERB> by name
_.do_POST  # http.server.BaseHTTPRequestHandler dispatches do_<VERB> by name
_.isatty  # file-like protocol: logging and tqdm probe stream.isatty()
_.model_post_init  # pydantic v2 hook, called by the model constructor
_.atexit  # weakref.finalize attribute, read by the weakref module
_.postprocess  # ultralytics Predictor method replaced on the instance; the framework calls it
_.intra_op_num_threads  # onnxruntime SessionOptions attribute, read by the runtime
_.catIds  # pycocotools COCOeval.params attribute, read by the evaluator
_.imgIds  # pycocotools COCOeval.params attribute, read by the evaluator (scripts/research/video/video_prep_coco.py scores the listed images only)
_.connect_unix_socket  # httpcore AsyncNetworkBackend protocol method, called by the connection pool
_.downgrade  # Alembic calls a revision module's downgrade() by name
_.down_revision  # Alembic reads the revision module attributes by name
_.branch_labels  # Alembic reads the revision module attributes by name
_.depends_on  # Alembic reads the revision module attributes by name
_.get_col_spec  # SQLAlchemy UserDefinedType hook, called by the DDL compiler
_.get_next  # onnxruntime CalibrationDataReader protocol, called by the quantizer

_.on_start  # Locust calls a user class's hook by name (scripts/bench/sqlaudit/load/locustfile.py)
_.pytest_addoption  # pytest calls a plugin's hook by name (scripts/bench/sqlaudit/capture_plugin.py)
_.pytest_configure  # pytest calls a plugin's hook by name (scripts/bench/sqlaudit/capture_plugin.py)
_.pytest_unconfigure  # pytest calls a plugin's hook by name (scripts/bench/sqlaudit/capture_plugin.py)
_.pytest_sessionfinish  # pytest calls a plugin's hook by name (scripts/bench/sqlaudit/capture_plugin.py)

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
_.QdrantAdapter  # scripts/bench/vectordb/run.py imports adapters by module and class name from a table
_.write_abs  # public writer API used by examples/bakeoff/*/converters.py, which are outside the scanned trees

# Wire and job-file fields (dataclass or pydantic fields written in code, serialised by asdict or model_dump under the same name)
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
_.cascade_tables  # src/services/erasure/catalogue.py; read by tests/storage/test_erasure_catalogue.py: the catalogue must match the cascade the schema defines (vulture scans without tests)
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
_.put_one  # src/routers/curation/research_configs.py; route handler (PUT /{kind}/{name}) registered by decorator inside the factory
_.delete_one  # src/routers/curation/research_configs.py; route handler (DELETE /{kind}/{name}) registered by decorator inside the factory
_.get_schema  # src/routers/curation/research_configs.py; route handler (GET /{kind}/schema) registered by decorator inside the factory
_.__getattr__  # src/clients/__init__.py; PEP 562 module attribute hook
_.__qualname__  # src/tasks/runtime/register.py; assigned so Celery names the task by it
_.trust_env  # src/services/library/calendar/caldav.py; a requests.Session attribute the session reads: the system's proxy variables are ignored for a CalDAV server
_.max_redirects  # src/services/library/calendar/caldav.py; a requests.Session attribute the session reads: caps the redirects it follows itself
_.registry_sha  # src/services/training/jobs.py; stored in training_runs.spec, read by name in docker/trainer/job_manifest.py

# Called by tests only, or generated: still without a production caller. Each stays for the reason on its line; delete it when that reason ends.
_.import_item  # src/domain/claim_builders_import.py: the import item claim; called only by tests/domain until the import writers (storage step 4) use it
_.profile_lanes  # scripts/codegen/frame_engine_lane_budget.py: the installer profile lane arithmetic the recorded lane_budget.json and tests/test_frame_engine_profile_sizes.py are held to; its generator was deleted with the Python engine (lane A1, chapter 1)
_.sized_megapixels  # scripts/codegen/frame_engine_lane_budget.py: the sizing arithmetic the recorded lane_budget.json is held to; its generator was deleted with the Python engine (lane A1, chapter 1)

_.exc_type  # src/utils/stage_timing.py: a parameter of the context-manager protocol (__exit__)
_._compile_explain  # src/db/queries/totals.py: the SQLAlchemy @compiles hook of the Explain construct; SQLAlchemy calls it by registration
_.items_restored  # serialised to the wire or the job file by asdict/model_dump
_.items_deleted  # serialised to the wire or the job file by asdict/model_dump
_.class_labels_removed  # serialised to the wire or the job file by asdict/model_dump
_.boxes_removed  # serialised to the wire or the job file by asdict/model_dump
_.boxes_kept_human_edited  # serialised to the wire or the job file by asdict/model_dump
_.holdout_flags_cleared  # serialised to the wire or the job file by asdict/model_dump

_.SESSION_REVOKED_LABELS  # src/domain/account_words.py: the served words of each session end reason; tests/domain/test_account_words.py checks that every reason has one (vulture scans without tests)
_.CLIP_SOURCE_WORDS  # src/domain/video_words.py: the words of each clip source; tests/schemas/test_library_video_analysis_wire.py checks that every `ClipSource` has one (vulture scans without tests)
_.MEDIA_KIND_WORDS  # src/domain/video_words.py: the words of each media kind; tests/schemas/test_library_video_analysis_wire.py checks that every `MediaKind` has one (vulture scans without tests)
_.is_trained  # src/services/curation/item_scores/uniqueness.py: set on a faiss index, which reads it so add() skips k-means

_.RenderStaleDetail  # src/schemas/curation/library_create.py: the documented wire model of the 410 `render_stale` answer (docs/design/curation_api_contract.md); no route declares it in `responses` yet, tests/schemas/test_library_create_wire.py pins it
_.named_modules  # src/domain/outbound.py: the registry's module list, read by tests/domain/test_outbound_registry.py (vulture scans without tests)
_.CLIENT_CALLS  # src/domain/outbound.py: the client calls the registry test looks for, read by tests/domain/test_outbound_registry.py
_.CLASS_SCOPES  # src/domain/access.py: the scope rule of each route class; read by tests/domain/test_access_catalogue.py (vulture scans without tests)
_.ROUTE_CLASSES  # src/domain/access.py: the closed list of route classes; read by tests/domain/test_access_catalogue.py and tests/auth/test_route_access.py (vulture scans without tests)
_.pytest_collection_finish  # scripts/codegen/check_tier_matrix.py: the pytest plugin hook of its --ids collection; pytest calls it by name (-p check_tier_matrix)
_.auth_flow  # src/services/curation/bulk_ingest/sender.py: httpx.Auth hook the HTTP client calls by name
_.WINDOW_MAX_FRAMES  # src/domain/video_analysis.py: the Python side of a limit the native video engine enforces (engine/video_engine/src/core/events.hpp names it); tests/schemas/test_library_video_analysis_wire.py pins both
_.CORRUPT_WINDOW_SHARE  # src/domain/video_analysis.py: the Python side of a limit the native video engine enforces; tests/schemas/test_library_video_analysis_wire.py pins it
_.FACE_CROPS_PER_FRAME  # src/domain/video_analysis.py: the Python side of a limit the native video engine enforces; tests/schemas/test_library_video_analysis_wire.py pins it
_.FACE_CROP_WIDTH_PX  # src/domain/video_analysis.py: the Python side of a limit the native video engine enforces; tests/schemas/test_library_video_analysis_wire.py pins it
_.trigger_tables  # src/db/phone_marks.py: the marked tables, read by the guard test tests/phone/test_marks_cover_view_tables.py (vulture scans without tests)
_.READ_TIME_ONLY  # src/db/phone_marks.py: the reasoned read-time tables, read by the guard test tests/phone/test_marks_cover_view_tables.py
_.text_det_max_side_limit  # scripts/research/copy_text_ocr/arms.py: PaddleX's OCR pipeline reads this attribute (set from the arm's long-side cap); kept while the harness exists
_.execution_mode  # scripts/native_parity/oracle_ort.py: onnxruntime SessionOptions field, read by the runtime (the frozen golden's session policy)
_.graph_optimization_level  # scripts/native_parity/oracle_ort.py: onnxruntime SessionOptions field, read by the runtime (ORT_DISABLE_ALL)
_.inter_op_num_threads  # scripts/native_parity/oracle_ort.py: onnxruntime SessionOptions field, read by the runtime
_.allow_tf32  # scripts/native_parity/oracle_torch.py: torch backend switches read by torch (TF32 off for the FP32 oracle)
_.enable_profiling  # export/trt/streaming_reference.py: onnxruntime SessionOptions field, read by the runtime (the probe run that sizes each node output)
_.profile_file_prefix  # export/trt/streaming_reference.py: onnxruntime SessionOptions field, read by the runtime (where the probe's profile is written)
_.log_severity_level  # export/trt/streaming_reference.py: onnxruntime SessionOptions field, read by the runtime (quiet reference sessions)
_.nearest_tracks  # src/db/repos/video_track_vectors.py: the nearest-track read plan 15's following logic calls; tests/library/test_video_track_vectors.py and tests/db/test_video_track_vector_plans.py run it (vulture scans without tests)
_.read_vector  # src/db/repos/video_track_vectors.py: the one-track vector read plan 15 calls (track to track, a box to a track); tests/library/test_video_window_store_db.py runs it

# Plan 15 cores whose first callers are later lanes of the same plan (delete each line when its caller lands)

_.residency_for  # src/config/footprint.py: the Python twin of residency_lines in scripts/lib/footprint.sh, which the installer calls; tests/installer/test_footprint_choice.py keeps the two equal (vulture scans without tests)

# Names the second pass of check_vulture reports (nothing in src, scripts, export or docker reads them). Each stays for the reason on its line. A name is `_.name` for any module, `_.module.name` for the one defined in module.py.
_.FAMILY  # export/trt/sources/*.py; export/trt/build_engines.py builds SOURCES from each family module (m.FAMILY) and reads calibration_input, output_rows and AUTOCAST_EXCLUDE_WHY off the module of the family
_.calibration_input  # export/trt/sources/*.py; read off the family module by export/trt/build_engines.py (source.calibration_input)
_.output_rows  # export/trt/sources/*.py; read off the family module by export/trt/build_engines.py (SOURCES[family].output_rows)
_.AUTOCAST_EXCLUDE_WHY  # export/trt/sources/pe.py; read off the family module by export/trt/build_engines.py (source.AUTOCAST_EXCLUDE_WHY)
_.oidc_provider.clear_cache  # src/services/accounts/oidc_provider.py; resets module state only the module can reach; called by tests/auth/test_oidc.py (test reset hook)
_.eval_datasets.clear_cache  # src/services/curation/eval_datasets.py; resets module state; called by tests/curation/bakeoff_router/conftest.py (test reset hook)
_.resolve.clear_cache  # src/services/embedding_spaces/resolve.py; resets the space registry cache; called by tests/_embedding_registry_fake.py and others (test reset hook)
_.global_store.reset_global_config_store  # src/services/config_store/global_store.py; drops the process-wide store; called by tests/conftest.py and the store tests (test reset hook)
_.store.reset_config_stores  # src/services/config_store/store.py; drops the per-project stores; called by tests/conftest.py and the store tests (test reset hook)
_.vlm_factory.reset_labeler_cache  # src/services/labeling/vlm_factory.py; resets the labeler cache; called by tests/curation/test_vlm_factory.py (test reset hook)
_.vlm_url_policy.reset_policy_caches  # src/services/labeling/vlm_url_policy.py; resets the DNS-pin and policy caches; called by tests/conftest.py and the fetch tests (test reset hook)
_.class_names.clear_class_name_cache  # src/utils/class_names.py; resets the cache; called by tests/test_class_names.py (test reset hook)
_.verify_policy.reset_cache  # scripts/curation/worker/verify_policy.py; resets the cache; called by tests/curation/test_region_run_verify.py (test reset hook)
_.assign.forget_prototypes  # src/services/clustering/assign.py; resets the prototype cache; called by tests/clustering/test_incremental_placement.py (test reset hook)
_.engine.dispose_inherited_engines  # src/db/engine.py; src/tasks/runtime/gpu_app.py reads it off sys.modules['src.db.engine'] (no import, so a parent that never opened a database loads nothing)
_.region_rejection.REJECTION_REASON_KINDS  # src/config/region_rejection.py; the closed list tests/curation/test_region_vocabulary.py compares with the vocabulary (contract table)
_.access.SESSION_STATES  # src/domain/access.py; tests/domain/test_account_words.py checks that every state has a served word (contract table)
_.assist_loop_metrics.loop_metrics  # src/domain/assist_loop_metrics.py; plan 23 wires it into the loop screen; tests/domain/test_assist_loop_events.py pins it
_.memory_titles.VARIANTS  # src/domain/memory_titles.py; tests/domain/test_memory_titles.py checks the variant count of every title (contract table)
_.phone_words.REFUSAL_CODES  # src/domain/phone_words.py; tests/schemas/test_phone_wire.py checks it against the wire refusals (contract table)
_.processing_choice.PRESETS  # src/domain/processing_choice.py; tests/test_processing_choice.py walks every preset (contract table)
_.processing_choice.effects  # src/domain/processing_choice.py; tests/test_processing_choice.py checks what a choice switches on; the routes use the same table through resolve_choice
_.processing_choice.needed_by  # src/domain/processing_choice.py; tests/test_processing_choice.py checks the stage dependencies
_.processing_choice.preset_named  # src/domain/processing_choice.py; tests/test_processing_choice.py and test_processing_expressions.py map a stage set back to its preset
_.processing_choice.preset_stages  # src/domain/processing_choice.py; tests/test_processing_choice.py and test_processing_expressions.py list the stages of a preset
_.video_burn.BURN_FALLBACKS  # src/domain/video_burn.py; tests/domain/test_video_burn_plan.py walks every fallback in order (contract table)
_.webvtt.REFUSALS  # src/domain/webvtt.py; tests/domain/test_webvtt.py checks every refusal has a served sentence (contract table)
_.registry.known_fields  # src/db/queries/item_filter/registry.py; tests/storage/test_item_filter_sql.py checks the registry against ItemFilter (registry guard)
_.library_filter.known_fields  # src/db/queries/library_filter/__init__.py; tests/domain/test_library_filter_registry.py and the filter tests check every field is registered (registry guard)
_.make_twins.has_icc  # scripts/research/colour_heic/make_twins.py; research harness, kept whole (owner decision); tests/research_scripts/test_colour_heic.py pins it
_.methods.ahc_cuts  # scripts/research/fine_grained/methods.py; research harness, kept whole (owner decision); tests/research/test_fine_grained_metrics.py pins it
_.score.recall_at  # scripts/research/multilingual/score.py; research harness, kept whole (owner decision); tests/research_scripts/test_multilingual.py pins it
_.lifecycle.create_project  # src/services/projects/lifecycle.py; the project factory 14 test files build projects through; moving it into tests/ is a follow-up
_.records.list_holdout_freezes  # src/db/repos/records.py; the history read tests/records, tests/projects/combine and the query-plan test use to check what a freeze wrote; no screen lists the history yet
_.registry.registered_backends  # scripts/curation/bakeoff/backends/registry.py; tests/examples/test_bakeoff_license_plate_example.py and tests/curation/bakeoff_harness/test_domain_neutral_core_guard.py check which plugins loaded
_.OP_SOURCE_IMAGE_DECODE_COUNT  # src/services/curation/metrics.py; monitoring/dashboards/ingest-pipeline.json charts it; nothing increments it, so remove it together with the panels
_.OP_SOURCE_IMAGE_PREFETCH_HITS  # src/services/curation/metrics.py; monitoring/dashboards/ingest-pipeline.json charts it; nothing increments it, so remove it together with the panels
_.OP_SOURCE_IMAGE_PREFETCH_MISSES  # src/services/curation/metrics.py; monitoring/dashboards/ingest-pipeline.json charts it; nothing increments it, so remove it together with the panels
_.OP_VLM_CALL_COMBINED_COUNT  # src/services/curation/metrics.py; monitoring/dashboards/api-curation.json charts it; nothing increments it, so remove it together with the panels
_.OP_VLM_CALL_SEPARATE_COUNT  # src/services/curation/metrics.py; monitoring/dashboards/api-curation.json charts it; nothing increments it, so remove it together with the panels
_.OP_VLM_COMBINED_PARSE_FAILURE  # src/services/curation/metrics.py; monitoring/dashboards/api-curation.json charts it; nothing increments it, so remove it together with the panels
_.OP_WORKER_SKIP_HUMAN_WON  # src/services/curation/metrics.py; tests/curation/test_metrics.py increments it; nothing in the workers does
_.user_groups.groups_of_stmt  # src/db/repos/user_groups.py; the groups-of-a-person subquery the members policy runs; tests/db/test_sharing_plans.py pins the index it reads
_.frame_engine_branch_status.encode_branch_status  # src/domain/frame_engine_branch_status.py; the encoder of the branch-status text the engine sends; the engine fakes (tests/curation/engine_fakes.py) and the wire and native contract tests build the text with it
