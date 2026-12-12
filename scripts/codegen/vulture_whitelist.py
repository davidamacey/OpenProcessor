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
_.__getattr__  # type: ignore[attr-defined]  # src/clients/__init__.py; PEP 562 module attribute hook
_.ServerReady  # tests/clients/_engine_server.py; called by gRPC by the KServe method name
_.ModelReady  # tests/clients/_engine_server.py; called by gRPC by the KServe method name
_.RepositoryModelLoad  # tests/clients/_engine_server.py; called by gRPC by the KServe method name
_.ModelInfer  # tests/clients/_engine_server.py; called by gRPC by the KServe method name
_.__qualname__  # src/tasks/runtime/register.py; assigned so Celery names the task by it
_.trust_env  # src/services/library/calendar/caldav.py; a requests.Session attribute the session reads: the system's proxy variables are ignored for a CalDAV server
_.max_redirects  # src/services/library/calendar/caldav.py; a requests.Session attribute the session reads: caps the redirects it follows itself
_.registry_sha  # src/services/training/jobs.py; stored in training_runs.spec, read by name in docker/trainer/job_manifest.py

# Called by tests only, or generated: still without a production caller. Each stays for the reason on its line; delete it when that reason ends.
_.moved_placement  # src/domain/fold.py: the cluster a moved item counts under (M21); called only by tests/domain/test_fold_properties.py until the cluster-move reader lands
_.without_replays  # src/domain/claims.py: drops the drafts a stored log already holds (replay safety); called only by tests/domain until a writer uses it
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

_.skip_unless_seeded  # scripts/dev/gate_pytest.py: loaded by path by the live conftests (tests/live/_gate.py, frontend/e2e/live/conftest.py); a gate helper, not imported
_.skip_or_fail  # scripts/dev/gate_pytest.py: same, the tier-wide precondition of frontend/e2e/live/conftest.py
_.is_trained  # src/services/curation/item_scores/uniqueness.py: set on a faiss index, which reads it so add() skips k-means

_.RenderStaleDetail  # src/schemas/curation/library_create.py: the documented wire model of the 410 `render_stale` answer (docs/design/curation_api_contract.md); no route declares it in `responses` yet, tests/schemas/test_library_create_wire.py pins it
_.named_modules  # src/domain/outbound.py: the registry's module list, read by tests/domain/test_outbound_registry.py (vulture scans without tests)
_.CLIENT_CALLS  # src/domain/outbound.py: the client calls the registry test looks for, read by tests/domain/test_outbound_registry.py
_.AskRequest  # src/schemas/curation/library_understand.py: the wire model the search page's `ask` call sends (frontend/src/lib/api_libraryPlaces.ts); the route `POST {L}/search/ask` is not built
_.AskAnswer  # src/schemas/curation/library_understand.py: the wire model the search page's `askAnswer` call reads (frontend/src/lib/api_libraryPlaces.ts); the route `GET {L}/search/ask/{job_id}` is not built
_.CLASS_SCOPES  # src/domain/access.py: the scope rule of each route class; read by tests/domain/test_access_catalogue.py (vulture scans without tests)
_.ROUTE_CLASSES  # src/domain/access.py: the closed list of route classes; read by tests/domain/test_access_catalogue.py and tests/auth/test_route_access.py (vulture scans without tests)
_.SESSION_REVOKED_LABELS  # src/domain/account_words.py: the served words of each session end reason; tests/domain/test_account_words.py checks that every reason has one (vulture scans without tests)
_.auth_flow  # src/services/curation/bulk_ingest/sender.py: httpx.Auth hook the HTTP client calls by name
_.CLIP_SOURCE_WORDS  # src/domain/video_words.py: the words of each clip source; tests/schemas/test_library_video_analysis_wire.py checks that every `ClipSource` has one (vulture scans without tests)
_.MEDIA_KIND_WORDS  # src/domain/video_words.py: the words of each media kind; tests/schemas/test_library_video_analysis_wire.py checks that every `MediaKind` has one (vulture scans without tests)
_.WINDOW_MAX_FRAMES  # src/domain/video_analysis.py: the Python side of a limit the native video engine enforces (engine/video_engine/src/core/events.hpp names it); tests/schemas/test_library_video_analysis_wire.py pins both
_.CORRUPT_WINDOW_SHARE  # src/domain/video_analysis.py: the Python side of a limit the native video engine enforces; tests/schemas/test_library_video_analysis_wire.py pins it
_.FACE_CROPS_PER_FRAME  # src/domain/video_analysis.py: the Python side of a limit the native video engine enforces; tests/schemas/test_library_video_analysis_wire.py pins it
_.FACE_CROP_WIDTH_PX  # src/domain/video_analysis.py: the Python side of a limit the native video engine enforces; tests/schemas/test_library_video_analysis_wire.py pins it
_.trigger_tables  # src/db/phone_marks.py: the marked tables, read by the guard test tests/phone/test_marks_cover_view_tables.py (vulture scans without tests)
_.READ_TIME_ONLY  # src/db/phone_marks.py: the reasoned read-time tables, read by the guard test tests/phone/test_marks_cover_view_tables.py
_.end_all  # src/services/sharing/link_sessions.py: ends every session of a link; the revoke and password-change paths of the sharing service do not call it yet, tests/sharing/test_guard.py does
_.text_det_max_side_limit  # scripts/research/copy_text_ocr/arms.py: PaddleX's OCR pipeline reads this attribute (set from the arm's long-side cap); kept while the harness exists
_.write_model  # export/weights/common.py: the converter framework's writer, called by the per-model converters of the native-model phases; tests/export/test_weights_converter.py runs it (vulture scans without tests)
_.verify_model  # export/weights/common.py: the converter framework's verifier, called by the per-model converters of the native-model phases; tests/export/test_weights_converter.py runs it
_.fold_batch_norm  # export/weights/common.py: the shared batch-norm fold of the per-model converters; tests/export/test_weights_converter.py runs it
_.compare_modules  # export/weights/reference.py: the per-module numeric check of the per-model converters; tests/export/test_weights_converter.py runs it
_.compare_final_outputs  # export/weights/reference.py: the final-output check of the per-model converters; tests/export/test_weights_converter.py runs it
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
_.lookalike_key  # src/domain/region_text.py: the look-alike search key, called by the search side of lane PV5 (docs/design/v080_rust/15_plates_vehicles_privacy_plan.md); tests/domain/test_lookalike_key.py runs it
_.text_served  # src/domain/privacy_display.py: the text gate of the shares and the viewer, called by lanes PV2 and PV7; tests/domain/test_privacy_display.py runs it
_.share_file_action  # src/domain/privacy_display.py: the stricter action of a file sent through a share, called by lane PV8; tests/domain/test_privacy_display.py runs it
_.delete_memberless_alerts  # src/db/repos/following_alerts.py: called by the privacy closure (lane PV1), the following sweep (lane PV6) and the erasure runner; tests/storage/test_following_alerts_repo_offline.py runs it

# The phone_uploads repository (docs/design/phone_async_ingest_plan.md section 5.2): functions whose first callers are later commits of
# lane v8-phone-async-store or lane v8-phone-async-hooks (delete each line when its caller lands); tests/phone/test_phone_uploads_repo_offline.py runs each
_.claim_due  # src/db/repos/phone_uploads.py: called by the drain (lane L1 commit 5)
_.defer  # src/db/repos/phone_uploads.py: called by the drain close (L1 commit 5)
_.fail_members_of  # src/db/repos/phone_uploads.py: called by the drain close (L1 commit 5)
_.finish_stored  # src/db/repos/phone_uploads.py: called by the drain close (L1 commit 5)
_.has_due  # src/db/repos/phone_uploads.py: called by the drain slice check (L1 commit 5)
_.has_open  # src/db/repos/phone_uploads.py: called by the tick (L1 commit 6)
_.release_members  # src/db/repos/phone_uploads.py: called by the drain close (L1 commit 5)
_.reset_dead_claims  # src/db/repos/phone_uploads.py: called by the drain start (L1 commit 5)
_.delete_failed_orphans  # src/db/repos/phone_uploads.py: called by the tick (L1 commit 6)
_.delete_failed_of_device  # src/db/repos/phone_uploads.py: called by devices.forget_device (lane v8-phone-async-hooks)
_.device_summaries  # src/db/repos/phone_uploads.py: called by devices.list_devices and report_device (lane v8-phone-async-hooks)
_.live_original_ids  # src/db/repos/phone_uploads.py: called by backup.check (lane v8-phone-async-hooks)
_.lock_original  # src/db/repos/phone_uploads.py: called by the accept step of pre-finish (lane v8-phone-async-hooks)
_.requeue_failed  # src/db/repos/phone_uploads.py: called by the accept step of pre-finish (lane v8-phone-async-hooks)
_.ingest_kept_files  # src/services/curation/uploaded_ingest.py: called by the phone upload job (lane v8-phone-async-store, commit 5); tests/curation/test_ingest_kept_files.py runs it
