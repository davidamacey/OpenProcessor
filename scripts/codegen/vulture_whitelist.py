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
_.write_abs  # public writer API used by examples/bakeoff/*/converters.py, which are outside the scanned trees

# Wire and job-file fields (dataclass or pydantic fields written in code, serialised by asdict or model_dump under the same name)
_.error_detail  # serialised to the wire or the job file by asdict/model_dump
_.skipped_known  # serialised to the wire or the job file by asdict/model_dump
_.walked  # serialised to the wire or the job file by asdict/model_dump
_.holdout_frozen  # serialised to the wire or the job file by asdict/model_dump
_.items_created  # serialised to the wire or the job file by asdict/model_dump
_.items_noop  # serialised to the wire or the job file by asdict/model_dump
_.items_reconciled_removed  # serialised to the wire or the job file by asdict/model_dump
_.items_updated  # serialised to the wire or the job file by asdict/model_dump
_.label_conflicts_locked  # serialised to the wire or the job file by asdict/model_dump
_.labels_written  # serialised to the wire or the job file by asdict/model_dump
_.parents_detected  # serialised to the wire or the job file by asdict/model_dump
_.proposals_created  # serialised to the wire or the job file by asdict/model_dump
_.proposals_merged  # serialised to the wire or the job file by asdict/model_dump
_.images_kept  # serialised to the wire or the job file by asdict/model_dump
_.items_kept_human_edited  # serialised to the wire or the job file by asdict/model_dump
_.items_reinstated  # serialised to the wire or the job file by asdict/model_dump
_.computed_groups  # serialised to the wire or the job file by asdict/model_dump
_.pinned_groups  # serialised to the wire or the job file by asdict/model_dump
_.pinned_overridden_by_holdout  # serialised to the wire or the job file by asdict/model_dump
_.pinned_split_conflicts  # serialised to the wire or the job file by asdict/model_dump
_.detector_class_id  # serialised to the wire or the job file by asdict/model_dump
_.updated_count  # serialised to the wire or the job file by asdict/model_dump
_.registry_snapshot_path  # serialised to the wire or the job file by asdict/model_dump
_.ocr_error  # serialised to the wire or the job file by asdict/model_dump

# Test seams and oracles: production code whose only caller is the named test. Each has a
# non-test reason to exist (state reset, a contract table the plan requires), so it stays.
_._reset_registry_for_tests  # src/services/detection/profile_registry.py; called by tests/conftest.py and the profile-registry tests to clear the registry
_.set_project_registry  # src/services/projects/registry.py; called by tests/conftest.py and the project tests to install the registry they need
_.reset_reachability_cache  # src/services/resource_links.py; called by tests/curation/test_resource_links.py to clear the cache
_.wait_for_inflight_refresh  # src/services/resource_links.py; awaited by tests/curation/test_resource_links.py for the background refresh
_.cross_project_access_count  # src/services/projects/guard_errors.py; asserted on by tests/projects/test_worker_leak.py and test_opensearch_guard.py
_.CHOICE_SOURCES  # src/routers/curation/config_vocabulary.py; read by tests/curation/test_config_vocabulary.py (contract check against the vocabulary)
_.ALL_STEPS  # src/services/curation/next_steps.py; enumerated by tests/curation/test_next_steps_paths.py so a new builder must be covered
_.QUEUE_PROFILE  # src/config/queue.py (plan 03a 1B-2); read by tests/config/test_queue_settings.py and test_job_kind_fields.py (consumers-from-compose check)
_.TABLE_USE  # src/db/table_use.py (plan 02d section 0.1); read by tests/db/test_research_schema_matches_plan.py (a new table must state its writer and reader)

# Planned callers that do not exist yet; each names the plan that owns the caller.
_.PlanReport  # src/schemas/processing_plan.py; response model of the plan-aware routes, docs/design/processing_plans_plan.md phase P2
_.ProcessingPlan  # src/schemas/processing_plan.py; request model of the plan-aware routes, docs/design/processing_plans_plan.md phase P2
_.to_request  # ProcessingPlan.to_request; the route that parses the plan, docs/design/processing_plans_plan.md phase P2
_.replace_groups  # src/db/repos/region_text.py; the consensus job of docs/design/v070_rebuild/06e_w5e_plate_text.md lane w5e/region-text-jobs; only tests/db/test_region_text_repo.py calls it today
_.groups_for_boxes  # src/db/repos/region_text.py; the region-text wire and review lanes of 06e_w5e_plate_text.md; only tests/db/test_region_text_repo.py calls it today
_.get_or_create_analyser  # src/db/repos/analysers.py; wired by storage steps 2 to 4; entry removed by that lane
_.record_ledger  # src/db/repos/analysers.py; wired by storage steps 2 to 4; entry removed by that lane
_.photos_needing  # src/db/repos/analysers.py; wired by storage steps 2 to 4; entry removed by that lane
_.live_claims_of_operation  # src/db/repos/claims.py; wired by storage steps 2 to 4; entry removed by that lane
_.insert_items  # src/db/repos/items.py; wired by storage steps 2 to 4; entry removed by that lane
_.item_keys_by_crop_id  # src/db/repos/items.py; wired by storage steps 2 to 4; entry removed by that lane
_.cascade_tables  # src/services/erasure/catalogue.py; wired by storage steps 2 to 4; entry removed by that lane
_.vector_delete_statement  # src/services/erasure/catalogue.py; wired by storage steps 2 to 4; entry removed by that lane
_.NOT_ERASED  # src/services/erasure/catalogue.py; wired by storage steps 2 to 4; entry removed by that lane
_.DOCUMENT_REFERENCES  # src/services/erasure/catalogue.py; wired by storage steps 2 to 4; entry removed by that lane
_.RANK_NEUTRAL_TABLES  # src/db/repos/results.py; read by tests/storage/test_apply_offline.py: with RANK_CHANGING_TABLES it must cover every result table, so a new table cannot go unclassified

# Registered or read by a framework through a name, a decorator or a protocol
_._on_worker_init  # src/tasks/app.py; connected to Celery's worker_init signal by decorator
_._on_beat_init  # src/tasks/app.py; connected to Celery's beat_init signal by decorator
_._on_worker_process_shutdown  # src/tasks/app.py; connected to Celery's worker_process_shutdown signal by decorator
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
_.registry_sha  # src/services/training/jobs.py; stored in training_runs.spec, read by name in docker/trainer/job_manifest.py
_.tb  # src/utils/stage_timing.py; the __exit__ signature of the context manager protocol

# Storage redesign, step 1 (plan 15 section 10): pure domain code whose only callers are its tests
# until the lanes that wire it land
_.fold_item  # the fold and its readers: wired by storage steps 2 to 4; entry removed by that lane
_.moved_placement  # the fold and its readers: wired by storage steps 2 to 4; entry removed by that lane
_.rank_items  # the fold and its readers: wired by storage steps 2 to 4; entry removed by that lane
_.freeze_machine_class  # the fold and its readers: wired by storage steps 2 to 4; entry removed by that lane
_.present_opinions  # the fold and its readers: the class_cleared payload the clear route writes; wired by storage steps 2 to 4; entry removed by that lane
_.match_items  # claim matching: wired by storage steps 2 to 4; entry removed by that lane
_.parse_payload  # claim payload and replay helpers: wired by storage steps 2 to 4; entry removed by that lane
_.payload_json  # claim payload and replay helpers: wired by storage steps 2 to 4; entry removed by that lane
_.without_replays  # claim payload and replay helpers: wired by storage steps 2 to 4; entry removed by that lane
_.accept_machine  # human write path builders: wired by storage steps 2 to 4; entry removed by that lane
_.accept_machine_eligible  # human write path builders: wired by storage steps 2 to 4; entry removed by that lane
_.duplicate_verdict  # human write path builders: wired by storage steps 2 to 4; entry removed by that lane
_.move_to_cluster  # human write path builders: wired by storage steps 2 to 4; entry removed by that lane
_.probe_dismiss  # human write path builders: wired by storage steps 2 to 4; entry removed by that lane
_.unlabel  # human write path builders: wired by storage steps 2 to 4; entry removed by that lane
_.vlm_dismiss  # human write path builders: wired by storage steps 2 to 4; entry removed by that lane
_.carry_item_claims  # src/domain/claim_builders_combine.py, a source item's claims for the target: first caller lane S7a-3b (chapter 2); entry removed by that lane
_.carry_class_onto  # src/domain/claim_builders_combine.py, a source class claim onto a merged item: first caller lane S7a-3b (chapter 2); entry removed by that lane
_.combine_merge_record  # src/domain/claim_builders_combine.py, the record of a merge: first caller lane S7a-3b (chapter 2); entry removed by that lane
_.combine_holdout_freeze  # src/domain/claim_builders_combine.py, a freeze the combine writes itself: first caller lane S7a-3b (chapter 2); entry removed by that lane
_.combine_region_box  # src/domain/claim_builders_combine.py, a box claim of the combine: first caller lane S7a-3b (chapter 2); entry removed by that lane
_.combine_standalone_item  # src/domain/claim_builders_combine.py, a standalone item of the combine: first caller lane S7a-3b (chapter 2); entry removed by that lane
_.import_box  # import and combine claim builders: wired by storage steps 2 to 4; entry removed by that lane
_.import_item  # import and combine claim builders: wired by storage steps 2 to 4; entry removed by that lane
_.DEFAULT_PRECEDENCE  # the machine class precedence order: wired by storage steps 2 to 4; entry removed by that lane
_.profile_lanes  # scripts/codegen/frame_engine_lane_budget.py: the installer profile lane arithmetic the recorded lane_budget.json and tests/test_frame_engine_profile_sizes.py are held to; its generator was deleted with the Python engine (lane A1, chapter 1)
_.sized_megapixels  # scripts/codegen/frame_engine_lane_budget.py: the sizing arithmetic the recorded lane_budget.json is held to; its generator was deleted with the Python engine (lane A1, chapter 1)

# Lane S1b-ii (chapter 2)
_.members_of  # src/db/repos/region_text.py: the vote-table reader; chapter 5 lane B0a deletes it with the vote tables, no caller until then
_.FILES  # src/services/erasure/catalogue.py: the files an erased photo leaves; first caller lane ER-a (chapter 4); entry removed by that lane
_.exc_type  # src/utils/stage_timing.py: a parameter of the context-manager protocol (__exit__)
_.wait_for_writers  # the wait for in-flight writers of 15b section 6.7 (src/db/repos/sum_compact.py): first caller lane S6a (chapter 2); entry removed by that lane
_.scroll_ids  # src/clients/opensearch/scroll.py: no caller since the class merge job left it; deleted with the module in phase 3 (INTERFACE section 8), its test is tests/test_scroll_cleanup.py
_._compile_explain  # src/db/queries/totals.py: the SQLAlchemy @compiles hook of the Explain construct; SQLAlchemy calls it by registration
_.fold_context  # the fold's context built from the project's active profile: first caller lane S1c step 2 / S1a-ii (chapter 2); entry removed by that lane
_.renditions_analyser  # src/db/repos/analysers.py, the analyser of a photo_derivatives row: first caller lane S1a-ii step 3 (chapter 2); entry removed by that step
_.insert_vectors  # src/db/repos/vectors.py, the vectors of a commit group: first caller lane S1a-ii step 3 (chapter 2); entry removed by that step
_.record_gaps  # src/db/repos/vectors.py, why a subject has no vector: first caller lane S1a-ii step 3 (chapter 2); entry removed by that step
_.lock_original_hashes  # src/db/repos/photos.py, the lock on a stored original's hash: first caller lane S1a-ii step 3 commit_group (chapter 2), ER-a and L-M1b (chapter 4); entry removed by that step
_.stream_frame_vectors  # src/db/repos/vector_stream.py, the whole frame space of a project in key order: first caller lane L-C7b (chapter 5); entry removed by that lane
_.disagreement_reason  # review_reasons.py, why an item sits in the disagreements queue: first caller lane S8b (chapter 2); entry removed by that lane
_.mismatch_reason  # review_reasons.py, the reason of a VLM-unmatched item: first caller lane S8b (chapter 2); entry removed by that lane
_.combined_origins  # src/db/repos/photo_provenance.py, the combine copy's duplicate check by source: first caller lane S7a-3b (chapter 2); entry removed by that lane
_.frozen_crop_ids  # src/db/repos/combine_reads.py, the crop ids a combine's operations froze (R10): first caller lane S7a-3c (chapter 2); entry removed by that lane
_.target_revisions  # src/db/repos/combine_reads.py, the target's own revisions after a page's fold (R11): first caller lane S7a-3b (chapter 2); entry removed by that lane
_.source_pin  # src/db/repos/combine_reads.py, what preview_sha pins of a source (P3): first caller lane S7a-3c (chapter 2); entry removed by that lane
_.read_page  # src/services/projects/combine/source.py, one keyset page of a source: first caller lane S7a-3c (chapter 2); entry removed by that lane
_.read_vector_rows_by_keys  # src/db/repos/vector_stream.py, vectors with their input_rev: first caller lane S7a-3b (chapter 2); entry removed by that lane
_.items_restored  # serialised to the wire or the job file by asdict/model_dump
_.items_deleted  # serialised to the wire or the job file by asdict/model_dump
_.class_labels_removed  # serialised to the wire or the job file by asdict/model_dump
_.boxes_removed  # serialised to the wire or the job file by asdict/model_dump
_.boxes_kept_human_edited  # serialised to the wire or the job file by asdict/model_dump
_.holdout_flags_cleared  # serialised to the wire or the job file by asdict/model_dump

# Lane S6c (chapter 2)
_.same_text_key  # region_text_search.py, the text of the box a same_text_as names: its consumer is `same_text_as` in S4a's boxes filter (chapter 5 lane PT1, plan 15b row `same_text_as`, X33); its db tests prove the project scope; entry removed when that consumer calls it
_.new_export_id  # src/db/repos/dataset_exports.py, an export's id before its row exists: first caller lane S7b-ii (chapter 2); entry removed by that lane
_.insert_export  # src/db/repos/dataset_exports.py, the export row and its photo list: first caller lane S7b-ii (chapter 2); entry removed by that lane

# Lane S8c (chapter 2)
# Lane S9d-a (chapter 2)
_.bind_index_inventory_read  # src/services/projects/guard_policy.py, the one `_cat/indices` exemption: its only caller was the storage gauges S9d-a removed; it and its guard tests go with the search guard in S9a / S9d-b (chapter 2)
# Lane S8a-i (chapter 2)
_.AnnotationsRequest  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A1 (chapter 4); entry removed by that lane
_.LibraryOpResponse  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A1 (chapter 4); entry removed by that lane
_.TrashRequest  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A1 (chapter 4); entry removed by that lane
_.TrashEmptyRequest  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A1 (chapter 4); entry removed by that lane
_.TrashEmptyResponse  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A1 (chapter 4); entry removed by that lane
_.TrashEmptyJobResult  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A1 (chapter 4); entry removed by that lane
_.TrashPage  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A1 (chapter 4); entry removed by that lane
_.ByContentResponse  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A2 (chapter 4); entry removed by that lane
_.LibrarySummary  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A3 (chapter 4); entry removed by that lane
_.TimelineBuckets  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A3 (chapter 4); entry removed by that lane
_.TimelineBucketsQuery  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A3 (chapter 4); entry removed by that lane
_.TimelineLocate  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A3 (chapter 4); entry removed by that lane
_.TimelineLocateQuery  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A3 (chapter 4); entry removed by that lane
_.TimelinePhotos  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A3 (chapter 4); entry removed by that lane
_.TimelinePhotosQuery  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A3 (chapter 4); entry removed by that lane
_.NeighboursQuery  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A3 (chapter 4); entry removed by that lane
_.PhotoNeighbours  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A3 (chapter 4); entry removed by that lane
_.Facets  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A3 (chapter 4); entry removed by that lane
_.FacetsQuery  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A3 (chapter 4); entry removed by that lane
_.RuleInvalidDetail  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A3 (chapter 4); entry removed by that lane
_.RulePreview  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A3 (chapter 4); entry removed by that lane
_.RulePreviewRequest  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A3 (chapter 4); entry removed by that lane
_.RuleSchema  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A3 (chapter 4); entry removed by that lane
_.SmartAlbumWrite  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A3 (chapter 4); entry removed by that lane
_.SmartAlbums  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A3 (chapter 4); entry removed by that lane
_.Albums  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A5 (chapter 4); entry removed by that lane
_.AlbumCreate  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A5 (chapter 4); entry removed by that lane
_.AlbumPatch  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A5 (chapter 4); entry removed by that lane
_.AlbumReorderRequest  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A5 (chapter 4); entry removed by that lane
_.Places  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A6 (chapter 4); entry removed by that lane
_.PlacesQuery  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A6 (chapter 4); entry removed by that lane
_.LibrarySearch  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A6 (chapter 4); entry removed by that lane
_.SearchQuery  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A6 (chapter 4); entry removed by that lane
_.SearchSuggest  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A6 (chapter 4); entry removed by that lane
_.SuggestQuery  # src/schemas/curation/library_organise.py wire model of a route: first caller lane L-A6 (chapter 4); entry removed by that lane
_.CaptureTimeRequest  # src/schemas/curation/library_metadata.py wire model of a route: first caller lane L-M2 (chapter 4); entry removed by that lane
_.GeotagRequest  # src/schemas/curation/library_metadata.py wire model of a route: first caller lane L-M2 (chapter 4); entry removed by that lane
_.KeywordCreate  # src/schemas/curation/library_metadata.py wire model of a route: first caller lane L-M2 (chapter 4); entry removed by that lane
_.KeywordPatch  # src/schemas/curation/library_metadata.py wire model of a route: first caller lane L-M2 (chapter 4); entry removed by that lane
_.KeywordTree  # src/schemas/curation/library_metadata.py wire model of a route: first caller lane L-M2 (chapter 4); entry removed by that lane
_.KeywordsRequest  # src/schemas/curation/library_metadata.py wire model of a route: first caller lane L-M2 (chapter 4); entry removed by that lane
_.LocationRequest  # src/schemas/curation/library_metadata.py wire model of a route: first caller lane L-M2 (chapter 4); entry removed by that lane
_.TextRequest  # src/schemas/curation/library_metadata.py wire model of a route: first caller lane L-M2 (chapter 4); entry removed by that lane
_.LibraryOperations  # src/schemas/curation/library_metadata.py wire model of a route: first caller lane L-M2 (chapter 4); entry removed by that lane
_.MetadataErrorDetail  # src/schemas/curation/library_metadata.py wire model of a route: first caller lane L-M2 (chapter 4); entry removed by that lane
_.MetadataOpResponse  # src/schemas/curation/library_metadata.py wire model of a route: first caller lane L-M2 (chapter 4); entry removed by that lane
_.MetadataReport  # src/schemas/curation/library_metadata.py wire model of a route: first caller lane L-M2 (chapter 4); entry removed by that lane
_.MediaMetadata  # src/schemas/curation/library_metadata.py wire model of a route: first caller lane L-M2 (chapter 4); entry removed by that lane
_.Tracks  # src/schemas/curation/library_metadata.py wire model of a route: first caller lane L-M1b (chapter 4); entry removed by that lane
_.TracksQuery  # src/schemas/curation/library_metadata.py wire model of a route: first caller lane L-M1b (chapter 4); entry removed by that lane
_.TrackQuery  # src/schemas/curation/library_metadata.py wire model of a route: first caller lane L-M1b (chapter 4); entry removed by that lane
_.Track  # src/schemas/curation/library_metadata.py wire model of a route: first caller lane L-M1b (chapter 4); entry removed by that lane
_.Videos  # src/schemas/curation/library_metadata.py wire model of a route: first caller lane L-M1b (chapter 4); entry removed by that lane
_.SidecarExportRequest  # src/schemas/curation/library_metadata.py wire model of a route: first caller lane L-M3 (chapter 4); entry removed by that lane
_.People  # src/schemas/curation/library_people.py wire model of a route: first caller lane L-P2 (chapter 4); entry removed by that lane
_.PeopleQuery  # src/schemas/curation/library_people.py wire model of a route: first caller lane L-P2 (chapter 4); entry removed by that lane
_.PersonPatch  # src/schemas/curation/library_people.py wire model of a route: first caller lane L-P2 (chapter 4); entry removed by that lane
_.Faces  # src/schemas/curation/library_people.py wire model of a route: first caller lane L-P2 (chapter 4); entry removed by that lane
_.FacesQuery  # src/schemas/curation/library_people.py wire model of a route: first caller lane L-P2 (chapter 4); entry removed by that lane
_.FaceThumbnailQuery  # src/schemas/curation/library_people.py wire model of a route: first caller lane L-P2 (chapter 4); entry removed by that lane
_.FaceActRequest  # src/schemas/curation/library_people.py wire model of a route: first caller lane L-P2 (chapter 4); entry removed by that lane
_.PeopleWriteResponse  # src/schemas/curation/library_people.py wire model of a route: first caller lane L-P2 (chapter 4); entry removed by that lane
_.SplitRequest  # src/schemas/curation/library_people.py wire model of a route: first caller lane L-P2 (chapter 4); entry removed by that lane
_.SplitResponse  # src/schemas/curation/library_people.py wire model of a route: first caller lane L-P2 (chapter 4); entry removed by that lane
_.ForgetRequest  # src/schemas/curation/library_people.py wire model of a route: first caller lane L-P2 (chapter 4); entry removed by that lane
_.ForgetResponse  # src/schemas/curation/library_people.py wire model of a route: first caller lane L-P2 (chapter 4); entry removed by that lane
_.GroupingRunRequest  # src/schemas/curation/library_people.py wire model of a route: first caller lane L-P2 (chapter 4); entry removed by that lane
_.GroupingStatus  # src/schemas/curation/library_people.py wire model of a route: first caller lane L-P2 (chapter 4); entry removed by that lane
_.SendToProjectRequest  # src/schemas/curation/library_people.py wire model of a route: first caller lane L-P3 (chapter 4); entry removed by that lane
_.SendToProjectResponse  # src/schemas/curation/library_people.py wire model of a route: first caller lane L-P3 (chapter 4); entry removed by that lane
_.SendToProjectJobResult  # src/schemas/curation/library_people.py wire model of a route: first caller lane L-P3 (chapter 4); entry removed by that lane
_.crop_rect  # src/domain/image_geometry.py: the reference arithmetic the Rust crop-rect cases and the GPU crop encoder tests are checked against (tests/curation/test_crop_is_stored_box.py, tests/test_image_geometry.py); its production caller was the deleted parity harness (lane S9a)
_.VideoDetail  # src/schemas/curation/library_video.py wire model of a route: first caller lane L-V1 (chapter 4); entry removed by that lane
_.VideoTrack  # src/schemas/curation/library_video.py wire model of a route: first caller lane L-V1 (chapter 4); entry removed by that lane
_.TrackVideos  # src/schemas/curation/library_video.py wire model of a route: first caller lane L-V1 (chapter 4); entry removed by that lane
_.TrackVideosQuery  # src/schemas/curation/library_video.py wire model of a route: first caller lane L-V1 (chapter 4); entry removed by that lane
_.PlaybackQuery  # src/schemas/curation/library_video.py wire model of a route: first caller lane L-V3b (chapter 4); entry removed by that lane
_.PlaybackRequest  # src/schemas/curation/library_video.py wire model of a route: first caller lane L-V3b (chapter 4); entry removed by that lane
_.PlaybackPlan  # src/schemas/curation/library_video.py wire model of a route: first caller lane L-V3b (chapter 4); entry removed by that lane
_.transcode  # src/config/media.py MediaSettings field: first caller lane L-V1 (chapter 4); entry removed by that lane
_.cache_max_gb  # src/config/media.py MediaSettings field: first caller lane L-V3a-2 (chapter 4); entry removed by that lane
_.from_env  # src/config/media.py MediaSettings reader: first caller lane L-V1 (chapter 4); entry removed by that lane
_.probe_specs  # src/domain/video_codec.py rule: first caller lane L-V1 (chapter 4); entry removed by that lane
_.codec_label  # src/domain/video_codec.py rule: first caller lane L-V1 (chapter 4); entry removed by that lane
_.display_size  # src/domain/video_codec.py rule: first caller lane L-V1 (chapter 4); entry removed by that lane
_.MediaSettings  # src/config/media.py settings class: first caller lane L-V1 (chapter 4); entry removed by that lane
_.require_library  # src/services/library/scope.py FastAPI dependency of every library route: first caller lane L-A3 (chapter 4); entry removed by that lane
_.visibility  # src/domain/library_visibility.py the visibility of one photo: first caller lane GF (chapter 4); entry removed by that lane
_.VISIBILITY_SQL  # src/domain/library_visibility.py the same rule as SQL: first caller lane L-A3 (chapter 4); entry removed by that lane
_.LIBRARY_TRASH_EXPIRE  # src/config/advisory_locks.py advisory lock class of the daily trash expiry: first caller lane L-A1 (chapter 4); entry removed by that lane
_.LIBRARY_PERSON_ASSIGN  # src/config/advisory_locks.py advisory lock class of a person assignment: first caller lane L-P1 (chapter 4); entry removed by that lane
_.LIBRARY_SOURCE_SCAN  # src/config/advisory_locks.py advisory lock class of the source scan: first caller lane L-N10 (chapter 4); entry removed by that lane
_.timeline_deltas  # src/domain/tallies.py the kind 11 rows of one photo_state write: first caller lane GF (chapter 4); entry removed by that lane
_.timeline_key  # src/domain/tallies.py the key a photo_state row counts under: first caller lane GF (chapter 4); entry removed by that lane
_.run_gallery_act  # src/services/record/human.py bulk library act: first caller lane L-A1 (chapter 4); entry removed by that lane
_.run_gallery_one  # src/services/record/human.py one-subject library act: first caller lane L-A1 (chapter 4); entry removed by that lane
_.undo_gallery_operation  # src/services/record/human.py undo of a library operation: first caller lane L-A1 (chapter 4); entry removed by that lane
_.keyword_key_by_name  # src/db/repos/entities.py keyword lookup by name: first caller lane L-M2 (chapter 4); entry removed by that lane
_.create_entity  # src/db/repos/entities.py identity row of a new entity: first caller lane L-M2 (chapter 4); entry removed by that lane
_.entity_keys_by_id  # src/db/repos/entities.py entity wire ids to keys: first caller lane L-M2 (chapter 4); entry removed by that lane
_.refresh_membership  # src/db/repos/gallery_state.py refold after machine edges: first caller lane L-M2 (chapter 4); entry removed by that lane
_.create_machine_entity  # src/db/repos/gallery_state.py entity a machine made: first caller lane L-M2 (chapter 4); entry removed by that lane
_.entity_created  # src/domain/claim_builders_entity.py builder: first caller lane L-M2 (chapter 4); entry removed by that lane
_.entity_named  # src/domain/claim_builders_entity.py builder: first caller lane L-M2 (chapter 4); entry removed by that lane
_.member_added  # src/domain/claim_builders_entity.py builder: first caller lane L-M2 (chapter 4); entry removed by that lane
_.member_removed  # src/domain/claim_builders_entity.py builder: first caller lane L-M2 (chapter 4); entry removed by that lane
_.entity_described  # src/domain/claim_builders_entity.py builder: first caller lane L-A5 (chapter 4); entry removed by that lane
_.entity_cover_set  # src/domain/claim_builders_entity.py builder: first caller lane L-A5 (chapter 4); entry removed by that lane
_.entity_sort_set  # src/domain/claim_builders_entity.py builder: first caller lane L-A5 (chapter 4); entry removed by that lane
_.entity_merged  # src/domain/claim_builders_entity.py builder: first caller lane L-P2 (chapter 4); entry removed by that lane
_.entity_hidden  # src/domain/claim_builders_entity.py builder: first caller lane L-P2 (chapter 4); entry removed by that lane
_.face_confirmed  # src/domain/claim_builders_face.py builder: first caller lane L-P2 (chapter 4); entry removed by that lane
_.face_rejected  # src/domain/claim_builders_face.py builder: first caller lane L-P2 (chapter 4); entry removed by that lane
_.load_photo_claims  # src/db/repos/claims.py loader of fold_photo: first caller lane GF step 3 (chapter 4); entry removed by that step
_.fold_photo  # src/domain/fold_photo.py the photo fold: first caller lane GF step 3 (chapter 4); entry removed by that step
_.delete_photo_states  # src/db/repos/photo_state.py erasure path: first caller lane GF step 3 (chapter 4); entry removed by that step
_.load_entity_claims  # src/db/repos/claims.py loader of fold_entity: first caller lane GF step 4 (chapter 4); entry removed by that step
_.load_member_claims  # src/db/repos/claims.py member loader: first caller lane GF step 4 (chapter 4); entry removed by that step
_.fold_entity  # src/domain/fold_entity.py the entity fold: first caller lane GF step 4 (chapter 4); entry removed by that step
_.MembershipRow  # src/domain/fold_gallery_state.py membership fold output: first caller lane GF step 4 (chapter 4); entry removed by that step
_.load_face_claims  # src/db/repos/claims.py loader of fold_face: first caller lane GF step 5 (chapter 4); entry removed by that step
_.fold_face  # src/domain/fold_face.py the face fold: first caller lane GF step 5 (chapter 4); entry removed by that step
