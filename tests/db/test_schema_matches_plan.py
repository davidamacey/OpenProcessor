"""The migrated database equals the plan of docs/design/v070_rebuild/02a_postgres_schema.md.

The expectations below are written out by hand from the plan, not read from the models, so a
model and a migration that drift together still fail here. ``alembic check`` cannot see
policies, triggers, functions, storage parameters or the partial-index predicates.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import _accounts_plan as accounts
import _backup_plan as backup
import _camera_clock_plan as camera_clock
import _captions_plan as captions
import _class_former_names_plan as former_names
import _colour_plan as colour
import _culling_plan as culling
import _db_audit_plan as db_audit
import _erasure_redrive_plan as erasure_redrive
import _graph_schema_plan as graph
import _library9_plan as library9
import _library_advanced_plan as advanced
import _library_plan as library
import _memories8_plan as memories8
import _memory_event_plan as memory_event
import _motion_plan as motion
import _near_dup_plan as near_dup
import _phone2_plan as phone2
import _phone_pairing_plan as phone_pairing
import _phone_pass_plan as phone_pass
import _phone_plan as phone
import _phone_uploads_plan as phone_uploads
import _prints_plan as prints
import _privacy_reads_plan as privacy_reads
import _region_text_plan as region_text
import _research_plan as research
import _share_reservation_plan as reservations
import _sharing_plan as sharing
import _storage_plan as storage
import _unused_schema_plan as unused
import _video_plan as video14
import _video_still_boxes_plan as still_boxes
import _video_track_vectors_plan as track_vectors
import psycopg
import pytest


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

TABLES = {
    'project_slugs', 'projects', 'deployment_counters', 'deployment_settings',
    'class_registries', 'project_classes',
    'config_documents', 'config_revisions', 'config_activations', 'config_activation_events',
    'vlm_endpoint_probes', 'config_runtime_reports', 'project_settings', 'project_keymaps',
    'project_state', 'projection_states',
    'jobs', 'job_attempts', 'job_items', 'events', 'stream_worker_claims', 'worker_capabilities',
    'gpu_devices', 'gpu_reservations',
    'dataset_uploads', 'dataset_imports', 'dataset_import_images', 'combine_runs',
    'combine_sources', 'ingest_sources', 'ingest_source_files', 'label_operations',
    'holdout_freezes',
    'dataset_exports', 'training_runs', 'models', 'model_engines', 'promotions', 'model_shares',
    'bakeoff_runs', 'upgrade_runs', 'privacy_purges',
}  # fmt: skip

UNIQUE_CONSTRAINTS = {
    'uq_projects_lock_key', 'uq_projects_slug',
    'uq_config_documents_project_id_kind_name', 'uq_config_documents_id_kind',
    'uq_job_items_job_id_item_id', 'uq_dataset_uploads_storage_key', 'uq_dataset_imports_job_id',
    'uq_ingest_sources_project_id_name', 'uq_training_runs_job_id',
    'uq_models_project_id_name_version', 'uq_model_engines_build_key',
}  # fmt: skip

PARTIAL_INDEXES = {
    'uq_project_classes_hotkey', 'uq_project_classes_active_name',
    'uq_jobs_one_active', 'uq_jobs_idempotency',
    'ix_jobs_live', 'ix_jobs_queued', 'ix_jobs_interrupted', 'ix_events_cursor_global',
    'ix_dataset_import_images_pending', 'ix_ingest_source_files_pending', 'uq_holdout_current',
    'uq_promotions_live', 'uq_upgrade_step_done', 'ix_ingest_source_files_failed',
    'ix_calendar_events_described',  # 0100: the entries that hold a description
}  # fmt: skip

PLAIN_INDEXES = {
    'ix_project_classes_name_key', 'ix_config_activation_events_axis', 'ix_jobs_project_recent',
    'ix_events_cursor', 'ix_events_created',
}  # fmt: skip

NULLS_NOT_DISTINCT = {
    'uq_config_documents_project_id_kind_name', 'uq_models_project_id_name_version',
    'uq_jobs_one_active', 'uq_jobs_idempotency',
}  # fmt: skip

# CHECKs a later revision alters: explicit, stable names.
NAMED_CHECKS = {
    'ck_config_documents_kind', 'ck_config_documents_scope', 'ck_config_activations_axis',
    'ck_config_activations_axis_kind', 'ck_project_state_key',
}  # fmt: skip

FUNCTIONS = {
    'op_scope_project', 'op_scope_is_deployment', 'op_scope_allows',
    'op_project_delete_allows', 'op_model_project',
    'jobs_status_transition_guard', 'config_revisions_immutable',
}  # fmt: skip

TRIGGERS = {
    ('jobs', 'jobs_status_transition_guard'),
    ('config_revisions', 'config_revisions_immutable'),
}

POLICIES = {
    ('model_shares', 'p_model_shares_owner'),
    ('model_shares', 'p_model_shares_consumer'),
    ('models', 'p_models_project'),
    ('models', 'p_models_shared'),
    ('model_engines', 'p_model_engines_project'),
    ('model_engines', 'p_model_engines_shared'),
}
_SCOPED = {
    'class_registries', 'project_classes',
    'config_documents', 'config_activations', 'config_activation_events',
    'config_runtime_reports', 'project_settings', 'project_keymaps', 'project_state',
    'projection_states', 'jobs', 'events', 'stream_worker_claims', 'dataset_uploads',
    'dataset_imports', 'ingest_sources', 'label_operations', 'holdout_freezes',
    'dataset_exports', 'training_runs', 'promotions', 'bakeoff_runs', 'combine_runs',
    'job_attempts', 'job_items', 'gpu_reservations', 'dataset_import_images',
    'combine_sources', 'ingest_source_files', 'config_revisions',
    'vlm_endpoint_probes',
}  # fmt: skip
POLICIES |= {(t, f'p_{t}_project') for t in _SCOPED}

# Tables with no row-level security: deployment data read by every process.
UNPROTECTED = {
    'project_slugs', 'projects', 'deployment_counters', 'deployment_settings',
    'worker_capabilities', 'gpu_devices', 'upgrade_runs', 'privacy_purges',
}  # fmt: skip

# (table, column, referenced table, ON DELETE) as PostgreSQL stores it: c cascade, n set null,
# a no action, r restrict.
FOREIGN_KEYS = {
    ('bakeoff_runs', 'job_id', 'jobs', 'c'), ('bakeoff_runs', 'project_id', 'projects', 'c'),
    ('class_registries', 'project_id', 'projects', 'c'), ('combine_runs', 'job_id', 'jobs', 'c'),
    ('combine_runs', 'target_project_id', 'projects', 'c'),
    ('combine_sources', 'job_id', 'combine_runs', 'c'),
    ('combine_sources', 'source_project_id', 'projects', 'n'),
    ('config_activation_events', 'project_id', 'projects', 'c'),
    ('config_activations', 'config_id', 'config_documents', 'a'),
    ('config_activations', 'config_id', 'config_revisions', 'a'),
    ('config_activations', 'project_id', 'projects', 'c'),
    ('config_documents', 'cloned_from_id', 'config_documents', 'n'),
    ('config_documents', 'project_id', 'projects', 'c'),
    ('config_revisions', 'config_id', 'config_documents', 'c'),
    ('config_runtime_reports', 'project_id', 'projects', 'c'),
    ('dataset_exports', 'job_id', 'jobs', 'n'), ('dataset_exports', 'project_id', 'projects', 'c'),
    ('dataset_import_images', 'import_id', 'dataset_imports', 'c'),
    ('dataset_imports', 'job_id', 'jobs', 'n'), ('dataset_imports', 'project_id', 'projects', 'c'),
    ('dataset_imports', 'undo_job_id', 'jobs', 'n'),
    ('dataset_imports', 'upload_id', 'dataset_uploads', 'n'),
    ('dataset_uploads', 'extract_job_id', 'jobs', 'n'),
    ('dataset_uploads', 'project_id', 'projects', 'c'),
    ('events', 'job_id', 'jobs', 'c'), ('events', 'project_id', 'projects', 'c'),
    ('gpu_reservations', 'holder_job_id', 'jobs', 'c'),
    ('holdout_freezes', 'project_id', 'projects', 'c'),
    ('ingest_source_files', 'job_id', 'jobs', 'n'),
    ('ingest_source_files', 'source_id', 'ingest_sources', 'c'),
    ('ingest_sources', 'project_id', 'projects', 'c'),
    ('job_attempts', 'job_id', 'jobs', 'c'), ('job_items', 'job_id', 'jobs', 'c'),
    ('jobs', 'parent_job_id', 'jobs', 'n'), ('jobs', 'project_id', 'projects', 'c'),
    ('label_operations', 'job_id', 'jobs', 'n'),
    ('label_operations', 'project_id', 'projects', 'c'),
    ('model_engines', 'build_job_id', 'jobs', 'n'), ('model_engines', 'model_id', 'models', 'c'),
    ('models', 'project_id', 'projects', 'c'),
    ('models', 'training_run_id', 'training_runs', 'n'),
    ('model_shares', 'consumer_project_id', 'projects', 'c'),
    ('model_shares', 'model_id', 'models', 'c'),
    ('project_classes', 'project_id', 'class_registries', 'c'),
    ('project_classes', 'project_id', 'project_classes', 'a'),
    ('projection_states', 'job_id', 'jobs', 'n'), ('projection_states', 'project_id', 'projects', 'c'),
    ('project_keymaps', 'project_id', 'projects', 'c'), ('projects', 'slug', 'project_slugs', 'a'),
    ('project_settings', 'project_id', 'projects', 'c'),
    ('project_state', 'project_id', 'projects', 'c'),
    ('promotions', 'job_id', 'jobs', 'n'), ('promotions', 'model_id', 'models', 'a'),
    ('promotions', 'project_id', 'projects', 'c'),
    ('stream_worker_claims', 'project_id', 'projects', 'c'),
    ('training_runs', 'dataset_export_id', 'dataset_exports', 'n'),
    ('training_runs', 'job_id', 'jobs', 'a'), ('training_runs', 'project_id', 'projects', 'c'),
    ('vlm_endpoint_probes', 'config_id', 'config_documents', 'c'),
    ('vlm_endpoint_probes', 'config_id', 'config_revisions', 'c'),
}  # fmt: skip


# The two plan files are one contract: 02d's objects (revision 0002) join 02a's here.
TABLES |= research.TABLES
UNIQUE_CONSTRAINTS |= research.UNIQUE_CONSTRAINTS
PARTIAL_INDEXES |= research.PARTIAL_INDEXES
PLAIN_INDEXES |= research.PLAIN_INDEXES
NULLS_NOT_DISTINCT |= research.NULLS_NOT_DISTINCT
NAMED_CHECKS |= research.NAMED_CHECKS
FUNCTIONS |= research.FUNCTIONS
TRIGGERS |= research.TRIGGERS
POLICIES |= research.POLICIES
UNPROTECTED |= research.UNPROTECTED
FOREIGN_KEYS |= research.FOREIGN_KEYS
TABLES |= near_dup.TABLES
UNIQUE_CONSTRAINTS |= near_dup.UNIQUE_CONSTRAINTS
PARTIAL_INDEXES |= near_dup.PARTIAL_INDEXES
PLAIN_INDEXES |= near_dup.PLAIN_INDEXES
NULLS_NOT_DISTINCT |= near_dup.NULLS_NOT_DISTINCT
NAMED_CHECKS |= near_dup.NAMED_CHECKS
FUNCTIONS |= near_dup.FUNCTIONS
TRIGGERS |= near_dup.TRIGGERS
POLICIES |= near_dup.POLICIES
UNPROTECTED |= near_dup.UNPROTECTED
FOREIGN_KEYS |= near_dup.FOREIGN_KEYS
TABLES |= region_text.TABLES
UNIQUE_CONSTRAINTS |= region_text.UNIQUE_CONSTRAINTS
PARTIAL_INDEXES |= region_text.PARTIAL_INDEXES
PLAIN_INDEXES |= region_text.PLAIN_INDEXES
NULLS_NOT_DISTINCT |= region_text.NULLS_NOT_DISTINCT
NAMED_CHECKS |= region_text.NAMED_CHECKS
POLICIES |= region_text.POLICIES
UNPROTECTED |= region_text.UNPROTECTED
FOREIGN_KEYS |= region_text.FOREIGN_KEYS
TABLES |= storage.TABLES
TABLES |= storage.TABLES_0011
TABLES |= storage.TABLES_0016B
POLICIES |= storage.POLICIES_0016B
TABLES |= storage.TABLES_0017A
UNIQUE_CONSTRAINTS |= storage.UNIQUE_CONSTRAINTS
PARTIAL_INDEXES |= storage.ALL_PARTIAL_INDEXES
PLAIN_INDEXES |= storage.ALL_PLAIN_INDEXES
NULLS_NOT_DISTINCT |= storage.NULLS_NOT_DISTINCT
FUNCTIONS |= storage.FUNCTIONS
TRIGGERS |= storage.TRIGGERS
POLICIES |= storage.POLICIES
POLICIES |= storage.POLICIES_0011
POLICIES |= storage.POLICIES_0017A
POLICIES |= storage.POLICIES_TXT
UNPROTECTED |= storage.UNPROTECTED
FOREIGN_KEYS |= storage.ALL_FOREIGN_KEYS
NAMED_CHECKS |= storage.NAMED_CHECKS_0012
NAMED_CHECKS |= storage.NAMED_CHECKS_0017C
TABLES |= library.TABLES | library.TABLES_0019F
UNIQUE_CONSTRAINTS |= library.UNIQUE_CONSTRAINTS
PARTIAL_INDEXES |= library.PARTIAL_INDEXES | library.INDEXES_0019D | library.INDEXES_0019F
PLAIN_INDEXES |= library.PLAIN_INDEXES | library.INDEXES_0019C | library.INDEXES_0019E
NAMED_CHECKS |= library.NAMED_CHECKS
POLICIES |= library.POLICIES | library.POLICIES_0019F
UNPROTECTED |= library.UNPROTECTED
FOREIGN_KEYS |= library.FOREIGN_KEYS | library.FOREIGN_KEYS_0019F
# 0020: chapter 5's tables (the two vote tables of 0007 are gone from _region_text_plan)
TABLES |= advanced.TABLES
UNIQUE_CONSTRAINTS |= advanced.UNIQUE_CONSTRAINTS
PARTIAL_INDEXES |= advanced.PARTIAL_INDEXES
PLAIN_INDEXES |= advanced.PLAIN_INDEXES
NULLS_NOT_DISTINCT |= advanced.NULLS_NOT_DISTINCT
NAMED_CHECKS |= advanced.NAMED_CHECKS
POLICIES |= advanced.POLICIES
UNPROTECTED |= advanced.UNPROTECTED
FOREIGN_KEYS |= advanced.FOREIGN_KEYS
# 0020b: the photos a utility meaning keeps out of created outputs without listing them
TABLES |= {'meaning_keep_out'}
PLAIN_INDEXES |= {'ix_meaning_keep_out_entity_key', 'ix_meaning_keep_out_project_id'}
POLICIES |= {('meaning_keep_out', 'p_meaning_keep_out_project')}
FOREIGN_KEYS |= {
    ('meaning_keep_out', 'project_id', 'projects', 'c'),
    ('meaning_keep_out', 'photo_key', 'photos', 'c'),
    ('meaning_keep_out', 'entity_key', 'entities', 'c'),
}
# 0026: chapter 8's tables
TABLES |= memories8.TABLES
UNIQUE_CONSTRAINTS |= memories8.UNIQUE_CONSTRAINTS
PARTIAL_INDEXES |= memories8.PARTIAL_INDEXES
PLAIN_INDEXES |= memories8.PLAIN_INDEXES
NULLS_NOT_DISTINCT |= memories8.NULLS_NOT_DISTINCT
NAMED_CHECKS |= memories8.NAMED_CHECKS
POLICIES |= memories8.POLICIES
UNPROTECTED |= memories8.UNPROTECTED
FOREIGN_KEYS |= memories8.FOREIGN_KEYS
# 0029: the event reference of a memory
PARTIAL_INDEXES |= memory_event.PARTIAL_INDEXES
FOREIGN_KEYS |= memory_event.FOREIGN_KEYS
# 0031: chapter 9's tables, indexes and checks
TABLES |= library9.TABLES
UNIQUE_CONSTRAINTS |= library9.UNIQUE_CONSTRAINTS
PARTIAL_INDEXES |= library9.PARTIAL_INDEXES
PLAIN_INDEXES |= library9.PLAIN_INDEXES
NULLS_NOT_DISTINCT |= library9.NULLS_NOT_DISTINCT
NAMED_CHECKS |= library9.NAMED_CHECKS
POLICIES |= library9.POLICIES
UNPROTECTED |= library9.UNPROTECTED
FOREIGN_KEYS |= library9.FOREIGN_KEYS
# 0032: chapter 10's two partial indexes (the camera pairs of a library, the age of a short-lived result)
PARTIAL_INDEXES |= {'ix_photo_capture_camera', 'ix_jobs_result_age'}
# 0035: chapter 12's tables, keys and checks
TABLES |= prints.TABLES
UNIQUE_CONSTRAINTS |= prints.UNIQUE_CONSTRAINTS
PARTIAL_INDEXES |= prints.PARTIAL_INDEXES
PLAIN_INDEXES |= prints.PLAIN_INDEXES
NULLS_NOT_DISTINCT |= prints.NULLS_NOT_DISTINCT
NAMED_CHECKS |= prints.NAMED_CHECKS
POLICIES |= prints.POLICIES
UNPROTECTED |= prints.UNPROTECTED
FOREIGN_KEYS |= prints.FOREIGN_KEYS
# 0037: chapter 14's tables, indexes and checks
TABLES |= video14.TABLES
UNIQUE_CONSTRAINTS |= video14.UNIQUE_CONSTRAINTS
PARTIAL_INDEXES |= video14.PARTIAL_INDEXES
PLAIN_INDEXES |= video14.PLAIN_INDEXES
NULLS_NOT_DISTINCT |= video14.NULLS_NOT_DISTINCT
NAMED_CHECKS |= video14.NAMED_CHECKS
POLICIES |= video14.POLICIES
UNPROTECTED |= video14.UNPROTECTED
FOREIGN_KEYS |= video14.FOREIGN_KEYS
# 0079: the boxes of a video's kept stills
TABLES |= still_boxes.TABLES
UNIQUE_CONSTRAINTS |= still_boxes.UNIQUE_CONSTRAINTS
PLAIN_INDEXES |= still_boxes.PLAIN_INDEXES
NAMED_CHECKS |= still_boxes.NAMED_CHECKS
POLICIES |= still_boxes.POLICIES
UNPROTECTED |= still_boxes.UNPROTECTED
FOREIGN_KEYS |= still_boxes.FOREIGN_KEYS
# 0080: the key of an object track (its column is in the whole-schema column plan) and its unique index
PLAIN_INDEXES |= track_vectors.PLAIN_INDEXES
# 0081, 0082: the privacy row, the plate readings and places of a video, "is a vehicle following me", the burned copies
TABLES |= privacy_reads.TABLES
UNIQUE_CONSTRAINTS |= privacy_reads.UNIQUE_CONSTRAINTS
PARTIAL_INDEXES |= privacy_reads.PARTIAL_INDEXES
PLAIN_INDEXES |= privacy_reads.PLAIN_INDEXES
NAMED_CHECKS |= privacy_reads.NAMED_CHECKS
POLICIES |= privacy_reads.POLICIES
UNPROTECTED |= privacy_reads.UNPROTECTED
FOREIGN_KEYS |= privacy_reads.FOREIGN_KEYS
# 0085: the face scores' checks, the face counts and the focus grid
TABLES |= culling.TABLES
PARTIAL_INDEXES |= culling.PARTIAL_INDEXES
PLAIN_INDEXES |= culling.PLAIN_INDEXES
NAMED_CHECKS |= culling.NAMED_CHECKS
POLICIES |= culling.POLICIES
UNPROTECTED |= culling.UNPROTECTED
FOREIGN_KEYS |= culling.FOREIGN_KEYS
# 0102: the machine captions of a library's photos
TABLES |= captions.TABLES
PARTIAL_INDEXES |= captions.PARTIAL_INDEXES
PLAIN_INDEXES |= captions.PLAIN_INDEXES
NAMED_CHECKS |= captions.NAMED_CHECKS
POLICIES |= captions.POLICIES
UNPROTECTED |= captions.UNPROTECTED
FOREIGN_KEYS |= captions.FOREIGN_KEYS
# 0112: the names a rename took from a class
TABLES |= former_names.TABLES
PARTIAL_INDEXES |= former_names.PARTIAL_INDEXES
NAMED_CHECKS |= former_names.NAMED_CHECKS
POLICIES |= former_names.POLICIES
FOREIGN_KEYS |= former_names.FOREIGN_KEYS
# 0115: the places an upload holds on a share link
TABLES |= reservations.TABLES
PLAIN_INDEXES |= reservations.PLAIN_INDEXES
NAMED_CHECKS |= reservations.NAMED_CHECKS
POLICIES |= reservations.POLICIES
FOREIGN_KEYS |= reservations.FOREIGN_KEYS
# 0087: the camera clocks and the digest index of the photos' cameras
TABLES |= camera_clock.TABLES
PARTIAL_INDEXES |= camera_clock.PARTIAL_INDEXES
PLAIN_INDEXES |= camera_clock.PLAIN_INDEXES
NULLS_NOT_DISTINCT |= camera_clock.NULLS_NOT_DISTINCT
NAMED_CHECKS |= camera_clock.NAMED_CHECKS
POLICIES |= camera_clock.POLICIES
PARTIAL_INDEXES |= erasure_redrive.PARTIAL_INDEXES
PLAIN_INDEXES |= erasure_redrive.PLAIN_INDEXES
FOREIGN_KEYS |= erasure_redrive.FOREIGN_KEYS
UNPROTECTED |= camera_clock.UNPROTECTED
FOREIGN_KEYS |= camera_clock.FOREIGN_KEYS
# 0072: the suppression a person set for a detector, deployment-wide (no project, no row security)
TABLES |= {'model_suppression_settings'}
UNIQUE_CONSTRAINTS |= {'uq_model_suppression_settings_model_name'}
UNPROTECTED |= {'model_suppression_settings'}
# the partial index of the ledger rows a re-analysis opens again
PARTIAL_INDEXES |= {'ix_analysis_ledger_reopen'}
# 0019g: the kept data sizes (ruling M16): one project-scoped counter table, four triggers on each counted table
TABLES |= {'project_data_sizes'}
FUNCTIONS |= {'project_data_sizes_apply', 'project_data_sizes_truncate'}
TRIGGERS |= {
    (table, f'size_counter_{event}')
    for table in ('items', 'text_lines')
    for event in ('insert', 'update', 'delete', 'truncate')
}
POLICIES |= {('project_data_sizes', 'p_project_data_sizes_project')}
# 0019j (FX-PLC): the country outlines, shared reference data like geo_places (no project, no row security)
TABLES |= {'geo_country_shapes'}
PLAIN_INDEXES |= {'ix_geo_country_shapes_box'}
UNPROTECTED |= {'geo_country_shapes'}
# 0044: the alias names of the first-level regions, shared reference data (keyed by the folded name)
TABLES |= {'geo_place_aliases'}
UNPROTECTED |= {'geo_place_aliases'}
FOREIGN_KEYS |= {('project_data_sizes', 'project_id', 'projects', 'c')}

# 0034: chapter 11's two deployment-wide tables (no project column, no row security) and their indexes
TABLES |= backup.TABLES
UNIQUE_CONSTRAINTS |= backup.UNIQUE_CONSTRAINTS
PARTIAL_INDEXES |= backup.PARTIAL_INDEXES
PLAIN_INDEXES |= backup.PLAIN_INDEXES
NULLS_NOT_DISTINCT |= backup.NULLS_NOT_DISTINCT
NAMED_CHECKS |= backup.NAMED_CHECKS
POLICIES |= backup.POLICIES
UNPROTECTED |= backup.UNPROTECTED
FOREIGN_KEYS |= backup.FOREIGN_KEYS

# 0036: chapter 13's account tables, policies, functions and checks
TABLES |= accounts.TABLES
UNIQUE_CONSTRAINTS |= accounts.UNIQUE_CONSTRAINTS
PARTIAL_INDEXES |= accounts.PARTIAL_INDEXES
PLAIN_INDEXES |= accounts.PLAIN_INDEXES
NAMED_CHECKS |= accounts.NAMED_CHECKS
FUNCTIONS |= accounts.FUNCTIONS
TRIGGERS |= accounts.TRIGGERS
POLICIES |= accounts.POLICIES
UNPROTECTED |= accounts.UNPROTECTED
FOREIGN_KEYS |= accounts.FOREIGN_KEYS

# 0037b (the video cut-over) drops what named a video's own id and trash: the unique key on the id, the partial
# index on the trash, and the predicate of the size index (a video's trash is its photo's)
UNIQUE_CONSTRAINTS -= {'uq_library_videos_video_id'}
PARTIAL_INDEXES -= {'ix_library_videos_trashed', 'ix_library_videos_size'}
PLAIN_INDEXES -= {'ix_library_videos_trashed'}
PLAIN_INDEXES |= {'ix_library_videos_size'}

# 0041: a Live clip's stream facts, and the prepared copies re-keyed by photo (the 0019 key, its unique key, its
# index and its foreign key are gone)
TABLES |= motion.TABLES
UNIQUE_CONSTRAINTS |= motion.UNIQUE_CONSTRAINTS
UNIQUE_CONSTRAINTS -= motion.REPLACED_BY_REKEY['unique']
PLAIN_INDEXES |= motion.PLAIN_INDEXES
PLAIN_INDEXES -= motion.REPLACED_BY_REKEY['plain_indexes']
NAMED_CHECKS |= motion.NAMED_CHECKS
POLICIES |= motion.POLICIES
FOREIGN_KEYS |= motion.FOREIGN_KEYS
FOREIGN_KEYS -= motion.REPLACED_BY_REKEY['foreign_keys']

# 0039: chapter 16's phone sync: five library tables, the marking functions and their statement triggers
TABLES |= phone.TABLES
UNIQUE_CONSTRAINTS |= phone.UNIQUE_CONSTRAINTS
PARTIAL_INDEXES |= phone.PARTIAL_INDEXES
PLAIN_INDEXES |= phone.PLAIN_INDEXES
NULLS_NOT_DISTINCT |= phone.NULLS_NOT_DISTINCT
NAMED_CHECKS |= phone.NAMED_CHECKS
FUNCTIONS |= phone.FUNCTIONS
TRIGGERS |= phone.TRIGGERS
POLICIES |= phone.POLICIES
UNPROTECTED |= phone.UNPROTECTED
FOREIGN_KEYS |= phone.FOREIGN_KEYS

# 0038: chapter 15's sharing tables, indexes, checks, limit triggers and policies (the share actor replaces
# op_bind_scope in place)
TABLES |= sharing.TABLES
UNIQUE_CONSTRAINTS |= sharing.UNIQUE_CONSTRAINTS
PARTIAL_INDEXES |= sharing.PARTIAL_INDEXES
PLAIN_INDEXES |= sharing.PLAIN_INDEXES
NULLS_NOT_DISTINCT |= sharing.NULLS_NOT_DISTINCT
NAMED_CHECKS |= sharing.NAMED_CHECKS
FUNCTIONS |= sharing.FUNCTIONS
TRIGGERS |= sharing.TRIGGERS
POLICIES |= sharing.POLICIES
UNPROTECTED |= sharing.UNPROTECTED
FOREIGN_KEYS |= sharing.FOREIGN_KEYS

# 0042: the partial index the transcript refresh sweep reads the speech rows through
PARTIAL_INDEXES |= {'ix_video_captions_speech'}

# 0047: a photo's colours as rows with a strength; the array column's GIN index is gone with the column
TABLES |= colour.TABLES
PLAIN_INDEXES |= colour.PLAIN_INDEXES
PLAIN_INDEXES -= colour.DROPPED_PLAIN_INDEXES
NAMED_CHECKS |= colour.NAMED_CHECKS
POLICIES |= colour.POLICIES
FOREIGN_KEYS |= colour.FOREIGN_KEYS

# 0048: chapter 17's hints and title drafts, the HDR kind of a capture, the shared albums' marks function
TABLES |= phone2.TABLES
PARTIAL_INDEXES |= phone2.PARTIAL_INDEXES
PLAIN_INDEXES |= phone2.PLAIN_INDEXES
NAMED_CHECKS |= phone2.NAMED_CHECKS
FUNCTIONS |= phone2.FUNCTIONS
POLICIES |= phone2.POLICIES
FOREIGN_KEYS |= phone2.FOREIGN_KEYS
# 0063: the pairing columns of the phone connect codes
UNIQUE_CONSTRAINTS |= phone_pairing.UNIQUE_CONSTRAINTS
NAMED_CHECKS |= phone_pairing.NAMED_CHECKS
NAMED_CHECKS |= phone_pass.NAMED_CHECKS
# 0091: the uploads a phone handed over and the server has not finished
TABLES |= phone_uploads.TABLES
UNIQUE_CONSTRAINTS |= phone_uploads.UNIQUE_CONSTRAINTS
PARTIAL_INDEXES |= phone_uploads.PARTIAL_INDEXES
PLAIN_INDEXES |= phone_uploads.PLAIN_INDEXES
NAMED_CHECKS |= phone_uploads.NAMED_CHECKS
POLICIES |= phone_uploads.POLICIES
UNPROTECTED |= phone_uploads.UNPROTECTED
FOREIGN_KEYS |= phone_uploads.FOREIGN_KEYS

# 0051: the memories knowledge graph's relations and details, the away evidence of an event, the located-photo index
TABLES |= graph.TABLES
PARTIAL_INDEXES |= graph.PARTIAL_INDEXES
PLAIN_INDEXES |= graph.PLAIN_INDEXES
NAMED_CHECKS |= graph.NAMED_CHECKS
FUNCTIONS |= graph.FUNCTIONS
POLICIES |= graph.POLICIES
FOREIGN_KEYS |= graph.FOREIGN_KEYS

# 0055: the indexes of the database query audit (foreign keys, work lists, job gauges); one is replaced
PARTIAL_INDEXES |= db_audit.PARTIAL_INDEXES
PLAIN_INDEXES |= db_audit.PLAIN_INDEXES
PLAIN_INDEXES -= db_audit.DROPPED_INDEXES

# 0062: a space's newest relist runs, read by the back-off of the index beat
PARTIAL_INDEXES |= {'ix_embedding_reindex_runs_relist'}

# 0097: the live keys of a person (every kind) and the jobs of a kind that are queued, running, paused or cancelling
PARTIAL_INDEXES |= {'ix_api_keys_user_live', 'ix_jobs_active'}

# 0066: the person key of every config write (a person is never deleted, so the delete rule is no action, as 0036's)
FOREIGN_KEYS |= {
    ('config_revisions', 'created_by_user_key', 'users', 'a'),
    ('config_activations', 'activated_by_user_key', 'users', 'a'),
    ('config_activation_events', 'by_user_key', 'users', 'a'),
    ('project_settings', 'updated_by_user_key', 'users', 'a'),
}
TRIGGERS |= {('project_settings', 'project_settings_updated_by')}

# 0098: the table and the columns no code reads or writes, with the index and the key they carried
TABLES -= unused.DROPPED_TABLES
UNPROTECTED -= unused.DROPPED_TABLES
PARTIAL_INDEXES -= unused.DROPPED_INDEXES
FOREIGN_KEYS -= unused.DROPPED_FOREIGN_KEYS

# 0099: the research seams no feature was built on, with their indexes, checks, keys, trigger and policies
TABLES -= unused.DROPPED_TABLES_0099
UNPROTECTED -= unused.DEPLOYMENT_TABLES_0099
PARTIAL_INDEXES -= unused.DROPPED_INDEXES_0099
PLAIN_INDEXES -= unused.DROPPED_INDEXES_0099
NAMED_CHECKS -= unused.DROPPED_CHECKS_0099
FUNCTIONS -= unused.DROPPED_FUNCTIONS_0099
TRIGGERS -= unused.DROPPED_TRIGGERS_0099
POLICIES -= unused.DROPPED_POLICIES_0099
FOREIGN_KEYS -= unused.DROPPED_FOREIGN_KEYS_0099

# 0111: a person names the person a regroup gave its faces to
PARTIAL_INDEXES |= storage.FOREIGN_KEY_INDEXES_0111
FOREIGN_KEYS |= storage.FOREIGN_KEYS_0111


@pytest.fixture(scope='module')
def catalog(pg: PgDatabase):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        yield conn


def _set(conn, query: str, *params) -> set:
    return {tuple(r) if len(r) > 1 else r[0] for r in conn.execute(query, params).fetchall()}


def test_exactly_the_planned_tables_exist(catalog) -> None:
    found = _set(
        catalog,
        "SELECT tablename FROM pg_tables WHERE schemaname = 'public' AND tablename <> 'alembic_version'",
    )
    assert found == TABLES


def test_unique_constraints(catalog) -> None:
    assert (
        _set(
            catalog,
            "SELECT conname FROM pg_constraint WHERE contype = 'u' AND connamespace = 'public'::regnamespace",
        )
        == UNIQUE_CONSTRAINTS
    )


def test_partial_and_plain_indexes(catalog) -> None:
    rows = catalog.execute(
        "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'public' "
        "AND indexname ~ '^(ix|uq)_'"
    ).fetchall()
    partial = {name for name, definition in rows if ' WHERE ' in definition}
    plain = {name for name, definition in rows if ' WHERE ' not in definition}
    assert partial == PARTIAL_INDEXES
    assert plain >= PLAIN_INDEXES


def test_singleton_indexes_treat_nulls_as_equal(catalog) -> None:
    found = _set(
        catalog,
        'SELECT i.relname FROM pg_index x JOIN pg_class i ON i.oid = x.indexrelid '
        'WHERE x.indnullsnotdistinct',
    )
    assert found == NULLS_NOT_DISTINCT


def test_the_active_set_predicate_comes_from_the_state_table(catalog) -> None:
    definition = catalog.execute(
        "SELECT indexdef FROM pg_indexes WHERE indexname = 'uq_jobs_one_active'"
    ).fetchone()[0]
    for status in ('queued', 'running', 'paused', 'cancelling'):
        assert f"'{status}'" in definition
    for status in ('interrupted', 'completed', 'failed', 'cancelled'):
        assert f"'{status}'" not in definition


def test_the_checks_a_later_revision_alters_have_stable_names(catalog) -> None:
    assert _set(catalog, "SELECT conname FROM pg_constraint WHERE contype = 'c'") >= NAMED_CHECKS


def test_foreign_keys_and_their_delete_rules(catalog) -> None:
    found = _set(
        catalog,
        'SELECT c.conrelid::regclass::text, a.attname, c.confrelid::regclass::text, c.confdeltype::text '
        'FROM pg_constraint c JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = c.conkey[1] '
        "WHERE c.contype = 'f'",
    )
    assert found == FOREIGN_KEYS


def test_functions_and_triggers(catalog) -> None:
    assert (
        _set(catalog, "SELECT proname FROM pg_proc WHERE pronamespace = 'public'::regnamespace")
        >= FUNCTIONS
    )
    assert (
        _set(
            catalog,
            'SELECT tgrelid::regclass::text, tgname FROM pg_trigger WHERE NOT tgisinternal',
        )
        == TRIGGERS
    )


def test_policies(catalog) -> None:
    assert _set(catalog, 'SELECT tablename, policyname FROM pg_policies') == POLICIES


def test_every_table_with_a_project_column_has_forced_row_level_security(
    catalog, pg: PgDatabase
) -> None:
    protected = _set(
        catalog,
        "SELECT relname FROM pg_class WHERE relnamespace = 'public'::regnamespace "
        "AND relkind = 'r' AND relrowsecurity AND relforcerowsecurity",
    )
    # a view cannot carry row security: the tables only (relkind r), the views below
    with_project_column = _set(
        catalog,
        'SELECT c.relname FROM pg_class c JOIN pg_attribute a ON a.attrelid = c.oid '
        "WHERE c.relnamespace = 'public'::regnamespace AND c.relkind = 'r' AND NOT a.attisdropped "
        "AND a.attname IN ('project_id', 'target_project_id')",
    )
    assert protected == TABLES - UNPROTECTED
    # projects and project_slugs carry no project column; every other project table is protected
    assert (with_project_column - {'combine_sources'}) <= protected | {'model_shares'}
    # a view over a protected table applies the caller's policies only with security_invoker (CREATE VIEW);
    # an extension's own view (VectorChord's vchordrq_sampled_queries) reads no table of ours and is the
    # extension's to guard: the application role may not read it at all
    views = catalog.execute(
        "SELECT c.relname, coalesce('security_invoker=true' = ANY(c.reloptions), false), "
        "EXISTS (SELECT 1 FROM pg_depend d WHERE d.classid = 'pg_class'::regclass AND d.objid = c.oid "
        "AND d.deptype = 'e'), has_table_privilege(%s, c.oid, 'SELECT') FROM pg_class c "
        "WHERE c.relnamespace = 'public'::regnamespace AND c.relkind = 'v'",
        (pg.settings.app_user,),
    ).fetchall()
    assert [name for name, _, of_extension, _ in views if not of_extension]
    assert [
        name for name, invoker, of_extension, _ in views if not of_extension and not invoker
    ] == []
    assert [name for name, _, of_extension, readable in views if of_extension and readable] == []


def test_hot_row_tables_carry_their_storage_parameters(catalog) -> None:
    rows = dict(
        catalog.execute(
            "SELECT relname, reloptions FROM pg_class WHERE relname IN ('jobs', 'events')"
        ).fetchall()
    )
    assert 'fillfactor=70' in rows['jobs']
    assert 'autovacuum_vacuum_scale_factor=0.02' in rows['jobs']
    assert 'autovacuum_vacuum_insert_scale_factor=0.05' in rows['events']


def test_entity_keys_default_to_uuidv7_and_events_use_xid8(catalog) -> None:
    defaults = _set(
        catalog,
        "SELECT table_name FROM information_schema.columns WHERE table_schema = 'public' "
        "AND column_name = 'id' AND data_type = 'uuid' AND column_default = 'uuidv7()'",
    )
    assert {'projects', 'jobs', 'config_documents', 'models', 'training_runs'} <= defaults
    xid = catalog.execute(
        "SELECT udt_name FROM information_schema.columns WHERE table_name = 'events' AND column_name = 'xid'"
    ).fetchone()[0]
    assert xid == 'xid8'
