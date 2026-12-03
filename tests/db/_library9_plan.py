"""The objects of revision 0031_library_completeness (chapter 9, lane B9), written by hand from INTERFACE section 3.

Written out from the interface file, not read from the models or the migration, so a model and a
migration that drift together still fail. ``tests/storage/test_library9_schema_offline.py`` compares the models and
the rendered revision with these sets; ``test_schema_matches_plan.py`` and ``test_storage_schema_matches_plan.py``
merge them into the whole-schema comparisons and compare the migrated database;
``test_library9_schema.py`` proves what only a server can answer.
"""

from __future__ import annotations


TABLES = {
    'library_health_findings', 'queue_controls', 'library_statistics', 'library_import_items',
    'automation_runs', 'automation_cursors', 'storage_tree_links', 'geo_points',
}  # fmt: skip

# the deployment-wide table (like gpu_devices) and the shared reference data (like geo_places)
UNPROTECTED = {'queue_controls', 'geo_points'}

# in the order the migration creates them
CREATION_ORDER = (
    'library_health_findings', 'queue_controls', 'library_statistics', 'library_import_items',
    'automation_runs', 'automation_cursors', 'storage_tree_links', 'geo_points',
)  # fmt: skip

COLUMNS = {
    'library_health_findings': (
        'finding_key', 'project_id', 'job_id', 'kind', 'photo_key', 'path', 'detail', 'found_at',
        'dismissed_at', 'resolved_at',
    ),
    'queue_controls': ('queue', 'paused_at', 'paused_by'),
    'library_statistics': ('project_id', 'computed_at', 'body'),
    'library_import_items': (
        'project_id', 'source_kind', 'subject_kind', 'source_ref', 'photo_key', 'entity_key',
        'fields', 'op_id', 'job_id', 'imported_at',
    ),
    'automation_runs': (
        'project_id', 'rule_id', 'action_id', 'action', 'photo_key', 'op_id', 'ran_at',
    ),
    'automation_cursors': (
        'rule_id', 'project_id', 'rule_revision', 'after_xid', 'after_key', 'updated_at',
    ),
    'storage_tree_links': ('photo_key', 'project_id', 'link_path', 'template_rev', 'written_at'),
    'geo_points': ('point_id', 'gers_id', 'name', 'kind', 'lat', 'lon', 'dataset_version'),
}  # fmt: skip

# columns the revision appends to tables that exist, in the order it adds them
ADDED_COLUMNS = {
    'person_details': ('pinned_at',),
    'erased_originals': ('source_key', 'quarantine_key', 'quarantined_at'),
    'photo_signals': ('colours',),
    'photos': ('checked_at', 'added_xid'),
    'claims': ('added_xid',),
    'photo_capture': ('projection',),
    'near_dup_groups': ('reason',),
    'photo_places': ('point_gers_id',),
}  # fmt: skip

UNIQUE_CONSTRAINTS = {'uq_storage_tree_links_link_path', 'uq_geo_points_gers_id'}

# indexes with a WHERE (the statement each serves is in schema_0031/indexes.py)
PARTIAL_INDEXES = {
    'ix_person_details_pinned', 'ix_erased_originals_quarantine', 'ix_erased_originals_refused',
    'ix_claims_face_confirmed', 'ix_claims_mark_photo',
    'ix_face_state_review', 'ix_photo_places_point', 'ix_photo_signals_no_colours',
    'ix_library_health_open', 'ix_library_health_closed', 'ix_library_videos_size',
    'ix_library_health_findings_photo_key', 'ix_library_health_findings_job_id',
    'ix_library_import_items_photo_key', 'ix_library_import_items_entity_key',
    'ix_library_import_items_op', 'ix_photos_uploaded',
}  # fmt: skip
PLAIN_INDEXES = {
    'ix_photo_signals_colours', 'ix_photos_storage_key_c', 'ix_photos_checked', 'ix_photos_added_xid',
    'uq_library_health_findings_target', 'ix_automation_runs_photo', 'ix_geo_points_point',
    # foreign keys that no key leads with: the project column of two tables keyed by the rule
    'ix_automation_runs_project_id', 'ix_automation_cursors_project_id',
    'ix_library_import_items_recent',  # I2 the imports page, newest first
}  # fmt: skip
NULLS_NOT_DISTINCT: set[str] = set()

POLICIES = {(t, f'p_{t}_project') for t in TABLES - UNPROTECTED}

# (table, column, referenced table, ON DELETE) as PostgreSQL stores it: c cascade, n set null
FOREIGN_KEYS = {(t, 'project_id', 'projects', 'c') for t in TABLES - UNPROTECTED} | {
    ('library_health_findings', 'job_id', 'jobs', 'n'),
    ('library_health_findings', 'photo_key', 'photos', 'c'),
    ('library_import_items', 'photo_key', 'photos', 'c'),
    ('library_import_items', 'entity_key', 'entities', 'c'),
    ('automation_runs', 'rule_id', 'config_documents', 'c'),
    ('automation_runs', 'photo_key', 'photos', 'c'),
    ('automation_cursors', 'rule_id', 'config_documents', 'c'),
    ('storage_tree_links', 'photo_key', 'photos', 'c'),
}  # fmt: skip

NAMED_CHECKS = {
    'ck_library_health_findings_kind', 'ck_queue_controls_queue', 'ck_library_import_items_source_kind',
    'ck_library_import_items_subject_kind', 'ck_library_import_items_one_subject',
    'ck_photo_capture_projection', 'ck_near_dup_groups_reason', 'ck_faces_landmarks',
    'ck_faces_detection_pair',
}  # fmt: skip

# (table, check name) -> the whole closed list after 0031, written out: the models' constants must equal it
CLOSED_LISTS = {
    ('analysers', 'ck_analysers_kind'): (
        'detector', 'open_vocab', 'region_stage', 'text_reader', 'vlm', 'classifier', 'probe',
        'score', 'projection', 'capture_parser', 'encoder', 'face_detector', 'assist',
        'raw_label_clustering', 'import', 'renditions', 'face_grouping', 'geocoder', 'events',
        'memories', 'exclusion_sweep', 'text_vote', 'meanings', 'signals', 'face_drawn',
        'face_region_import',
    ),
    ('config_documents', 'ck_config_documents_kind'): (
        'prompt_pack', 'region_profile', 'open_vocab_set', 'ingest_profile', 'vlm_endpoint',
        'serving_profile', 'cluster_profile', 'assist_loop_preset', 'near_dup_profile',
        'culling_profile', 'memories_profile', 'meaning_set', 'memories_ranking',
        'library_automation',
    ),
    ('jobs', 'ck_jobs_pause_reason'): (
        'user', 'audit', 'budget', 'project_paused', 'vlm_unavailable', 'queue_paused',
    ),
}  # fmt: skip

# the closed lists as the revisions before 0031 left them (the downgrade restores them)
PREVIOUS_LISTS = {
    ('analysers', 'ck_analysers_kind'): CLOSED_LISTS['analysers', 'ck_analysers_kind'][:-2],
    ('config_documents', 'ck_config_documents_kind'): CLOSED_LISTS[
        'config_documents', 'ck_config_documents_kind'
    ][:-1],
    ('jobs', 'ck_jobs_pause_reason'): CLOSED_LISTS['jobs', 'ck_jobs_pause_reason'][:-1],
}

# closed lists written beside a new column or inside a new table: (table, check name) -> the values
COLUMN_CHECKS = {
    ('photo_capture', 'ck_photo_capture_projection'): ('equirectangular',),
    ('near_dup_groups', 'ck_near_dup_groups_reason'): ('near_copy', 'edited_copy'),
}
TABLE_CHECKS = {
    ('library_health_findings', 'ck_library_health_findings_kind'): (
        'unknown_file', 'missing_original', 'checksum_mismatch', 'orphan_derived', 'root_unmounted',
    ),
    ('queue_controls', 'ck_queue_controls_queue'): (
        'jobs', 'interactive', 'periodic', 'arbiter', 'open_vocab', 'autolabel', 'assist_loop',
        'gpu_train', 'gpu_export', 'gpu_eval', 'cluster', 'library', 'media_remux',
        'media_transcode', 'media_render',
    ),
    ('library_import_items', 'ck_library_import_items_source_kind'): ('takeout', 'immich'),
    ('library_import_items', 'ck_library_import_items_subject_kind'): (
        'photo', 'album', 'person',
    ),
}  # fmt: skip

# the claim kinds the revision adds to the catalogue
CLAIM_KINDS = ('person_pinned_set',)
