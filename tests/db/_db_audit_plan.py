"""Revision 0055's indexes, written out by hand from the database query audit of 2026-12-05 (the findings are
named in the revision's docstring).

``FOREIGN_KEY_INDEXES`` are the foreign keys the revision indexes, ``(table, column, nullable)``: a nullable column
gets a partial index ``WHERE <column> IS NOT NULL`` (the repository's rule), a ``NOT NULL`` one a plain index. The
other indexes read one statement each (see the revision). ``test_schema_matches_plan`` merges the sets below; the
offline revision test compares them with the rendered statements and the models.
"""

from __future__ import annotations


FOREIGN_KEY_INDEXES = {
    ('api_keys', 'project_id', True),
    ('auth_flows', 'session_key', True),
    ('cluster_activation_events', 'project_id', False),
    ('cluster_calibrations', 'project_id', False),
    ('config_documents', 'cloned_from_id', True),
    ('jobs', 'parent_job_id', True),
    ('stream_worker_claims', 'project_id', False),
    ('bakeoff_runs', 'project_id', False),
    ('combine_runs', 'target_project_id', False),
    ('dataset_exports', 'job_id', True),
    ('dataset_exports', 'project_id', False),
    ('dataset_uploads', 'extract_job_id', True),
    ('dataset_uploads', 'project_id', False),
    ('embedding_spaces', 'built_by_job_id', True),
    ('events', 'job_id', True),
    ('gpu_reservations', 'holder_job_id', False),
    ('ingest_source_files', 'job_id', True),
    ('near_dup_pending', 'claimed_by_job_id', True),
    ('projection_states', 'job_id', True),
    ('vlm_usage_hourly', 'endpoint_config_id', False),
    ('assist_loop_runs', 'preset_config_id', True),
    ('cluster_partitions', 'calibration_id', True),
    ('cluster_partitions', 'job_id', True),
    ('cluster_partitions', 'profile_config_id', True),
    ('cluster_partitions', 'parent_partition_id', True),
    ('combine_sources', 'source_project_id', True),
    ('config_activations', 'config_id', False),
    ('dataset_imports', 'undo_job_id', True),
    ('dataset_imports', 'project_id', False),
    ('dataset_imports', 'upload_id', True),
    ('embedding_evaluation_runs', 'job_id', True),
    ('embedding_evaluation_runs', 'project_id', False),
    ('embedding_evaluation_runs', 'baseline_space_id', False),
    ('embedding_evaluation_runs', 'candidate_space_id', False),
    ('embedding_reindex_runs', 'project_id', False),
    ('embedding_reindex_runs', 'space_id', False),
    ('near_dup_runs', 'profile_config_id', True),
    ('near_dup_runs', 'parent_run_id', True),
    ('near_dup_runs', 'job_id', True),
    ('region_text_runs', 'job_id', True),
    ('region_text_runs', 'profile_config_id', True),
    ('training_runs', 'project_id', False),
    ('cluster_activations', 'serving_partition_id', False),
    ('cluster_activations', 'pending_partition_id', True),
    ('cluster_identities', 'last_partition_id', True),
    ('cluster_identities', 'project_id', False),
    ('cluster_identities', 'first_partition_id', True),
    ('holdout_freezes', 'near_dup_item_run_id', True),
    ('holdout_freezes', 'project_id', False),
    ('holdout_freezes', 'near_dup_image_run_id', True),
    ('label_operations', 'job_id', True),
    ('assist_loop_nodes', 'label_op_id', True),
    ('assist_loop_reviews', 'label_op_id', True),
    ('holdout_near_dup_moves', 'freeze_id', True),
    ('holdout_near_dup_moves', 'run_id', True),
    ('model_engines', 'model_id', False),
    ('model_engines', 'build_job_id', True),
    ('model_shares', 'consumer_project_id', False),
    ('partition_clusters', 'cluster_uid', False),
    ('promotions', 'job_id', True),
    ('promotions', 'model_id', False),
    ('promotions', 'project_id', False),
}  # fmt: skip

PARTIAL_INDEXES = {f'ix_{t}_{c}' for t, c, nullable in FOREIGN_KEY_INDEXES if nullable} | {
    'ix_jobs_open',
    'ix_jobs_paused',
}
PLAIN_INDEXES = {f'ix_{t}_{c}' for t, c, nullable in FOREIGN_KEY_INDEXES if not nullable} | {
    'ix_item_state_project_key',
    'ix_photo_capture_project_key',
    'ix_faces_project_key',
    'ix_geo_places_admin1',
    'ix_jobs_finished_at',
}

# the foreign-key index of ``photo_capture.project_id`` is the first column of ``ix_photo_capture_project_key``
DROPPED_INDEXES = {'ix_photo_capture_project_id'}

# Tables no row of which is ever deleted: a foreign key that points at one is never looked up by a delete, so it needs
# no index (``users`` by the trigger ``users_never_deleted``, the others are shipped catalogues).
NEVER_DELETED = {'users', 'analysers', 'claim_kinds', 'embedding_model_versions'}
