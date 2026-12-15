"""Revisions 0098_drop_unused_schema and 0099_drop_unbuilt_research, written out by hand from plan 24 card Q6: what
each drops.

The whole-schema tests take these out of the sets earlier revisions planned; the offline revision tests compare them
with the rendered statements and the models.
"""

from __future__ import annotations


DROPPED_TABLES = {'upgrade_runs'}

DROPPED_COLUMNS = {
    'model_engines': (
        'engine_sha256',
        'cuda_graphs',
        'parity_ref',
        'parity_report_key',
        'engine_storage_key',
        'build_job_id',
    ),
    'gpu_devices': ('cuda_index',),
    'cluster_partitions': ('peak_vram_mb',),
    'near_dup_runs': ('summaries_named_at',),
    'claims': ('subject_key_hint',),
}

# taken with their table or column
DROPPED_INDEXES = {'uq_upgrade_step_done', 'ix_model_engines_build_job_id'}
DROPPED_FOREIGN_KEYS = {('model_engines', 'build_job_id', 'jobs', 'n')}
DROPPED_FOREIGN_KEY_INDEXES = {('model_engines', 'build_job_id', True)}

# 0099: the research seams no feature was built on (the coordinator's decision of the Q6 drop list)
DROPPED_TABLES_0099 = {
    'cluster_calibrations',
    'cluster_backend_validations',
    'embedding_evaluation_runs',
}
DEPLOYMENT_TABLES_0099 = {'cluster_backend_validations'}  # no project column, no row-level security

DROPPED_COLUMNS_0099 = {
    'cluster_partitions': ('calibration_id', 'n_review', 'n_unassigned'),
    'cluster_memberships': ('state',),
    'cluster_identities': ('name_source', 'anchored_at', 'anchored_by', 'promoted_class_id'),
    'assist_loop_runs': ('preset_config_id', 'preset_revision'),
    'config_activation_events': ('by_user_key',),
}

DROPPED_FUNCTIONS_0099 = {'cluster_calibrations_immutable'}
DROPPED_TRIGGERS_0099 = {('cluster_calibrations', 'cluster_calibrations_immutable')}
DROPPED_POLICIES_0099 = {
    ('cluster_calibrations', 'p_cluster_calibrations_project'),
    ('embedding_evaluation_runs', 'p_embedding_evaluation_runs_project'),
}
DROPPED_CHECKS_0099 = {
    'ck_cluster_calibrations_kind',
    'ck_cluster_calibrations_level',
    'ck_cluster_calibrations_target',
    'ck_cluster_memberships_state',
    'ck_cluster_memberships_unassigned_iff_no_cluster',
    'ck_cluster_identities_anchored_pair',
    'ck_cluster_identities_name_source',
    'ck_assist_loop_runs_preset_pair',
    'ck_embedding_evaluation_runs_distinct_spaces',
    'ck_embedding_evaluation_runs_protocol',
    'ck_embedding_evaluation_runs_verdict',
}
DROPPED_FOREIGN_KEYS_0099 = {
    ('cluster_calibrations', 'project_id', 'projects', 'c'),
    ('cluster_partitions', 'calibration_id', 'cluster_calibrations', 'a'),
    ('cluster_identities', 'project_id', 'project_classes', 'a'),
    ('assist_loop_runs', 'preset_config_id', 'config_revisions', 'a'),
    ('config_activation_events', 'by_user_key', 'users', 'a'),
    ('embedding_evaluation_runs', 'project_id', 'projects', 'c'),
    ('embedding_evaluation_runs', 'job_id', 'jobs', 'n'),
    ('embedding_evaluation_runs', 'baseline_space_id', 'embedding_spaces', 'c'),
    ('embedding_evaluation_runs', 'candidate_space_id', 'embedding_spaces', 'c'),
}
DROPPED_FOREIGN_KEY_INDEXES_0099 = {
    ('cluster_calibrations', 'project_id', False),
    ('cluster_partitions', 'calibration_id', True),
    ('assist_loop_runs', 'preset_config_id', True),
    ('embedding_evaluation_runs', 'job_id', True),
    ('embedding_evaluation_runs', 'project_id', False),
    ('embedding_evaluation_runs', 'baseline_space_id', False),
    ('embedding_evaluation_runs', 'candidate_space_id', False),
}
DROPPED_INDEXES_0099 = {f'ix_{t}_{c}' for t, c, _ in DROPPED_FOREIGN_KEY_INDEXES_0099}
