"""The objects of revision 0034_library_backup (chapter 11, lane B11), written by hand from INTERFACE section 3.

Written out from the interface file, not read from the models or the migration, so a model and a migration
that drift together still fail. ``tests/storage/test_backup_schema_offline.py`` compares the models and the
rendered revision with the same facts; ``test_schema_matches_plan.py`` and ``test_storage_schema_matches_plan.py``
merge these sets into the whole-schema comparisons and compare the migrated database; ``test_backup_schema.py``
proves what only a server can answer.

Both tables are deployment-wide: no ``project_id``, no row-level security, in the pattern of ``queue_controls``.
"""

from __future__ import annotations


TABLES = {'backup_targets', 'backup_runs'}

# neither table holds a photo or names a project: the application role reaches them through its grant on the schema
UNPROTECTED = {'backup_targets', 'backup_runs'}

COLUMNS = {
    'backup_targets': (
        'target_key', 'target_id', 'name', 'kind', 'repository', 'enabled', 'time_zone',
        'schedule_hour', 'every_hours', 'keep_daily', 'keep_weekly', 'keep_monthly',
        'include_originals', 'include_state_files', 'include_promoted_models',
        'include_install_files', 'include_sources', 'verify_every_days', 'check_next_group',
        'check_groups', 'created_at', 'updated_at',
    ),
    'backup_runs': (
        'run_key', 'run_id', 'target_key', 'job_id', 'kind', 'status', 'started_at', 'finished_at',
        'db_snapshot', 'files_snapshots', 'schema_revision', 'manifest', 'bytes_added', 'error_code',
        'verified_at', 'verify', 'forgotten_at', 'detail',
    ),
}  # fmt: skip

UNIQUE_CONSTRAINTS = {
    'uq_backup_targets_target_id',
    'uq_backup_targets_name',
    'uq_backup_runs_run_id',
}

# indexes with a WHERE; the statement each serves (R1 to R4) is in schema_0034/indexes.py
PARTIAL_INDEXES = {
    'ix_backup_runs_points',  # R2, a target's restore points
    'ix_backup_runs_verified',  # R3, the newest verified run of a target
    'uq_backup_runs_snapshot',  # R4, the reconcile upsert by snapshot id
    # the SET NULL of a deleted job: no key leads with it, no statement reads it
    'ix_backup_runs_job_id',
}  # fmt: skip
PLAIN_INDEXES = {'ix_backup_runs_target'}  # R1, a target's runs, newest first
NULLS_NOT_DISTINCT: set[str] = set()

POLICIES: set[tuple[str, str]] = set()

# (table, column, referenced table, ON DELETE) as PostgreSQL stores it: c cascade, n set null
FOREIGN_KEYS = {
    ('backup_runs', 'target_key', 'backup_targets', 'c'),
    ('backup_runs', 'job_id', 'jobs', 'n'),
}

NAMED_CHECKS = {
    'ck_backup_targets_name_format', 'ck_backup_targets_kind',
    'ck_backup_targets_repository_no_credentials', 'ck_backup_targets_schedule_hour',
    'ck_backup_targets_every_hours', 'ck_backup_targets_keep_daily',
    'ck_backup_targets_keep_weekly', 'ck_backup_targets_keep_monthly',
    'ck_backup_targets_verify_every_days', 'ck_backup_targets_check_group',
    'ck_backup_runs_kind', 'ck_backup_runs_status',
    # the closed lists the revision widens (a later revision alters them again)
    'ck_queue_controls_queue', 'ck_library_import_items_source_kind',
}  # fmt: skip
