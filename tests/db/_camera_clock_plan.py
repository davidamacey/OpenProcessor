"""The objects of revision 0088_camera_clocks (plan 17, card CQ12), written by hand.

Written out, not read from the models or the migration, so a model and a migration that drift together still fail.
``tests/storage/test_migration_0088_camera_clocks_offline.py`` compares the revision and the models with these sets;
``_storage_plan.py`` and ``test_schema_matches_plan.py`` merge them into the whole-schema comparisons of the migrated
database (pending the wave run).
"""

from __future__ import annotations


TABLES = {'camera_clocks'}
UNPROTECTED: set[str] = set()

COLUMNS = {
    'camera_clocks': (
        'camera_clock_key', 'project_id', 'camera_key', 'raw_from', 'raw_to', 'offset_seconds',
        'created_by', 'created_at',
    ),
}  # fmt: skip

# the stored digest of a body's key, appended to ``photo_capture``
ADDED_COLUMNS = {'photo_capture': ('camera_digest',)}

# the unique index leads with the project and the body (``NULLS NOT DISTINCT``, so one whole-time segment per body);
# the digest index of photo_capture is a partial index of the generated digest column, built concurrently on the filled table
PLAIN_INDEXES = {'uq_camera_clocks_segment'}
PARTIAL_INDEXES = {'ix_photo_capture_camera_digest'}
NULLS_NOT_DISTINCT = {'uq_camera_clocks_segment'}
POLICIES = {('camera_clocks', 'p_camera_clocks_project')}

# (table, column, referenced table, ON DELETE) as PostgreSQL stores it: c cascade, n set null, a no action
FOREIGN_KEYS = {('camera_clocks', 'project_id', 'projects', 'c')}

NAMED_CHECKS = {'ck_camera_clocks_offset', 'ck_camera_clocks_range'}
MAX_OFFSET_SECONDS = 31_622_400  # 366 days
