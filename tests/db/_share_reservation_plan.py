"""The objects of revision 0115_share_upload_reservations (``docs/design/share_upload_reservations_plan.md``),
written by hand.

Written out, not read from the models or the migration, so a model and a migration that drift together still fail.
``tests/storage/test_migration_0115_share_reservations_offline.py`` compares the revision and the model with these
sets; ``_storage_plan.py`` and ``test_schema_matches_plan.py`` merge them into the whole-schema comparisons of the
migrated database.
"""

from __future__ import annotations


TABLES = {'share_upload_reservations'}
UNPROTECTED: set[str] = set()

COLUMNS = {
    'share_upload_reservations': (
        'reservation_key', 'project_id', 'link_key', 'files', 'bytes', 'created_at',
    ),
}  # fmt: skip

PARTIAL_INDEXES: set[str] = set()
PLAIN_INDEXES = {
    'ix_share_upload_reservations_link',  # the sum of a link's live rows, the cascade of a link
    'ix_share_upload_reservations_created_at',  # the sweep
    'ix_share_upload_reservations_project_id',  # the cascade of a library
}
POLICIES = {('share_upload_reservations', 'p_share_upload_reservations_project')}

# (table, column, referenced table, ON DELETE) as PostgreSQL stores it: c cascade, n set null, a no action
FOREIGN_KEYS = {
    ('share_upload_reservations', 'project_id', 'projects', 'c'),
    ('share_upload_reservations', 'link_key', 'share_links', 'c'),
}

NAMED_CHECKS = {
    'ck_share_upload_reservations_files',
    'ck_share_upload_reservations_bytes',
}
