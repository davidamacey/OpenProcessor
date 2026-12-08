"""The objects of revision 0039_phone_sync (chapter 16, lane B16), written by hand from INTERFACE section 4.

Written out from the interface file, not read from the models or the migration, so a model and a migration
that drift together still fail. ``tests/storage/test_phone_schema_offline.py`` compares the models and the
rendered revision with the same facts; ``test_schema_matches_plan.py`` and ``test_storage_schema_matches_plan.py``
merge these sets into the whole-schema comparisons and compare the migrated database; ``test_phone_plans.py``
reads the plans of the statements.
"""

from __future__ import annotations


TABLES = {
    'phone_devices', 'phone_sync_checkpoints', 'phone_sync_marks', 'phone_connect_codes',
    'phone_sync_floors',
}  # fmt: skip

UNPROTECTED: set[str] = set()

COLUMNS = {
    'phone_devices': (
        'device_key', 'project_id', 'device_id', 'credential_ref', 'name', 'platform', 'os_version',
        'app_version', 'created_at', 'last_seen_at', 'last_backup_at', 'backed_up', 'waiting', 'failed',
        'last_error', 'settings',
    ),
    'phone_sync_checkpoints': (
        'device_key', 'project_id', 'kind', 'ack_xid', 'ack_key1', 'ack_key2', 'updated_at',
    ),
    'phone_sync_marks': (
        'project_id', 'kind', 'key1', 'key2', 'wire1', 'wire2', 'deleted', 'sync_xid',
    ),
    'phone_connect_codes': (
        'code_sha256', 'user_key', 'project_id', 'device_name', 'platform', 'challenge', 'state',
        'expires_at', 'used_at',
    ),
    'phone_sync_floors': ('project_id', 'pruned_below'),
}  # fmt: skip

UNIQUE_CONSTRAINTS = {'uq_phone_devices_device_id'}

# indexes with a WHERE; the statement each serves (S1 to S11) is in schema_0039/indexes.py
PARTIAL_INDEXES = {
    'ix_phone_sync_marks_pruned',  # S8, the prune walks a library's tombstones from the oldest transaction
    'ix_phone_sync_marks_member_photo',  # the trigger that marks the album members of a photo
}  # fmt: skip
PLAIN_INDEXES = {
    'ix_phone_sync_marks_feed',  # S1, one feed page of one kind in cursor order
    'ix_phone_devices_seen',  # S6, the Phones list, newest first
    # foreign keys that no key leads with: the cascade of a deleted project
    'ix_phone_sync_checkpoints_project_id', 'ix_phone_connect_codes_project_id',
}  # fmt: skip
NULLS_NOT_DISTINCT: set[str] = set()

POLICIES = {(t, f'p_{t}_project') for t in TABLES}

# (table, column, referenced table, ON DELETE) as PostgreSQL stores it: c cascade
FOREIGN_KEYS = {(t, 'project_id', 'projects', 'c') for t in TABLES} | {
    ('phone_sync_checkpoints', 'device_key', 'phone_devices', 'c'),
}

NAMED_CHECKS = {
    'ck_phone_devices_platform', 'ck_phone_devices_last_error', 'ck_phone_sync_checkpoints_kind',
    'ck_phone_sync_marks_kind', 'ck_phone_sync_marks_member', 'ck_phone_connect_codes_code_sha256',
    'ck_phone_connect_codes_device_name', 'ck_phone_connect_codes_platform',
    'ck_phone_connect_codes_challenge',
    # the closed list the revision widens (a later revision alters it again)
    'ck_library_import_items_source_kind',
}  # fmt: skip

FUNCTIONS = {
    'phone_marks_photo_state', 'phone_marks_photo_exclusions', 'phone_marks_face_state',
    'phone_marks_faces', 'phone_marks_photo_derivatives', 'phone_marks_library_videos',
    'phone_marks_photo_capture', 'phone_marks_photo_places', 'phone_marks_photo_files',
    'phone_marks_analysis_ledger', 'phone_marks_exclusion_candidates', 'phone_marks_item_state',
    'phone_marks_photo_search', 'phone_marks_photos', 'phone_marks_entity_state',
    'phone_marks_entities', 'phone_marks_membership_state',
}  # fmt: skip

# a statement-level AFTER trigger for each watched table and event, with transition tables: the table's
# events (INTERFACE section 4, "the marks")
WATCHED = {
    'photo_state': ('insert', 'update'),
    'photo_exclusions': ('insert', 'update', 'delete'),
    'face_state': ('insert', 'update', 'delete'),
    'faces': ('insert', 'delete'),
    'photo_derivatives': ('insert', 'update'),
    'library_videos': ('insert', 'update'),
    'photo_capture': ('insert', 'update'),
    'photo_places': ('insert', 'update', 'delete'),
    'photo_files': ('insert', 'update', 'delete'),
    'analysis_ledger': ('insert', 'update'),
    'exclusion_candidates': ('insert', 'update', 'delete'),
    'item_state': ('insert', 'update', 'delete'),
    'photo_search': ('insert', 'update', 'delete'),
    'photos': ('update', 'delete'),
    'entity_state': ('insert', 'update'),
    'entities': ('delete',),
    'membership_state': ('insert', 'update', 'delete'),
}  # fmt: skip
TRIGGERS = {
    (table, f'phone_marks_{event}') for table, events in WATCHED.items() for event in events
}
