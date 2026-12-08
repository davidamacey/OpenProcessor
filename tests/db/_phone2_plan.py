"""The objects of revision 0048_phone_features (chapter 17, lane B17), written by hand from INTERFACE section 4.

Written out from the interface file, not read from the models or the migration, so a model and a migration that
drift together still fail. ``tests/storage/test_phone2_schema_offline.py`` compares the models and the rendered
revision with the same facts; ``test_schema_matches_plan.py`` and ``test_storage_schema_matches_plan.py`` merge these
sets into the whole-schema comparisons and compare the migrated database; ``test_phone2_plans.py`` reads the plans of
the statements.
"""

from __future__ import annotations


TABLES = {'phone_hints', 'memory_title_drafts'}

COLUMNS = {
    'phone_hints': ('photo_key', 'kind', 'project_id', 'device_key', 'model', 'payload', 'at'),
    'memory_title_drafts': (
        'memory_entity_key', 'project_id', 'device_key', 'draft', 'facts_revision', 'state', 'at',
    ),
}  # fmt: skip

# ``photo_capture`` gains the HDR kind, appended last
ADDED_COLUMNS = {'photo_capture': ('hdr_kind',)}

# foreign keys no key leads with: the cascade of a deleted project, and the SET NULL of a forgotten phone
PLAIN_INDEXES = {'ix_phone_hints_project_id', 'ix_memory_title_drafts_project_id'}
PARTIAL_INDEXES = {'ix_phone_hints_device_key', 'ix_memory_title_drafts_device_key'}

NAMED_CHECKS = {
    'ck_phone_hints_kind', 'ck_phone_hints_payload', 'ck_phone_hints_payload_size',
    'ck_memory_title_drafts_draft', 'ck_memory_title_drafts_state', 'ck_photo_capture_hdr_kind',
}  # fmt: skip

POLICIES = {(t, f'p_{t}_project') for t in TABLES}

# (table, column, referenced table, ON DELETE) as PostgreSQL stores it: c cascade, n set null
FOREIGN_KEYS = {(t, 'project_id', 'projects', 'c') for t in TABLES} | {
    ('phone_hints', 'photo_key', 'photos', 'c'),
    ('phone_hints', 'device_key', 'phone_devices', 'n'),
    ('memory_title_drafts', 'memory_entity_key', 'entities', 'c'),
    ('memory_title_drafts', 'device_key', 'phone_devices', 'n'),
}

# the cross-library read of the marks of shared albums (a definer function), owned by the migration role
FUNCTIONS = {'op_phone_shared_marks'}
