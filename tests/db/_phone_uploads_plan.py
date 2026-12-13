"""The objects of revision 0091_phone_uploads (lane v8-phone-async-store; plan ``docs/design/phone_async_ingest_plan.md``
section 5.1), written by hand.

Written out, not read from the models or the migration, so a model and a migration that drift together still fail.
``tests/storage/test_migration_0091_phone_uploads_offline.py`` compares the revision and the model with these facts;
``_storage_plan.py`` and ``test_schema_matches_plan.py`` merge them into the whole-schema comparisons of the migrated
database (pending the wave run).
"""

from __future__ import annotations


TABLES = {'phone_uploads'}
UNPROTECTED: set[str] = set()

COLUMNS = {
    'phone_uploads': (
        'upload_key', 'project_id', 'device_key', 'role', 'content_sha256', 'imohash', 'size_bytes',
        'kept_key', 'extension', 'image_id', 'of_image_id', 'local_ref', 'client_name', 'state', 'due_at',
        'job_id', 'crashes', 'last_error_code', 'last_error_message', 'created_at', 'updated_at',
    ),
}  # fmt: skip

UNIQUE_CONSTRAINTS = {'uq_phone_uploads_content'}
PARTIAL_INDEXES = {
    'uq_phone_uploads_original_id',
    'ix_phone_uploads_due',
    'ix_phone_uploads_waiting',
    'ix_phone_uploads_processing',
    'ix_phone_uploads_device_key',
}
PLAIN_INDEXES = {'ix_phone_uploads_device'}
POLICIES = {('phone_uploads', 'p_phone_uploads_project')}

# (table, column, referenced table, ON DELETE) as PostgreSQL stores it: c cascade, n set null, a no action
FOREIGN_KEYS = {
    ('phone_uploads', 'project_id', 'projects', 'c'),
    ('phone_uploads', 'device_key', 'phone_devices', 'n'),
}

NAMED_CHECKS = {
    'ck_phone_uploads_role',
    'ck_phone_uploads_content_sha256',
    'ck_phone_uploads_imohash',
    'ck_phone_uploads_size_bytes',
    'ck_phone_uploads_state',
    'ck_phone_uploads_original_id',
    'ck_phone_uploads_member_of',
    'ck_phone_uploads_waiting_member',
    'ck_phone_uploads_failed_code',
    'ck_phone_uploads_crashes',
    'ck_phone_uploads_client_name',
    'ck_phone_uploads_last_error_message',
}

ROLES = ('original', 'edited', 'recipe', 'motion')
STATES = ('queued', 'waiting', 'processing', 'failed')
