"""The objects of revision 0035_prints_books (chapter 12, lane B12), written by hand from INTERFACE section 4.

Written out from the interface file, not read from the models or the migration, so a model and a
migration that drift together still fail. ``tests/storage/test_prints_schema_offline.py`` compares the models
and the rendered revision with these sets; ``test_schema_matches_plan.py`` and
``test_storage_schema_matches_plan.py`` merge them into the whole-schema comparisons and compare the migrated
database; ``test_prints_schema.py`` proves what only a server can answer.
"""

from __future__ import annotations


TABLES = {'print_documents', 'print_members', 'print_outputs'}

UNPROTECTED: set[str] = set()

# in the order the migration creates them
CREATION_ORDER = ('print_documents', 'print_members', 'print_outputs')

COLUMNS = {
    'print_documents': (
        'print_key', 'project_id', 'print_id', 'kind', 'title', 'source_kind', 'source_entity_key',
        'source_body', 'profile_id', 'page_size_id', 'options', 'layout', 'revision', 'state',
        'job_id', 'n_photos', 'created_at', 'updated_at',
    ),
    'print_members': ('print_key', 'photo_key', 'project_id'),
    'print_outputs': (
        'output_key', 'project_id', 'output_id', 'print_key', 'layout_revision', 'media', 'status',
        'job_id', 'output_key_store', 'size_bytes', 'page_count', 'report', 'created_at',
        'file_deleted_at',
    ),
}  # fmt: skip

UNIQUE_CONSTRAINTS = {'uq_print_documents_print_id', 'uq_print_outputs_output_id'}

# indexes with a WHERE; the statement each serves (INTERFACE section 4) is in schema_0035/indexes.py
PARTIAL_INDEXES = {
    'ix_print_outputs_file',  # P6, the sweep of superseded and stale files
    # foreign keys that no key leads with: the SET NULL of a deleted entity and of a deleted job
    'ix_print_documents_source_entity_key', 'ix_print_documents_job_id',
}  # fmt: skip
PLAIN_INDEXES = {
    'ix_print_documents_recent',  # P1, the list of documents, newest first
    'ix_print_members_photo',  # P4, the documents that hold any of a set of photos
    'ix_print_outputs_document',  # P5, the newest output of a document
    'ix_print_members_project_id',  # the project column of the table whose key is the document
}  # fmt: skip
NULLS_NOT_DISTINCT: set[str] = set()

POLICIES = {(t, f'p_{t}_project') for t in TABLES}

# (table, column, referenced table, ON DELETE) as PostgreSQL stores it: c cascade, n set null
FOREIGN_KEYS = {
    ('print_documents', 'project_id', 'projects', 'c'),
    ('print_documents', 'source_entity_key', 'entities', 'n'),
    ('print_documents', 'job_id', 'jobs', 'n'),
    ('print_members', 'print_key', 'print_documents', 'c'),
    ('print_members', 'photo_key', 'photos', 'c'),
    ('print_members', 'project_id', 'projects', 'c'),
    ('print_outputs', 'project_id', 'projects', 'c'),
    ('print_outputs', 'print_key', 'print_documents', 'c'),
}

NAMED_CHECKS = {
    'ck_print_documents_kind', 'ck_print_documents_source_kind', 'ck_print_documents_state',
    'ck_print_outputs_media', 'ck_print_outputs_status',
}  # fmt: skip

# closed lists written inside a new table: (table, check name) -> the values
TABLE_CHECKS = {
    ('print_documents', 'ck_print_documents_kind'): (
        'book', 'calendar', 'prints', 'collage', 'contact_sheet',
    ),
    ('print_documents', 'ck_print_documents_source_kind'): (
        'memory', 'album', 'range', 'selection',
    ),
    ('print_documents', 'ck_print_documents_state'): ('laying_out', 'draft', 'failed'),
    ('print_outputs', 'ck_print_outputs_media'): ('pdf', 'zip'),
    ('print_outputs', 'ck_print_outputs_status'): ('queued', 'running', 'done', 'failed'),
}  # fmt: skip
