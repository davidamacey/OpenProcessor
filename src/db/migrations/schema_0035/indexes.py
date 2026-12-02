"""The indexes of revision 0035, each with the statement of INTERFACE section 4 (chapter 12) that needs it.

All are built in the revision's transaction, not concurrently: the tables are created by the same revision and
are empty (``CREATE INDEX CONCURRENTLY`` cannot run in the transaction that creates the table, and an empty
table needs no lock-free build; PostgreSQL 18 CREATE INDEX). The unique keys ``uq_print_documents_print_id``
(P2, one document by wire id) and ``uq_print_outputs_output_id``, and the primary key of ``print_members`` (P3,
the members of a document), are in ``tables.py``. The last block is foreign-key indexes no statement reads
(15a section 1): erasing an entity or a job, or a project, must not scan the child table.
"""

from __future__ import annotations


INDEXES: tuple[str, ...] = (
    # P1 (lane L-PD): the list of documents, newest first, keyset ``print_key < :after``
    'CREATE INDEX ix_print_documents_recent ON print_documents (project_id, print_key DESC)',
    # P4 (lane L-PX): the documents that hold any of a set of photos (erasure, staleness)
    'CREATE INDEX ix_print_members_photo ON print_members (photo_key)',
    # P5 (lanes L-PD, L-PX): the newest output of a document
    'CREATE INDEX ix_print_outputs_document ON print_outputs (print_key, output_key DESC)',
    # P6 (lane L-PX): the sweep of superseded and stale files, the done outputs whose file is still stored
    (
        'CREATE INDEX ix_print_outputs_file ON print_outputs (project_id, output_key) '
        "WHERE status = 'done' AND file_deleted_at IS NULL"
    ),
    # foreign keys that no key leads with: the SET NULL of a deleted entity and of a deleted job, and the
    # project column of the table whose primary key is the document
    (
        'CREATE INDEX ix_print_documents_source_entity_key ON print_documents (source_entity_key) '
        'WHERE source_entity_key IS NOT NULL'
    ),
    ('CREATE INDEX ix_print_documents_job_id ON print_documents (job_id) WHERE job_id IS NOT NULL'),
    'CREATE INDEX ix_print_members_project_id ON print_members (project_id)',
)
