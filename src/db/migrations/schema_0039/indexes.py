"""The indexes of revision 0039, each with the statement of chapter 16 INTERFACE section 4 that needs it.

All are built in the revision's transaction, not concurrently: the tables are new, and ``phone_sync_marks``
is filled by the backfill of the same transaction, which holds the writers of every marked table off until
the commit (``CREATE TRIGGER``); built after that commit, the triggers' "album member marks of these photos"
would run without their index meanwhile. Each is built after the backfill, so it is sorted once (PostgreSQL 18
CREATE INDEX, https://www.postgresql.org/docs/18/sql-createindex.html; partial indexes,
https://www.postgresql.org/docs/18/indexes-partial.html).
"""

from __future__ import annotations


INDEXES: tuple[str, ...] = (
    # S1 (lane L-SF): one feed page of one kind, marks after the ack and below the horizon, in cursor order
    'CREATE INDEX ix_phone_sync_marks_feed ON phone_sync_marks (project_id, kind, sync_xid, key1, key2)',
    # S8 (lane L-SF): the prune walks a library's tombstones from the oldest transaction
    (
        'CREATE INDEX ix_phone_sync_marks_pruned ON phone_sync_marks (project_id, sync_xid) '
        'WHERE deleted'
    ),
    # the triggers (schema_0039/phone_marks.py): the album member marks of the photos a statement marked
    (
        'CREATE INDEX ix_phone_sync_marks_member_photo ON phone_sync_marks (project_id, key2) '
        'WHERE kind = 3'
    ),
    # S6 (lane L-DV): the Phones list, keyset on (last_seen_at, device_key), newest first
    (
        'CREATE INDEX ix_phone_devices_seen ON phone_devices '
        '(project_id, last_seen_at DESC, device_key DESC)'
    ),
)
