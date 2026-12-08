"""What revision 0029 changes: the event or trip an event or trip memory is made from, as a typed reference.

``memory_details.event_entity_key`` replaces the string ``reasons->>'subject' = 'event:<key>'`` as the way to find
the event of a memory. ``ON DELETE SET NULL``: deleting the event never deletes the memory. The column is added
null (PostgreSQL 18 ALTER TABLE: no table rewrite), then filled from the stored subject, then indexed.
The migration role has ``BYPASSRLS`` (``src/db/roles.py``), so the backfill sees every project's rows.
"""

from __future__ import annotations


UP_STATEMENTS: tuple[str, ...] = (
    (
        'ALTER TABLE memory_details ADD COLUMN event_entity_key bigint NULL '
        'CONSTRAINT fk_memory_details_event_entity_key_entities '
        'REFERENCES entities(entity_key) ON DELETE SET NULL'
    ),
)

# The subject of an event or trip memory is ``<kind>:<entity key>``; only a subject of exactly that shape whose
# entity still exists, of the same kind and project, is carried over (the join is the foreign key's check).
BACKFILL = (
    'UPDATE memory_details d SET event_entity_key = e.entity_key FROM entities e '
    "WHERE d.kind IN ('event', 'trip') AND starts_with(d.reasons->>'subject', d.kind || chr(58)) "
    "AND e.entity_key = CAST(substring(d.reasons->>'subject' FROM '^[a-z]+[:]([0-9]{1,18})$') AS bigint) "
    'AND e.kind = d.kind AND e.project_id = d.project_id'
)

# The pin of the events job reads memories by event key (``PINNED_SQL``), and the ``SET NULL`` of a deleted event
# probes them by the same key; the index is partial because every kind but ``event`` and ``trip`` leaves it null.
INDEX = (
    'CREATE INDEX ix_memory_details_event ON memory_details (event_entity_key) '
    'WHERE event_entity_key IS NOT NULL'
)

DOWN_STATEMENTS: tuple[str, ...] = (
    # the column takes its foreign key and its index with it
    'ALTER TABLE memory_details DROP COLUMN event_entity_key',
)
