"""What revision 0034 changes in tables that exist: two closed lists get one word each.

``queue_controls.queue`` gains the queue ``backup`` and ``library_import_items.source_kind`` gains
``apple_photos``. The old lists are frozen here (``schema_0031.tables`` holds what 0031 wrote), so a later
change to a model constant does not change this revision.
"""

from __future__ import annotations

from src.db.migrations.schema_0020.changes import swap_check
from src.db.migrations.schema_0031.tables import IMPORT_SOURCE_KINDS_0031, QUEUE_NAMES_0031


QUEUE_NAMES_0033 = (*QUEUE_NAMES_0031, 'gpu_probe')
"""The list chapter S's ``0033_probe_queue`` wrote, the revision 0034 chains on (frozen here)."""
QUEUE_NAMES_0034 = (*QUEUE_NAMES_0033, 'backup')
"""``TaskQueues.ALL`` as 0034 saw it."""
IMPORT_SOURCE_KINDS_0034 = (*IMPORT_SOURCE_KINDS_0031, 'apple_photos')
"""``IMPORT_SOURCE_KINDS`` as 0034 saw it (chapter 16's ``0039_phone_sync`` appends ``phone``)."""

# (table, constraint name, column, the new list, the previous list)
CLOSED_LISTS: tuple[tuple[str, str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    ('queue_controls', 'queue', 'queue', QUEUE_NAMES_0034, QUEUE_NAMES_0033),
    (
        'library_import_items',
        'source_kind',
        'source_kind',
        IMPORT_SOURCE_KINDS_0034,
        IMPORT_SOURCE_KINDS_0031,
    ),
)

# A pause row of the new queue is only a flag, so it goes and the old check is restored valid. An item
# imported from the new source is a person's record: its row stays and the old check returns ``NOT VALID``
# (PostgreSQL 18, ALTER TABLE, ``ADD CONSTRAINT ... NOT VALID``).
DELETE_NEW_QUEUE_ROWS = "DELETE FROM queue_controls WHERE queue = 'backup'"


def widen_statements() -> tuple[str, ...]:
    return tuple(s for t, n, c, new, _ in CLOSED_LISTS for s in swap_check(t, n, c, new))


def narrow_statements() -> tuple[str, ...]:
    out: list[str] = [DELETE_NEW_QUEUE_ROWS]
    for table, name, column, _, old in CLOSED_LISTS:
        suffix = '' if table == 'queue_controls' else ' NOT VALID'
        out.extend(swap_check(table, name, column, old, suffix))
    return tuple(out)
