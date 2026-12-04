"""What revision 0049 changes: ``queue_controls.queue`` accepts the queue ``library_scan``.

The older list is frozen in ``schema_0037.changes`` (``QUEUE_NAMES_0037``), so a later change to
``TaskQueues.ALL`` does not change this revision.
"""

from __future__ import annotations

from src.db.migrations.schema_0020.changes import swap_check
from src.db.migrations.schema_0037.changes import QUEUE_NAMES_0037


QUEUE_NAMES_0049 = (*QUEUE_NAMES_0037, 'library_scan')
"""``TaskQueues.ALL`` as 0049 saw it (``tests/storage/test_library_scan_queue_offline.py`` compares them)."""

# A hold on the new queue is only a flag, so the downgrade deletes it and the old check comes back valid.
DELETE_NEW_QUEUE_ROWS = "DELETE FROM queue_controls WHERE queue = 'library_scan'"


def widen_statements() -> tuple[str, ...]:
    return swap_check('queue_controls', 'queue', 'queue', QUEUE_NAMES_0049)


def narrow_statements() -> tuple[str, ...]:
    return (
        DELETE_NEW_QUEUE_ROWS,
        *swap_check('queue_controls', 'queue', 'queue', QUEUE_NAMES_0037),
    )
