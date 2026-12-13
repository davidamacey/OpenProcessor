"""What revision 0091 changes in a table that exists: ``queue_controls.queue`` accepts the queue ``phone_ingest``.

The older list is frozen in ``schema_0049.changes`` (``QUEUE_NAMES_0049``), so a later change to ``TaskQueues.ALL``
does not change this revision. The check is added ``NOT VALID`` and validated, as in revision 0051: the list only
widens, so every row holds it at once.
"""

from __future__ import annotations

from src.db.migrations.schema_0049.changes import QUEUE_NAMES_0049
from src.db.migrations.schema_0051.changes import swap_check


QUEUE_NAMES_0091 = (*QUEUE_NAMES_0049, 'phone_ingest')
"""``TaskQueues.ALL`` as 0091 saw it (``tests/storage/test_migration_0091_phone_uploads_offline.py`` compares them)."""

# A hold on the new queue is only a flag, so the downgrade deletes it and the old check comes back valid.
DELETE_NEW_QUEUE_ROWS = "DELETE FROM queue_controls WHERE queue = 'phone_ingest'"


def widen_statements() -> tuple[str, ...]:
    return swap_check('queue_controls', 'queue', 'queue', QUEUE_NAMES_0091)


def narrow_statements() -> tuple[str, ...]:
    return (
        DELETE_NEW_QUEUE_ROWS,
        *swap_check('queue_controls', 'queue', 'queue', QUEUE_NAMES_0049),
    )
