"""The steps of revision 0086 (the revision file only calls them): the word search reads every text of a photo.

Revisions 0067 and 0068 made the word search plate-aware: text read on objects (a plate) was stored under the
tsvector weight ``C``, ``op_photos_matching(query, plates)`` left that weight out while plate reading was off, and a
whole-photo copy-text line on a stored box was left out of every document. Plan 15b (owner decision of 12 December
2026) ends that: copy text is whole-photo text, always stored and searchable, and plate settings govern only the plate
feature and the display.

Upgrade:

* the function steps of 0067 are undone (:func:`src.db.migrations.schema_0067.apply.downgrade_all`: the one-argument
  ``op_photos_matching(tsquery)`` of revision 0024 is back and revoked from ``PUBLIC``, the two-argument form and
  both helpers are dropped), so no SQL is repeated here;
* the documents that held a reading on a box (weight ``C``) or a copy-text line on a box (left out) are made again
  with the writer's current statement, as the owner role (which bypasses row security), in the same transaction, so a
  query never meets documents the function was not made for. A document that would not change is not written, so
  the step is idempotent (the installed-database catch-up may replay it).

The downgrade restores the function steps of 0067 and leaves the documents as they are, as the downgrade of 0068
does: the old query functions read an unweighted document as ordinary text. ``lock_timeout`` bounds every wait for a
lock, as in revisions 0079 and 0082.

Official documentation read: PostgreSQL 18 "Text Search Types", "Controlling Text Search", "Manipulating Documents"
(``setweight``), "GIN Extensibility", CREATE FUNCTION, INSERT ... ON CONFLICT; Alembic "Operation Reference"
(``op.execute``).
"""

from __future__ import annotations

from typing import Final

from alembic import op

from src.db.migrations.schema_0067 import apply as weight
from src.db.migrations.schema_0068 import apply as lines
from src.db.repos.search_copy import rebuild_documents_sql
from src.db.search_config import SEARCH_CONFIG


LOCK_TIMEOUT: Final = '60s'


def _condition(scope: str) -> str:
    return scope.removeprefix('WHERE ')


REBUILD_SCOPE: Final = (
    f'WHERE ({_condition(weight.WHERE_OBJECT_TEXT)}) OR ({_condition(lines.WHERE_LINE_ON_BOX)})'
)
"""The photos whose document differs under the new statement: a reading on a box (0067) or a line on a box (0068)."""


def upgrade_all() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'")
    weight.downgrade_all()
    op.execute(rebuild_documents_sql(SEARCH_CONFIG, scope=REBUILD_SCOPE, captions=False))


def downgrade_all() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'")
    weight.create_functions()
    op.execute(f'DROP FUNCTION IF EXISTS {weight.OLD_SIGNATURE}')
