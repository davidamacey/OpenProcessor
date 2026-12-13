"""The idle-unload markers of Triton's models: ``deployment_settings('triton_model_residency')``.

One row whose jsonb value maps a model name to ``{since, count}`` (``src/services/models/idle_unload.py``). Every
function takes the caller's sync ``Session`` inside a deployment transaction and never commits. Only the idle-unload
tick writes it, one pass at a time under the ``MODEL_IDLE_UNLOAD`` advisory lock, so a plain upsert of the whole value
is enough; the revision counts the writes.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from sqlalchemy import text


if TYPE_CHECKING:
    from sqlalchemy.orm import Session

KEY = 'triton_model_residency'
UPDATED_BY = 'model_idle_unload'

#: The two statements as text (``tests/db/test_model_residency_plans.py`` reads their plans).
READ_SQL = 'SELECT value FROM deployment_settings WHERE key = :key'
# upsert kept as written: the revision and updated_at move on every write
WRITE_SQL = (
    'INSERT INTO deployment_settings (key, value, updated_by) '
    'VALUES (:key, CAST(:value AS jsonb), :by) '
    'ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, '
    'revision = deployment_settings.revision + 1, updated_at = now(), updated_by = EXCLUDED.updated_by'
)
_READ = text(READ_SQL)
_WRITE = text(WRITE_SQL)


def read_value(session: Session) -> Any:
    """The stored document, ``None`` when nothing wrote it yet."""
    return session.execute(_READ, {'key': KEY}).scalar_one_or_none()


def write_value(session: Session, value: dict[str, Any]) -> None:
    session.execute(_WRITE, {'key': KEY, 'value': json.dumps(value), 'by': UPDATED_BY})
