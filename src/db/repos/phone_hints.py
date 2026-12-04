"""What a phone reads in a photo (chapter 17 INTERFACE sections 4 and 7).

Statements and the index each uses (plans in ``tests/db/test_phone2_plans.py``, as the application role):

* H1 :data:`HINTS_OF_PHOTOS`: the hints of a page of photos, ``pk_phone_hints``. The names of the phones that
  sent them are read by :data:`DEVICE_NAMES` from the primary key of ``phone_devices``.
* H2 :data:`UPSERT_HINTS`: a batch of hints in one statement (``jsonb_to_recordset``), the primary key as the
  conflict arbiter. A batch holds each ``(photo, kind)`` once: ``ON CONFLICT DO UPDATE`` cannot change a row twice.

PostgreSQL 18 ``INSERT ... ON CONFLICT``: https://www.postgresql.org/docs/18/sql-insert.html#SQL-ON-CONFLICT
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import text


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

HINTS_OF_PHOTOS: Final = (
    'SELECT photo_key, kind, device_key, model, payload, at FROM phone_hints '
    'WHERE photo_key = ANY(CAST(:photos AS bigint[])) ORDER BY photo_key, kind'
)
DEVICE_NAMES: Final = (
    'SELECT device_key, name FROM phone_devices WHERE device_key = ANY(CAST(:keys AS bigint[]))'
)
UPSERT_HINTS: Final = (
    'INSERT INTO phone_hints (photo_key, kind, project_id, device_key, model, payload, at) '
    'SELECT r.photo_key, r.kind, :project, :device, r.model, r.payload, now() '
    'FROM jsonb_to_recordset(CAST(:rows AS jsonb)) AS r(photo_key bigint, kind text, model text, payload jsonb) '
    'ON CONFLICT (photo_key, kind) DO UPDATE SET device_key = EXCLUDED.device_key, '
    'model = EXCLUDED.model, payload = EXCLUDED.payload, at = EXCLUDED.at'
)


@dataclass(frozen=True)
class Hint:
    photo_key: int
    kind: str
    device_key: int | None
    model: str
    payload: Any
    at: dt.datetime


async def hints_of(session: AsyncSession, photo_keys: Sequence[int]) -> list[Hint]:
    """The hints of the photos, by photo then kind (H1); empty for no keys."""
    if not photo_keys:
        return []
    rows = await session.execute(text(HINTS_OF_PHOTOS), {'photos': sorted(set(photo_keys))})
    return [Hint(r.photo_key, r.kind, r.device_key, r.model, r.payload, r.at) for r in rows]


async def device_names(session: AsyncSession, keys: Sequence[int]) -> dict[int, str]:
    """The names of the phones among ``keys``; a phone that was forgotten has none."""
    if not keys:
        return {}
    rows = await session.execute(text(DEVICE_NAMES), {'keys': sorted(set(keys))})
    return {int(r.device_key): r.name for r in rows}


async def upsert_hints(
    session: AsyncSession,
    project: uuid.UUID,
    device_key: int,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    """Keep ``rows`` (``photo_key``, ``kind``, ``model``, ``payload``; each pair once) in one statement (H2)."""
    if rows:
        await session.execute(
            text(UPSERT_HINTS),
            {'project': project, 'device': device_key, 'rows': json.dumps(list(rows))},
        )
