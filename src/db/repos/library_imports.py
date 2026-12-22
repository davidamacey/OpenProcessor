"""The statements of the library imports: what each item remembers, and the imports page.

Every function takes a session already inside ``project_tx`` and never commits. Each statement is a module
constant so the plan test reads the very text the code sends.

* ``ENSURE_SQL`` (I1): inserts the items of a batch that are new, ``ON CONFLICT DO NOTHING`` on the primary key
  ``(project_id, source_kind, subject_kind, source_ref)``. A concurrent batch that inserts the same key
  makes this one wait for its commit, so two batches never both think an item is new (PostgreSQL 18,
  INSERT, "ON CONFLICT Clause", https://www.postgresql.org/docs/18/sql-insert.html). It returns the keys it
  inserted.
* ``LOCK_SQL`` (I1): the items of the batch by the primary key, ``FOR UPDATE`` in key order (rows another batch
  is still changing make this one wait; the same order in every batch keeps two batches from a lock cycle).
* ``SAVE_SQL`` (I1): the stored hashes and the operation of the items a batch wrote or settled.
* ``PAGE_FIRST_SQL`` and ``PAGE_AFTER_SQL`` (I2): the imports page, newest first, on ``ix_library_import_items_recent``
  scanned backward, with the photo's and the album's wire ids.
* ``COUNT_SQL`` (I2): the items, counted up to a cap.
* ``FORGET_SQL`` (I1): the items the last operation of which is the one undone.
* ``SERVED_SQL`` (I1): what the library serves for photos now, by the primary key of ``photo_state``.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, bindparam, text
from sqlalchemy.dialects.postgresql import JSONB

from src.domain.import_fields import Served
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_KEYS = ARRAY(BigInteger())

ENSURE_SQL = text(
    """INSERT INTO library_import_items
  (project_id, source_kind, subject_kind, source_ref, photo_key, entity_key, fields)
SELECT CAST(:project AS uuid), CAST(:source AS text), t.s, t.r, t.photo_key, t.entity_key, '{}'::jsonb
FROM jsonb_to_recordset(:rows) AS t(s text, r text, photo_key bigint, entity_key bigint)
ORDER BY t.s, t.r
ON CONFLICT (project_id, source_kind, subject_kind, source_ref) DO NOTHING
RETURNING subject_kind, source_ref"""
).bindparams(bindparam('rows', type_=JSONB))

LOCK_SQL = text(
    """SELECT i.subject_kind, i.source_ref, i.photo_key, i.entity_key, i.fields, i.op_id
FROM jsonb_to_recordset(:rows) AS t(s text, r text)
JOIN library_import_items i ON i.project_id = :project AND i.source_kind = :source
  AND i.subject_kind = t.s AND i.source_ref = t.r
ORDER BY i.subject_kind, i.source_ref
FOR UPDATE OF i"""
).bindparams(bindparam('rows', type_=JSONB))

SAVE_SQL = text(
    """UPDATE library_import_items i
SET fields = t.f, op_id = t.op, imported_at = now()
FROM jsonb_to_recordset(:rows) AS t(s text, r text, f jsonb, op uuid)
WHERE i.project_id = :project AND i.source_kind = :source
  AND i.subject_kind = t.s AND i.source_ref = t.r"""
).bindparams(bindparam('rows', type_=JSONB))

REPOINT_SQL = text(
    """UPDATE library_import_items i
SET photo_key = t.k, fields = '{}'::jsonb, op_id = NULL
FROM jsonb_to_recordset(:rows) AS t(s text, r text, k bigint)
WHERE i.project_id = :project AND i.source_kind = :source
  AND i.subject_kind = t.s AND i.source_ref = t.r"""
).bindparams(bindparam('rows', type_=JSONB))

_PAGE = """SELECT i.source_kind, i.subject_kind, i.source_ref, i.imported_at, i.op_id,
       p.image_id AS photo_id, e.entity_id AS album_id
FROM library_import_items i
LEFT JOIN photos p ON p.photo_key = i.photo_key
LEFT JOIN entities e ON e.entity_key = i.entity_key
WHERE i.project_id = :project{after}
ORDER BY i.imported_at DESC, i.source_kind DESC, i.subject_kind DESC, i.source_ref DESC
LIMIT :n"""
PAGE_FIRST_SQL = text(_PAGE.format(after=''))
PAGE_AFTER_SQL = text(
    _PAGE.format(
        after=(
            ' AND (i.imported_at, i.source_kind, i.subject_kind, i.source_ref)'
            ' < (:at, :source, :subject, :ref)'
        )
    )
)

COUNT_SQL = text(
    'SELECT count(*) FROM (SELECT 1 FROM library_import_items WHERE project_id = :project LIMIT :cap) s'
)

MEMBERS_SQL = text(
    """SELECT entity_key, subject_key FROM membership_state
WHERE entity_key = ANY(:albums) AND subject_kind = 'photo' AND source = 'human'
  AND subject_key = ANY(:photos)"""
).bindparams(bindparam('albums', type_=_KEYS), bindparam('photos', type_=_KEYS))

FORGET_SQL = text(
    'DELETE FROM library_import_items WHERE project_id = :project AND op_id = :op '
    'RETURNING subject_kind, source_ref'
)

SERVED_SQL = text(
    'SELECT photo_key, taken_local, taken_utc, lat, lon, caption, favourite, archived '
    'FROM photo_state WHERE photo_key = ANY(:keys)'
).bindparams(bindparam('keys', type_=_KEYS))

Key = tuple[str, str]
"""``(subject_kind, source_ref)``: an item inside one source's imports."""


@dataclass(frozen=True)
class StoredItem:
    subject_kind: str
    source_ref: str
    photo_key: int | None
    entity_key: int | None
    fields: Mapping[str, str]
    op_id: uuid.UUID | None


@dataclass(frozen=True)
class NewItem:
    """An item the batch asks the table to hold: a photo's key or an album's, never both."""

    subject_kind: str
    source_ref: str
    photo_key: int | None = None
    entity_key: int | None = None


@dataclass(frozen=True)
class ImportedRow:
    source_kind: str
    subject_kind: str
    source_ref: str
    imported_at: dt.datetime
    op_id: uuid.UUID | None
    image_id: str | None
    album_id: str | None


async def ensure_items(
    session: AsyncSession, project: uuid.UUID, source: str, items: Sequence[NewItem]
) -> set[Key]:
    """Insert the items not held yet; the keys this call inserted (the batch's new items)."""
    if not items:
        return set()
    rows = [
        {
            's': i.subject_kind,
            'r': i.source_ref,
            'photo_key': i.photo_key,
            'entity_key': i.entity_key,
        }
        for i in items
    ]
    done = await session.execute(ENSURE_SQL, {'project': project, 'source': source, 'rows': rows})
    return {(r.subject_kind, r.source_ref) for r in done}


async def lock_items(
    session: AsyncSession, project: uuid.UUID, source: str, keys: Sequence[Key]
) -> dict[Key, StoredItem]:
    """The items among ``keys`` that exist, locked ``FOR UPDATE`` in key order."""
    if not keys:
        return {}
    rows = [{'s': s, 'r': r} for s, r in keys]
    found = await session.execute(LOCK_SQL, {'project': project, 'source': source, 'rows': rows})
    return {
        (r.subject_kind, r.source_ref): StoredItem(
            r.subject_kind, r.source_ref, r.photo_key, r.entity_key, dict(r.fields or {}), r.op_id
        )
        for r in found
    }


async def repoint_items(
    session: AsyncSession,
    project: uuid.UUID,
    source: str,
    moved: Sequence[tuple[StoredItem, int]],
) -> dict[Key, StoredItem]:
    """Make the locked items name another photo, with nothing of the source applied to it yet."""
    if not moved:
        return {}
    rows = [{'s': i.subject_kind, 'r': i.source_ref, 'k': photo} for i, photo in moved]
    await session.execute(REPOINT_SQL, {'project': project, 'source': source, 'rows': rows})
    return {
        (i.subject_kind, i.source_ref): replace(i, photo_key=photo, fields={}, op_id=None)
        for i, photo in moved
    }


async def save_items(
    session: AsyncSession,
    project: uuid.UUID,
    source: str,
    saved: Sequence[tuple[Key, Mapping[str, str], uuid.UUID | None]],
) -> None:
    """Store the hashes and the operation of the items a batch wrote or settled."""
    if not saved:
        return
    rows = [
        {'s': s, 'r': r, 'f': dict(fields), 'op': None if op is None else str(op)}
        for (s, r), fields, op in saved
    ]
    await session.execute(SAVE_SQL, {'project': project, 'source': source, 'rows': rows})


async def forget_operation(
    session: AsyncSession, project: uuid.UUID, op_id: uuid.UUID
) -> list[Key]:
    """Delete the items whose last operation is ``op_id``: a run of the source brings them in again."""
    done = await session.execute(FORGET_SQL, {'project': project, 'op': op_id})
    return [(r.subject_kind, r.source_ref) for r in done]


async def served_of(session: AsyncSession, photo_keys: Sequence[int]) -> dict[int, Served]:
    """What the library serves for each photo that has a ``photo_state`` row."""
    if not photo_keys:
        return {}
    rows = await session.execute(SERVED_SQL, {'keys': sorted(set(photo_keys))})
    return {
        r.photo_key: Served(
            r.taken_local, r.taken_utc, r.lat, r.lon, r.caption, bool(r.favourite), bool(r.archived)
        )
        for r in rows
    }


async def members_of(
    session: AsyncSession, albums: Sequence[int], photos: Sequence[int]
) -> set[tuple[int, int]]:
    """The ``(album, photo)`` pairs among these that a person (or an import) put in the album."""
    if not albums or not photos:
        return set()
    rows = await session.execute(
        MEMBERS_SQL, {'albums': sorted(set(albums)), 'photos': sorted(set(photos))}
    )
    return {(r.entity_key, r.subject_key) for r in rows}


async def import_page(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    after: tuple[dt.datetime, str, str, str] | None,
    limit: int,
) -> list[ImportedRow]:
    """The imported items, newest first, ``limit`` of them after the keyset ``after``."""
    if after is None:
        rows = await session.execute(PAGE_FIRST_SQL, {'project': project, 'n': limit})
    else:
        at, source, subject, ref = after
        rows = await session.execute(
            PAGE_AFTER_SQL,
            {
                'project': project,
                'at': at,
                'source': source,
                'subject': subject,
                'ref': ref,
                'n': limit,
            },
        )
    return [
        ImportedRow(
            r.source_kind,
            r.subject_kind,
            r.source_ref,
            r.imported_at,
            r.op_id,
            None if r.photo_id is None else to_wire(r.photo_id),
            None if r.album_id is None else str(r.album_id),
        )
        for r in rows
    ]


async def import_count(session: AsyncSession, project: uuid.UUID, cap: int) -> int:
    """The imported items, counted up to ``cap`` (a longer list reads as ``cap``)."""
    return int((await session.execute(COUNT_SQL, {'project': project, 'cap': cap})).scalar_one())


__all__ = [
    'ENSURE_SQL',
    'FORGET_SQL',
    'MEMBERS_SQL',
    'PAGE_AFTER_SQL',
    'PAGE_FIRST_SQL',
    'SAVE_SQL',
    'SERVED_SQL',
    'ImportedRow',
    'Key',
    'NewItem',
    'StoredItem',
    'ensure_items',
    'forget_operation',
    'import_count',
    'import_page',
    'lock_items',
    'members_of',
    'save_items',
    'served_of',
]
