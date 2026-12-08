"""Which members or wire ids belong to a photo a library hides (trashed or hidden).

A library lists those photos only on its own routes (the Trash and Hidden screens); the routes it
shares with a workspace (near-duplicate groups and pins, the ingest path lookup) read photos by key
or id. These reads say which of a given set the library hides, so the service can leave them out. A
workspace has no ``photo_state`` rows, so nothing is ever hidden there. Every statement runs inside
``project_tx``.

An item (item level) is hidden with its photo: ``item_state.photo_key`` to ``photo_state``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, bindparam, text
from sqlalchemy.dialects.postgresql import UUID

from src.domain.wire_ids import to_uuid, to_wire


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable

    from sqlalchemy.ext.asyncio import AsyncSession

_IMAGE_HIDDEN_KEYS_SQL = text(
    'SELECT ps.photo_key AS key FROM photo_state ps '
    'WHERE ps.project_id = :project AND ps.photo_key = ANY(:keys) '
    'AND (ps.trashed_at IS NOT NULL OR ps.hidden)'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
_ITEM_HIDDEN_KEYS_SQL = text(
    'SELECT s.item_key AS key FROM item_state s '
    'JOIN photo_state ps ON ps.project_id = s.project_id AND ps.photo_key = s.photo_key '
    'WHERE s.project_id = :project AND s.item_key = ANY(:keys) '
    'AND (ps.trashed_at IS NOT NULL OR ps.hidden)'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))


async def hidden_member_keys(
    session: AsyncSession, project_id: uuid.UUID, level: str, keys: Iterable[int]
) -> set[int]:
    """The keys among ``keys`` (photo keys, or item keys at the item level) whose photo the library
    hides (by ``photo_state``'s key and ``pk_item_state``)."""
    wanted = sorted(set(keys))
    if not wanted:
        return set()
    statement = _IMAGE_HIDDEN_KEYS_SQL if level == 'image' else _ITEM_HIDDEN_KEYS_SQL
    rows = await session.execute(statement, {'project': project_id, 'keys': wanted})
    return {r.key for r in rows}


_IMAGE_HIDDEN_IDS_SQL = text(
    'SELECT p.image_id AS wire FROM photos p '
    'JOIN photo_state ps ON ps.project_id = p.project_id AND ps.photo_key = p.photo_key '
    'WHERE p.project_id = :project AND p.image_id = ANY(:ids) '
    'AND (ps.trashed_at IS NOT NULL OR ps.hidden)'
).bindparams(bindparam('ids', type_=ARRAY(UUID(as_uuid=True))))
_ITEM_HIDDEN_IDS_SQL = text(
    'SELECT i.crop_id AS wire FROM items i '
    'JOIN item_state s ON s.project_id = i.project_id AND s.item_key = i.item_key '
    'JOIN photo_state ps ON ps.project_id = s.project_id AND ps.photo_key = s.photo_key '
    'WHERE i.project_id = :project AND i.crop_id = ANY(:ids) '
    'AND (ps.trashed_at IS NOT NULL OR ps.hidden)'
).bindparams(bindparam('ids', type_=ARRAY(UUID(as_uuid=True))))


async def hidden_wire_ids(
    session: AsyncSession, project_id: uuid.UUID, level: str, wire_ids: Iterable[str]
) -> set[str]:
    """The wire ids among ``wire_ids`` (image ids, or crop ids at the item level) whose photo the
    library hides."""
    wanted = sorted({to_uuid(w) for w in wire_ids})
    if not wanted:
        return set()
    statement = _IMAGE_HIDDEN_IDS_SQL if level == 'image' else _ITEM_HIDDEN_IDS_SQL
    rows = await session.execute(statement, {'project': project_id, 'ids': wanted})
    return {to_wire(r.wire) for r in rows}
