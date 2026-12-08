"""The reads behind the region evaluator: the frames of a ground-truth set and the items on them.

A cohort names its frames by ``image_id`` or by the stored path. ``photos`` holds both under a
unique key (``uq_photos_image_id`` and ``ix_photos_storage_key``), so the whole set is resolved by
ONE statement; the items of those photos come from ``ix_item_state_photo_rank`` in one statement,
and :func:`~src.db.repos.item_records.load_item_records` reads their boxes per chunk of items. There
is no read per frame.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from sqlalchemy import or_, select

from src.db.models.item_state import ItemStateRow
from src.db.models.photos import Photo
from src.db.repos.item_records import load_item_records


if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.item_records import ItemRecord

ITEM_CHUNK: Final = 1000
"""Items whose records are read at a time."""


@dataclass(frozen=True)
class Frame:
    photo_key: int
    image_id: uuid.UUID
    storage_key: str


def frames_statement(
    project_id: uuid.UUID, image_ids: Sequence[uuid.UUID], storage_keys: Sequence[str]
) -> Select[int, uuid.UUID, str]:
    return select(Photo.photo_key, Photo.image_id, Photo.storage_key).where(
        Photo.project_id == project_id,
        Photo.media_kind == 'photo',
        or_(Photo.image_id.in_(list(image_ids)), Photo.storage_key.in_(list(storage_keys))),
    )


def item_keys_statement(project_id: uuid.UUID, photo_keys: Sequence[int]) -> Select[Any]:
    return (
        select(ItemStateRow.item_key)
        .where(ItemStateRow.project_id == project_id, ItemStateRow.photo_key.in_(list(photo_keys)))
        .order_by(ItemStateRow.item_key)
    )


async def frames_by_set(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    image_ids: Sequence[uuid.UUID],
    storage_keys: Sequence[str],
) -> list[Frame]:
    """The photos of the project whose ``image_id`` is in ``image_ids`` or whose stored path is in
    ``storage_keys``; a name that matches no photo is simply absent."""
    if not image_ids and not storage_keys:
        return []
    statement = frames_statement(project_id, image_ids, storage_keys)
    return [Frame(key, image_id, path) for key, image_id, path in await session.execute(statement)]


async def item_keys_of_photos(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> list[int]:
    """Every item on ``photo_keys``, in ``item_key`` order."""
    if not photo_keys:
        return []
    return list((await session.scalars(item_keys_statement(project_id, photo_keys))).all())


async def item_records_of_photos(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> list[ItemRecord]:
    """The records (boxes included) of every item on ``photo_keys``, read per chunk of items."""
    keys = await item_keys_of_photos(session, project_id, photo_keys)
    records: list[ItemRecord] = []
    for start in range(0, len(keys), ITEM_CHUNK):
        records.extend(await load_item_records(session, keys[start : start + ITEM_CHUNK]))
    return records
