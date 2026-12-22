"""The photo lock: rank 5 of the lock order (15a section 7), in its own module so that every writer,
the ``photo_state`` writer included, can take it without importing the photo catalogue (which imports
``state.py``)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import select

from src.db.models.photos import Photo
from src.db.repos.upserts import any_of


if TYPE_CHECKING:
    from collections.abc import Iterable

    from sqlalchemy.ext.asyncio import AsyncSession


async def hold_photos(session: AsyncSession, photo_keys: Iterable[int]) -> set[int]:
    """``FOR KEY SHARE`` on the photos, in key order: until the caller's transaction ends none of them
    can be erased (the erasure locks ``FOR UPDATE``), while other writers go on. The keys that exist;
    one an erasure holds is waited for and then missing."""
    wanted = sorted(set(photo_keys))
    if not wanted:
        return set()
    rows = await session.execute(
        select(Photo.photo_key)
        .where(any_of(Photo.photo_key, wanted))
        .order_by(Photo.photo_key)
        .with_for_update(read=True, key_share=True)
    )
    return {r.photo_key for r in rows}


async def lock_photos(session: AsyncSession, photo_keys: Iterable[int]) -> list[int]:
    """``FOR NO KEY UPDATE`` on the photos, in key order (rank 5 of the lock order, 15a section 7).

    It does not conflict with the ``FOR KEY SHARE`` a child row's foreign-key check takes, so a
    writer that holds a photo never blocks an insert of its items' results. The rows locked: a key
    that is missing was deleted meanwhile (the caller skips it or answers 404).
    """
    wanted = sorted(set(photo_keys))
    if not wanted:
        return []
    rows = await session.execute(
        select(Photo.photo_key)
        .where(any_of(Photo.photo_key, wanted))
        .order_by(Photo.photo_key)
        .with_for_update(key_share=True)
    )
    return [r.photo_key for r in rows]
