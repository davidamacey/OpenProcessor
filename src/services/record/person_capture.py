"""A re-read of files never replaces what a person set on a project's photo (the lock rule on the
capture row): every writer that reads a stored photo's file again passes its rows through here.

A library is left alone: its capture rows hold the file's values and its fold applies the claims.
The stored position is kept under the location policy as it is now.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.repos.claims import load_photo_claims
from src.db.repos.photo_state import is_library
from src.db.repos.photos import captures_for_update
from src.domain.person_capture import claimed_fields, with_held_fields
from src.services.source_backfill.location_purge import within_policy


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


async def keep_person_set(
    session: AsyncSession,
    project: uuid.UUID,
    rows: Sequence[dict[str, Any]],
    *,
    policy: str,
) -> list[dict[str, Any]]:
    """``rows`` (capture rows about to be upserted), each with the fields a person set taken from the
    row the photo holds now, which is locked until the caller's transaction ends."""
    if not rows or await is_library(session, project):
        return list(rows)
    claims = await load_photo_claims(session, [r['photo_key'] for r in rows])
    said = {key: fields for key, cs in claims.items() if (fields := claimed_fields(cs))}
    if not said:
        return list(rows)
    held = {r['photo_key']: r for r in await captures_for_update(session, said)}
    kept: list[dict[str, Any]] = []
    for row in rows:
        before = held.get(row['photo_key'])
        if before is None:
            kept.append(row)
            continue
        merged = with_held_fields(row, before, said[row['photo_key']])
        kept.append(merged if merged['lat'] is None else within_policy(merged, policy))
    return kept


__all__ = ['keep_person_set']
