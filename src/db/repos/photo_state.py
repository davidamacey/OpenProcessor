"""``photo_state``: its one writer, and the one inserter of the month counts (delta kind 11).

Every function takes a session inside ``project_tx`` and never commits. :func:`store_photo_states`
folds each photo's capture row and live claims (:func:`src.domain.fold_photo.fold_photo`), writes
the rows that differ and emits the kind-11 deltas of each change of month or visibility, so
``sum_timeline_now`` always equals a ``GROUP BY`` of this table. :func:`delete_photo_states` is the
erasure path: it removes the rows and emits the reversing deltas. Both are called from
``store_states`` (``src/db/repos/state.py``) for every photo insert, capture write and photo
deletion of a library project, and from ``apply_gallery`` for the photo claims of an act.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import select

from src.db.models.gallery import PhotoState
from src.db.repos.upserts import any_of


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


async def store_photo_states(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> int:
    """Refold the photos and write the rows that differ, with their kind-11 deltas; the rows
    changed. The caller holds the photos (rank 5) or inserted them in this transaction."""
    raise NotImplementedError('GF step 3')


async def delete_photo_states(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> int:
    """Delete the photos' rows and emit the deltas that reverse their counts; the rows deleted. The
    caller holds the photos ``FOR UPDATE`` (rank 5) and deletes them after."""
    raise NotImplementedError('GF step 3')


async def photo_revisions(
    session: AsyncSession, project: uuid.UUID, photo_keys: Iterable[int]
) -> dict[int, int]:
    """``photo_state.revision`` of each photo that has a row (the primary key): what an act's
    ``expected_revision`` is compared with, read under the photo lock."""
    wanted = sorted(set(photo_keys))
    if not wanted:
        return {}
    rows = await session.execute(
        select(PhotoState.photo_key, PhotoState.revision).where(
            PhotoState.project_id == project, any_of(PhotoState.photo_key, wanted)
        )
    )
    return {r.photo_key: r.revision for r in rows}
