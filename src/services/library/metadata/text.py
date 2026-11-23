"""Titles and captions of library photos: a ``text_set`` claim over what the file says.

The word-search copy (``photo_search``) is refreshed by the ``photo_state`` writer in the act's own
transaction, for every photo whose title or caption changed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.domain.claim_builders_library_meta import text_set
from src.services.library.metadata.edits import EditOutcome, run_photo_edit


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.record import human


async def edit_text(
    project: uuid.UUID,
    photo_keys: Sequence[int],
    *,
    title: str | None = None,
    caption: str | None = None,
    expected_revision: int | None = None,
    op_id: uuid.UUID | None = None,
) -> EditOutcome:
    """Set the title and/or caption (operation ``text_edit``); ``None`` leaves a field alone, an
    empty string clears it back to what the file says."""

    async def make(_session: AsyncSession, op_id: str) -> human.GalleryBuilder:
        return lambda seen: [
            text_set(k, title=title, caption=caption, op_id=op_id) for k in sorted(seen.photos)
        ]

    params = {k: v for k, v in (('title', title), ('caption', caption)) if v is not None}
    return await run_photo_edit(
        project,
        kind='text_edit',
        params=params,
        photo_keys=photo_keys,
        build_for=make,
        expected_revision=expected_revision,
        op_id=op_id,
    )
