"""What the choice of a print's photos reads of their stored text.

One statement for a whole list of keys, never one per photo. Every function takes a session already inside
``project_tx``.

* ``WATERMARKED_SQL``: the whole-photo lines (``item_key`` NULL) of the photos, by ``ix_text_lines_photo_key``
  and the project, filtered by a case-insensitive pattern; only the photos that match come back.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.types import BigInteger


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

WATERMARKED_SQL = text(
    'SELECT DISTINCT photo_key FROM text_lines WHERE project_id = :project '
    'AND photo_key = ANY(:keys) AND item_key IS NULL AND text ~* :pattern'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))


async def watermarked_among(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int], pattern: str
) -> set[int]:
    """The photos among ``photo_keys`` with a stored whole-photo text line that matches ``pattern``."""
    if not photo_keys:
        return set()
    found = await session.execute(
        WATERMARKED_SQL,
        {'project': project, 'keys': sorted(set(photo_keys)), 'pattern': pattern},
    )
    return {int(r.photo_key) for r in found}
