"""The statements that take text on an object out of the stored rows (sinks S1 to S5 of chapter 5).

``drop_overlapping_lines`` is the scrub of S5: the whole-photo OCR lines that sit at least half inside
a box of the given items are deleted, and the photos that lost a line are returned for the search
copy's refresh. Every statement runs in the caller's session and never commits.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from sqlalchemy import BigInteger, bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable

    from sqlalchemy.ext.asyncio import AsyncSession

LINE_OVERLAP: Final = 0.5
"""The share of a whole-photo line that lies inside a box for the line to count as text on it."""

# A line and a box are ``[x1, y1, x2, y2]`` in the photo's frame (``text_lines.box_norm``,
# ``box_state.bbox``; SQL arrays count from 1). The line goes when the area it shares with one box is
# at least LINE_OVERLAP of its own area. Boxes of any state count: a rejected plate box still marks
# where the text is. ix_text_lines_photo_key (photo), the items' primary key, uq_box_state_item_box.
_OVERLAP = (
    'greatest(0, least(tl.box_norm[3], b.bbox[3]) - greatest(tl.box_norm[1], b.bbox[1])) '
    '* greatest(0, least(tl.box_norm[4], b.bbox[4]) - greatest(tl.box_norm[2], b.bbox[2])) '
    '>= :share * (tl.box_norm[3] - tl.box_norm[1]) * (tl.box_norm[4] - tl.box_norm[2]) '
    'AND (tl.box_norm[3] - tl.box_norm[1]) * (tl.box_norm[4] - tl.box_norm[2]) > 0'
)
DROP_OVERLAPPING_LINES: Final = text(
    'DELETE FROM text_lines tl USING items i, box_state b '  # nosec B608 constant fragments only
    'WHERE i.item_key = ANY(:items) AND b.item_key = i.item_key AND b.project_id = :project '
    'AND tl.project_id = :project AND tl.photo_key = i.photo_key AND tl.item_key IS NULL '
    f'AND {_OVERLAP} RETURNING tl.photo_key'
).bindparams(bindparam('items', type_=ARRAY(BigInteger())))


async def drop_overlapping_lines(
    session: AsyncSession, project: uuid.UUID, item_keys: Iterable[int]
) -> list[int]:
    """Delete the whole-photo lines at least half inside a box of ``item_keys``; the photo key of
    each line deleted, ascending (a photo that lost two lines is named twice). Idempotent: a second
    call finds nothing."""
    keys = sorted(set(item_keys))
    if not keys:
        return []
    rows = await session.execute(
        DROP_OVERLAPPING_LINES, {'items': keys, 'project': project, 'share': LINE_OVERLAP}
    )
    return sorted(r.photo_key for r in rows)
