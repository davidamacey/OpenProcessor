"""The statements that take text on an object out of the stored rows (sinks S1, S2, S4 and S5 of
chapter 5; the claims of S3 are in :mod:`src.db.repos.identity_text_claims`).

``drop_overlapping_lines`` is the scrub of S5: the whole-photo OCR lines that sit at least half inside
a box of the given items are deleted, and the photos that lost a line are returned for the search
copy's refresh. The rest serves the purge, one chunk of photos at a time: the page of photos, the items
that hold a reading, the delete of their ``box_texts`` rows and the count of every sink. Every statement
runs in the caller's session and never commits.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from sqlalchemy import BigInteger, bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY

from src.db.repos.identity_text_claims import TEXT_CLAIM


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Sequence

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


_KEYS = ARRAY(BigInteger())

# The next photos of the project above the cursor: ix_photos_project_photo, in key order, bounded.
PHOTO_PAGE: Final = text(
    'SELECT photo_key FROM photos WHERE project_id = :project AND photo_key > :after '
    'ORDER BY photo_key LIMIT :limit'
)

_TEXT_STATE = '(b.text IS NOT NULL OR b.text_fold IS NOT NULL OR b.text_frame IS NOT NULL)'

# The items of the photos (ix_items_photo_key) that hold a reading in any sink the purge reaches: a
# box_texts row (uq_region_boxes_item_box, then the primary key), a box_state row (uq_box_state_item_box)
# or a box claim with text (ix_claims_photo).
AFFECTED_ITEMS: Final = text(
    'SELECT i.item_key FROM items i WHERE i.project_id = :project AND i.photo_key = ANY(:photos) '  # nosec B608
    'AND (EXISTS (SELECT 1 FROM region_boxes rb JOIN box_texts bt ON bt.box_key = rb.box_key '
    'WHERE rb.item_key = i.item_key) '
    f'OR EXISTS (SELECT 1 FROM box_state b WHERE b.item_key = i.item_key AND {_TEXT_STATE}) '
    'OR EXISTS (SELECT 1 FROM claims c WHERE c.photo_key = i.photo_key '
    f"AND c.subject_crop_id = i.crop_id AND c.subject_kind = 'box' AND {TEXT_CLAIM})) "
    'ORDER BY i.item_key'
).bindparams(bindparam('photos', type_=_KEYS))

# Every reading of every item (any reader, the vote rows too): by the box keys of the items.
DELETE_BOX_TEXTS: Final = text(
    'DELETE FROM box_texts WHERE project_id = :project AND box_key IN '
    '(SELECT box_key FROM region_boxes WHERE item_key = ANY(:items)) RETURNING box_key'
).bindparams(bindparam('items', type_=_KEYS))

# What the chunk still holds, per sink: the items' box_texts rows and box_state rows with text, the
# photos' claims of a typed reading or a drawn box with text (ix_claims_photo), and the whole-photo
# lines on a box (the scrub's own predicate).
CHUNK_COUNTS: Final = text(
    'SELECT (SELECT count(*) FROM box_texts bt JOIN region_boxes rb ON rb.box_key = bt.box_key '  # nosec B608
    'WHERE rb.item_key = ANY(:items)) AS box_texts, '
    f'(SELECT count(*) FROM box_state b WHERE b.item_key = ANY(:items) AND {_TEXT_STATE}) '
    'AS box_state, '
    "(SELECT count(*) FROM claims c WHERE c.photo_key = ANY(:photos) AND c.kind = 'box_text_set') "
    'AS claims_text_set, '
    "(SELECT count(*) FROM claims c WHERE c.photo_key = ANY(:photos) AND c.kind = 'box_created' "
    "AND c.payload ->> 'text' IS NOT NULL) AS claims_created_with_text, "
    '(SELECT count(DISTINCT tl.line_key) FROM text_lines tl JOIN items i ON i.photo_key = tl.photo_key '
    'JOIN box_state b ON b.item_key = i.item_key '
    'WHERE tl.photo_key = ANY(:photos) AND tl.item_key IS NULL AND i.item_key = ANY(:items) '
    f'AND {_OVERLAP}) AS lines'
).bindparams(bindparam('items', type_=_KEYS), bindparam('photos', type_=_KEYS))

SINKS: Final = (
    'box_texts',
    'box_state',
    'claims_text_set',
    'claims_created_with_text',
    'lines',
)
"""The counted sinks, in the order of ``CHUNK_COUNTS``; the search copy has no count (the application
role reads it through functions only) and is checked by search."""


async def photo_page(
    session: AsyncSession, project: uuid.UUID, after: int, limit: int
) -> list[int]:
    """The next ``limit`` photo keys of the project above ``after``, ascending."""
    rows = await session.execute(PHOTO_PAGE, {'project': project, 'after': after, 'limit': limit})
    return [r.photo_key for r in rows]


async def affected_items(
    session: AsyncSession, project: uuid.UUID, photos: Sequence[int]
) -> list[int]:
    """The items of ``photos`` that hold a reading in a sink the purge reaches, ascending."""
    rows = await session.execute(AFFECTED_ITEMS, {'project': project, 'photos': list(photos)})
    return [r.item_key for r in rows]


async def delete_box_texts(session: AsyncSession, project: uuid.UUID, items: Sequence[int]) -> int:
    """Delete every ``box_texts`` row of the items' boxes; how many went."""
    if not items:
        return 0
    rows = await session.execute(DELETE_BOX_TEXTS, {'project': project, 'items': list(items)})
    return len(rows.all())


async def chunk_counts(
    session: AsyncSession, photos: Sequence[int], items: Sequence[int]
) -> dict[str, int]:
    """What the photos and their items hold per sink (:data:`SINKS`)."""
    row = (
        await session.execute(
            CHUNK_COUNTS,
            {'photos': list(photos), 'items': list(items), 'share': LINE_OVERLAP},
        )
    ).one()
    return {name: int(getattr(row, name)) for name in SINKS}
