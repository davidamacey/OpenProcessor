"""What the text re-read job reads from the record: the accepted stored boxes of a filter's items
that carry no typed reading, and the check that a box is still one of them (``region_text_reread``).

Every function takes a session inside ``project_tx`` and never commits. A page is two statements for
any number of items, never one per row:

* :func:`readable_boxes_page`: the keyset page of items (``item_state`` primary key, the filter's own
  conjuncts) joined to their photo by primary key, then their accepted boxes by
  ``uq_box_state_item_box``;
* :func:`boxes_unchanged`: ``uq_box_state_item_box`` again, for the boxes about to get a reading.

A box is *readable* when the fold holds it ``accepted``, it has a stored ``region_boxes`` row
(``box_state.box_key``: a region-stage box or an import's suggestion a person accepted) and no
reading a person or an import typed (``text_source`` ``human`` or ``import``). A box that exists only
as a claim (a person's drawing, a validated import's box) has no row to hang a machine reading on:
it is counted, not read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.types import REAL, BigInteger, Text

from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter import FilterSql

PAGE_ITEMS = 200
"""Items one page reads."""

TYPED_SOURCES = ('human', 'import')
"""``text_source`` of a reading a person typed or an import's claim set: a decision, never replaced
by a machine reading (``fold_boxes._source_of``)."""

Box4 = tuple[float, float, float, float]


@dataclass(frozen=True)
class ReadableBox:
    item_key: int
    box_id: str
    box_key: int
    bbox: Box4
    """The stored box, in the photo's own frame."""


@dataclass(frozen=True)
class ReadableItem:
    """An item with the boxes to read, and what a cut of its photo needs: the photo's wire id and
    storage key and the item's box in the photo."""

    item_key: int
    image_id: str
    storage_key: str
    bbox: Box4
    boxes: tuple[ReadableBox, ...] = field(default=())


@dataclass(frozen=True)
class ReadPage:
    items: tuple[ReadableItem, ...]
    """The items of the page that hold a readable box."""
    seen: int
    """Items the page covered (with or without a readable box)."""
    last_key: int | None
    """The last item key of the page, the next page's ``after``; ``None`` when the page is empty."""
    typed_skipped: int
    """Accepted stored boxes whose reading a person or an import typed."""
    claim_only: int
    """Accepted boxes with no stored row (a person's drawing, a validated import's box)."""


ITEMS_SQL = (
    'SELECT s.item_key, s.bbox, p.image_id, p.storage_key FROM item_state s '  # nosec B608
    'JOIN photos p ON p.photo_key = s.photo_key '
    'WHERE s.project_id = :flt_project AND s.item_key > :after '
    "AND EXISTS (SELECT 1 FROM box_state b WHERE b.item_key = s.item_key AND b.state = 'accepted') "
    '{extra} ORDER BY s.item_key LIMIT :n'
)
BOXES_SQL = (
    'SELECT b.item_key, b.box_id, b.box_key, b.bbox, b.text_source FROM box_state b '
    "WHERE b.item_key = ANY(:keys) AND b.state = 'accepted' ORDER BY b.item_key, b.ordinal"
)
_BOXES = text(BOXES_SQL).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
UNCHANGED_STATEMENT = text(
    'SELECT b.item_key, b.box_id FROM box_state b JOIN unnest(:items, :ids, :keys, :x1, :y1, :x2, :y2) '
    'AS w(item_key, box_id, box_key, x1, y1, x2, y2) '
    'ON b.item_key = w.item_key AND b.box_id = w.box_id '
    "WHERE b.state = 'accepted' AND b.box_key = w.box_key "
    'AND b.bbox[1] = w.x1 AND b.bbox[2] = w.y1 AND b.bbox[3] = w.x2 AND b.bbox[4] = w.y2 '
    'AND (b.text_source IS NULL OR NOT b.text_source = ANY(:typed))'
).bindparams(
    bindparam('items', type_=ARRAY(BigInteger())),
    bindparam('ids', type_=ARRAY(Text())),
    bindparam('keys', type_=ARRAY(BigInteger())),
    bindparam('x1', type_=ARRAY(REAL())),
    bindparam('y1', type_=ARRAY(REAL())),
    bindparam('x2', type_=ARRAY(REAL())),
    bindparam('y2', type_=ARRAY(REAL())),
    bindparam('typed', type_=ARRAY(Text())),
)


def _box4(raw: Sequence[float]) -> Box4:
    x1, y1, x2, y2 = (float(v) for v in raw)
    return x1, y1, x2, y2


async def readable_boxes_page(
    session: AsyncSession,
    project_id: uuid.UUID,
    where: FilterSql,
    *,
    after: int,
    limit: int = PAGE_ITEMS,
) -> ReadPage:
    """A keyset page of the filter's items that hold an accepted box, with their readable boxes.

    The filter's own conjuncts (``where``) keep hold-out and human-ignored items out.
    """
    extra = f'AND {where.where}' if where.where else ''
    rows = (
        await session.execute(
            text(ITEMS_SQL.format(extra=extra)),  # nosec B608  the filter's conjuncts are bound
            {**where.params, 'flt_project': project_id, 'after': after, 'n': limit},
        )
    ).all()
    if not rows:
        return ReadPage((), 0, None, 0, 0)
    by_item = {int(r.item_key): r for r in rows}
    boxes = (await session.execute(_BOXES, {'keys': sorted(by_item)})).all()
    readable: dict[int, list[ReadableBox]] = {}
    typed = claim_only = 0
    for b in boxes:
        if b.box_key is None:
            claim_only += 1
        elif b.text_source in TYPED_SOURCES:
            typed += 1
        else:
            readable.setdefault(int(b.item_key), []).append(
                ReadableBox(int(b.item_key), b.box_id, int(b.box_key), _box4(b.bbox))
            )
    items = tuple(
        ReadableItem(
            key,
            to_wire(by_item[key].image_id),
            by_item[key].storage_key,
            _box4(by_item[key].bbox),
            tuple(found),
        )
        for key, found in sorted(readable.items())
    )
    return ReadPage(items, len(rows), max(by_item), typed, claim_only)


async def boxes_unchanged(
    session: AsyncSession, boxes: Sequence[ReadableBox]
) -> set[tuple[int, str]]:
    """The ``(item_key, box_id)`` of those boxes that are still what was read: accepted, the same
    stored row and place, and no typed reading. Call it after the items are locked, so a person's
    edit that came first is seen and one that comes later waits."""
    if not boxes:
        return set()
    found = await session.execute(
        UNCHANGED_STATEMENT,
        {
            'items': [b.item_key for b in boxes],
            'ids': [b.box_id for b in boxes],
            'keys': [b.box_key for b in boxes],
            'x1': [b.bbox[0] for b in boxes],
            'y1': [b.bbox[1] for b in boxes],
            'x2': [b.bbox[2] for b in boxes],
            'y2': [b.bbox[3] for b in boxes],
            'typed': list(TYPED_SOURCES),
        },
    )
    return {(int(r.item_key), r.box_id) for r in found}
