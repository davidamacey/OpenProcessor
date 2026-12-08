"""What the library's plate pass reads from the record, one statement per page of photos (never per photo).

Every function takes a session inside ``project_tx`` and never commits.

* :func:`vehicles_of_photos`: the items of the page's photos whose detector class is a vehicle, with the photo's
  size (``ix_item_state_photo_rank`` by photo key, the photo by its primary key);
* :func:`text_boxes_of_photos`: the accepted machine plate boxes of those photos' items that carry no reading a
  person or an import typed (``ix_item_state_photo_rank``, then ``uq_box_state_item_box`` by item).

Which vehicles are large enough, and how many are searched or read, is decided by the caller from these rows
(``src.services.library.identity_text_pass``): a photo holds at most the detector's own cap of items.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.types import BigInteger, Text

from src.db.repos.region_text_reread import TYPED_SOURCES, Box4, ReadableBox, ReadableItem
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class Vehicle:
    """A vehicle item of a photo: its box in the photo and what a cut of the photo needs."""

    item_key: int
    photo_key: int
    image_id: str
    storage_key: str
    bbox: Box4
    width: int
    height: int
    """The photo's size in native pixels."""

    @property
    def long_side_px(self) -> float:
        """The vehicle box's longer side in native pixels."""
        x1, y1, x2, y2 = self.bbox
        return max((x2 - x1) * self.width, (y2 - y1) * self.height)


@dataclass(frozen=True)
class PlatePhoto:
    """The stored plate boxes of one photo, by vehicle item, each box at least as high as the floor asked."""

    photo_key: int
    items: tuple[ReadableItem, ...]

    @property
    def n_boxes(self) -> int:
        return sum(len(i.boxes) for i in self.items)


VEHICLES_SQL = text(
    'SELECT s.item_key, s.photo_key, s.bbox, p.image_id, p.storage_key, p.width, p.height '
    'FROM item_state s JOIN photos p ON p.photo_key = s.photo_key '
    'WHERE s.project_id = :project AND s.photo_key = ANY(:photos) AND NOT s.excluded '
    'AND lower(s.detector_class_name) = ANY(:classes) ORDER BY s.photo_key, s.area DESC, s.item_key'
).bindparams(
    bindparam('photos', type_=ARRAY(BigInteger())), bindparam('classes', type_=ARRAY(Text()))
)
TEXT_BOXES_SQL = text(
    'SELECT s.item_key, s.photo_key, s.bbox AS item_bbox, p.image_id, p.storage_key, '
    'b.box_id, b.box_key, b.bbox, b.score '
    'FROM item_state s JOIN photos p ON p.photo_key = s.photo_key '
    'JOIN box_state b ON b.item_key = s.item_key '
    "WHERE s.project_id = :project AND s.photo_key = ANY(:photos) AND b.state = 'accepted' "
    'AND b.box_key IS NOT NULL AND b.detector = :detector '
    'AND (b.text_source IS NULL OR NOT b.text_source = ANY(:typed)) '
    'AND (b.bbox[4] - b.bbox[2]) * p.height >= :min_px '
    'ORDER BY s.photo_key, b.score DESC NULLS LAST, b.item_key, b.ordinal'
).bindparams(
    bindparam('photos', type_=ARRAY(BigInteger())), bindparam('typed', type_=ARRAY(Text()))
)


def _box4(raw: Sequence[float]) -> Box4:
    x1, y1, x2, y2 = (float(v) for v in raw)
    return x1, y1, x2, y2


async def vehicles_of_photos(
    session: AsyncSession,
    project_id: uuid.UUID,
    photo_keys: Sequence[int],
    classes: Sequence[str],
) -> list[Vehicle]:
    """The vehicle items of ``photo_keys`` (lower-case ``classes``), largest first per photo, in photo order."""
    if not photo_keys:
        return []
    rows = await session.execute(
        VEHICLES_SQL,
        {'project': project_id, 'photos': sorted(photo_keys), 'classes': list(classes)},
    )
    return [
        Vehicle(
            int(r.item_key),
            int(r.photo_key),
            to_wire(r.image_id),
            r.storage_key,
            _box4(r.bbox),
            int(r.width),
            int(r.height),
        )
        for r in rows
    ]


async def text_boxes_of_photos(
    session: AsyncSession,
    project_id: uuid.UUID,
    photo_keys: Sequence[int],
    *,
    detector: str,
    min_height_px: float,
    per_photo: int,
) -> list[PlatePhoto]:
    """The readable stored plate boxes of ``photo_keys``: accepted, a stored row to hang a reading on, found by
    ``detector``, at least ``min_height_px`` high in the photo, and not typed by a person or an import.

    At most ``per_photo`` boxes of a photo, the highest score first; a photo with none is absent."""
    if not photo_keys:
        return []
    rows = await session.execute(
        TEXT_BOXES_SQL,
        {
            'project': project_id,
            'photos': sorted(photo_keys),
            'detector': detector,
            'typed': list(TYPED_SOURCES),
            'min_px': min_height_px,
        },
    )
    by_photo: dict[int, dict[int, ReadableItem]] = {}
    for r in rows:
        photo = int(r.photo_key)
        items = by_photo.setdefault(photo, {})
        if sum(len(i.boxes) for i in items.values()) >= per_photo:
            continue
        box = ReadableBox(int(r.item_key), r.box_id, int(r.box_key), _box4(r.bbox))
        item = items.get(box.item_key)
        if item is None:
            item = ReadableItem(
                box.item_key, to_wire(r.image_id), r.storage_key, _box4(r.item_bbox)
            )
        items[box.item_key] = replace(item, boxes=(*item.boxes, box))
    return [
        PlatePhoto(photo, tuple(items[k] for k in sorted(items)))
        for photo, items in sorted(by_photo.items())
    ]
