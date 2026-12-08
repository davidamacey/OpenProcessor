"""The plate readings of one library photo, read by the photo's key.

Each statement runs inside the caller's ``project_tx`` as the application role. The statements are
module constants so the plan test (``tests/db/test_identity_text_library_search_plans.py``) reads the
very text the code sends. A reading is a box of a vehicle item of the photo with a text
(``ix_items_photo_key``, then ``uq_box_state_item_box``); a rejected box is no reading; the two readers'
texts come from ``box_texts`` by its primary key ``(box_key, reader)``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.types import Text


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

VEHICLES_CAP: Final = 64
"""The most vehicles one photo is searched for a drawn plate: four times the pass's own per-photo bound (16)."""
READINGS_CAP: Final = 64
"""The most readings one photo serves: four times the reader's own per-photo bound (16)."""

_LIVE = (
    'FROM items i JOIN box_state b ON b.item_key = i.item_key WHERE i.photo_key = :key '
    "AND i.project_id = :project AND b.project_id = :project AND b.state <> 'rejected' "
    'AND b.text IS NOT NULL'
)

READINGS_SQL = text(
    'SELECT i.crop_id, b.box_id, b.bbox, b.text, b.text_tier, b.text_source, b.text_choice, '  # nosec B608  constant fragments
    'b.text_disagreement, b.text_reader, '
    '(SELECT jsonb_object_agg(t.reader, t.text) FROM box_texts t WHERE t.box_key = b.box_key '
    "AND t.project_id = :project AND t.reader IN ('line_reader', 'ocr') AND t.text IS NOT NULL) "
    f'AS texts {_LIVE} ORDER BY i.item_key, b.ordinal LIMIT :cap'
)

SUMMARY_SQL = text(
    'SELECT count(*)::int AS n, count(*) FILTER (WHERE b.text_disagreement)::int AS to_check '  # nosec B608  constant fragments
    f'{_LIVE}'
)

LEDGER_SQL = text(
    'SELECT kind, state FROM analysis_ledger WHERE photo_key = :key '
    "AND kind IN ('identity_text_boxes', 'identity_text_read')"
)

VEHICLES_OF_PHOTO_SQL = text(
    'SELECT i.crop_id, st.bbox FROM items i JOIN item_state st ON st.item_key = i.item_key '
    'WHERE i.photo_key = :key AND i.project_id = :project AND st.project_id = :project '
    'AND NOT st.excluded AND lower(st.detector_class_name) = ANY(:classes) '
    'ORDER BY st.area, i.item_key LIMIT :cap'
).bindparams(bindparam('classes', type_=ARRAY(Text())))

HOLDS_BOX_SQL = text(
    'SELECT 1 FROM items i JOIN box_state b ON b.item_key = i.item_key '
    'WHERE i.crop_id = :crop AND i.photo_key = :key AND i.project_id = :project '
    "AND b.project_id = :project AND b.box_id = :box AND b.state <> 'rejected'"
)


async def readings(
    session: AsyncSession, project: uuid.UUID, photo_key: int
) -> Sequence[Mapping[str, Any]]:
    """The photo's readings, at most :data:`READINGS_CAP`, by vehicle then box order."""
    found = await session.execute(
        READINGS_SQL, {'key': photo_key, 'project': project, 'cap': READINGS_CAP}
    )
    return [dict(r) for r in found.mappings()]


async def summary(session: AsyncSession, project: uuid.UUID, photo_key: int) -> tuple[int, int]:
    """``(readings, readings the two readers disagree on)`` of the photo."""
    row = (await session.execute(SUMMARY_SQL, {'key': photo_key, 'project': project})).one()
    return int(row.n), int(row.to_check)


async def ledger_states(session: AsyncSession, photo_key: int) -> dict[str, str]:
    """The state of the photo's two plate-reading ledger rows, by kind (a kind never run is absent)."""
    found = await session.execute(LEDGER_SQL, {'key': photo_key})
    return {r.kind: r.state for r in found}


async def vehicles_of_photo(
    session: AsyncSession, project: uuid.UUID, photo_key: int, classes: Sequence[str]
) -> list[tuple[uuid.UUID, list[float]]]:
    """``(crop_id, box)`` of the photo's vehicle items (lower-case ``classes``), the smallest box first, at
    most :data:`VEHICLES_CAP`."""
    found = await session.execute(
        VEHICLES_OF_PHOTO_SQL,
        {'key': photo_key, 'project': project, 'classes': list(classes), 'cap': VEHICLES_CAP},
    )
    return [(r.crop_id, [float(v) for v in r.bbox]) for r in found]


async def holds_box(
    session: AsyncSession, project: uuid.UUID, photo_key: int, crop_id: uuid.UUID, box_id: str
) -> bool:
    """Whether the vehicle item ``crop_id`` of the photo holds the live box ``box_id``."""
    row = (
        await session.execute(
            HOLDS_BOX_SQL,
            {'crop': crop_id, 'key': photo_key, 'project': project, 'box': box_id},
        )
    ).first()
    return row is not None
