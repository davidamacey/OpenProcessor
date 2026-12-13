"""The groups of plate text: one folded text per group, in folded-text order.

A group holds the readings of tier ``partial`` or ``confident`` (``GROUP_TIERS``); the tier of
each box stays on the box (``RegionBox.text_tier``) of the opened group. A group opens through the
crops list with ``same_text_as``, the box the group's representative names. While the effective mode is
``off`` the answer holds no group of a library or of a workspace whose regions are plate text
(``region_text_marked``); a workspace whose regions are ordinary text serves its groups under any mode.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.project_context import project_api_base
from src.db.repos import photo_reads
from src.db.repos.plate_text_groups import (
    GroupRow,
    RepresentativeRow,
    group_rows,
    group_total,
    representatives,
)
from src.db.session import project_tx
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_plate_text import (
    PlateTextGroup,
    PlateTextGroups,
    RepresentativeBox,
)
from src.services.curation.image_facts import region_thumbnail_url
from src.services.curation.list_cursor import (
    CursorError,
    cursor_carry,
    decode_cursor,
    encode_cursor,
)
from src.services.curation.plate_text_mode import project_mode, region_text_marked, text_admitted
from src.services.privacy.cover_redaction import plate_crops_covered


if TYPE_CHECKING:
    import uuid
    from typing import Any

    from sqlalchemy.ext.asyncio import AsyncSession

SORT_ID = 'plate_text_groups'


def _after(cursor: str | None) -> str | None:
    if cursor is None:
        return None
    after = decode_cursor(cursor, sort_id=SORT_ID)
    if len(after) != 1 or not isinstance(after[0], str):
        msg = 'cursor is not one this route served'
        raise CursorError(msg)
    return after[0]


def _total(cursor: str | None) -> tuple[int, bool] | None:
    carry = None if cursor is None else cursor_carry(cursor, sort_id=SORT_ID)
    if carry is None:
        return None
    return int(carry['total']), bool(carry['capped'])


def _group(
    row: GroupRow, rep: RepresentativeRow, prefix: str, key: str, *, covered: bool
) -> PlateTextGroup:
    crop_id = to_wire(rep.crop_id)
    return PlateTextGroup(
        text=row.text_fold,
        n_items=row.n_items,
        first_indexed_at=row.first_at.isoformat(),
        last_indexed_at=row.last_at.isoformat(),
        representative=RepresentativeBox(
            crop_id=crop_id,
            box_id=rep.box_id,
            bbox_norm=rep.bbox,
            thumbnail_url=None
            if covered
            else region_thumbnail_url(prefix, crop_id, rep.box_id, key),
            same_text_as=f'{crop_id}:{rep.box_id}',
        ),
    )


async def list_groups(
    session: AsyncSession, project: uuid.UUID, cursor: str | None, limit: int
) -> PlateTextGroups:
    """One page of groups after ``cursor``; no group while the effective mode is ``off`` for text that is
    plate text (a library's always, a workspace's when its profile marks it).

    Raises:
        CursorError: the cursor is garbage or belongs to another list (400).
    """
    after = _after(cursor)
    async with project_tx(session, project):
        mode = await project_mode(session, project)
        if not text_admitted(mode, marked=await region_text_marked(session, project)):
            return PlateTextGroups(next_cursor=None, total=0, effective_mode=mode, groups=[])
        rows = await group_rows(session, project, after, limit + 1)
        page = rows[:limit]
        reps = await representatives(session, project, [r.text_fold for r in page])
        total, capped = _total(cursor) or await group_total(session, project)
        covered = await plate_crops_covered(session, project)
        keys = await photo_reads.crop_cache_keys(
            session, project, [to_wire(r.crop_id) for r in reps.values()]
        )
    prefix = project_api_base()
    more = len(rows) > limit
    carry: dict[str, Any] = {'total': total, 'capped': capped}
    return PlateTextGroups(
        next_cursor=encode_cursor(SORT_ID, [page[-1].text_fold], carry) if more else None,
        total=total,
        total_capped=capped,
        effective_mode=mode,
        groups=[
            _group(
                r,
                reps[r.text_fold],
                prefix,
                keys[to_wire(reps[r.text_fold].crop_id)],
                covered=covered,
            )
            for r in page
        ],
    )
