"""The entities the graph build makes: holidays (G17 for holidays, and their creation).

A holiday entity is a machine entity (``create_machine_entities``, with the stage's analyser) and a ``holiday_details``
row that carries its key. The key is unique in the project (``uq_holiday_details_key``), so a holiday seen again in a
later build resolves to the entity it already has.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from sqlalchemy import bindparam, select
from sqlalchemy.dialects.postgresql import UUID

from src.db.models.library_graph import HolidayDetail
from src.db.repos.gallery_state import create_machine_entities


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

HOLIDAY: Final = 'holiday'


HOLIDAY_ENTITIES = select(HolidayDetail.holiday_key, HolidayDetail.entity_key).where(
    HolidayDetail.project_id == bindparam('p', type_=UUID(as_uuid=True))
)
"""The holiday key and entity key of every holiday the project holds (G17; ``uq_holiday_details_key``)."""


async def holiday_entities(session: AsyncSession, project: uuid.UUID) -> dict[str, int]:
    """Holiday key to entity key for every holiday the project holds."""
    rows = await session.execute(HOLIDAY_ENTITIES, {'p': project})
    return {r.holiday_key: r.entity_key for r in rows}


async def ensure_holidays(
    session: AsyncSession,
    project: uuid.UUID,
    analyser_id: int,
    wanted: Mapping[str, tuple[str, str, str | None]],
) -> dict[str, int]:
    """Entity key for each wanted holiday key, creating the missing ones. ``wanted`` maps a holiday key to its
    ``(name, country, subdivision)``. Returns the entity key of every wanted key."""
    known = await holiday_entities(session, project)
    missing = [key for key in wanted if key not in known]
    if missing:
        refs = await create_machine_entities(
            session,
            project,
            HOLIDAY,
            [(wanted[key][0], {'analyser_id': analyser_id}) for key in missing],
        )
        session.add_all(
            HolidayDetail(
                entity_key=ref.entity_key,
                project_id=project,
                analyser_id=analyser_id,
                holiday_key=key,
                country_code=wanted[key][1],
                subdivision=wanted[key][2],
            )
            for key, ref in zip(missing, refs, strict=True)
        )
        await session.flush()
        known.update({key: ref.entity_key for key, ref in zip(missing, refs, strict=True)})
    return {key: known[key] for key in wanted}
