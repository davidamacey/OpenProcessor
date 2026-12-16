"""The holdout freeze history, newest first, for tests that check what a freeze wrote.

No route or task lists the history, so the product has no read for it; the rows are read here.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from sqlalchemy import select

from src.db.models import HoldoutFreeze
from src.db.repos.records import HoldoutFreezeRow, _freeze_row


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


async def list_holdout_freezes(
    session: AsyncSession, project_id: uuid.UUID, *, limit: int = 50
) -> list[HoldoutFreezeRow]:
    """The freezes of ``project_id``, newest first (ids are time-ordered uuidv7)."""
    rows = (
        await session.execute(
            select(HoldoutFreeze)
            .where(HoldoutFreeze.project_id == project_id)
            .order_by(HoldoutFreeze.id.desc())
            .limit(limit)
        )
    ).scalars()
    return [_freeze_row(r) for r in rows]
