"""The privacy policy of text on an object: one row per project (no row reads as ``off``).

Every function takes a session already inside ``project_tx`` and never commits. This module reads
the row; the writes belong to the policy route's lane.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import select

from src.db.models.library_advanced import IdentityTextPolicy


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class PolicyRow:
    mode: str
    raw_retention_days: int | None
    revision: int


async def read_policy(session: AsyncSession, project_id: uuid.UUID) -> PolicyRow | None:
    """The project's policy row (primary key ``project_id``); ``None`` before the first ``PUT``."""
    row = (
        await session.execute(
            select(
                IdentityTextPolicy.mode,
                IdentityTextPolicy.raw_retention_days,
                IdentityTextPolicy.revision,
            ).where(IdentityTextPolicy.project_id == project_id)
        )
    ).one_or_none()
    return None if row is None else PolicyRow(row.mode, row.raw_retention_days, row.revision)
