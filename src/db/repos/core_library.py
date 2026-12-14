"""The two statements of the built-in ``core`` library's start: its single-creator lock and
whether it already holds a photo."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import exists, select, text

from src.config.advisory_locks import LIBRARY_CORE_ENSURE
from src.db.models.photos import Photo


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

_LOCK = text(f'SELECT pg_advisory_xact_lock({LIBRARY_CORE_ENSURE}, 0)')  # nosec B608  an int constant
_TABLE_EXISTS = text('SELECT to_regclass(:name) IS NOT NULL')


async def lock_core_ensure(session: AsyncSession) -> None:
    """Serialise the processes that start together on ``core``'s space check; held to the end of
    the transaction."""
    await session.execute(_LOCK)


async def project_has_photos(session: AsyncSession, project_id: uuid.UUID) -> bool:
    """Whether the project holds any photo: an ``EXISTS``. For a project that holds photos the planner starts a
    scan of ``photos`` and stops at the first match (a handful of rows read); for a project with none it reads
    ``ix_photos_added_xid`` (``tests/db/test_core_library_site_plans.py`` reads both plans)."""
    return bool(await session.scalar(select(exists().where(Photo.project_id == project_id))))


async def table_exists(session: AsyncSession, qualified_name: str) -> bool:
    """Whether the table ``qualified_name`` (schema-qualified) exists."""
    return bool((await session.execute(_TABLE_EXISTS, {'name': qualified_name})).scalar_one())
