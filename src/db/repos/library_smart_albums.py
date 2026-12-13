"""The stored rule of a library's smart albums, read by their wire ids.

One statement for any number of ids (``uq_smart_albums_smart_album_id``: project, then the id), so a read of
a rule never costs a query per album. The writes and the page of the albums are in
:mod:`src.services.library.smart_albums`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

from sqlalchemy import text

from src.db.queries.library_filter.collections import (
    SMART_ALBUM_COUNT_SQL,
    SMART_ALBUM_DELETE_SQL,
    SMART_ALBUM_INSERT_SQL,
    SMART_ALBUM_RULES_SQL,
)
from src.db.queries.totals import rows_in_budget


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


class StoredRule(NamedTuple):
    smart_album_id: Any
    rule: dict[str, Any]
    kind: str
    smart_album_key: int


async def stored_rules(
    session: AsyncSession, project: uuid.UUID, smart_album_ids: Sequence[str]
) -> list[StoredRule]:
    """The rule, kind and key of each of the project's smart albums named by ``smart_album_ids``
    (canonical UUID text); an id the project lacks is absent."""
    rows = await session.execute(
        text(SMART_ALBUM_RULES_SQL), {'project': project, 'ids': sorted(smart_album_ids)}
    )
    return [StoredRule(*r) for r in rows.all()]


_COUNT = text(SMART_ALBUM_COUNT_SQL)
_INSERT = text(SMART_ALBUM_INSERT_SQL)
_DELETE = text(SMART_ALBUM_DELETE_SQL)


def _statement(sql: str) -> Any:
    return text(sql)


async def page_counts(
    session: AsyncSession, sql: str, params: Mapping[str, Any], budget_ms: int
) -> list[Any] | None:
    """The rows (position, count, cover) of the counting statement ``sql`` read inside ``budget_ms``, or
    ``None`` when it ran over."""
    return await rows_in_budget(session, _statement(sql), params, budget_ms)


async def album_page(
    session: AsyncSession, sql: str, params: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """The rows of a page of smart albums (``smart_albums_page_sql``)."""
    return [dict(r) for r in (await session.execute(_statement(sql), params)).mappings()]


async def album_total(session: AsyncSession, project: uuid.UUID) -> Any:
    """How many smart albums the library holds."""
    return (await session.execute(_COUNT, {'project': project})).scalar_one()


async def album_row(
    session: AsyncSession, sql: str, project: uuid.UUID, params: Mapping[str, Any]
) -> Any | None:
    """The first row of the one-album statement ``sql`` (a read or an update) as a mapping, or ``None``."""
    found = await session.execute(_statement(sql), {'project': project, **params})
    return found.mappings().first()


async def insert_album(session: AsyncSession, project: uuid.UUID, params: Mapping[str, Any]) -> Any:
    """Insert a smart album (revision 1); its row as a mapping."""
    return (await session.execute(_INSERT, {'project': project, **params})).mappings().one()


async def delete_album(session: AsyncSession, params: Mapping[str, Any]) -> Any | None:
    """Delete a smart album; its row, or ``None`` when it was not there."""
    return (await session.execute(_DELETE, params)).first()
