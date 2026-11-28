"""The stored rule of a library's smart albums, read by their wire ids.

One statement for any number of ids (``uq_smart_albums_smart_album_id``: project, then the id), so a read of
a rule never costs a query per album. The writes and the page of the albums are in
:mod:`src.services.library.smart_albums`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

from sqlalchemy import text

from src.db.queries.library_filter.collections import SMART_ALBUM_RULES_SQL


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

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
