"""A fake database session that answers the three statements of ``project_totals`` from dicts.

It reads the summary view each statement names (``sum_items_now``, ``sum_photos_now``,
``sum_region_now``), records the statement text and never opens a transaction, so
``deployment_tx`` and ``project_tx`` run over it unchanged.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any, cast


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


class SummarySession:
    def __init__(
        self,
        *,
        items: dict[uuid.UUID, tuple[int, int, int]] | None = None,
        photos: dict[uuid.UUID, int] | None = None,
        region: list[tuple[uuid.UUID, str, int]] | None = None,
        fail: Exception | None = None,
    ) -> None:
        self.items = items or {}
        self.photos = photos or {}
        self.region = region or []
        self.fail = fail
        self.statements: list[str] = []

    @property
    def session(self) -> AsyncSession:
        """This fake where an ``AsyncSession`` is expected."""
        return cast('AsyncSession', self)

    def in_transaction(self) -> bool:
        return False

    async def commit(self) -> None:
        return None

    async def rollback(self) -> None:
        return None

    async def execute(self, statement: Any, params: Any = None) -> list[tuple[Any, ...]]:
        sql = str(statement)
        self.statements.append(sql)
        if self.fail is not None:
            raise self.fail
        if 'sum_items_now' in sql:
            return [(p, *v) for p, v in self.items.items()]
        if 'sum_photos_now' in sql:
            return list(self.photos.items())
        assert 'sum_region_now' in sql
        return list(self.region)
