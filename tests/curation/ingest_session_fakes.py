"""Count the PostgreSQL sessions an ingest opens, over the in-memory record (``_record_fake``).

A session here is one pool checkout and one transaction, whatever the code runs inside it. The
record answers every repository call without a network, so the count is the code's own.
``count_sessions`` patches every module that imported ``async_session_factory`` and records, for
each pending-rows write, which session it ran in.
"""

from __future__ import annotations

import asyncio
import dataclasses
import sys
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import src.db.session as db_session
from src.services.curation import ingest_dedup, ingest_index


if TYPE_CHECKING:
    from collections.abc import Callable

    import pytest
    from _record_fake import Record

_REAL_FACTORY = db_session.async_session_factory


@dataclasses.dataclass
class Sessions:
    """Sessions opened (pool checkouts; each is one transaction and one COMMIT)."""

    opened: int = 0
    peak: int = 0
    open_now: int = 0
    made: list[Any] = dataclasses.field(default_factory=list)
    """The sessions in the order they were opened."""
    pending_in: list[Any] = dataclasses.field(default_factory=list)
    """The session of each pending-rows write."""


class _Session:
    def __init__(self, counts: Sessions) -> None:
        self._counts = counts
        self.sync_session = SimpleNamespace(info={})

    async def __aenter__(self) -> _Session:
        self._counts.opened += 1
        self._counts.made.append(self)
        self._counts.open_now += 1
        self._counts.peak = max(self._counts.peak, self._counts.open_now)
        await asyncio.sleep(0)
        return self

    async def __aexit__(self, *_exc: object) -> None:
        self._counts.open_now -= 1

    def in_transaction(self) -> bool:
        return False


def count_sessions(monkeypatch: pytest.MonkeyPatch, record: Record) -> Sessions:
    counts = Sessions()
    project = uuid.uuid4()

    def factory() -> Callable[[], _Session]:
        return lambda: _Session(counts)

    for module in list(sys.modules.values()):
        if module in (ingest_index, ingest_dedup) or (
            getattr(module, 'async_session_factory', None) is _REAL_FACTORY
        ):
            monkeypatch.setattr(module, 'async_session_factory', factory)
        if hasattr(module, 'bound_project_id') and module.__name__.startswith('src.'):

            async def bound() -> uuid.UUID:
                return project

            monkeypatch.setattr(module, 'bound_project_id', bound)

    async def enqueue(session: Any, *args: Any) -> int:
        counts.pending_in.append(session)
        return await record.enqueue_pending(session, *args)

    monkeypatch.setattr(ingest_index, 'enqueue_pending', enqueue)
    return counts
