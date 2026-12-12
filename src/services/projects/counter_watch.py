"""The process snapshot of the revision counters in ``deployment_counters`` (:mod:`src.db.repos.deployment_counters`).

One statement reads every counter this process watches (the project registry's revision, the accounts
revision and the settings revision of each project it has served), at most once a window
(:data:`WINDOW_SECONDS`) however many requests ask. The project registry's own poll runs the same statement
(:meth:`CounterWatch.read_now`), so a process makes about one such read a second, not one per request.

A cache that keys its entries on a counter calls :meth:`CounterWatch.revision`: ``None`` means the value is not
known now (the read failed, or too many counters are watched), and the caller must read the database instead,
never serve from the cache (a revoked API key must not stay valid because the database was unreachable).
A change then reaches every process within :data:`WINDOW_SECONDS` of its commit; the writer's own process reads
again at once, because a session that bumped a counter expires the snapshot when it commits.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING, Final

from sqlalchemy import event
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.config.database import DatabaseConfigError
from src.db.engine import get_poll_engine
from src.db.repos import deployment_counters as counters
from src.db.repos.projects import PROJECTS_REVISION
from src.db.session import sync_deployment_tx, system_actor


if TYPE_CHECKING:
    from collections.abc import Callable, Collection

logger = logging.getLogger(__name__)

WINDOW_SECONDS: Final = 1.0
"""How old the snapshot may be when a cache trusts it: the bound on how long a revoked key, a disabled person
or a changed setting is still served by another process."""
MAX_WATCHED: Final = 2048
"""The most counters one process watches; past it a counter is unknown, so its cache is bypassed."""

_READ_ERRORS = (SQLAlchemyError, OSError, DatabaseConfigError)

type Reader = Callable[[Collection[str]], dict[str, int]]


def read_from_database(names: Collection[str]) -> dict[str, int]:
    """The one statement, over the one-connection poll engine apart from the request pool. It reads
    deployment-wide counters and names no person, so it acts as the system: a caller reads it during API-key
    sign-in, before any actor is bound."""
    with (
        system_actor('counter watch'),
        Session(get_poll_engine()) as session,
        sync_deployment_tx(session, 'counter watch'),
    ):
        return counters.read_counters_sync(session, names)


class CounterWatch:
    def __init__(
        self, reader: Reader = read_from_database, *, window_s: float = WINDOW_SECONDS
    ) -> None:
        self._reader = reader
        self._window_s = window_s
        self._names: set[str] = {PROJECTS_REVISION, counters.ACCOUNTS_COUNTER}
        self._values: dict[str, int] = {}
        self._read_at = float('-inf')
        self._failed_at = float('-inf')
        self._ok = False
        self._lock = asyncio.Lock()
        self.local_bumps = 0
        """How many commits of this process bumped a counter: a reader that skips reads inside its own window
        asks again at once when this moved, so a writer never sees its own change late."""

    def read_now(self) -> dict[str, int]:
        """Run the statement now (the registry's poll calls it, in a thread); the values it read. A failed
        read forgets the snapshot, so nothing is trusted until a read succeeds."""
        try:
            values = self._reader(sorted(self._names))
        except _READ_ERRORS:
            self._ok = False
            self._failed_at = time.monotonic()
            self._values = {}
            raise
        self._values = values
        self._ok = True
        self._read_at = time.monotonic()
        return values

    def note_local_bump(self) -> None:
        """A session of this process bumped a counter and committed."""
        self.local_bumps += 1
        self.expire()

    def expire(self) -> None:
        """The snapshot is out of date (a session of this process bumped a counter and committed)."""
        self._read_at = float('-inf')

    async def revision(self, name: str) -> int | None:
        """The value of counter ``name`` (0 while its row does not exist), at most one window old; ``None``
        when it is not known now."""
        if name not in self._names:
            if len(self._names) >= MAX_WATCHED:
                return None
            self._names.add(name)
            self.expire()
        now = time.monotonic()
        if now - self._read_at >= self._window_s:
            if now - self._failed_at < self._window_s:
                return None
            async with self._lock:
                if time.monotonic() - self._read_at >= self._window_s:
                    try:
                        await asyncio.to_thread(self.read_now)
                    except _READ_ERRORS as exc:
                        logger.warning('counter_watch_read_failed error=%s', type(exc).__name__)
                        return None
        return self._values.get(name, 0) if self._ok else None


_PROCESS: dict[str, CounterWatch] = {}
"""The process watch under ``'watch'``, built on first use (a module dict, not a ``global``)."""


def get_counter_watch() -> CounterWatch:
    """The process watch, built on first use."""
    if 'watch' not in _PROCESS:
        _PROCESS['watch'] = CounterWatch()
    return _PROCESS['watch']


def _expire_after_a_bump(session: Session) -> None:
    watch = _PROCESS.get('watch')
    if session.info.pop(counters.BUMPED_INFO_KEY, False) and watch is not None:
        watch.note_local_bump()


event.listen(Session, 'after_commit', _expire_after_a_bump)
