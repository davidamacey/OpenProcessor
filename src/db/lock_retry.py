"""Run DDL on a live database so a routine write cannot fail it, and say who blocked it when it fails.

``CREATE TABLE ... REFERENCES projects`` takes ``SHARE ROW EXCLUSIVE`` on ``projects``; ``DROP TABLE``
takes ``ACCESS EXCLUSIVE``. Both conflict with the ``ROW EXCLUSIVE`` that any open transaction holding
an ``UPDATE`` or ``INSERT`` on the table has (lock-mode conflict table:
https://www.postgresql.org/docs/18/explicit-locking.html#LOCKING-TABLES). A lock request that waits
also queues every later conflicting request behind it, so a long wait stalls the writers it waits
for: the practice is a short ``lock_timeout`` per try and a retry
(https://www.postgresql.org/docs/18/runtime-config-client.html#GUC-LOCK-TIMEOUT). A wait that ends
on ``lock_timeout`` is SQLSTATE ``55P03`` ``lock_not_available``
(https://www.postgresql.org/docs/18/errcodes-appendix.html).

:func:`run_ddl_with_lock_retry` is the one place this is done. Each try is a new transaction
(``SET LOCAL lock_timeout``), so a failed try leaves nothing and the caller's ``work`` runs again
from the start: it must check what exists before it creates. Tries are spaced by a jittered
exponential backoff until the budget is spent (tenacity ``stop_after_delay``,
``wait_exponential_jitter``: https://tenacity.readthedocs.io/en/stable/). While a try waits, a second
connection of the same pool samples ``pg_blocking_pids`` of the DDL backend
(https://www.postgresql.org/docs/18/functions-info.html#FUNCTIONS-INFO-SESSION-TABLE): the answer is
empty once the wait has ended, so it cannot be read after the failure. Another role's sessions show
only pid and user unless the role may read all stats
(https://www.postgresql.org/docs/18/monitoring-stats.html#MONITORING-STATS-VIEWS).
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import psycopg.errors
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, SQLAlchemyError
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_delay,
    wait_exponential_jitter,
)


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

logger = logging.getLogger(__name__)

_BLOCKERS = text(
    'SELECT p.pid, a.usename, a.application_name, a.state '
    'FROM unnest(pg_blocking_pids(:pid)) AS p(pid) LEFT JOIN pg_stat_activity a ON a.pid = p.pid'
)


@dataclass(frozen=True)
class LockRetryPolicy:
    """How long one try waits for a lock, and how long the tries go on.

    The defaults: a 5 s wait per try keeps the queue of writers behind our request short, while
    a routine transaction (a worker's batch commit, a request) is far shorter than that; the
    backoff (1 s doubling plus up to 1 s of jitter, at most 15 s) gives a longer transaction time to end without
    a busy loop; a 300 s budget outlasts any routine background write and ends before the 600 s a
    one-shot step is given, so a real stuck holder fails with its name instead of a step timeout.
    The budget is checked after each failed try, so the last try may end up to one try plus one
    backoff past it.
    """

    lock_timeout_s: int = 5
    budget_s: float = 300.0
    backoff_initial_s: float = 1.0
    backoff_max_s: float = 15.0
    probe_interval_s: float = 1.0


DDL_POLICY = LockRetryPolicy()


@dataclass(frozen=True)
class Blocker:
    """One session that held up the DDL: ``pid`` 0 is a prepared transaction; the other fields
    are ``None`` when the role cannot see that session."""

    pid: int
    user: str | None
    application_name: str | None
    state: str | None

    def __str__(self) -> str:
        detail = ', '.join(
            f'{name} {value!r}'
            for name, value in (
                ('user', self.user),
                ('application_name', self.application_name),
                ('state', self.state),
            )
            if value
        )
        return f'pid {self.pid}' + (f' ({detail})' if detail else ' (details not visible)')


class LockWaitExhaustedError(RuntimeError):
    """The DDL could not get its lock within the budget; ``blockers`` are the sessions last seen."""

    def __init__(self, message: str, blockers: tuple[Blocker, ...]) -> None:
        super().__init__(message)
        self.blockers = blockers


def _is_lock_not_available(exc: BaseException) -> bool:
    return isinstance(exc, DBAPIError) and isinstance(exc.orig, psycopg.errors.LockNotAvailable)


def _names(blockers: list[Blocker]) -> str:
    return '; '.join(map(str, blockers)) or 'no session was seen holding it'


async def _sample_blockers(
    engine: AsyncEngine, pid: int, seen: list[Blocker], interval_s: float
) -> None:
    """Keep ``seen`` as the last non-empty answer of ``pg_blocking_pids(pid)``, until cancelled.
    A probe that cannot run is not the DDL's failure: it only leaves ``seen`` as it was."""
    while True:
        await asyncio.sleep(interval_s)
        try:
            async with engine.connect() as conn:
                rows = (await conn.execute(_BLOCKERS, {'pid': pid})).all()
        except SQLAlchemyError:
            logger.debug('lock_blocker_probe_failed', exc_info=True)
            continue
        if rows:
            seen[:] = [Blocker(*row) for row in rows]


async def _attempt[T](
    engine: AsyncEngine,
    work: Callable[[AsyncConnection], Awaitable[T]],
    policy: LockRetryPolicy,
    seen: list[Blocker],
) -> T:
    seen.clear()
    tx_engine = engine.execution_options(isolation_level='READ COMMITTED')
    async with tx_engine.begin() as conn:
        await conn.execute(text(f"SET LOCAL lock_timeout = '{policy.lock_timeout_s}s'"))
        pid = (await conn.execute(text('SELECT pg_backend_pid()'))).scalar_one()
        probe = asyncio.create_task(_sample_blockers(engine, pid, seen, policy.probe_interval_s))
        try:
            return await work(conn)
        finally:
            probe.cancel()
            await asyncio.wait({probe})


async def run_ddl_with_lock_retry[T](
    engine: AsyncEngine,
    work: Callable[[AsyncConnection], Awaitable[T]],
    *,
    what: str,
    policy: LockRetryPolicy | None = None,
) -> T:
    """Run ``work(conn)`` in a transaction with ``SET LOCAL lock_timeout``; on ``lock_not_available``
    log the blockers and run it again in a new transaction, until ``policy.budget_s`` is spent.

    ``engine`` is the pool of the role that owns the DDL, with room for two connections (the DDL
    and the probe). ``what`` names the DDL in the logs and the error.

    Raises:
        LockWaitExhaustedError: every try waited out ``lock_timeout``; the message names the
            blockers last seen. Any other database error is raised as it is, at once.
    """
    policy = policy or DDL_POLICY
    seen: list[Blocker] = []

    def log_retry(state: RetryCallState) -> None:
        sleep = state.next_action.sleep if state.next_action else 0.0
        logger.warning(
            'ddl_lock_wait_retry what=%s attempt=%d lock_timeout=%ds next_try_in=%.1fs blockers=[%s]',
            what,
            state.attempt_number,
            policy.lock_timeout_s,
            sleep,
            _names(seen),
        )

    retrying = AsyncRetrying(
        retry=retry_if_exception(_is_lock_not_available),
        stop=stop_after_delay(policy.budget_s),
        wait=wait_exponential_jitter(multiplier=policy.backoff_initial_s, max=policy.backoff_max_s),
        before_sleep=log_retry,
        reraise=True,
    )
    try:
        return await retrying(_attempt, engine, work, policy, seen)
    except DBAPIError as exc:
        if not _is_lock_not_available(exc):
            raise
        tries = retrying.statistics['attempt_number']
        msg = (
            f'{what}: no lock after {tries} tries within the {policy.budget_s:g} s budget '
            f'(lock_timeout {policy.lock_timeout_s} s each); blocked by: {_names(seen)}'
        )
        raise LockWaitExhaustedError(msg, tuple(seen)) from exc
