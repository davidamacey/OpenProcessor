"""``op.periodic.accounts_prune``: expired sessions and sign-in flows, dead job keys, and the audit rows past 400 days.

Sessions are kept 30 days past their absolute expiry (a person's list still shows that one ended and
why), flows one day and job keys 30 days past their expiry (A14: ``ix_user_sessions_expires``,
``ix_auth_flows_expires`` and ``ix_api_keys_job_expiry``). The audit log is append only; its rows older than ``AUDIT_RETENTION`` go through ``op_audit_prune``, the one delete
path the database allows (it refuses a cut-off nearer than 400 days). Each statement removes at most
``PRUNE_BATCH`` rows in a transaction of its own, so the tick never holds a long lock; it repeats while
a batch is full. Only one tick runs at a time (advisory lock ``ACCOUNTS_PRUNE``).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.config.advisory_locks import ACCOUNTS_PRUNE
from src.core.logging import get_logger
from src.db.repos import accounts, api_keys
from src.db.session import async_session_factory, deployment_tx
from src.domain.access import AUDIT_RETENTION
from src.services.periodic.runner import tick_lock


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from sqlalchemy.ext.asyncio import AsyncSession

logger = get_logger(__name__)

TASK = 'op.periodic.accounts_prune'
SESSION_HISTORY = dt.timedelta(days=30)
FLOW_HISTORY = dt.timedelta(days=1)
JOB_KEY_HISTORY = dt.timedelta(days=30)
MAX_BATCHES = 1000
"""A tick stops after this many full batches of one kind; the next tick goes on."""


@dataclass
class PruneReport:
    sessions: int = 0
    flows: int = 0
    job_keys: int = 0
    audit: int = 0
    skipped_busy: bool = False


async def _drain(statement: Callable[[AsyncSession], Awaitable[int]], *, full: int) -> int:
    """Run one batch statement in a transaction each until a batch comes back short."""
    total = 0
    for _ in range(MAX_BATCHES):
        async with async_session_factory()() as session, deployment_tx(session, 'accounts prune'):
            removed = await statement(session)
        total += removed
        if removed < full:
            break
    return total


async def tick(*, now: dt.datetime | None = None) -> PruneReport:
    moment = now or dt.datetime.now(dt.UTC)
    report = PruneReport()
    async with tick_lock(ACCOUNTS_PRUNE) as held:
        if not held:
            report.skipped_busy = True
            return report
        report.sessions = await _drain(
            lambda s: accounts.delete_expired_sessions(s, moment - SESSION_HISTORY),
            full=accounts.PRUNE_BATCH,
        )
        report.flows = await _drain(
            lambda s: accounts.delete_expired_flows(s, moment - FLOW_HISTORY),
            full=accounts.PRUNE_BATCH,
        )
        report.job_keys = await _drain(
            lambda s: api_keys.delete_dead_job_keys(s, moment - JOB_KEY_HISTORY),
            full=accounts.PRUNE_BATCH,
        )
        async with async_session_factory()() as session, deployment_tx(session, 'audit prune'):
            report.audit = await accounts.prune_audit(session, moment - AUDIT_RETENTION)
    logger.info(
        'accounts_pruned',
        sessions=report.sessions,
        flows=report.flows,
        job_keys=report.job_keys,
        audit=report.audit,
    )
    return report
