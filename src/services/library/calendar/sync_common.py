"""What the calendar sync of every provider shares: the span of dates wanted, and the guarded write.

A sync writes in its own short transactions and never while a network call is open. Before each write it
checks, in the same transaction and under a share lock, that the account is still active, so nothing lands
after the person disconnected (``DisconnectedError``).
"""

from __future__ import annotations

import datetime as dt
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from src.core.logging import get_logger
from src.db.repos import library_calendar as repo
from src.services.events.publish import apublish
from src.tasks.runtime.context import JobResult


if TYPE_CHECKING:
    import uuid
    from collections.abc import AsyncIterator

    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

NO_PHOTO_BEHIND: Final = dt.timedelta(days=365)
OLDEST_BEHIND: Final = dt.timedelta(days=365 * 30)
AHEAD: Final = dt.timedelta(days=365)
RENEW_WITHIN: Final = dt.timedelta(days=90)
"""The occurrences are listed again when the stored window ends within this of now."""
REAUTH_EVENT: Final = 'calendar.needs_reauth'
EVENT_TOPIC: Final = 'calendar'


@dataclass
class Counts:
    upserted: int = 0
    deleted: int = 0
    resets: int = 0
    sources: int = 0
    capped: int = 0
    changed: set[str] = field(default_factory=set)
    """The external ids of the entries a pass wrote: the ones matching looks at again."""


@dataclass(frozen=True)
class Plan:
    """What one run of the job shares across its calendars."""

    keep_description: bool
    now: dt.datetime
    window: tuple[dt.datetime, dt.datetime]
    """The span the occurrences of recurring entries are wanted for."""
    account_key: int


class DisconnectedError(Exception):
    """The person disconnected the account while the job ran: nothing more is written for it."""


@asynccontextmanager
async def writing(ctx: JobContext, project: uuid.UUID, account_key: int) -> AsyncIterator[Any]:
    """A session for a write of this job. The account must still be active, checked in the same
    transaction with a share lock (a disconnect waits for it), so no write lands after a disconnect.

    Raises:
        DisconnectedError: the account is no longer active or holds no secret.
    """
    async with ctx.session() as session:
        if not await repo.account_is_active(session, project, account_key):
            raise DisconnectedError
        yield session


def window_is_stale(source: repo.SourceRow, plan: Plan) -> bool:
    """Whether the occurrences of this calendar were listed for a narrower window than the wanted one."""
    return (
        source.instances_from is None
        or source.instances_to is None
        or plan.window[0] < source.instances_from
        or source.instances_to < plan.now + RENEW_WITHIN
    )


async def needs_reauth(
    ctx: JobContext, project: uuid.UUID, target: repo.SyncTarget, reason: str
) -> JobResult:
    """The connection is gone or unusable (a revoked grant, a refused password, a secret no key opens): the
    account stops syncing, a ``calendar.needs_reauth`` event reaches the project's feed, the person reconnects."""
    async with writing(ctx, project, target.account_key) as session:
        await repo.mark_needs_reauth(session, project, target.account_key, reason)
        await apublish(
            REAUTH_EVENT,
            {'topic': EVENT_TOPIC, 'account_id': str(target.account_id)},
            project=project,
            session=session,
        )
    logger.warning('calendar_needs_reauth', reason=reason)
    return JobResult({'status': 'needs_reauth', 'reason': reason}, with_errors=True)


def window_for(first_photo: dt.date | None, now: dt.datetime) -> tuple[dt.datetime, dt.datetime]:
    """From the day of the oldest photo (at most 30 years back; a year back with no photo) to a year ahead."""
    behind = (now - OLDEST_BEHIND).date()
    start = (
        now.date() - NO_PHOTO_BEHIND if first_photo is None else max(first_photo, behind)
    )  # fmt: skip
    return dt.datetime.combine(start, dt.time.min, tzinfo=dt.UTC), now + AHEAD
