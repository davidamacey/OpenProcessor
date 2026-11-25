"""The routes of the re-read and the vote: start a job, list the runs.

``POST region_text/reread`` and ``POST region_text/vote`` answer a job reference; the work is the
jobs of :mod:`src.services.curation.region_text_reread` and
:mod:`src.services.curation.region_text_vote`. A run is codes and counts, never a reading.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any

from src.db.repos.region_text import count_runs, list_runs
from src.db.session import project_tx
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_identity_text import RegionTextRun as RunWire, RegionTextRuns
from src.services.curation.list_cursor import (
    CursorError,
    cursor_carry,
    decode_cursor,
    encode_cursor,
)
from src.services.curation.region_text_reread import filter_has_text
from src.services.jobs.service import start_job


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.item_filter import ItemFilter

SORT_ID = 'region_text_runs'
REREAD = ('region_text_reread', 'Read text on objects again')
VOTE = ('region_text_vote', 'Vote over the photos of one object')


class RereadRefusedError(ValueError):
    """The request asks for something the re-read does not do (422 ``code``)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _ref(kind: tuple[str, str], job_id: uuid.UUID) -> JobRefWire:
    return JobRefWire(kind=kind[0], kind_label=kind[1], id=str(job_id), label=kind[1])


async def start_reread(
    session: AsyncSession,
    project: uuid.UUID,
    item_filter: ItemFilter | None,
    reader: str | None,
    idempotency_key: str | None,
) -> JobRefWire:
    """Queue the re-read of the filter's items.

    Raises:
        RereadRefusedError: a reader override (the region worker reads with the profile's reader
            only) or a filter that holds a reading (a job row never carries one).
    """
    if reader is not None:
        raise RereadRefusedError(
            'reader_override_unsupported',
            'a re-read uses the reader of the active region profile; change the profile instead',
        )
    if item_filter is not None and filter_has_text(item_filter):
        raise RereadRefusedError(
            'identity_text_filter_refused', 'a re-read filter cannot name a text'
        )
    params: dict[str, Any] = (
        {'filter': item_filter.model_dump(exclude_defaults=True)}
        if (item_filter is not None)
        else {}
    )
    started = await start_job(
        session,
        REREAD[0],
        project,
        params=params,
        requested_by='api',
        idempotency_key=idempotency_key,
    )
    return _ref(REREAD, started.job.id)


async def start_vote(
    session: AsyncSession,
    project: uuid.UUID,
    item_filter: ItemFilter | None,
    idempotency_key: str | None,
) -> JobRefWire:
    """Queue the vote over every group.

    Raises:
        RereadRefusedError: a filter (the vote runs over the groups of the library, not over a
            selection of items).
    """
    if item_filter is not None:
        raise RereadRefusedError(
            'vote_filter_unsupported', 'the vote runs over every group; leave the filter out'
        )
    started = await start_job(
        session,
        VOTE[0],
        project,
        params={},
        requested_by='api',
        idempotency_key=idempotency_key,
    )
    return _ref(VOTE, started.job.id)


def _after(cursor: str | None) -> tuple[dt.datetime, uuid.UUID] | None:
    if cursor is None:
        return None
    after = decode_cursor(cursor, sort_id=SORT_ID)
    try:
        return dt.datetime.fromisoformat(after[0]), uuid.UUID(after[1])
    except (IndexError, TypeError, ValueError) as exc:
        msg = 'cursor is not one this route served'
        raise CursorError(msg) from exc


def _wire(run: Any) -> RunWire:
    return RunWire(
        run_id=str(run.id),
        trigger=run.trigger,
        reader=run.reader,
        reader_version=run.reader_version,
        profile_config_id=None if run.profile_config_id is None else str(run.profile_config_id),
        profile_revision=run.profile_revision,
        job_id=None if run.job_id is None else str(run.job_id),
        started_at=run.started_at.isoformat(),
        finished_at=None if run.finished_at is None else run.finished_at.isoformat(),
        created_by=run.created_by,
        counts={k: int(v) for k, v in run.counts.items()},
    )


async def runs_page(
    session: AsyncSession, project: uuid.UUID, cursor: str | None, limit: int
) -> RegionTextRuns:
    """One page of runs, newest first.

    Raises:
        CursorError: the cursor is garbage or belongs to another list (400).
    """
    after = _after(cursor)
    carry = None if cursor is None else cursor_carry(cursor, sort_id=SORT_ID)
    async with project_tx(session, project):
        rows = await list_runs(session, project, after, limit + 1)
        total, capped = (
            (int(carry['total']), bool(carry['capped']))
            if carry
            else await count_runs(session, project)
        )
    page = rows[:limit]
    more = len(rows) > limit
    last = page[-1] if more else None
    return RegionTextRuns(
        next_cursor=None
        if last is None
        else encode_cursor(
            SORT_ID,
            [last.started_at.isoformat(timespec='microseconds'), str(last.id)],
            {'total': total, 'capped': capped},
        ),
        total=total,
        total_capped=capped,
        runs=[_wire(r) for r in page],
    )


__all__ = ['RereadRefusedError', 'runs_page', 'start_reread', 'start_vote']
