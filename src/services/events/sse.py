"""The resumable event stream behind the SSE routes, free of any web framework.

The routes (``src/routers/curation/_event_streams.py``) turn each :class:`Frame` into a
``fastapi.sse.ServerSentEvent`` with ``id="<xid>-<id>"``; the browser re-sends the last id as
``Last-Event-ID`` on reconnect
(https://fastapi.tiangolo.com/tutorial/server-sent-events/#resuming-with-last-event-id).
A stream holds no database connection between queries.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.services.events.cursor import START, Cursor, InvalidCursorError
from src.services.events.listener import Overflow, Subscription, get_listener
from src.services.events.publish import DEPLOYMENT_JOB_PREFIX, DEPLOYMENT_WIDE_PREFIXES, OWNER_FIELD


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from src.db.repos.events import EventRow
    from src.services.events.stream_guard import StreamGuard


@dataclass(frozen=True)
class Frame:
    event: str
    data: dict[str, Any]
    id: str | None = None


async def open_subscription(slug: str | None) -> AsyncIterator[Subscription]:
    """Join a project's stream (``None``: the global one) for the life of the request."""
    listener = get_listener()
    sub = await listener.subscribe(slug)
    try:
        yield sub
    finally:
        await listener.unsubscribe(sub)


def wire_event(slug: str | None, row: EventRow) -> dict[str, Any]:
    """The event as the browser has always seen it: payload fields plus ``type`` and ``project``."""
    return {
        **{k: v for k, v in row.payload.items() if k != OWNER_FIELD},
        'type': row.type,
        'project': slug,
    }


def _owned_by(row: EventRow, person: int, *, admin: bool = False) -> bool:
    """A global event is for a person when it is about a project they own, or about the deployment; the
    events of a deployment-level job are for an administrator (``GET /jobs`` is theirs)."""
    if admin and row.type.startswith(DEPLOYMENT_JOB_PREFIX):
        return True
    return row.type.startswith(DEPLOYMENT_WIDE_PREFIXES) or row.payload.get(OWNER_FIELD) == person


def _wanted(event: dict[str, Any], topic: str | None, class_id: int | None) -> bool:
    if topic is not None and event.get('topic') not in (None, topic):
        return False
    if class_id is not None:
        cid = event.get('class_id')
        # Events without a class_id are not about one class; a class-filtered client skips them.
        if cid is None or int(cid) != class_id:
            return False
    return True


def _frame(
    sub: Subscription,
    row: EventRow,
    topic: str | None,
    class_id: int | None,
    person: int | None = None,
    *,
    admin: bool = False,
) -> Frame | None:
    if person is not None and not _owned_by(row, person, admin=admin):
        return None
    data = wire_event(sub.slug, row)
    if not _wanted(data, topic, class_id):
        return None
    return Frame(id=Cursor(row.xid, row.id).format(), event=row.type, data=data)


def _reset(reason: str, head: Cursor) -> Frame:
    return Frame(
        event='reset', data={'reason': reason}, id=head.format() if head != START else None
    )


_ENDED = object()
"""What :func:`_next_item` answers when the credential of the stream no longer stands."""


async def _next_item(sub: Subscription, guard: StreamGuard | None) -> Any:
    """The next queued row, ``None`` when a heartbeat passed with nothing queued, or ``_ENDED`` when the
    guard says the credential no longer stands (it is asked on each row and each heartbeat)."""
    try:
        item = await asyncio.wait_for(sub.queue.get(), None if guard is None else guard.interval)
    except TimeoutError:
        item = None
    if guard is not None and not await guard.holds():
        return _ENDED
    return item


async def event_stream(
    sub: Subscription,
    last_event_id: str | None,
    *,
    topic: str | None = None,
    class_id: int | None = None,
    person: int | None = None,
    admin: bool = False,
    guard: StreamGuard | None = None,
) -> AsyncIterator[Frame]:
    """Replay from ``last_event_id`` up to the cursor the subscription joined at, then go live.

    ``person`` is the viewer of the global stream: only the events about their projects (and the
    deployment-wide ones; with ``admin`` also the events of the jobs of no project) are framed;
    ``None`` frames every event, as a project stream does (its project was checked when it opened). ``guard`` is asked at most every heartbeat whether the credential
    still stands; the stream ends when it does not (finding F12)."""
    listener = get_listener()
    position = sub.start
    if last_event_id:
        try:
            resume = Cursor.parse(last_event_id)
            reason = await listener.reset_reason(sub.project_id, resume)
        except InvalidCursorError:
            resume, reason = None, 'cursor_invalid'
        if reason is not None:
            yield _reset(reason, sub.start)
        elif resume is not None:
            while resume < sub.start:
                rows = [
                    r
                    for r in await listener.read_after(sub.project_id, resume)
                    if Cursor(r.xid, r.id) <= sub.start
                ]
                if not rows:
                    break
                for row in rows:
                    resume = Cursor(row.xid, row.id)
                    if (
                        frame := _frame(sub, row, topic, class_id, person, admin=admin)
                    ) is not None:
                        yield frame
            position = max(resume, sub.start)
    while True:
        item = await _next_item(sub, guard)
        if item is _ENDED:
            return
        if item is None:
            continue
        if isinstance(item, Overflow):
            yield Frame(event='reconnect', data={'reason': 'slow_client'})
            return
        if Cursor(item.xid, item.id) <= position:
            continue
        if (frame := _frame(sub, item, topic, class_id, person, admin=admin)) is not None:
            yield frame
