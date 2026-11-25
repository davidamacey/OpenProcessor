"""Fakes for the calendar sync tests: Google's events endpoint as a script, a job context and the repository.

``SyncWorld`` adds the ``events.list`` endpoint to ``GoogleWorld``: a test scripts the answers of one
calendar in the order they are asked for, and the world records every request (so a test can read the
parameters and the timeout of each). A request the script did not expect fails the test.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote

from _calendar_fakes import PROJECT, SLUG, Call, FakeRepo, FakeTx, GoogleWorld, response

from src.db.repos.library_calendar import SourceRow, SyncTarget


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterable

    import requests

EVENTS = 'https://www.googleapis.com/calendar/v3/calendars/'
USAGE_LIMIT = {'error': {'errors': [{'domain': 'usageLimits', 'reason': 'rateLimitExceeded'}]}}
Answer = tuple[int, dict[str, Any]]


def page(
    items: Iterable[dict[str, Any]], *, next_page: str | None = None, sync: str | None = None
) -> Answer:
    body: dict[str, Any] = {'items': list(items)}
    if next_page:
        body['nextPageToken'] = next_page
    if sync:
        body['nextSyncToken'] = sync
    return 200, body


def timed(external_id: str, summary: str = 'Dinner', day: int = 13, **over: Any) -> dict[str, Any]:
    return {
        'id': external_id,
        'status': 'confirmed',
        'summary': summary,
        'start': {'dateTime': f'2026-06-{day:02d}T20:00:00+01:00', 'timeZone': 'Europe/Lisbon'},
        'end': {'dateTime': f'2026-06-{day:02d}T22:00:00+01:00', 'timeZone': 'Europe/Lisbon'},
        'updated': '2026-06-01T10:00:00.000Z',
        'description': 'private notes',
        'attendees': [{'email': 'bea@example.org'}],
        **over,
    }


class SyncWorld(GoogleWorld):
    """``GoogleWorld`` plus ``events.list`` per calendar, from a script."""

    def __init__(self) -> None:
        super().__init__()
        self.scripts: dict[str, list[Answer]] = {}
        self.asked: dict[str, list[Call]] = {}
        self.instance_scripts: dict[tuple[str, str], list[Answer]] = {}
        self.instance_makers: dict[tuple[str, str], Callable[[dict[str, Any]], Answer]] = {}
        self.asked_instances: dict[tuple[str, str], list[Call]] = {}
        self.refresh_error: str | None = None

    def script(self, calendar_id: str, *answers: Answer) -> None:
        self.scripts.setdefault(calendar_id, []).extend(answers)

    def script_instances(self, calendar_id: str, event_id: str, *answers: Answer) -> None:
        """What ``events.instances`` of one recurring entry answers, page by page."""
        self.instance_scripts.setdefault((calendar_id, event_id), []).extend(answers)

    def instances_from(
        self, calendar_id: str, event_id: str, maker: Callable[[dict[str, Any]], Answer]
    ) -> None:
        """Answer every ``events.instances`` request of one entry with ``maker(params)``."""
        self.instance_makers[(calendar_id, event_id)] = maker

    def _instances(self, call: Call, calendar_id: str, event_id: str) -> requests.Response:
        key = (calendar_id, event_id)
        self.asked_instances.setdefault(key, []).append(call)
        if key in self.instance_makers:
            return response(*self.instance_makers[key](call.params))
        script = self.instance_scripts.get(key)
        if not script:
            raise AssertionError(
                f'the test did not script instances of {event_id} in {calendar_id}'
            )
        return response(*script.pop(0))

    def handle(self, method: str, url: str, kwargs: dict[str, Any]) -> requests.Response:
        base = url.split('?', maxsplit=1)[0]
        if not base.startswith(EVENTS):
            return super().handle(method, url, kwargs)
        tail = base[len(EVENTS) :]
        if tail.endswith('/instances'):
            calendar_part, _, event_part = tail.removesuffix('/instances').partition('/events/')
            call = Call(method, base, {}, dict(kwargs.get('params') or {}), kwargs.get('timeout'))
            self.calls.append(call)
            if self.on_call is not None:
                self.on_call(call)
            return self._instances(call, unquote(calendar_part), unquote(event_part))
        calendar_id = unquote(tail.removesuffix('/events'))
        call = Call(method, base, {}, dict(kwargs.get('params') or {}), kwargs.get('timeout'))
        self.calls.append(call)
        self.asked.setdefault(calendar_id, []).append(call)
        if self.on_call is not None:
            self.on_call(call)
        script = self.scripts.get(calendar_id)
        if not script:
            raise AssertionError(f'the test did not script a request for {calendar_id}')
        status, body = script.pop(0)
        return response(status, body)

    def _token(self, call: Call) -> requests.Response:
        if self.refresh_error and call.form.get('grant_type') == 'refresh_token':
            return response(
                400, {'error': self.refresh_error, 'error_description': 'Token has been revoked.'}
            )
        return super()._token(call)


@dataclasses.dataclass
class FakeSource:
    source_key: int
    account_key: int
    external_id: str
    title: str
    enabled: bool = True
    time_zone: str = 'UTC'
    sync_token: str | None = None
    full_synced_at: dt.datetime | None = None
    instances_from: dt.datetime | None = None
    instances_to: dt.datetime | None = None


class SyncRepo(FakeRepo):
    """``FakeRepo`` with the sync's reads and writes."""

    def __init__(self) -> None:
        super().__init__()
        self.first_photo: dt.date | None = None
        self.deleted: list[str] = []
        self.src: dict[int, FakeSource] = {}
        self.stored: dict[int, dict[str, dict[str, Any]]] = {}
        self.account_errors: dict[int, str | None] = {}
        self._source_keys = iter(range(100, 1000))
        self.ids: dict[int, uuid.UUID] = {}

    def add_source(self, account_key: int, external_id: str, **over: Any) -> FakeSource:
        key = next(self._source_keys)
        source = FakeSource(key, account_key, external_id, over.pop('title', external_id), **over)
        self.src[key] = source
        self.ids[key] = uuid.uuid4()
        self.stored[key] = {}
        return source

    async def sync_target(
        self, session: Any, project: uuid.UUID, account_id: uuid.UUID
    ) -> SyncTarget | None:
        for row in self.rows.values():
            if row.account_id == account_id:
                cipher, _ = self.secrets.get(row.account_key, (None, None))
                return SyncTarget(row.account_key, row.account_id, row.provider, row.status, cipher)
        return None

    async def sources_of(
        self, session: Any, project: uuid.UUID, account_key: int, *, enabled_only: bool = False
    ) -> list[SourceRow]:
        return [
            SourceRow(
                s.source_key,
                self.ids[s.source_key],
                s.external_id,
                s.title,
                s.enabled,
                s.time_zone,
                s.sync_token,
                s.full_synced_at,
                s.instances_from,
                s.instances_to,
            )
            for s in self.src.values()
            if s.account_key == account_key and (s.enabled or not enabled_only)
        ]

    async def set_enabled(
        self,
        session: Any,
        project: uuid.UUID,
        account_key: int,
        source_ids: list[uuid.UUID],
        enabled: bool,
    ) -> None:
        for source in self.src.values():
            if source.account_key == account_key and self.ids[source.source_key] in source_ids:
                source.enabled = enabled

    async def upsert_events(
        self, session: Any, project: uuid.UUID, source_key: int, rows: list[dict[str, Any]]
    ) -> int:
        for row in rows:
            self.stored[source_key][row['external_id']] = dict(row)
        return len(rows)

    async def delete_events(
        self, session: Any, project: uuid.UUID, source_key: int, ids: list[str]
    ) -> int:
        stored = self.stored[source_key]
        doomed = [k for k, r in stored.items() if k in ids or r.get('recurring_event_id') in ids]
        return self._remove(source_key, doomed)

    def _remove(self, source_key: int, keys: list[str]) -> int:
        """Delete these entries and remember each: a test reads ``deleted`` to see what was ever removed."""
        for key in keys:
            self.stored[source_key].pop(key)
        self.deleted.extend(keys)
        return len(keys)

    async def delete_events_not_in(
        self, session: Any, project: uuid.UUID, source_key: int, ids: list[str]
    ) -> int:
        kept = set(ids)
        gone = [
            k
            for k, r in self.stored[source_key].items()
            if k not in kept and r.get('recurring_event_id') not in kept
        ]
        return self._remove(source_key, gone)

    async def delete_instances_not_in(
        self, session: Any, project: uuid.UUID, source_key: int, master_id: str, ids: list[str]
    ) -> int:
        gone = [
            k
            for k, r in self.stored[source_key].items()
            if r.get('recurring_event_id') == master_id and k not in ids
        ]
        return self._remove(source_key, gone)

    async def master_ids(self, session: Any, project: uuid.UUID, source_key: int) -> list[str]:
        return [k for k, r in self.stored[source_key].items() if r.get('recurrence')]

    async def earliest_capture(self, session: Any, project: uuid.UUID) -> dt.date | None:
        return self.first_photo

    async def finish_source(
        self,
        session: Any,
        project: uuid.UUID,
        source_key: int,
        sync_token: str | None,
        window: tuple[dt.datetime, dt.datetime] | None = None,
    ) -> None:
        self.src[source_key].sync_token = sync_token
        self.src[source_key].full_synced_at = dt.datetime.now(dt.UTC)
        if window is not None:
            self.src[source_key].instances_from, self.src[source_key].instances_to = window

    async def finish_account(
        self, session: Any, project: uuid.UUID, account_key: int, error: str | None
    ) -> None:
        self.account_errors[account_key] = error
        self.rows[account_key] = dataclasses.replace(
            self.rows[account_key], last_sync_at=dt.datetime.now(dt.UTC), last_error=error
        )

    async def mark_needs_reauth(
        self, session: Any, project: uuid.UUID, account_key: int, reason: str
    ) -> None:
        self.rows[account_key] = dataclasses.replace(
            self.rows[account_key], status='needs_reauth', last_error=reason
        )

    async def syncable_account_ids(self, session: Any, project: uuid.UUID) -> list[uuid.UUID]:
        return [
            r.account_id
            for r in self.rows.values()
            if r.provider == 'google'
            and r.status == 'active'
            and self.secrets.get(r.account_key, (None, None))[0] is not None
            and any(s.enabled for s in self.src.values() if s.account_key == r.account_key)
        ]


class FakeCtx:
    """The parts of ``JobContext`` the sync uses."""

    def __init__(self, account_id: uuid.UUID, tx: FakeTx) -> None:
        self.params = {'account_id': str(account_id)}
        self.job_id = uuid.uuid4()
        self.project_id = PROJECT
        self.project_slug = SLUG
        self.tx = tx
        self.cancel_after_sessions: int | None = None
        self.sessions = 0
        self.progress_calls: list[tuple[Any, ...]] = []

    def cancelled(self) -> bool:
        return (
            self.cancel_after_sessions is not None and self.sessions >= self.cancel_after_sessions
        )

    @asynccontextmanager
    async def session(self) -> AsyncIterator[Any]:
        self.sessions += 1
        async with self.tx(None, PROJECT):
            yield object()

    async def progress(self, *args: Any, **kwargs: Any) -> None:
        self.progress_calls.append(args)
