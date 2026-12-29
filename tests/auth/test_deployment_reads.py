"""The deployment-wide reads that serve a person are filtered to what the person owns (INTERFACE section 9).

Offline: the global event stream and its heartbeat, a job by id, the copies an erasure walks, the grants a
calendar revoke looks at and a model share. The wire and database tiers are in ``test_membership.py`` and
``tests/db/test_accounts_plans.py``.
"""

from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.db.session import bind_user_actor, system_actor
from src.services.events import publish, sse, stream_guard
from src.services.events.cursor import START
from src.services.events.listener import OVERFLOW, Subscription, _Stream
from src.services.events.sse import Frame, event_stream
from src.services.events.stream_guard import StreamGuard
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PERSON, OTHER = 2, 3


class Row:
    def __init__(self, n: int, type_: str, payload: dict[str, Any]) -> None:
        self.xid, self.id, self.type, self.payload = 1, n, type_, payload


def _owned(n: int, type_: str, owner: int | None, **payload: Any) -> Row:
    stamped = {} if owner is None else {publish.OWNER_FIELD: owner}
    return Row(n, type_, {**payload, **stamped})


class FakeListener:
    async def reset_reason(self, *_a: Any) -> None:
        return None

    async def read_after(self, *_a: Any) -> list[Row]:
        return []


@pytest.fixture(autouse=True)
def _listener(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sse, 'get_listener', lambda: FakeListener())


def _subscription(rows: list[Any]) -> Subscription:
    queue: asyncio.Queue[Any] = asyncio.Queue()
    for row in rows:
        queue.put_nowait(row)
    return Subscription(None, None, START, queue, _Stream(None, None, START))


async def _frames(sub: Subscription, **kwargs: Any) -> list[Frame]:
    return [frame async for frame in event_stream(sub, None, **kwargs)]


@pytest.mark.asyncio
async def test_the_global_stream_carries_only_the_events_about_the_viewers_projects() -> None:
    rows = [
        _owned(1, 'project.created', PERSON, target='mine'),
        _owned(2, 'project.created', OTHER, target='theirs'),
        _owned(3, 'combine.finished', OTHER, target='theirs'),
        _owned(4, 'project.deleted', None, target='unknown'),
        _owned(5, 'vlm.changed', None, axis='endpoint'),
        _owned(6, 'combine.finished', PERSON, target='mine'),
    ]
    frames = await _frames(_subscription([*rows, OVERFLOW]), person=PERSON)
    assert [f.event for f in frames] == [
        'project.created',
        'vlm.changed',
        'combine.finished',
        'reconnect',
    ]
    assert [f.data.get('target') for f in frames[:3] if 'target' in f.data] == ['mine', 'mine']


@pytest.mark.asyncio
async def test_the_owner_stamp_never_reaches_the_browser() -> None:
    frames = await _frames(
        _subscription([_owned(1, 'project.created', PERSON, target='mine'), OVERFLOW]),
        person=PERSON,
    )
    assert publish.OWNER_FIELD not in frames[0].data


@pytest.mark.asyncio
async def test_a_stream_with_no_viewer_frames_every_event_as_a_project_stream_does() -> None:
    rows = [_owned(1, 'crop.created', None, topic='crop'), _owned(2, 'crop.created', OTHER)]
    frames = await _frames(_subscription([*rows, OVERFLOW]))
    assert [f.event for f in frames] == ['crop.created', 'crop.created', 'reconnect']


@pytest.mark.asyncio
async def test_a_global_event_is_stamped_with_the_acting_person(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    written: list[dict[str, Any]] = []

    async def apublish(_type: str, body: dict[str, Any], **_kw: Any) -> None:
        written.append(body)

    monkeypatch.setattr(publish, 'apublish', apublish)
    with bind_user_actor(PERSON):
        await publish.apublish_global_event('project.created', target='mine', status='active')
        await publish.apublish_global_event('vlm.changed', axis='endpoint')
    assert written[0][publish.OWNER_FIELD] == PERSON
    assert publish.OWNER_FIELD not in written[1]


@pytest.mark.asyncio
async def test_a_system_made_global_event_is_stamped_with_the_owner_of_its_project(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    written: list[dict[str, Any]] = []

    async def apublish(_type: str, body: dict[str, Any], **_kw: Any) -> None:
        written.append(body)

    @asynccontextmanager
    async def session() -> AsyncIterator[None]:
        yield None

    @asynccontextmanager
    async def transaction(_s: Any, _reason: str) -> AsyncIterator[None]:
        yield None

    async def owner_key_of(_session: Any, project_id: uuid.UUID) -> int | None:
        return OTHER if project_id == known else None

    known = uuid.uuid4()
    registry = SimpleNamespace(
        get=lambda slug: SimpleNamespace(id=known) if slug == 'theirs' else None
    )
    monkeypatch.setattr('src.services.projects.registry.get_project_registry', lambda: registry)
    monkeypatch.setattr(publish, 'apublish', apublish)
    monkeypatch.setattr(publish, 'async_session_factory', lambda: session)
    monkeypatch.setattr(publish, 'deployment_tx', transaction)
    monkeypatch.setattr(publish, 'owner_key_of', owner_key_of)
    with system_actor('test'):
        await publish.apublish_global_event('project.updated', target='theirs')
        await publish.apublish_global_event('project.deleted', target='gone')
    assert written[0][publish.OWNER_FIELD] == OTHER
    assert publish.OWNER_FIELD not in written[1]


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _guard(
    clock: Clock, calls: list[int], *, stands: bool = True, interval: float = 30.0
) -> StreamGuard:
    async def check() -> bool:
        calls.append(1)
        return stands

    return StreamGuard(check, interval=interval, clock=clock)


@pytest.mark.asyncio
async def test_the_guard_asks_once_a_heartbeat_and_not_between() -> None:
    clock = Clock()
    calls: list[int] = []
    guard = _guard(clock, calls)
    assert await guard.holds()
    clock.now += 29
    assert await guard.holds()
    assert calls == []
    clock.now += 2
    assert await guard.holds()
    assert calls == [1]
    assert await guard.holds()
    assert calls == [1]


@pytest.mark.asyncio
async def test_a_revoked_session_ends_the_stream_within_one_heartbeat() -> None:
    clock = Clock()
    calls: list[int] = []
    guard = _guard(clock, calls, stands=False)
    sub = _subscription([_owned(1, 'project.created', PERSON, target='mine')])
    clock.now += 31  # the next heartbeat has come when the first event is read
    frames = await asyncio.wait_for(_frames(sub, person=PERSON, guard=guard), 5)
    assert frames == []
    assert calls == [1]


@pytest.mark.asyncio
async def test_a_quiet_stream_checks_at_each_heartbeat_and_ends_when_the_credential_goes() -> None:
    state: dict[str, Any] = {'stands': True, 'asked': 0}

    async def check() -> bool:
        state['asked'] += 1
        return state['stands']

    guard = StreamGuard(check, interval=0.05)
    sub = _subscription([])
    stream = event_stream(sub, None, guard=guard)
    task = asyncio.ensure_future(stream.__anext__())
    for _ in range(1000):  # ends at the second check; bounded at ten seconds
        if state['asked'] >= 2:
            break
        await asyncio.sleep(0.01)
    assert not task.done()  # still standing: the stream waits on, it does not end
    assert state['asked'] >= 2
    state['stands'] = False
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(task, 10)


class Record(SimpleNamespace):
    pass


def _session(**kw: Any) -> Any:
    from datetime import UTC, datetime, timedelta

    now = datetime.now(UTC)
    base = {
        'revoked_at': None,
        'idle_expires_at': now + timedelta(hours=1),
        'expires_at': now + timedelta(days=1),
        'state': 'active',
    }
    return Record(**{**base, **kw})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('change', 'stands'),
    [
        ({}, True),
        ({'revoked_at': 'now'}, False),
        ({'state': 'disabled'}, False),
        ({'expires_at': 'past'}, False),
        ({'idle_expires_at': 'past'}, False),
    ],
)
async def test_a_session_stands_until_it_is_revoked_expired_or_its_person_is_not_active(
    monkeypatch: pytest.MonkeyPatch, change: dict[str, str], stands: bool
) -> None:
    from datetime import UTC, datetime, timedelta

    resolved = {
        k: (datetime.now(UTC) - timedelta(seconds=5) if v in ('now', 'past') else v)
        for k, v in change.items()
    }

    async def lookup(_token: str) -> Any:
        return _session(**resolved)

    monkeypatch.setattr(stream_guard.credentials, 'lookup_session', lookup)
    assert await stream_guard._session_stands('t') is stands


@pytest.mark.asyncio
async def test_a_session_that_is_gone_or_cannot_be_read_does_not_stand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sqlalchemy.exc import OperationalError

    async def gone(_token: str) -> None:
        return None

    async def broken(_token: str) -> None:
        raise OperationalError('select', {}, OSError('lost'))

    monkeypatch.setattr(stream_guard.credentials, 'lookup_session', gone)
    assert await stream_guard._session_stands('t') is False
    monkeypatch.setattr(stream_guard.credentials, 'lookup_session', broken)
    assert await stream_guard._session_stands('t') is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('record', 'stands'),
    [
        (Record(revoked_at=None, expires_at=None, kind='person', state='active'), True),
        (Record(revoked_at=None, expires_at=None, kind='service', state=None), True),
        (Record(revoked_at='x', expires_at=None, kind='person', state='active'), False),
        (Record(revoked_at=None, expires_at=None, kind='person', state='disabled'), False),
        (None, False),
    ],
)
async def test_a_key_stands_until_it_is_revoked_or_its_person_is_not_active(
    monkeypatch: pytest.MonkeyPatch, record: Any, stands: bool
) -> None:
    async def lookup(_secret: str) -> Any:
        return record

    monkeypatch.setattr(stream_guard.credentials, 'lookup_key', lookup)
    assert await stream_guard._key_stands('a' * 64) is stands


def test_the_guard_follows_the_credential_a_request_carried() -> None:
    key = 'op_' + 'abcd1234' + '_' + 'f' * 64
    assert stream_guard.guard_for(None, None) is None
    assert stream_guard.guard_for('token', None) is not None
    assert stream_guard.guard_for(None, f'Bearer {key}') is not None
    assert stream_guard.guard_for(None, 'Bearer not-a-key') is None


# --- a job by id ------------------------------------------------------------------------------------


class _Session:
    async def run_sync(self, fn: Any) -> Any:
        return fn(None)


def _job(requested_by: int | None) -> Any:
    import datetime as dt

    now = dt.datetime.now(dt.UTC)
    row = SimpleNamespace(
        id=uuid.uuid4(), kind='project_create', status='completed', scope='cars', queue='jobs',
        attempt=1, retry_count=0, max_attempts=1, pause_reason=None, pause_requested_at=None,
        cancel_requested_at=None, progress={}, progress_updated_at=None, result=None,
        error_code=None, error_message=None, params={}, requested_by='api', created_at=now,
        queued_at=None, started_at=None, finished_at=None, updated_at=now,
        requested_by_user_key=requested_by,
    )  # fmt: skip
    return SimpleNamespace(row=row, project_slug=None)


@pytest.fixture
def job_of(monkeypatch: pytest.MonkeyPatch) -> Any:
    from src.services.jobs import status

    found: dict[str, Any] = {}

    @asynccontextmanager
    async def transaction(_session: Any, _project: Any) -> AsyncIterator[None]:
        yield None

    monkeypatch.setattr(
        status, '_transaction', lambda session, project: transaction(session, project)
    )
    monkeypatch.setattr(status.listing, 'get_one', lambda _s, _f, _id: found.get('job'))
    return lambda requested_by: found.update(job=_job(requested_by))


@pytest.mark.asyncio
async def test_a_job_another_person_started_answers_404_like_a_job_that_does_not_exist(
    job_of: Any,
) -> None:
    from src.core.exceptions import RequestRejectedError
    from src.services.jobs import status

    job_of(OTHER)
    with pytest.raises(RequestRejectedError) as refused:
        await status.get_job(
            fake_session(_Session()), uuid.uuid4(), project=None, requested_by=PERSON
        )
    assert refused.value.status_code == 404
    assert refused.value.detail['error'] == 'job_not_found'


@pytest.mark.asyncio
async def test_a_job_the_deployment_route_cannot_see_says_where_a_project_job_is_read(
    job_of: Any,
) -> None:
    """A project's job (a render, a scan) is not a deployment-level job: the answer names the route."""
    from src.core.exceptions import RequestRejectedError
    from src.services.jobs import status

    with pytest.raises(RequestRejectedError) as refused:
        await status.get_job(
            fake_session(_Session()), uuid.uuid4(), project=None, requested_by=PERSON
        )
    assert refused.value.detail['error'] == 'job_not_found'
    assert '/curation/projects/{project}/jobs/' in refused.value.detail['message']


@pytest.mark.asyncio
async def test_a_person_reads_the_job_they_started_and_the_system_reads_any(job_of: Any) -> None:
    from src.services.jobs import status

    job_of(PERSON)
    got = await status.get_job(
        fake_session(_Session()), uuid.uuid4(), project=None, requested_by=PERSON
    )
    assert got.kind == 'project_create'
    job_of(OTHER)
    assert await status.get_job(fake_session(_Session()), uuid.uuid4(), project=None)


@pytest.mark.asyncio
async def test_the_dashboard_stream_ends_when_its_credential_goes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.routers.curation import pipeline_events as pe
    from src.services.curation.autolabel import service as auto

    async def current(_session: Any) -> dict[str, Any]:
        return {'status': 'idle', 'stage': None}

    async def stats() -> dict[str, Any]:
        return {}

    @asynccontextmanager
    async def session() -> AsyncIterator[None]:
        yield None

    standing = {'now': True}

    async def stands() -> bool:
        return standing['now']

    monkeypatch.setattr('src.db.session.async_session_factory', lambda: session)
    monkeypatch.setattr(auto, 'current', current)
    monkeypatch.setattr(pe, '_cached_stats_payload', stats)
    frames = pe.pipeline_events(StreamGuard(stands, interval=0))
    assert (await frames.__anext__()).event == 'snapshot'
    standing['now'] = False
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(frames.__anext__(), 5)


@pytest.mark.asyncio
async def test_the_events_of_a_job_of_no_project_reach_an_administrator_only() -> None:
    """A deployment-level job (``op.infra.*``, a project create or delete) writes its ``job.state`` and
    ``job.progress`` rows to the global stream; ``GET /jobs`` lists those jobs to an administrator, and the
    stream shows their events to the same person and to nobody else."""
    rows = [
        _owned(1, 'job.state', None, job_id='j1', status='queued'),
        _owned(2, 'job.progress', None, job_id='j1', progress={'done': 1}),
        _owned(3, 'project.created', OTHER, target='theirs'),
    ]
    admin = await _frames(_subscription([*rows, OVERFLOW]), person=PERSON, admin=True)
    assert [f.event for f in admin] == ['job.state', 'job.progress', 'reconnect']
    person = await _frames(_subscription([*rows, OVERFLOW]), person=PERSON)
    assert [f.event for f in person] == ['reconnect']
