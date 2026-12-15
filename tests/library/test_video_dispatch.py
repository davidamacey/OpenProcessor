"""The video dispatcher (``services/library/video/dispatch.py`` and its tick): how many jobs it queues, in which
order, across which projects. The reads and the job start are replaced by fakes (no database); the real
statements are in ``tests/db/test_video_plans.py`` (V21 to V24) and ``test_video_dispatch_db.py``."""

from __future__ import annotations

import contextlib
import datetime as dt
import uuid
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from src.clients._video_engine_pb import video_engine_v1_pb2 as pb
from src.clients.video_engine import ReplicaStatus
from src.core.exceptions import RequestRejectedError
from src.db.repos import video_dispatch_reads as reads
from src.domain.wire_ids import to_wire
from src.services.library.video import dispatch
from src.services.periodic import video_dispatch as tick_module
from tests._fake_args import fake_session


NOW = dt.datetime(2026, 12, 2, 12, 0, tzinfo=dt.UTC)


def local(year: int, month: int, day: int, hour: int = 0) -> dt.datetime:
    """A capture time as the library keeps it: local, with no zone."""
    return dt.datetime.fromisoformat(f'{year}-{month:02d}-{day:02d}T{hour:02d}:00:00')


def ready(slots: int = 4, *, url: str = 'a:50051') -> ReplicaStatus:
    return ReplicaStatus(url, pb.EngineStatus(ready=True, slots_total=slots, slots_free=slots))


def project(name: str) -> Any:
    return SimpleNamespace(id=uuid.uuid5(uuid.NAMESPACE_DNS, name), slug=name)


@dataclass
class Library:
    """One project's pending videos: fresh by key, the backlog by capture time; some jobs already live."""

    fresh: list[reads.Waiting] = field(default_factory=list)
    backlog: list[reads.Waiting] = field(default_factory=list)
    live: set[str] = field(default_factory=set)


def waiting(key: int, *, age_h: float, taken: dt.datetime | None = None) -> reads.Waiting:
    return reads.Waiting(key, uuid.UUID(int=key), NOW - dt.timedelta(hours=age_h), taken)


@dataclass
class Harness:
    """The jobs the dispatcher started and the libraries it reads."""

    jobs: list[tuple[uuid.UUID, dict[str, str]]] = field(default_factory=list)
    libraries: dict[uuid.UUID, Library] = field(default_factory=dict)


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> Harness:
    harness = Harness()
    jobs, libraries = harness.jobs, harness.libraries

    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield object()

    class Factory:
        def __call__(self) -> Any:
            return session()

    @contextlib.asynccontextmanager
    async def project_tx(_session: Any, _project: uuid.UUID) -> Any:
        yield

    async def fresh_page(_s: Any, project_id: uuid.UUID, before: int) -> list[reads.Waiting]:
        rows = [w for w in libraries[project_id].fresh if w.photo_key < before]
        return sorted(rows, key=lambda w: -w.photo_key)[:50]

    async def backlog_page(
        _s: Any, project_id: uuid.UUID, taken: dt.datetime, key: int
    ) -> list[reads.Waiting]:
        rows = [
            w
            for w in libraries[project_id].backlog
            if w.taken_local is not None and (w.taken_local, w.photo_key) < (taken, key)
        ]
        return sorted(rows, key=lambda w: (w.taken_local, w.photo_key), reverse=True)[:50]

    async def undated_page(_s: Any, project_id: uuid.UUID, key: int) -> list[reads.Waiting]:
        rows = [
            w for w in libraries[project_id].backlog if w.taken_local is None and w.photo_key < key
        ]
        return sorted(rows, key=lambda w: -w.photo_key)[:50]

    async def live_images(_s: Any, project_id: uuid.UUID) -> set[str]:
        return set(libraries[project_id].live)

    keys: dict[str, dict[str, str]] = {}

    async def start_job(_s: Any, kind: str, project_id: uuid.UUID, **kw: Any) -> None:
        assert kind == 'library_video_analyse'
        if kw['params']['image_id'] in libraries[project_id].live:
            raise RequestRejectedError(409, {'error': 'job_busy'})
        # The job service's idempotency rule: a key used again answers its job when the parameters agree and
        # is refused when they differ.
        seen = keys.setdefault(kw['idempotency_key'], kw['params'])
        if seen != kw['params']:
            raise RequestRejectedError(422, {'error': 'idempotency_key_reused'})
        if seen is kw['params']:
            jobs.append((project_id, kw['params']))

    monkeypatch.setattr(dispatch, 'async_session_factory', lambda: Factory())
    monkeypatch.setattr(dispatch, 'project_tx', project_tx)
    monkeypatch.setattr(dispatch.reads, 'fresh_page', fresh_page)
    monkeypatch.setattr(dispatch.reads, 'backlog_page', backlog_page)
    monkeypatch.setattr(dispatch.reads, 'undated_page', undated_page)
    monkeypatch.setattr(dispatch.reads, 'live_images', live_images)
    monkeypatch.setattr(dispatch, 'start_job', start_job)
    return harness


def backlog_of(n: int, first_key: int = 1) -> list[reads.Waiting]:
    day = local(2020, 1, 1)
    return [
        waiting(first_key + i, age_h=24 * 90, taken=day + dt.timedelta(hours=i)) for i in range(n)
    ]


def test_the_capacity_is_the_ready_engines_slots_and_a_small_waiting_room() -> None:
    down = ReplicaStatus('b:50051', pb.EngineStatus(ready=False, slots_total=16), 'building')
    assert dispatch.capacity([ready(16), down]) == 16 + dispatch.WAITING_ROOM
    assert dispatch.capacity([ready(16), ready(16, url='b:50051')]) == 2 * (
        16 + dispatch.WAITING_ROOM
    )
    assert dispatch.capacity([down]) == 0


@pytest.mark.asyncio
async def test_it_never_queues_more_than_the_slots_and_the_room_less_the_jobs_already_live(
    started: Harness,
) -> None:
    p = project('holiday')
    started.libraries[p.id] = Library(backlog=backlog_of(100), live={to_wire(uuid.UUID(int=99))})
    queued = await dispatch.dispatch([ready(4)], [p], now=NOW, clock=0.0)
    assert queued == {'holiday': 4 + dispatch.WAITING_ROOM - 1}
    assert len(started.jobs) == 4 + dispatch.WAITING_ROOM - 1


@pytest.mark.asyncio
async def test_a_fresh_video_goes_before_a_thousand_backlog_videos(started: Harness) -> None:
    p = project('holiday')
    started.libraries[p.id] = Library(
        fresh=[waiting(5000, age_h=1)], backlog=backlog_of(1000, first_key=1)
    )
    await dispatch.dispatch([ready(1)], [p], now=NOW, clock=0.0)
    first = started.jobs[0][1]
    assert (first['image_id'], first['priority']) == (to_wire(uuid.UUID(int=5000)), 'fresh')
    assert all(job[1]['priority'] == 'backlog' for job in started.jobs[1:])


@pytest.mark.asyncio
async def test_a_fresh_video_that_is_also_in_the_dated_backlog_is_queued_once(
    started: Harness,
) -> None:
    """A video added today is fresh and, having a capture date, in the backlog too; the tick offered it twice and
    the second start reused its key with another priority, which the job service refuses (found live on w17: every
    tick failed with 422 idempotency_key_reused and no video was analysed)."""
    p = project('holiday')
    today = waiting(5000, age_h=1, taken=local(2026, 6, 1))
    started.libraries[p.id] = Library(fresh=[today], backlog=[today, *backlog_of(3, first_key=1)])
    await dispatch.dispatch([ready(8)], [p], now=NOW, clock=0.0)
    images = [job[1]['image_id'] for job in started.jobs]
    assert images.count(to_wire(uuid.UUID(int=5000))) == 1
    assert len(images) == 4


@pytest.mark.asyncio
async def test_a_reused_key_is_a_video_already_queued_and_never_stops_the_tick(
    started: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = project('holiday')
    started.libraries[p.id] = Library(backlog=backlog_of(3, first_key=1))
    real = dispatch.start_job

    async def refuse_the_first(*args: Any, **kw: Any) -> None:
        if kw['params']['image_id'] == to_wire(uuid.UUID(int=3)):
            raise RequestRejectedError(422, {'error': 'idempotency_key_reused'})
        await real(*args, **kw)

    monkeypatch.setattr(dispatch, 'start_job', refuse_the_first)
    queued = await dispatch.dispatch([ready(8)], [p], now=NOW, clock=0.0)
    assert [job[1]['image_id'] for job in started.jobs] == [
        to_wire(uuid.UUID(int=2)),
        to_wire(uuid.UUID(int=1)),
    ]
    assert queued == {'holiday': 2}


@pytest.mark.asyncio
async def test_the_fresh_page_stops_at_the_first_video_older_than_a_day(started: Harness) -> None:
    p = project('holiday')
    started.libraries[p.id] = Library(
        fresh=[waiting(30, age_h=2), waiting(20, age_h=30), waiting(10, age_h=1)]
    )
    await dispatch.dispatch([ready(8)], [p], now=NOW, clock=0.0)
    assert [(job[1]['image_id'], job[1]['priority']) for job in started.jobs] == [
        (to_wire(uuid.UUID(int=30)), 'fresh')
    ]


@pytest.mark.asyncio
async def test_the_backlog_is_the_newest_capture_first_dated_before_undated(
    started: Harness,
) -> None:
    p = project('holiday')
    older = waiting(1, age_h=500, taken=local(2019, 1, 1))
    newer = waiting(2, age_h=500, taken=local(2021, 1, 1))
    undated = waiting(3, age_h=500)
    started.libraries[p.id] = Library(backlog=[older, undated, newer])
    await dispatch.dispatch([ready(8)], [p], now=NOW, clock=0.0)
    assert [job[1]['image_id'] for job in started.jobs] == [
        to_wire(uuid.UUID(int=2)),
        to_wire(uuid.UUID(int=1)),
        to_wire(uuid.UUID(int=3)),
    ]


@pytest.mark.asyncio
async def test_projects_take_turns_so_one_library_cannot_starve_another(started: Harness) -> None:
    big, small = project('big'), project('small')
    started.libraries[big.id] = Library(backlog=backlog_of(50))
    started.libraries[small.id] = Library(backlog=backlog_of(50, first_key=1000))
    queued = await dispatch.dispatch([ready(2)], [big, small], now=NOW, clock=0.0)
    assert queued == {'big': 2, 'small': 2}
    assert [job[0] for job in started.jobs] == [big.id, small.id, big.id, small.id]


@pytest.mark.asyncio
async def test_a_video_whose_job_is_live_is_skipped_not_counted(started: Harness) -> None:
    p = project('holiday')
    started.libraries[p.id] = Library(backlog=backlog_of(3))
    started.libraries[p.id].live = set()
    # a stale read: the job went live between the list and the start
    started.libraries[p.id].backlog[2] = waiting(3, age_h=24 * 90, taken=local(2020, 1, 1, 2))
    queued = await dispatch.dispatch([ready(1)], [p], now=NOW, clock=0.0)
    assert queued == {'holiday': 3}


@pytest.mark.asyncio
async def test_nothing_is_queued_when_the_engines_have_no_capacity(started: Harness) -> None:
    p = project('holiday')
    started.libraries[p.id] = Library(backlog=backlog_of(5))
    down = ReplicaStatus('b:50051', None, 'unreachable')
    assert await dispatch.dispatch([down], [p], now=NOW, clock=0.0) == {'holiday': 0}
    assert started.jobs == []


@pytest.mark.asyncio
async def test_videos_pending_while_the_engines_are_away_are_queued_by_the_next_tick(
    started: Harness,
) -> None:
    """An engine restart (an upgrade) loses nothing: a tick with no reachable engine queues nothing and leaves
    every pending video pending, and the first tick after an engine answers queues them."""
    p = project('holiday')
    started.libraries[p.id] = Library(backlog=backlog_of(3))
    down = ReplicaStatus('b:50051', None, 'unreachable')
    assert await dispatch.dispatch([down], [p], now=NOW, clock=0.0) == {'holiday': 0}
    assert started.jobs == []
    assert len(started.libraries[p.id].backlog) == 3
    assert await dispatch.dispatch([ready(4)], [p], now=NOW, clock=0.0) == {'holiday': 3}
    assert sorted(params['image_id'] for _, params in started.jobs) == sorted(
        to_wire(uuid.UUID(int=key)) for key in (1, 2, 3)
    )


def test_a_refused_or_waiting_video_is_never_in_a_work_list() -> None:
    for statement in (reads.FRESH_SQL, reads.BACKLOG_SQL, reads.UNDATED_SQL):
        sql = ' '.join(statement.text.split())
        assert "l.state = 'pending'" in sql
        assert "l.reason IS DISTINCT FROM 'analysis_copy'" in sql
        assert 'trashed_at IS NULL' in sql


def test_a_video_waiting_for_a_copy_is_held_back_only_while_the_copys_job_is_live() -> None:
    """The copy's job starts the analysis (or marks it failed); a job lost or a start that never came must not
    leave the video waiting for good, so a waiting row with no queued, running or paused copy job is listed."""
    for statement in (reads.FRESH_SQL, reads.BACKLOG_SQL, reads.UNDATED_SQL):
        sql = ' '.join(statement.text.split())
        assert reads.NOT_WAITING_FOR_A_LIVE_COPY in sql
    fragment = ' '.join(reads.NOT_WAITING_FOR_A_LIVE_COPY.split())
    assert 'NOT EXISTS (SELECT 1 FROM video_playables y JOIN jobs j ON j.id = y.job_id' in fragment
    assert "y.mode = 'analysis' AND y.state = 'preparing'" in fragment
    assert "j.status IN ('queued', 'running', 'paused')" in fragment


@pytest.mark.asyncio
async def test_the_tick_queues_nothing_with_analysis_off(
    monkeypatch: pytest.MonkeyPatch, started: Harness
) -> None:
    monkeypatch.setenv('OP_VIDEO_ANALYSE', 'off')
    assert await tick_module.tick() == {}
    assert started.jobs == []


@pytest.mark.asyncio
async def test_the_backlog_line_counts_what_is_done_and_rates_the_time_left_by_the_last_hour(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def counts(_s: Any, _p: Any) -> reads.Counts:
        return reads.Counts(total=9800, pending=8560)

    async def rate(_s: Any, _p: Any) -> reads.Rate:
        return reads.Rate(finished=1426, media_s=0.0)

    monkeypatch.setattr(dispatch.reads, 'counts', counts)
    monkeypatch.setattr(dispatch.reads, 'rate', rate)
    backlog = await dispatch.video_backlog(fake_session(object()), uuid.uuid4())
    assert backlog is not None
    assert (backlog.videos_done, backlog.videos_total) == (1240, 9800)
    assert backlog.eta_s == round(8560 * 3600 / 1426)
    assert backlog.words == '1,240 of 9,800 videos, about 6 hours left'


@pytest.mark.asyncio
async def test_the_backlog_has_no_estimate_before_a_job_finished_and_no_line_when_nothing_waits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waiting = {'pending': 5}

    async def counts(_s: Any, _p: Any) -> reads.Counts:
        return reads.Counts(total=9, pending=waiting['pending'])

    async def rate(_s: Any, _p: Any) -> reads.Rate:
        return reads.Rate(finished=0, media_s=0.0)

    monkeypatch.setattr(dispatch.reads, 'counts', counts)
    monkeypatch.setattr(dispatch.reads, 'rate', rate)
    backlog = await dispatch.video_backlog(fake_session(object()), uuid.uuid4())
    assert backlog is not None
    assert (backlog.eta_s, backlog.words) == (None, '4 of 9 videos')
    waiting['pending'] = 0
    assert await dispatch.video_backlog(fake_session(object()), uuid.uuid4()) is None
