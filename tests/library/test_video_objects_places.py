"""The follow-up pass over analysed videos, step 1: each video's tracks are placed in time and space, its ledger row is
written, a start that meets a live job is not an error and the pass asks its work list again before it ends (plan 15
section 4.4). No database: the repository and the track reads are replaced by recorders; the real statements and their
plans are in ``tests/db/test_video_places_plans.py`` (pending the wave run)."""

from __future__ import annotations

import contextlib
import datetime as dt
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
from jobs_fakes import FakeJobContext

from src.config.job_kinds import KINDS
from src.config.task_routes import ROUTES
from src.db.repos import video_track_places as repo
from src.db.repos.video_track_places import VideoClock, WaitingVideo
from src.domain.track_place import TrackPlace, TrackSpan
from src.domain.video_track_time import TimedPoint
from src.services.library.video import analyse_ports, objects_job as job, track_places
from src.tasks.runtime.context import JobResult, Paused, Yield


PROJECT = uuid.uuid4()
START = dt.datetime(2026, 6, 14, 8, 0, tzinfo=dt.UTC)
SESSION: Any = object()


@dataclass
class _World:
    """The videos the work list holds (key to photo key and tracks) and what the pass did to them."""

    waiting: dict[int, int] = field(default_factory=dict)
    tracks: dict[int, int] = field(default_factory=dict)
    gone: set[int] = field(default_factory=set)
    placed: list[int] = field(default_factory=list)
    arrives_after: dict[int, dict[int, int]] = field(default_factory=dict)
    lists_asked: list[int] = field(default_factory=list)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> _World:
    w = _World()

    @asynccontextmanager
    async def bound(_ctx: object):
        yield PROJECT

    async def analyser(_s: Any) -> int:
        return 5

    async def policy(_s: Any, _p: Any) -> str:
        return 'store'

    async def lock(_s: Any, keys: Any) -> list[int]:
        return list(keys)

    async def needing(
        _s: Any, _p: Any, *, analyser_id: int, after_video_key: int = 0, limit: int
    ) -> list[WaitingVideo]:
        w.lists_asked.append(after_video_key)
        keys = sorted(k for k in w.waiting if k > after_video_key)[:limit]
        return [WaitingVideo(k, w.waiting[k]) for k in keys]

    async def place_video(
        _s: Any, _p: Any, photo_key: int, *, analyser: int, policy: str
    ) -> int | None:
        assert (analyser, policy) == (5, 'store')
        key = next(k for k, ph in w.waiting.items() if ph == photo_key)
        if key in w.gone:
            return None
        w.placed.append(key)
        del w.waiting[key]
        for late_key, late_photo in w.arrives_after.pop(key, {}).items():
            w.waiting[late_key] = late_photo
        return w.tracks.get(key, 0)

    async def plates_off(_s: Any, _p: Any) -> str:
        return job.STAGE_OFF

    monkeypatch.setattr(job, '_plates_skip', plates_off)
    monkeypatch.setattr(job, 'bound_job_project', bound)
    monkeypatch.setattr(job.track_places, 'places_analyser', analyser)
    monkeypatch.setattr(job.settings_repo, 'location_policy_for_write', policy)
    monkeypatch.setattr(job, 'lock_photos', lock)
    monkeypatch.setattr(job.places, 'videos_needing_places', needing)
    monkeypatch.setattr(job.track_places, 'place_video', place_video)
    return w


def _videos(w: _World, *keys: int) -> None:
    for k in keys:
        w.waiting[k] = 1000 + k
        w.tracks[k] = k % 3 + 1


async def _run(ctx: FakeJobContext | None = None) -> Any:
    return await job.run_job(ctx or FakeJobContext(project_id=PROJECT))


@pytest.mark.asyncio
async def test_every_waiting_video_is_placed_in_its_own_call_and_counted(world: _World) -> None:
    _videos(world, 3, 5, 9)
    result = await _run()
    assert world.placed == [3, 5, 9]
    assert result == {'videos': 3, 'tracks': sum(world.tracks.values()), 'not_analysed': 0}


@pytest.mark.asyncio
async def test_a_project_with_nothing_waiting_ends_at_once_with_nothing_done(
    world: _World,
) -> None:
    assert await _run() == {'videos': 0, 'tracks': 0, 'not_analysed': 0}
    assert world.lists_asked == [0]


@pytest.mark.asyncio
async def test_the_pass_asks_its_work_list_again_from_the_start_before_it_ends(
    world: _World,
) -> None:
    """A video analysed again while the job ran is behind the cursor: key 2 comes back on the list after key 9 was
    placed, and the second walk places it. The job ends only when a whole walk settles nothing."""
    _videos(world, 7, 9)
    world.arrives_after[9] = {2: 1002}
    world.tracks[2] = 4
    result = await _run()
    assert world.placed == [7, 9, 2]
    assert result['videos'] == 3
    assert world.lists_asked[-1] > 0 or world.lists_asked.count(0) >= 2


@pytest.mark.asyncio
async def test_a_video_that_is_not_analysed_is_left_alone_and_never_loops_the_pass(
    world: _World,
) -> None:
    """A re-analysis is under way for key 5: the step writes nothing for it, counts it, and the second walk (which
    settled nothing) ends the job. The analysis that rewound it starts the pass again when it ends."""
    _videos(world, 4, 5)
    world.gone.add(5)
    result = await _run()
    assert world.placed == [4]
    assert result['not_analysed'] >= 1
    assert result['videos'] == 1
    assert 5 in world.waiting


@pytest.mark.asyncio
async def test_a_pause_inside_a_page_leaves_the_cursor_at_the_last_video_it_went_through(
    world: _World,
) -> None:
    _videos(world, 1, 2, 3, 4)

    class _Pausing(FakeJobContext):
        def paused(self) -> bool:
            return len(world.placed) >= 2

    ctx = _Pausing(project_id=PROJECT)
    outcome = await _run(ctx)
    assert isinstance(outcome, Paused)
    assert world.placed == [1, 2]
    assert ctx.checkpoints[-1]['after'] == 2
    resumed = await _run(FakeJobContext(project_id=PROJECT, resume_from=ctx.checkpoints[-1]))
    assert world.placed == [1, 2, 3, 4]
    assert resumed['videos'] == 4, 'the counts of the first delivery are carried on'


@pytest.mark.asyncio
async def test_a_cancel_ends_the_job_with_the_counts_so_far(world: _World) -> None:
    _videos(world, 1, 2)
    ctx = FakeJobContext(project_id=PROJECT)
    ctx.cancel_now()
    outcome = await _run(ctx)
    assert isinstance(outcome, JobResult)
    assert outcome.result is not None
    assert outcome.result['cancelled'] is True
    assert world.placed == []


@pytest.mark.asyncio
async def test_a_slice_that_ends_yields_with_the_cursor_saved(world: _World) -> None:
    _videos(world, *range(1, 120))
    ctx = FakeJobContext(project_id=PROJECT, slice_after=1)
    outcome = await _run(ctx)
    assert isinstance(outcome, Yield)
    assert ctx.checkpoints[-1]['after'] == job.PAGE


# --- the start ---------------------------------------------------------------------------------


@pytest.fixture
def no_database(monkeypatch: pytest.MonkeyPatch) -> None:
    """The transaction the follow-ups are written in, for a test that fakes the start itself."""

    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield object()

    @contextlib.asynccontextmanager
    async def tx(_session: Any, _project: uuid.UUID) -> Any:
        yield

    monkeypatch.setattr(analyse_ports, 'async_session_factory', lambda: session)
    monkeypatch.setattr(analyse_ports, 'project_tx', tx)


class _Starts:
    def __init__(self, started: bool) -> None:
        self.started = started
        self.calls: list[tuple[Any, ...]] = []

    async def __call__(self, project: Any, kind: str, key: str, **fields: Any) -> bool:
        self.calls.append((project, kind, key, fields))
        return self.started


@pytest.mark.asyncio
@pytest.mark.usefixtures('no_database')
async def test_an_analysed_video_starts_the_pass_keyed_by_its_run_and_a_busy_group_is_not_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = uuid.uuid4()
    starts = _Starts(started=False)
    monkeypatch.setattr(analyse_ports, 'start_job_or_busy', starts)
    answer = await analyse_ports._follow_ups(PROJECT, uuid.uuid4(), run)
    (call,) = [c for c in starts.calls if c[1] == job.JOB_KIND]
    assert call[0] == PROJECT
    assert call[2] == f'{job.JOB_KIND}:run:{run}'
    assert call[3]['parent_job_id'] == run
    assert job.JOB_KIND in answer['busy']
    starts.started = True
    again = await analyse_ports._follow_ups(PROJECT, uuid.uuid4(), run)
    assert job.JOB_KIND in again['queued']


@pytest.mark.asyncio
@pytest.mark.usefixtures('no_database')
async def test_a_refused_video_does_not_start_the_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    starts = _Starts(started=True)
    monkeypatch.setattr(analyse_ports, 'start_job_or_busy', starts)
    await analyse_ports._follow_ups(PROJECT, uuid.uuid4(), uuid.uuid4(), analysed=False)
    assert job.JOB_KIND not in [c[1] for c in starts.calls]


def test_the_kind_runs_in_the_group_of_the_other_writers_of_readings_on_the_library_queue() -> None:
    spec = KINDS[job.JOB_KIND]
    assert spec.exclusive_group == KINDS['library_plates'].exclusive_group == 'region_text_write'
    assert spec.exclusive_scope == ''
    assert (spec.project_scope, spec.queue) == ('project', 'library')
    assert spec.pausable
    assert spec.slice_s
    assert spec.auto_resume
    assert ROUTES[spec.task_name] == spec.queue


# --- one video ---------------------------------------------------------------------------------


def _p(t_s: float, lon: float) -> TimedPoint:
    return TimedPoint(t_s, 0.0, lon, None, None, None)


@dataclass
class _Db:
    clock: VideoClock | None = field(
        default_factory=lambda: VideoClock(3, START, START + dt.timedelta(seconds=60), 60.0)
    )
    spans: list[TrackSpan] = field(default_factory=list)
    stored: list[list[TrackPlace]] = field(default_factory=list)
    ledger: list[Any] = field(default_factory=list)
    reads: list[str] = field(default_factory=list)


@pytest.fixture
def db(monkeypatch: pytest.MonkeyPatch) -> _Db:
    d = _Db()

    async def lock(_s: Any, _p: Any, _photo: int) -> VideoClock | None:
        return d.clock

    async def spans(_s: Any, _photo: int) -> list[TrackSpan]:
        return d.spans

    async def store(_s: Any, _photo: int, places: Any) -> None:
        d.stored.append(list(places))

    async def record(_s: Any, _p: Any, entries: Any) -> int:
        d.ledger.extend(entries)
        return len(entries)

    monkeypatch.setattr(track_places.repo, 'lock_analysed_video', lock)
    monkeypatch.setattr(track_places.repo, 'track_spans', spans)
    monkeypatch.setattr(track_places.repo, 'store_places', store)
    monkeypatch.setattr(track_places, 'record_ledger', record)
    return d


def _track_choice(monkeypatch: pytest.MonkeyPatch, d: _Db, *, state: Any, policy: str) -> None:
    async def choose(_s: Any, _p: Any, video: Any, given: str) -> Any:
        d.reads.append(f'choose:{given}:{video["video_key"]}')
        return SimpleNamespace(state=state, rows=[{'policy_applied': policy}], embedded=True)

    async def read(_s: Any, _choice: Any, _video: Any, given: str) -> Any:
        d.reads.append('read')
        assert given in ('store', 'store_coarse')
        return 'sample_time', [[_p(0.0, 0.0), _p(10.0, 0.010)]], 1

    monkeypatch.setattr(track_places.video_track, 'choose_track', choose)
    monkeypatch.setattr(track_places.video_track, 'read_segments', read)


@pytest.mark.asyncio
async def test_a_video_is_placed_and_its_ledger_row_is_written_done_in_the_same_call(
    db: _Db, monkeypatch: pytest.MonkeyPatch
) -> None:
    db.spans = [TrackSpan(1, 2.0, 8.0, 5.0)]
    _track_choice(monkeypatch, db, state=None, policy='store')
    placed = await track_places.place_video(SESSION, PROJECT, 77, analyser=5, policy='store')
    assert placed == 1
    ((one,),) = db.stored
    assert one.start_utc == START + dt.timedelta(seconds=2)
    assert one.best == pytest.approx((0.0, 0.005))
    (entry,) = db.ledger
    assert (entry.photo_key, entry.kind, entry.analyser_id, entry.state) == (
        77,
        'video_track_places',
        5,
        'done',
    )


@pytest.mark.asyncio
async def test_a_video_with_no_track_is_settled_without_reading_any_gps(db: _Db) -> None:
    placed = await track_places.place_video(SESSION, PROJECT, 77, analyser=5, policy='store')
    assert placed == 0
    assert db.reads == []
    assert [e.state for e in db.ledger] == ['done']


@pytest.mark.asyncio
async def test_a_video_whose_analysis_is_rewound_writes_nothing_not_even_the_ledger(
    db: _Db,
) -> None:
    db.clock = None
    placed = await track_places.place_video(SESSION, PROJECT, 77, analyser=5, policy='store')
    assert placed is None
    assert (db.stored, db.ledger) == ([], [])


@pytest.mark.asyncio
async def test_a_library_that_keeps_no_track_gives_tracks_a_time_and_no_place(
    db: _Db, monkeypatch: pytest.MonkeyPatch
) -> None:
    db.spans = [TrackSpan(1, 2.0, 8.0, 5.0)]
    _track_choice(monkeypatch, db, state='not_stored', policy='store')
    await track_places.place_video(SESSION, PROJECT, 77, analyser=5, policy='drop')
    ((one,),) = db.stored
    assert one.start_utc is not None
    assert (one.start, one.end, one.best, one.path_m) == (None, None, None, None)
    assert 'choose:drop:3' in db.reads
    assert 'read' not in db.reads


@pytest.mark.asyncio
async def test_coarse_positions_are_never_interpolated(
    db: _Db, monkeypatch: pytest.MonkeyPatch
) -> None:
    db.spans = [TrackSpan(1, 2.0, 8.0, 7.0)]
    _track_choice(monkeypatch, db, state=None, policy='store_coarse')
    await track_places.place_video(SESSION, PROJECT, 77, analyser=5, policy='store_coarse')
    ((one,),) = db.stored
    assert one.best == (0.0, 0.010), 'the nearest stored point, not a point in between'


@pytest.mark.asyncio
async def test_a_video_with_no_clock_is_placed_by_its_own_sample_times(
    db: _Db, monkeypatch: pytest.MonkeyPatch
) -> None:
    db.clock = VideoClock(3, None, None, 60.0)
    db.spans = [TrackSpan(1, 2.0, 8.0, 5.0)]
    _track_choice(monkeypatch, db, state=None, policy='store')
    await track_places.place_video(SESSION, PROJECT, 77, analyser=5, policy='store')
    ((one,),) = db.stored
    assert (one.start_utc, one.end_utc) == (None, None)
    assert one.best is not None


def test_the_repo_names_the_ledger_kind_the_analysis_ledger_check_allows() -> None:
    from src.db.models.analysis import ANALYSER_KINDS

    assert repo.KIND in ANALYSER_KINDS
