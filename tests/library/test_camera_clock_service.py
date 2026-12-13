"""The camera clock service with no database (plan 17 section 8, card CQ12): the list, the edit and its dry run, the
refusals, the undo, the reference pair and the apply job, over fakes of the repository and the writers. The database
half (the locks, the refold, the plans of the reads) is the wave run."""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos import camera_clocks as repo
from src.domain import camera_clock as clock
from src.domain.library_operations import CAMERA_CLOCK, LIBRARY_OPERATION_KINDS, OPERATION_SENTENCES
from src.schemas.curation.library_cameras import CameraClockEdit, ClockPairRequest
from src.services.curation.list_cursor import CursorError
from src.services.library import camera_clocks as service


PROJECT = uuid.uuid4()
SESSION: Any = object()
SERIAL = '0123456789ABCD'
KEY = f'serial:{SERIAL}'
BODY = repo.Body(clock.digest_of(KEY), SERIAL, 'Canon', 'EOS R5')
CAMERA_ID = uuid.UUID(hex=BODY.digest)
T = dt.datetime(2026, 6, 14, 18, 22, 5, tzinfo=dt.UTC).replace(tzinfo=None)


class World:
    """What the service asked of the repository and the writers."""

    def __init__(self) -> None:
        self.segments: list[clock.Segment] = []
        self.revision = 0
        self.n_photos = 1240
        self.own = 3
        self.body: repo.Body | None = BODY
        self.replaced: list[Any] = []
        self.locks = 0
        self.opened: list[dict[str, Any]] = []
        self.saved: list[dict[str, Any]] = []
        self.jobs: list[dict[str, Any]] = []
        self.status = 'written'
        self.operation: Any = None


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    w = World()

    @asynccontextmanager
    async def tx(_session: Any, _project: Any) -> Any:
        yield

    async def body_of(_s: Any, _p: Any, digest: str) -> Any:
        return w.body if w.body is not None and w.body.digest == digest else None

    async def clocks(_s: Any, _p: Any, keys: Any) -> Any:
        return {k: repo.Clock(tuple(w.segments), w.revision) for k in keys}

    async def replace(_s: Any, _p: Any, key: str, segments: Any, *, created_by: str) -> None:
        w.replaced.append((key, list(segments), created_by))
        w.segments = list(segments)
        w.revision += 1

    async def lock(_s: Any, _p: Any) -> None:
        w.locks += 1

    async def count(*_a: Any) -> int:
        return w.n_photos

    async def own(*_a: Any) -> int:
        return w.own

    async def open_operation(_s: Any, _p: Any, **kw: Any) -> uuid.UUID:
        w.opened.append(kw)
        return uuid.UUID(int=77)

    async def save(
        _s: Any, _p: Any, op_id: Any, *, status: str, params: Any, undone_at: Any = None
    ) -> None:
        w.saved.append(
            {'op': op_id, 'status': status, 'params': dict(params), 'undone_at': undone_at}
        )

    async def start_job(_s: Any, kind: str, project: Any, **kw: Any) -> Any:
        w.jobs.append({'kind': kind, 'project': project, **kw})
        return SimpleNamespace(job=SimpleNamespace(id=uuid.UUID(int=5)), created=True)

    async def status(*_a: Any) -> str:
        return w.status

    async def send(self: Any, *_a: Any) -> None:
        return None

    monkeypatch.setattr(service, 'project_tx', tx)
    for name, fn in (
        ('body_of', body_of),
        ('clocks_for_keys', clocks),
        ('replace_segments', replace),
        ('lock_clocks', lock),
        ('photo_count', count),
        ('own_time_count', own),
    ):
        monkeypatch.setattr(repo, name, fn)
    monkeypatch.setattr(service, 'open_operation', open_operation)
    monkeypatch.setattr(service, 'save_label_operation', save)
    monkeypatch.setattr(service, 'start_job', start_job)
    monkeypatch.setattr(service, 'lock_label_operation_status', status)
    monkeypatch.setattr(service.Outbox, 'send', send)
    return w


def _edit(offset: int | None = 192, *, expected: int = 0, dry: bool = False) -> CameraClockEdit:
    segments = (
        [] if offset is None else [{'raw_from': None, 'raw_to': None, 'offset_seconds': offset}]
    )
    return CameraClockEdit.model_validate(
        {'segments': segments, 'expected_revision': expected, 'dry_run': dry}
    )


async def _put(edit: CameraClockEdit, camera_id: uuid.UUID = CAMERA_ID) -> Any:
    return await service.put_clock(SESSION, PROJECT, camera_id, edit)


# --- the kind of operation ----------------------------------------------------------------------


def test_the_operation_kind_is_a_library_kind_with_a_sentence_that_names_the_camera_and_the_change() -> (
    None
):
    assert CAMERA_CLOCK in LIBRARY_OPERATION_KINDS
    params = {
        'n_photos': 1240,
        'camera': 'Canon EOS R5',
        'serial_suffix': 'ABCD',
        'before': [],
        'after': [clock.Segment(None, None, 192).as_json()],
    }
    assert OPERATION_SENTENCES[CAMERA_CLOCK](params) == (
        'Set the clock of Canon EOS R5 (serial ending ABCD) 3 min 12 s later'
    )
    removed = {**params, 'before': params['after'], 'after': []}
    assert OPERATION_SENTENCES[CAMERA_CLOCK](removed) == (
        'Took off the clock change of Canon EOS R5 (serial ending ABCD)'
    )


# --- the edit -----------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_dry_run_counts_the_photos_and_writes_nothing(world: World) -> None:
    result = await _put(_edit(dry=True))
    assert (result.dry_run, result.n_photos, result.own_time_photos) == (True, 1240, 3)
    assert result.op_id is None
    assert result.job_id is None
    assert 'keep a time you set yourself' in result.reach
    assert (world.replaced, world.opened, world.saved, world.jobs, world.locks) == (
        [],
        [],
        [],
        [],
        0,
    )


@pytest.mark.asyncio
async def test_an_edit_writes_the_segments_one_operation_and_the_job_in_one_go(
    world: World,
) -> None:
    result = await _put(_edit())
    assert world.locks == 1
    assert world.replaced == [(KEY, [clock.Segment(None, None, 192)], 'human:library')]
    [opened] = world.opened
    assert opened['kind'] == CAMERA_CLOCK
    assert opened['params']['before'] == []
    assert opened['params']['after'] == [clock.Segment(None, None, 192).as_json()]
    assert world.saved[-1]['status'] == 'written'
    assert world.saved[-1]['params']['revision'] == 1
    [job] = world.jobs
    assert (job['kind'], job['params']) == (
        'library_camera_clock_apply',
        {'op_id': str(uuid.UUID(int=77))},
    )
    assert (result.op_id, result.job_id) == (str(uuid.UUID(int=77)), str(uuid.UUID(int=5)))
    assert result.camera.revision == 1


@pytest.mark.asyncio
async def test_the_answer_and_the_job_never_carry_the_serial(world: World) -> None:
    result = await _put(_edit())
    assert SERIAL not in result.model_dump_json()
    assert SERIAL not in repr(world.jobs)
    assert result.camera.serial_suffix == 'ABCD'
    assert result.camera.camera_id == str(CAMERA_ID)


@pytest.mark.asyncio
async def test_a_stale_revision_is_a_409_and_writes_nothing(world: World) -> None:
    world.revision = 5
    with pytest.raises(RequestRejectedError) as caught:
        await _put(_edit(expected=2))
    assert caught.value.status_code == 409
    assert caught.value.detail['error'] == 'revision_conflict'
    assert caught.value.detail['current_revision'] == 5
    assert (world.replaced, world.opened, world.jobs) == ([], [], [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'segments',
    [
        [
            {'raw_from': None, 'raw_to': None, 'offset_seconds': 5},
            {'raw_from': '2026-01-01T00:00:00', 'raw_to': None, 'offset_seconds': 6},
        ],
        [{'raw_from': None, 'raw_to': None, 'offset_seconds': 0}],
        [{'raw_from': '2026-02-01T00:00:00', 'raw_to': '2026-01-01T00:00:00', 'offset_seconds': 6}],
    ],
)
async def test_overlapping_ranges_a_zero_offset_and_a_backwards_range_are_a_422(
    world: World, segments: list[dict[str, Any]]
) -> None:
    edit = CameraClockEdit.model_validate({'segments': segments, 'expected_revision': 0})
    with pytest.raises(RequestRejectedError) as caught:
        await _put(edit)
    assert caught.value.status_code == 422
    assert (world.replaced, world.opened, world.jobs) == ([], [], [])


def test_an_offset_beyond_a_year_and_a_day_is_refused_by_the_wire_model() -> None:
    with pytest.raises(ValueError, match='less than or equal'):
        _edit(clock.MAX_OFFSET_SECONDS + 1)


@pytest.mark.asyncio
async def test_a_body_no_photo_names_is_a_404(world: World) -> None:
    with pytest.raises(RequestRejectedError) as caught:
        await _put(_edit(), uuid.UUID(int=123))
    assert caught.value.status_code == 404
    assert caught.value.detail['error'] == 'not_found'
    world.body = None
    with pytest.raises(RequestRejectedError) as gone:
        await _put(_edit())
    assert gone.value.status_code == 404


@pytest.mark.asyncio
async def test_asking_for_the_clock_it_already_has_writes_nothing(world: World) -> None:
    world.segments = [clock.Segment(None, None, 192)]
    world.revision = 3
    result = await _put(_edit(192, expected=3))
    assert (world.replaced, world.opened, world.jobs) == ([], [], [])
    assert result.op_id is None


@pytest.mark.asyncio
async def test_no_segments_takes_the_clock_off(world: World) -> None:
    world.segments = [clock.Segment(None, None, 192)]
    world.revision = 3
    await _put(_edit(None, expected=3))
    assert world.replaced[0][1] == []
    assert world.opened[0]['params']['before'] == [clock.Segment(None, None, 192).as_json()]


# --- the undo -----------------------------------------------------------------------------------


def _params(before: list[clock.Segment], revision: int) -> dict[str, Any]:
    return {
        'n_photos': 1240,
        'camera_key': KEY,
        'camera': 'Canon EOS R5',
        'serial_suffix': 'ABCD',
        'before': [s.as_json() for s in before],
        'after': [],
        'revision': revision,
    }


@pytest.mark.asyncio
async def test_undo_writes_the_earlier_segments_back_marks_it_undone_and_starts_the_job(
    world: World,
) -> None:
    world.revision = 4
    before = [clock.Segment(None, None, 60)]
    n = await service.undo_clock(SESSION, PROJECT, uuid.UUID(int=77), _params(before, 4))
    assert n == 1240
    assert world.replaced == [(KEY, before, 'human:library')]
    assert world.saved[-1]['status'] == 'undone'
    assert world.saved[-1]['undone_at'] is not None
    assert [j['kind'] for j in world.jobs] == ['library_camera_clock_apply']


@pytest.mark.asyncio
async def test_undo_of_an_operation_a_later_change_followed_is_a_409(world: World) -> None:
    world.revision = 9
    with pytest.raises(RequestRejectedError) as caught:
        await service.undo_clock(SESSION, PROJECT, uuid.UUID(int=77), _params([], 4))
    assert caught.value.status_code == 409
    assert world.replaced == []


@pytest.mark.asyncio
async def test_undo_twice_is_a_409_already_undone(world: World) -> None:
    world.status = 'undone'
    with pytest.raises(RequestRejectedError) as caught:
        await service.undo_clock(SESSION, PROJECT, uuid.UUID(int=77), _params([], 0))
    assert caught.value.detail['error'] == 'already_undone'


# --- the list -----------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_list_serves_a_name_with_the_end_of_the_serial_and_the_clock_in_words(
    monkeypatch: pytest.MonkeyPatch, world: World
) -> None:
    world.segments = [clock.Segment(None, None, 192)]
    world.revision = 2
    other = repo.Body(clock.digest_of('model:|iPhone 15'), None, None, 'iPhone 15')

    async def bodies(_s: Any, _p: Any, after: str, limit: int) -> list[repo.Body]:
        assert after == ''
        assert limit == 3
        return [BODY, other, repo.Body('f' * 32, None, None, 'Third')]

    monkeypatch.setattr(repo, 'bodies_after', bodies)
    page = await service.list_cameras(SESSION, PROJECT, cursor=None, limit=2)
    assert [c.name for c in page.cameras] == ['Canon EOS R5 (serial ending ABCD)', 'iPhone 15']
    assert page.cameras[0].segments[0].words == 'All photos, 3 min 12 s later'
    assert page.next_cursor
    assert SERIAL not in page.model_dump_json()


@pytest.mark.asyncio
async def test_a_cursor_of_another_list_is_refused(world: World) -> None:
    with pytest.raises(CursorError):
        await service.list_cameras(SESSION, PROJECT, cursor='garbage', limit=2)


# --- the reference pair -------------------------------------------------------------------------


def _times(
    serial: str | None, taken: dt.datetime | None, raw: dt.datetime | None, model: str = 'EOS R5'
) -> repo.PhotoTimes:
    return repo.PhotoTimes(1, serial, 'Canon', model, raw, taken)


@pytest.fixture
def pair(monkeypatch: pytest.MonkeyPatch, world: World) -> dict[str, repo.PhotoTimes | None]:
    photos: dict[str, repo.PhotoTimes | None] = {}

    async def photo_times(_s: Any, _p: Any, image_id: uuid.UUID) -> Any:
        return photos.get(image_id.hex)

    monkeypatch.setattr(repo, 'photo_times', photo_times)
    return photos


REF, FIX = 'a' * 32, 'b' * 32


@pytest.mark.asyncio
async def test_the_pair_suggests_the_offset_that_aligns_the_second_photo_and_names_its_body(
    pair: dict[str, repo.PhotoTimes | None], world: World
) -> None:
    pair[REF] = _times('REFSERIAL', T, T)
    pair[FIX] = _times(SERIAL, T, T - dt.timedelta(seconds=192))
    got = await service.clock_from_pair(
        SESSION, PROJECT, ClockPairRequest(reference_image_id=REF, image_id=FIX)
    )
    assert got.offset_seconds == 192
    assert got.camera_id == str(CAMERA_ID)
    assert got.words == '3 min 12 s later'
    assert 'behind' in got.sentence
    assert world.replaced == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('ref', 'fix'),
    [
        (_times('S1', None, None), _times('S2', T, T)),
        (_times('S1', T, T), _times('S2', T, None)),
        (_times('S1', T, T), _times(None, T, T, model='')),
        (_times('S1', T, T), _times('S1', T, T)),
    ],
)
async def test_the_pair_refuses_a_photo_with_no_time_or_no_camera_and_two_photos_of_one_body(
    pair: dict[str, repo.PhotoTimes | None], ref: repo.PhotoTimes, fix: repo.PhotoTimes
) -> None:
    pair[REF], pair[FIX] = ref, fix
    with pytest.raises(RequestRejectedError) as caught:
        await service.clock_from_pair(
            SESSION, PROJECT, ClockPairRequest(reference_image_id=REF, image_id=FIX)
        )
    assert caught.value.status_code == 422


@pytest.mark.asyncio
async def test_a_photo_the_library_does_not_show_is_a_404_for_a_pair(
    pair: dict[str, repo.PhotoTimes | None],
) -> None:
    pair[REF] = _times('S1', T, T)
    with pytest.raises(RequestRejectedError) as caught:
        await service.clock_from_pair(
            SESSION, PROJECT, ClockPairRequest(reference_image_id=REF, image_id=FIX)
        )
    assert caught.value.status_code == 404
    with pytest.raises(RequestRejectedError) as bad:
        await service.clock_from_pair(
            SESSION, PROJECT, ClockPairRequest(reference_image_id='nope', image_id=FIX)
        )
    assert bad.value.status_code == 404


# --- the apply job ------------------------------------------------------------------------------


class Ctx:
    """The handler's view of a job: its params, a saved checkpoint and a log of progress."""

    def __init__(
        self, resume: dict[str, Any] | None = None, cancel_after: int | None = None
    ) -> None:
        self.params = {'op_id': str(uuid.UUID(int=77))}
        self.resume_from = resume
        self.job_id = uuid.UUID(int=9)
        self.checkpoints: list[dict[str, Any]] = []
        self._cancel_after = cancel_after

    def cancelled(self) -> bool:
        return self._cancel_after is not None and len(self.checkpoints) >= self._cancel_after

    async def checkpoint(self, state: dict[str, Any]) -> None:
        self.checkpoints.append(state)

    async def progress(self, *_a: Any) -> None:
        return None


def _ctx(*args: Any, **kwargs: Any) -> Any:
    """A :class:`Ctx` where a job context is asked for."""
    return Ctx(*args, **kwargs)


@pytest.fixture
def job(monkeypatch: pytest.MonkeyPatch, world: World) -> SimpleNamespace:
    seen = SimpleNamespace(chunks=[], stacks=[], events=[], afters=[])

    @asynccontextmanager
    async def bound(_ctx: Any) -> Any:
        yield PROJECT

    @asynccontextmanager
    async def factory_ctx() -> Any:
        yield object()

    class Factory:
        def __call__(self) -> Any:
            return factory_ctx()

    async def get_op(_s: Any, _p: Any, _op: Any) -> Any:
        return SimpleNamespace(params={'camera_key': KEY})

    async def chunk(project: Any, digest: str, after: int) -> tuple[list[int], list[int]]:
        seen.afters.append((digest, after))
        if not seen.chunks:
            return [], []
        return seen.chunks.pop(0)

    async def after_time_change(project: Any, keys: Any) -> bool:
        seen.stacks.append(sorted(keys))
        return True

    async def start_or_busy(project: Any, kind: str, key: str, **kw: Any) -> bool:
        seen.events.append((kind, kw['params']))
        return True

    monkeypatch.setattr(service, 'bound_job_project', bound)
    monkeypatch.setattr(service, 'async_session_factory', lambda: Factory())
    monkeypatch.setattr(service, 'get_label_operation', get_op)
    monkeypatch.setattr(service, '_chunk', chunk)
    monkeypatch.setattr(service.stack_chain, 'after_time_change', after_time_change)
    monkeypatch.setattr(service, 'start_job_or_busy', start_or_busy)
    return seen


@pytest.mark.asyncio
async def test_the_job_walks_the_body_by_key_checkpoints_each_chunk_reruns_stacks_and_starts_the_events(
    job: SimpleNamespace,
) -> None:
    job.chunks = [([1, 2, 3], [2, 3]), ([4, 5], [])]
    ctx = _ctx()
    result = await service.run_apply_job(ctx)
    assert result == {'photos': 5, 'moved': 2}
    assert job.afters == [(BODY.digest, 0), (BODY.digest, 3), (BODY.digest, 5)]
    assert job.stacks == [[2, 3]]
    assert ctx.checkpoints[-1] == {'after': 5, 'photos': 5, 'moved': 2}
    assert job.events == [('library_events_build', {'scope': 'incremental'})]


@pytest.mark.asyncio
async def test_a_job_that_moved_no_photo_starts_no_events_run(job: SimpleNamespace) -> None:
    job.chunks = [([1, 2], [])]
    assert await service.run_apply_job(_ctx()) == {'photos': 2, 'moved': 0}
    assert job.stacks == []
    assert job.events == []


@pytest.mark.asyncio
async def test_a_killed_job_resumes_after_its_last_chunk(job: SimpleNamespace) -> None:
    job.chunks = [([8, 9], [9])]
    result = await service.run_apply_job(_ctx({'after': 7, 'photos': 7, 'moved': 1}))
    assert job.afters[0] == (BODY.digest, 7)
    assert result == {'photos': 9, 'moved': 2}


@pytest.mark.asyncio
async def test_a_cancelled_job_stops_between_chunks(job: SimpleNamespace) -> None:
    job.chunks = [([1], [1]), ([2], [2])]
    result = await service.run_apply_job(_ctx(cancel_after=1))
    assert result == {'cancelled': True, 'photos': 1, 'moved': 1}
    assert job.events == []
